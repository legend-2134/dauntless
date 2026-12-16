mod harness;

use harness::*;
use solana_instruction::error::InstructionError;
use solana_signer::Signer;
use solana_transaction_error_shim::custom_code;
use unbound_common::propamm::*;

const BASE: u64 = 400_000_000_000_000; // 400M $DAUNTLESS (6 dec) POL
const OFFSET: u64 = 600_000_000_000_000; // 600M virtual
const FLOOR: u64 = 20_000_000_000_000; // 20M never sold

fn quote_amount(dec: u8) -> u64 {
    if dec == 9 {
        50_000_000_000 // 50 SOL
    } else {
        8_000_000_000 // 8,000 USDC
    }
}

fn live_pool(dec: u8, seed: u8) -> PoolEnv {
    let mut env = PoolEnv::new(dec, seed);
    env.init_and_fund(BASE, quote_amount(dec), OFFSET, FLOOR);
    let cu = env.rotate_brain(&test_weights(1), 1);
    assert_eq!(cu.chunks.len(), 18);
    env
}

mod solana_transaction_error_shim {
    use litesvm::types::FailedTransactionMetadata;
    use solana_instruction::error::InstructionError;
    use solana_transaction_error::TransactionError;

    pub fn custom_code(e: &FailedTransactionMetadata) -> Option<u32> {
        match &e.err {
            TransactionError::InstructionError(_, InstructionError::Custom(c)) => Some(*c),
            _ => None,
        }
    }
}

#[test]
fn lifecycle_wsol_and_usdc_pools() {
    for (dec, seed) in [(9u8, 0u8), (6, 7)] {
        let mut env = live_pool(dec, seed);
        let p0 = env.pool_state();
        assert_eq!(p0.quote_decimals, dec);
        assert_eq!(p0.base_decimals, 6);
        assert_eq!(p0.active_generation, 1);
        assert_eq!(p0.active_slot, 1, "first brain lands in slot B (standby of A)");
        assert_eq!(env.brain_data(1).len(), BRAIN_PDA_SIZE);

        // Retail buy.
        let qin = quote_amount(dec) / 1000;
        let ub0 = env.balance(&env.user_base);
        let m = env.swap(qin, 1, true).expect("buy");
        let got = env.balance(&env.user_base) - ub0;
        let ret = &m.return_data.data;
        assert_eq!(u64::from_le_bytes(ret[0..8].try_into().unwrap()), got);
        println!("[PROPAMM] dec={dec} retail buy CU={} out={got} fee_bps={}", m.compute_units_consumed, u32::from_le_bytes(ret[24..28].try_into().unwrap()));
        assert!(m.compute_units_consumed < 280_000);

        // Retail sell burns 30% of the fee from the vault, atomically.
        let supply0 = env.supply(&env.base_mint);
        let m = env.swap(got / 2, 1, false).expect("sell");
        let burn = u64::from_le_bytes(m.return_data.data[16..24].try_into().unwrap());
        let fee = u64::from_le_bytes(m.return_data.data[8..16].try_into().unwrap());
        assert!(burn > 0);
        assert_eq!(burn, fee * 3 / 10);
        assert_eq!(supply0 - env.supply(&env.base_mint), burn);
        println!("[PROPAMM] dec={dec} retail sell CU={} burn={burn}", m.compute_units_consumed);

        // Vault balances match tracked reserves (+ quote burn accumulator).
        let p = env.pool_state();
        assert_eq!(env.balance(&env.base_vault), p.reserve_base);
        assert_eq!(env.balance(&env.quote_vault), p.reserve_quote + p.quote_burn_accumulator);
        assert_eq!(p.base_burned_total, burn);

        // 100% emergency exit returns both vaults to the authority.
        let ab0 = env.balance(&env.auth_base);
        let aq0 = env.balance(&env.auth_quote);
        let vb = env.balance(&env.base_vault);
        let vq = env.balance(&env.quote_vault);
        let auth = env.authority.insecure_clone();
        let ix = env.ix_withdraw(u64::MAX, u64::MAX);
        env.send(&[ix], &[&auth]).expect("withdraw all");
        assert_eq!(env.balance(&env.base_vault), 0);
        assert_eq!(env.balance(&env.quote_vault), 0);
        assert_eq!(env.balance(&env.auth_base) - ab0, vb);
        assert_eq!(env.balance(&env.auth_quote) - aq0, vq);
        let p = env.pool_state();
        assert_eq!((p.reserve_base, p.reserve_quote, p.paused), (0, 0, 1));
        assert!(env.swap(1_000, 1, true).is_err());
    }
}

#[test]
fn shields_clip_ceiling_slippage_and_pause() {
    let mut env = live_pool(9, 1);
    let p = env.pool_state();
    // Clip cap: > 10% of real quote reserve.
    let e = env.swap(p.reserve_quote / 10 + 1, 1, true).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::ClipExceeded as u32));
    // Slippage guard.
    let e = env.swap(1_000_000_000, u64::MAX, true).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::SlippageExceeded as u32));

    // Pause blocks swaps; only the authority can toggle.
    let auth = env.authority.insecure_clone();
    let user = env.user.insecure_clone();
    let mut bad = env.ix_set_paused(true);
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());
    let ix = env.ix_set_paused(true);
    env.send(&[ix], &[&auth]).unwrap();
    let e = env.swap(1_000_000, 1, true).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::Paused as u32));
    let ix = env.ix_set_paused(false);
    env.send(&[ix], &[&auth]).unwrap();

    // Ceiling: recenter so only a sliver above the floor is sellable, then a buy that would
    // take more than reserve - floor reverts cleanly.
    let p = env.pool_state();
    let ix = env.ix_deposit(0, 0, p.virtual_token_offset, p.reserve_base - 1_000_000);
    env.send(&[ix], &[&auth]).unwrap();
    let e = env.swap(1_000_000_000, 1, true).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::CeilingBreached as u32));
}

#[test]
fn oracle_floor_and_fx_shield() {
    let mut env = live_pool(6, 2);
    let keeper = env.keeper.insecure_clone();
    // Never-set oracle => stale floor (>= 250 bps).
    let m = env.swap(1_000_000, 1, true).unwrap();
    assert!(u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap()) >= STALE_ORACLE_FEE_FLOOR_BPS);

    // Fresh oracle pinned at spot: fast path under 400 CU.
    let spot = env.pool_state().spot_q64().unwrap();
    let ix = env.ix_update_microprice(spot);
    let m = env.send(&[ix], &[&keeper]).unwrap();
    println!("[PROPAMM] UpdateMicroprice CU={}", m.compute_units_consumed);
    assert!(m.compute_units_consumed < 400, "UpdateMicroprice used {} CU", m.compute_units_consumed);
    // Wrong signer rejected.
    let user = env.user.insecure_clone();
    let mut bad = env.ix_update_microprice(spot);
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());

    // A large buy pushes spot well above the oracle: the FX shield binds.
    let big = env.pool_state().reserve_quote / 20;
    let m = env.swap(big, 1, true).unwrap();
    let fee_bps = u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap());
    assert!(fee_bps > STALE_ORACLE_FEE_FLOOR_BPS / 5, "fee {fee_bps}");
    let p = env.pool_state();
    let flags = p.ring[((p.ring_head as usize) + 15) & 15][7] as u8 / 4;
    assert!(flags & FLAG_FX_SHIELD != 0, "fx shield flag not set (flags {flags:#x}, fee {fee_bps})");

    // Let the oracle go stale (> 150 slots): floor applies again.
    let s = env.slot();
    env.warp(s + 151);
    let m = env.swap(1_000_000, 1, false).unwrap();
    assert!(u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap()) >= STALE_ORACLE_FEE_FLOOR_BPS);
}

#[test]
fn rotation_guards() {
    let mut env = live_pool(9, 3);
    let auth = env.authority.insecure_clone();
    let w2 = test_weights(2);
    let standby = env.brains[env.pool_state().standby_slot() as usize];
    let active = env.brains[env.pool_state().active_slot as usize];

    // Writing to the active slot is refused.
    let ix = env.ix_write_chunk(active, 0, &w2);
    assert!(env.send(&[ix], &[&auth]).is_err());
    // Non-authority writes are refused.
    let user = env.user.insecure_clone();
    let mut bad = env.ix_write_chunk(standby, 0, &w2);
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());

    for i in 0..BRAIN_CHUNK_COUNT {
        let ix = env.ix_write_chunk(standby, i, &w2);
        env.send(&[ix], &[&auth]).unwrap();
    }
    // Wrong signer for the receipt.
    let msg = env.rotation_msg(2, &w2);
    let rogue = solana_keypair::Keypair::new_from_array([99; 32]);
    let e = env.send(&[ed25519_ix(&rogue, &msg), env.ix_stage(standby, 2)], &[&auth]).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::BadSignature as u32));
    // Signature over different weights.
    let other = env.rotation_msg(2, &test_weights(3));
    let e = env.send(&[ed25519_ix(&env.brain_signer, &other), env.ix_stage(standby, 2)], &[&auth]).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::BadSignature as u32));
    // Missing Ed25519 instruction.
    assert!(env.send(&[env.ix_stage(standby, 2)], &[&auth]).is_err());
    // Skipped generation.
    let msg3 = env.rotation_msg(3, &w2);
    let e = env.send(&[ed25519_ix(&env.brain_signer, &msg3), env.ix_stage(standby, 3)], &[&auth]).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::BadGeneration as u32));

    // Valid stage; then writes are frozen until activation and the timelock holds.
    let m = env.send(&[ed25519_ix(&env.brain_signer, &msg), env.ix_stage(standby, 2)], &[&auth]).unwrap();
    println!("[PROPAMM] StageBrainRotation CU={}", m.compute_units_consumed);
    let ix = env.ix_write_chunk(standby, 0, &w2);
    let e = env.send(&[ix], &[&auth]).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::RotationPending as u32));
    // Swaps keep using the old brain during the timelock.
    env.swap(1_000_000, 1, true).unwrap();
    assert_eq!(env.pool_state().active_generation, 1);
    let e = env.send(&[env.ix_activate(standby)], &[&auth]).unwrap_err();
    assert_eq!(custom_code(&e), Some(PropError::TimelockActive as u32));
    let ready = env.pool_state().pending_activation_slot;
    env.warp(ready);
    env.send(&[env.ix_activate(standby)], &[&auth]).unwrap();
    let p = env.pool_state();
    assert_eq!((p.active_generation, p.rotation_nonce), (2, 2));
    // Replaying the old receipt fails (nonce + generation moved on).
    let e = env.send(&[ed25519_ix(&env.brain_signer, &msg), env.ix_stage(active, 2)], &[&auth]);
    assert!(e.is_err());
    let _ = InstructionError::Custom(0);
}

#[test]
fn authority_only_liquidity() {
    let mut env = live_pool(9, 4);
    let user = env.user.insecure_clone();
    let mut ix = env.ix_withdraw(1, 1);
    ix.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[ix], &[&user]).is_err());
    let mut ix = env.ix_deposit(1, 1, 0, 0);
    ix.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[ix], &[&user]).is_err());
    // Partial withdraw by the authority keeps state consistent.
    let auth = env.authority.insecure_clone();
    let p = env.pool_state();
    let ix = env.ix_withdraw(p.reserve_base / 10, p.reserve_quote / 10);
    env.send(&[ix], &[&auth]).unwrap();
    let q = env.pool_state();
    assert_eq!(q.reserve_base, p.reserve_base - p.reserve_base / 10);
    assert_eq!(env.balance(&env.base_vault), q.reserve_base);
}

#[test]
fn cu_probe_set_paused() {
    let mut env = live_pool(9, 5);
    let auth = env.authority.insecure_clone();
    let ix = env.ix_set_paused(false);
    let m = env.send(&[ix], &[&auth]).unwrap();
    println!("[PROPAMM] SetPaused CU={}", m.compute_units_consumed);
}

#[test]
fn cu_probe_fx_sell_trace() {
    let mut env = live_pool(9, 6);
    let keeper = env.keeper.insecure_clone();
    let m = env.swap(5_000_000_000, 1, true).unwrap();
    let got = u64::from_le_bytes(m.return_data.data[0..8].try_into().unwrap());
    let spot = env.pool_state().spot_q64().unwrap();
    env.send(&[env.ix_update_microprice(spot + spot / 50)], &[&keeper]).unwrap();
    let amt = (got / 2).min(env.pool_state().reserve_base / 20);
    let m = env.swap(amt, 1, false).unwrap();
    for l in m.logs.iter().filter(|l| l.contains("consumption") || l.contains("units")) {
        println!("[TRACE] {l}");
    }
    println!("[PROPAMM] fx sell CU={}", m.compute_units_consumed);
}
