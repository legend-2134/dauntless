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

    // Oracle 4% above the pool: a buy (adverse) pays at least gap + 15 bps; a sell does not.
    let spot = env.pool_state().spot_q64().unwrap();
    env.send(&[env.ix_update_microprice(spot + spot / 25)], &[&keeper]).unwrap();
    let gap = -div_bps(spot, spot + spot / 25) as u32;
    let m = env.swap(env.pool_state().reserve_quote / 1_000, 1, true).unwrap();
    let fee_bps = u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap());
    assert!(fee_bps >= gap + FX_SHIELD_MARGIN_BPS, "adverse buy fee {fee_bps} < gap {gap} + 15");
    let p = env.pool_state();
    let flags = p.ring[((p.ring_head as usize) + 15) & 15][7] as u8 / 4;
    assert!(flags & FLAG_FX_SHIELD != 0, "fx shield flag not set (flags {flags:#x}, fee {fee_bps})");
    let s = env.slot();
    env.warp(s + 1);
    let m = env.swap(1_000_000_000, 1, false).unwrap();
    let p = env.pool_state();
    let flags = p.ring[((p.ring_head as usize) + 15) & 15][7] as u8 / 4;
    let sell_fee = u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap());
    assert!(flags & FLAG_FX_SHIELD == 0, "favourable sell charged the shield ({sell_fee} bps)");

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


fn custom(r: Result<litesvm::types::TransactionMetadata, litesvm::types::FailedTransactionMetadata>) -> Option<u32> {
    match r {
        Ok(_) => None,
        Err(e) => custom_code(&e),
    }
}

#[test]
fn adverse_breaker_rejects_one_direction() {
    let mut env = live_pool(9, 8);
    let keeper = env.keeper.insecure_clone();
    let spot = env.pool_state().spot_q64().unwrap();
    // Oracle 12% above the pool: buys blocked, sells fine.
    env.send(&[env.ix_update_microprice(spot + spot * 12 / 100)], &[&keeper]).unwrap();
    let qin = env.pool_state().reserve_quote / 1_000;
    assert_eq!(custom(env.swap(qin, 1, true)), Some(PropError::AdverseGapBreaker as u32));
    let s = env.slot();
    env.warp(s + 1);
    env.swap(1_000_000_000, 1, false).expect("favourable sell");
    // Oracle stale: the breaker is off, the stale floor applies.
    let s = env.slot();
    env.warp(s + DEFAULT_MAX_ORACLE_STALENESS_SLOTS as u64 + 1);
    let m = env.swap(qin, 1, true).expect("buy with stale oracle");
    assert!(u32::from_le_bytes(m.return_data.data[24..28].try_into().unwrap()) >= STALE_ORACLE_FEE_FLOOR_BPS);
}

#[test]
fn repeg_lifecycle_cooldown_band_budget() {
    let mut env = live_pool(9, 9);
    let auth = env.authority.insecure_clone();
    let keeper = env.keeper.insecure_clone();
    let user = env.user.insecure_clone();
    // v1 pool: re-peg disabled.
    let spot0 = env.pool_state().spot_q64().unwrap();
    env.send(&[env.ix_update_microprice(spot0 + spot0 / 10)], &[&keeper]).unwrap();
    assert_eq!(custom(env.send(&[env.ix_repeg()], &[&keeper])), Some(PropError::RepegDisabled as u32));
    // Only the authority sets params; bad params refused.
    let params = env.default_repeg_params();
    let mut bad = env.ix_set_repeg_params(&params);
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());
    let ix = env.ix_set_repeg_params(&RepegParams { step_bps: 300, ..params });
    assert!(env.send(&[ix], &[&auth]).is_err());
    let m = env.send(&[env.ix_set_repeg_params(&params)], &[&auth]).unwrap();
    println!("[PROPAMM] SetRepegParams CU={}", m.compute_units_consumed);
    let p = env.pool_state();
    assert_eq!((p.version, p.repeg_band_bps, p.peg_anchor()), (2, 3_000, spot0));
    // Wrong signer.
    let mut bad = env.ix_repeg();
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());
    // One step; vaults and real reserves never move.
    let (vb, vq) = (env.balance(&env.base_vault), env.balance(&env.quote_vault));
    let p0 = env.pool_state();
    let m = env.send(&[env.ix_repeg()], &[&keeper]).unwrap();
    println!("[PROPAMM] Repeg CU={}", m.compute_units_consumed);
    assert!(m.compute_units_consumed < 20_000);
    let p1 = env.pool_state();
    let moved = div_bps(p1.spot_q64().unwrap(), p0.spot_q64().unwrap());
    assert!((249..=250).contains(&moved), "step {moved} bps");
    assert_eq!((p1.reserve_base, p1.reserve_quote), (p0.reserve_base, p0.reserve_quote));
    assert_eq!((env.balance(&env.base_vault), env.balance(&env.quote_vault)), (vb, vq));
    // Cooldown, then staleness.
    assert_eq!(custom(env.send(&[env.ix_repeg()], &[&keeper])), Some(PropError::RepegCooldown as u32));
    let s = env.slot();
    env.warp(s + 140);
    assert_eq!(custom(env.send(&[env.ix_repeg()], &[&keeper])), Some(PropError::RepegOracleStale as u32));
    // Keep stepping with a fresh oracle until the +10% oracle is reached.
    let oracle = spot0 + spot0 / 10;
    let mut steps = 1;
    loop {
        env.send(&[env.ix_update_microprice(oracle), env.ix_repeg()], &[&keeper]).map(|_| steps += 1).ok();
        let gap = div_bps(env.pool_state().spot_q64().unwrap(), oracle);
        if gap.abs() < 300 {
            break;
        }
        let s = env.slot();
        env.warp(s + 140);
        assert!(steps < 10);
    }
    assert_eq!(custom(env.send(&[env.ix_update_microprice(oracle), env.ix_repeg()], &[&keeper])), Some(PropError::RepegCooldown as u32));
    // Band: oracle at +80% of the anchor stops at +30%.
    let far = spot0 + spot0 * 8 / 10;
    let mut last = None;
    for _ in 0..40 {
        let s = env.slot();
        env.warp(s + 140);
        last = custom(env.send(&[env.ix_update_microprice(far), env.ix_repeg()], &[&keeper]));
        if last.is_some() {
            break;
        }
    }
    let p = env.pool_state();
    assert!(
        last == Some(PropError::RepegBandExhausted as u32) || last == Some(PropError::RepegBudgetExhausted as u32),
        "{last:?}"
    );
    assert!(div_bps(p.spot_q64().unwrap(), spot0) <= 3_000);
    assert!(p.repeg_window_used_bps <= p.repeg_window_budget_bps);
    // Past the breaker the adverse side is blocked until the authority re-anchors.
    let qin = p.reserve_quote / 1_000;
    assert_eq!(custom(env.swap(qin, 1, true)), Some(PropError::AdverseGapBreaker as u32));
    // DepositAndRecenter re-anchors (and resets the window) on a v2 pool.
    let (vb, vq) = solve_offsets(p.reserve_quote, p.reserve_base, far).unwrap();
    env.send(&[env.ix_deposit_v2(0, 0, vb, p.min_real_token_floor, vq)], &[&auth]).unwrap();
    let p = env.pool_state();
    assert!(div_bps(p.spot_q64().unwrap(), far).abs() <= 1);
    assert_eq!(p.peg_anchor(), p.spot_q64().unwrap());
    assert_eq!(p.repeg_window_used_bps, 0);
    env.send(&[env.ix_update_microprice(far)], &[&keeper]).unwrap();
    env.swap(qin, 1, true).expect("buy at the new peg");
}

#[test]
fn virtual_quote_offset_deposit_and_quote_floor() {
    let mut env = live_pool(9, 10);
    let auth = env.authority.insecure_clone();
    let p = env.pool_state();
    // Move the whole peg onto virtual quote (no virtual base).
    env.send(&[env.ix_deposit_v2(0, 0, 0, p.min_real_token_floor, p.reserve_quote)], &[&auth]).unwrap();
    let p = env.pool_state();
    assert_eq!(p.virtual_quote_offset, p.reserve_quote);
    assert_eq!(p.spot_q64().unwrap(), spot_q64(2 * p.reserve_quote, p.reserve_base).unwrap());
    let m = env.swap(p.reserve_quote / 100, 1, true).expect("buy with virtual quote");
    let got = u64::from_le_bytes(m.return_data.data[0..8].try_into().unwrap());
    let s = env.slot();
    env.warp(s + 1);
    env.swap(got / 2, 1, false).expect("sell with virtual quote");
    // Quote floor via SetRepegParams: sells may not dig into it.
    let p = env.pool_state();
    let params = RepegParams { min_real_quote_floor: p.reserve_quote - 1_000_000, ..env.default_repeg_params() };
    env.send(&[env.ix_set_repeg_params(&params)], &[&auth]).unwrap();
    let s = env.slot();
    env.warp(s + 1);
    assert_eq!(custom(env.swap(got / 4, 1, false)), Some(PropError::CeilingBreached as u32));
    // The 33-byte (v1) deposit form resets the virtual quote to 0.
    let p = env.pool_state();
    env.send(&[env.ix_deposit(0, 0, p.virtual_token_offset, p.min_real_token_floor)], &[&auth]).unwrap();
    assert_eq!(env.pool_state().virtual_quote_offset, 0);
    // Vaults still match the books.
    let p = env.pool_state();
    assert_eq!(env.balance(&env.base_vault), p.reserve_base);
    assert_eq!(env.balance(&env.quote_vault), p.reserve_quote + p.quote_burn_accumulator);
}

#[test]
fn oracle_keeper_rotation() {
    let mut env = live_pool(9, 11);
    let auth = env.authority.insecure_clone();
    let old = env.keeper.insecure_clone();
    let user = env.user.insecure_clone();
    let new_keeper = solana_keypair::Keypair::new_from_array([77; 32]);
    env.svm.airdrop(&new_keeper.pubkey(), 1_000_000_000).unwrap();
    let mut bad = env.ix_set_oracle_keeper(&new_keeper.pubkey());
    bad.accounts[0].pubkey = user.pubkey();
    assert!(env.send(&[bad], &[&user]).is_err());
    let zero = solana_address::Address::new_from_array([0; 32]);
    assert_eq!(custom(env.send(&[env.ix_set_oracle_keeper(&zero)], &[&auth])), Some(PropError::BadParams as u32));
    env.send(&[env.ix_set_oracle_keeper(&new_keeper.pubkey())], &[&auth]).unwrap();
    assert_eq!(env.pool_state().oracle_keeper, new_keeper.pubkey().to_bytes());
    let spot = env.pool_state().spot_q64().unwrap();
    assert!(env.send(&[env.ix_update_microprice(spot)], &[&old]).is_err());
    env.keeper = new_keeper.insecure_clone();
    env.send(&[env.ix_update_microprice(spot)], &[&new_keeper]).unwrap();
}

#[test]
fn v1_pool_upgraded_in_place_to_v2() {
    // A pool created and traded on the deployed v1 binary...
    let mut env = PoolEnv::new_with_program(9, 12, &program_v1_so());
    env.init_and_fund(BASE, quote_amount(9), OFFSET, FLOOR);
    env.rotate_brain(&test_weights(1), 1);
    let keeper = env.keeper.insecure_clone();
    let auth = env.authority.insecure_clone();
    env.swap(1_000_000_000, 1, true).expect("v1 buy");
    let spot = env.pool_state().spot_q64().unwrap();
    env.send(&[env.ix_update_microprice(spot)], &[&keeper]).unwrap();
    let before = env.svm.get_account(&env.pool).unwrap().data;
    assert_eq!(before[496], 1, "v1 version byte");
    assert!(before[640..704].iter().all(|b| *b == 0), "v1 tail is zero");
    // v1 has no re-peg instruction.
    assert!(env.send(&[env.ix_repeg()], &[&keeper]).is_err());
    // ...then the program is replaced under the same id: every byte of the pool is unchanged
    // and it still trades, with the v2 rules.
    env.upgrade_program(&program_so());
    assert_eq!(env.svm.get_account(&env.pool).unwrap().data, before);
    let p = env.pool_state();
    assert_eq!((p.version, p.virtual_quote_offset, p.repeg_band_bps), (1, 0, 0));
    let s = env.slot();
    env.warp(s + 1);
    env.send(&[env.ix_update_microprice(spot)], &[&keeper]).unwrap();
    env.swap(1_000_000_000, 1, true).expect("v2 buy on the v1 account");
    assert_eq!(custom(env.send(&[env.ix_repeg()], &[&keeper])), Some(PropError::RepegDisabled as u32));
    env.send(&[env.ix_set_repeg_params(&env.default_repeg_params())], &[&auth]).unwrap();
    assert_eq!(env.pool_state().version, 2);
    let spot = env.pool_state().spot_q64().unwrap();
    env.send(&[env.ix_update_microprice(spot + spot / 20), env.ix_repeg()], &[&keeper]).expect("first v2 re-peg");
    let p = env.pool_state();
    assert_eq!(env.balance(&env.base_vault), p.reserve_base);
    assert_eq!(env.balance(&env.quote_vault), p.reserve_quote + p.quote_burn_accumulator);
}
