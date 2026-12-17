//! 50-swap randomized LiteSVM exact-delta parity suite.
//!
//! Every swap is quoted through the `Amm` trait (state from `update`, slot from `ClockRef`) and
//! then executed on the real sBPFv3 program. Successful swaps must deliver exactly the quoted
//! output to the user's destination token account; rejected swaps must fail on-chain with the
//! same `PropError` the quoter returned. Covers WSOL-style (9 dec) and USDC-style (6 dec) quote
//! pools, asymmetric virtual reserves, ceiling reverts, multi-fill burst slots, stale-oracle and
//! FX floors, and a 100-slot timelocked brain rotation in the middle of trading. v2 adds the
//! adverse-gap breaker (matched rejections), keeper re-pegs (cooldown and band caps) and swaps on
//! a curve whose peg sits partly in `virtual_quote_offset`.

#[path = "../../unbound-propamm-prog/tests/harness.rs"]
mod harness;

use dauntless_jupiter_sdk::{PropAmm, SWAP_ACCOUNTS_LEN};
use harness::*;
use jupiter_amm_interface::{AccountMap, Amm, ClockRef, FlowType, QuoteParams, SwapMode, SwapParams};
use solana_address::Address;
use solana_instruction::error::InstructionError;
use solana_signer::Signer;
use solana_transaction_error::TransactionError;
use std::sync::atomic::Ordering;
use unbound_common::propamm::*;

const BASE: u64 = 400_000_000_000_000;
const OFFSET: u64 = 600_000_000_000_000;
const FLOOR: u64 = 20_000_000_000_000;
const SWAPS_PER_POOL: usize = 25;
const CU_TARGET: u64 = 235_000;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

fn account_map(env: &PoolEnv) -> AccountMap {
    let mut m = AccountMap::default();
    for a in [env.pool, env.brains[0], env.brains[1]] {
        m.insert(a, env.svm.get_account(&a).unwrap());
    }
    m
}

#[derive(Default)]
struct Tally {
    exact: usize,
    reverts_matched: usize,
    max_cu: u64,
    burst_fills: usize,
    stale_floor: usize,
    fx_shield: usize,
    ceiling: usize,
    swaps_during_timelock: usize,
    breaker: usize,
    repeg_ok: usize,
    repeg_cooldown: usize,
    repeg_band: usize,
    vq_swaps: usize,
}

/// Quotes through the Amm trait, executes on-chain, asserts parity. Returns Ok(out) or the
/// matched error code.
fn quote_and_swap(env: &mut PoolEnv, amm: &mut PropAmm, clock: &ClockRef, amount: u64, buy: bool, t: &mut Tally) -> Result<u64, u32> {
    amm.update(&account_map(env)).unwrap();
    clock.slot.store(env.slot(), Ordering::Relaxed);
    let (in_mint, out_mint) = if buy { (env.quote_mint, env.base_mint) } else { (env.base_mint, env.quote_mint) };
    let quoted = amm.quote(&QuoteParams {
        amount,
        input_mint: in_mint,
        output_mint: out_mint,
        swap_mode: SwapMode::ExactIn,
        onchain_flow_type: FlowType::Binary,
        request_flow_type: FlowType::Binary,
        api_org_id: None,
    });
    // Also check the swap account metas the SDK would hand to a router.
    let (src, dst) = if buy { (env.user_quote, env.user_base) } else { (env.user_base, env.user_quote) };
    let jup = Address::new_from_array([7; 32]);
    let metas = amm
        .get_swap_and_account_metas(&SwapParams {
            swap_mode: SwapMode::ExactIn,
            in_amount: amount,
            out_amount: quoted.as_ref().map(|q| q.out_amount).unwrap_or(0),
            source_mint: in_mint,
            destination_mint: out_mint,
            source_token_account: src,
            destination_token_account: dst,
            token_transfer_authority: env.user.pubkey(),
            user: env.user.pubkey(),
            payer: env.user.pubkey(),
            quote_mint_to_referrer: None,
            jupiter_program_id: &jup,
            missing_dynamic_accounts_as_default: false,
            auto_claim_cashback: false,
            request_flow_type: FlowType::Binary,
            api_org_id: None,
        })
        .unwrap()
        .account_metas;
    assert_eq!(metas.len(), SWAP_ACCOUNTS_LEN);
    assert_eq!(metas, env.ix_swap(amount, 0, buy).accounts);

    let pre_flags = {
        let p = amm.pool();
        dauntless_jupiter_sdk::quote_exact_in(p, amm.brain().unwrap(), env.slot(), amount, buy).map(|q| q.flags)
    };
    let before = env.balance(&dst);
    let min_out = quoted.as_ref().map(|q| q.out_amount).unwrap_or(1);
    let res = env.swap(amount, min_out, buy);
    match (quoted, res) {
        (Ok(q), Ok(meta)) => {
            let delta = env.balance(&dst) - before;
            assert_eq!(q.out_amount, delta, "quote/delta mismatch (buy={buy}, amount={amount})");
            assert_eq!(u64::from_le_bytes(meta.return_data.data[0..8].try_into().unwrap()), delta);
            t.exact += 1;
            if env.pool_state().virtual_quote_offset > 0 {
                t.vq_swaps += 1;
            }
            t.max_cu = t.max_cu.max(meta.compute_units_consumed);
            let f = pre_flags.unwrap();
            if f & FLAG_SAME_SLOT != 0 {
                t.burst_fills += 1;
            }
            if f & FLAG_STALE_FLOOR != 0 {
                t.stale_floor += 1;
            }
            if f & FLAG_FX_SHIELD != 0 {
                t.fx_shield += 1;
            }
            Ok(delta)
        }
        (Err(qe), Err(fail)) => {
            let code = match fail.err {
                TransactionError::InstructionError(_, InstructionError::Custom(c)) => c,
                other => panic!("on-chain failed with {other:?}, quoter said {qe}"),
            };
            let qs = qe.to_string();
            let want = format!("{:?}", prop_error_from(code));
            assert!(qs.contains(&want), "quoter error {qs} vs on-chain code {code} ({want})");
            t.reverts_matched += 1;
            if code == PropError::CeilingBreached as u32 {
                t.ceiling += 1;
            }
            if code == PropError::AdverseGapBreaker as u32 {
                t.breaker += 1;
            }
            Err(code)
        }
        (Ok(q), Err(fail)) => panic!("quoted {} but on-chain failed: {:?} {:?}", q.out_amount, fail.err, fail.meta.logs),
        (Err(qe), Ok(_)) => panic!("quoter rejected ({qe}) but on-chain succeeded"),
    }
}

fn prop_error_from(code: u32) -> PropError {
    use PropError::*;
    [Paused, ZeroAmount, ClipExceeded, CeilingBreached, SlippageExceeded, ZeroOutput, MathOverflow, BrainNotReady,
     InvariantViolated, EmptyReserves, BadAccount, BadSignature, TimelockActive, NoPendingRotation,
     RotationPending, BadChunk, BadGeneration, ReserveTooLarge, BadParams, AdverseGapBreaker, RepegDisabled,
     RepegCooldown, RepegOracleStale, RepegBelowTrigger, RepegBandExhausted, RepegBudgetExhausted]
        .into_iter()
        .find(|e| *e as u32 == code)
        .unwrap()
}

fn run_pool(quote_decimals: u8, seed: u8, rng: &mut Rng, t: &mut Tally) {
    let quote_amt = if quote_decimals == 9 { 50_000_000_000 } else { 8_000_000_000 };
    let mut env = PoolEnv::new(quote_decimals, seed);
    env.init_and_fund(BASE, quote_amt, OFFSET, FLOOR);
    env.rotate_brain(&test_weights(11), 1);
    let auth = env.authority.insecure_clone();
    let keeper = env.keeper.insecure_clone();
    let clock = ClockRef::default();
    let pool_data = env.svm.get_account(&env.pool).unwrap().data;
    let mut amm = PropAmm::new(env.pool, env.program_id, &pool_data, clock.clone()).unwrap();
    let mut held_base: u64 = 0;
    let w2 = test_weights(22);
    let mut rotation_stage: u8 = 0; // 0 none, 1 staged
    let mut done = 0usize;
    let mut step = 0u64;
    let mut repeg_visits = 0u64;
    let mut vq_done = false;

    while done < SWAPS_PER_POOL {
        step += 1;
        let p = env.pool_state();
        let scenario = step % 9;
        // Advance time unless this is part of a burst.
        if scenario != 3 && scenario != 4 {
            let s = env.slot();
            env.warp(s + rng.range(1, 4));
        }
        match scenario {
            // Fresh oracle near spot.
            0 => {
                let spot = p.spot_q64().unwrap();
                let jitter = rng.range(0, 40) as i128 - 20; // +-20 bps
                let px = (spot as i128 + spot as i128 * jitter / 10_000) as u128;
                env.send(&[env.ix_update_microprice(px)], &[&keeper]).unwrap();
            }
            // FX lag: oracle 3% away from spot, fresh.
            5 => {
                let spot = p.spot_q64().unwrap();
                let px = if rng.next() & 1 == 0 { spot - spot * 3 / 100 } else { spot + spot * 3 / 100 };
                env.send(&[env.ix_update_microprice(px)], &[&keeper]).unwrap();
            }
            // Stale oracle.
            6 => {
                let s = env.slot();
                env.warp(s + DEFAULT_MAX_ORACLE_STALENESS_SLOTS as u64 + rng.range(1, 30));
            }
            // Ceiling: pin the floor just under the real reserve and try a buy (expect revert),
            // then restore (keeping any virtual quote).
            7 => {
                let vq = p.virtual_quote_offset;
                let ix = env.ix_deposit_v2(0, 0, p.virtual_token_offset, p.reserve_base - 1_000, vq);
                env.send(&[ix], &[&auth]).unwrap();
                let fresh = env.pool_state().spot_q64().unwrap();
                env.send(&[env.ix_update_microprice(fresh)], &[&keeper]).unwrap();
                let r = quote_and_swap(&mut env, &mut amm, &clock, p.reserve_quote / 200, true, t);
                assert_eq!(r, Err(PropError::CeilingBreached as u32));
                let ix = env.ix_deposit_v2(0, 0, p.virtual_token_offset, FLOOR.min(p.reserve_base), vq);
                env.send(&[ix], &[&auth]).unwrap();
            }
            // Adverse gap past the breaker: the adverse direction must revert identically on both
            // sides; then the oracle comes back near spot.
            1 => {
                let spot = p.spot_q64().unwrap();
                let up = rng.next() & 1 == 0;
                let px = if up { spot + spot * 12 / 100 } else { spot - spot * 12 / 100 };
                env.send(&[env.ix_update_microprice(px)], &[&keeper]).unwrap();
                let amount = if up { p.reserve_quote / 500 } else { (p.reserve_base / 500).min(held_base.max(1)) };
                if up || held_base > 0 {
                    let r = quote_and_swap(&mut env, &mut amm, &clock, amount, up, t);
                    assert_eq!(r, Err(PropError::AdverseGapBreaker as u32));
                }
                env.send(&[env.ix_update_microprice(spot)], &[&keeper]).unwrap();
            }
            // Keeper re-peg toward an oracle 8% away (tight 400 bps band so the cap is reached);
            // every other visit skips the cooldown wait.
            2 => {
                if p.version < 2 {
                    let params = RepegParams { band_bps: 400, ..env.default_repeg_params() };
                    env.send(&[env.ix_set_repeg_params(&params)], &[&auth]).unwrap();
                }
                repeg_visits += 1;
                // Four attempts per visit: step, cooldown reject, step clipped at the band,
                // band reject; then re-anchor at the live spot.
                let spot = env.pool_state().spot_q64().unwrap();
                let px = if repeg_visits % 2 == 0 { spot + spot * 8 / 100 } else { spot - spot * 8 / 100 };
                for wait in [140u64, 0, 140, 140] {
                    let s = env.slot();
                    env.warp(s + wait.max(1));
                    match env.send(&[env.ix_update_microprice(px), env.ix_repeg()], &[&keeper]) {
                        Ok(_) => t.repeg_ok += 1,
                        Err(e) => match e.err {
                            TransactionError::InstructionError(_, InstructionError::Custom(c))
                                if c == PropError::RepegCooldown as u32 => t.repeg_cooldown += 1,
                            TransactionError::InstructionError(_, InstructionError::Custom(c))
                                if c == PropError::RepegBandExhausted as u32 => t.repeg_band += 1,
                            other => panic!("repeg failed: {other:?}"),
                        },
                    }
                }
                let params = RepegParams::of(&env.pool_state());
                env.send(&[env.ix_set_repeg_params(&params)], &[&auth]).unwrap();
                let spot = env.pool_state().spot_q64().unwrap();
                env.send(&[env.ix_update_microprice(spot)], &[&keeper]).unwrap();
            }
            // Clip cap breach.
            8 => {
                let r = quote_and_swap(&mut env, &mut amm, &clock, p.reserve_quote / 10 + 1, true, t);
                assert_eq!(r, Err(PropError::ClipExceeded as u32));
            }
            _ => {}
        }

        // Move part of the peg into virtual quote after the 14th swap (price steps up; the oracle
        // follows), so the rest of the run trades with `virtual_quote_offset > 0`.
        if done >= 14 && !vq_done {
            let p = env.pool_state();
            env.send(&[env.ix_deposit_v2(0, 0, 0, p.min_real_token_floor, p.reserve_quote / 10)], &[&auth]).unwrap();
            let spot = env.pool_state().spot_q64().unwrap();
            env.send(&[env.ix_update_microprice(spot)], &[&keeper]).unwrap();
            vq_done = true;
        }

        // Mid-run brain rotation: stage gen 2 after the 8th swap, keep trading through the
        // 100-slot timelock, activate once it passes.
        if done == 8 && rotation_stage == 0 {
            let standby = env.brains[env.pool_state().standby_slot() as usize];
            for i in 0..BRAIN_CHUNK_COUNT {
                let ix = env.ix_write_chunk(standby, i, &w2);
                env.send(&[ix], &[&auth]).unwrap();
            }
            let msg = env.rotation_msg(2, &w2);
            env.send(&[ed25519_ix(&env.brain_signer, &msg), env.ix_stage(standby, 2)], &[&auth]).unwrap();
            rotation_stage = 1;
        }
        if rotation_stage == 1 {
            let p = env.pool_state();
            if env.slot() >= p.pending_activation_slot {
                let b = env.brains[p.pending_slot as usize];
                env.send(&[env.ix_activate(b)], &[&auth]).unwrap();
                assert_eq!(env.pool_state().active_generation, 2);
                rotation_stage = 2;
            } else {
                t.swaps_during_timelock += 1;
                let s = env.slot();
                env.warp(s + 9); // reach activation within the run
            }
        }

        // The swap(s) for this step: scenario 3/4 = same-slot burst / sandwich of 3 fills.
        let fills = if scenario == 3 || scenario == 4 { 3 } else { 1 };
        for f in 0..fills {
            if done >= SWAPS_PER_POOL {
                break;
            }
            let p = env.pool_state();
            let buy = if scenario == 4 { f != 1 } else { held_base == 0 || rng.next() % 3 != 0 };
            let amount = if buy {
                let max = p.reserve_quote / 10;
                if scenario == 3 || scenario == 4 { rng.range(max / 4, max / 2) } else { rng.range(max / 2_000, max / 20) }
            } else {
                let max = (p.reserve_base / 10).min(held_base);
                rng.range(max / 50 + 1, max / 2 + 1)
            };
            if let Ok(out) = quote_and_swap(&mut env, &mut amm, &clock, amount, buy, t) {
                done += 1;
                if buy {
                    held_base += out;
                } else {
                    held_base -= amount;
                }
            }
        }
    }
    assert_eq!(rotation_stage, 2, "rotation must complete within the run");

    // Tracked reserves always equal vault balances (quote side plus the burn accumulator).
    let p = env.pool_state();
    assert_eq!(env.balance(&env.base_vault), p.reserve_base);
    assert_eq!(env.balance(&env.quote_vault), p.reserve_quote + p.quote_burn_accumulator);
}

#[test]
fn fifty_swap_litesvm_exact_delta_parity() {
    let mut rng = Rng(0xDA17_1E55_0000_0001);
    let mut t = Tally::default();
    run_pool(9, 20, &mut rng, &mut t); // WSOL-style
    run_pool(6, 30, &mut rng, &mut t); // USDC-style
    println!(
        "[PARITY] exact={}/{} reverts_matched={} burst_fills={} stale_floor={} fx_shield={} ceiling={} timelock_swaps={} breaker={} repeg_ok={} repeg_cooldown={} repeg_band={} vq_swaps={} max_swap_cu={}",
        t.exact, 2 * SWAPS_PER_POOL, t.reverts_matched, t.burst_fills, t.stale_floor, t.fx_shield, t.ceiling,
        t.swaps_during_timelock, t.breaker, t.repeg_ok, t.repeg_cooldown, t.repeg_band, t.vq_swaps, t.max_cu
    );
    assert_eq!(t.exact, 2 * SWAPS_PER_POOL);
    assert!(t.burst_fills > 0 && t.stale_floor > 0 && t.fx_shield > 0 && t.ceiling > 0 && t.swaps_during_timelock > 0);
    assert!(t.breaker > 0 && t.repeg_ok > 0 && t.repeg_cooldown > 0 && t.repeg_band > 0 && t.vq_swaps > 0);
    assert!(t.max_cu < CU_TARGET, "max swap CU {} >= {}", t.max_cu, CU_TARGET);
}
