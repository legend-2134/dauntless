//! Exports DAUNTLESS-PROPAMM parity vectors (JSON) from the canonical Rust core, for the
//! Python trainer and the in-browser TypeScript quoter:
//!
//!   cargo run -p dauntless-jupiter-sdk --bin propamm-vectors -- <out.json> [weights.bin]
//!
//! Without `weights.bin` the synthetic brain (`propamm::synthetic_weights(11)`) is used.
//! Integers above 2^53 are written as decimal strings.

#![recursion_limit = "512"]

use dauntless_jupiter_sdk::{quote_exact_in, BrainBlob};
use serde_json::{json, Value};
use std::mem::offset_of;
use unbound_common::onchain::{eval_reflex_bitnet, REFLEX_WEIGHTS_BLOB_SIZE};
use unbound_common::propamm::*;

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

fn pool_bytes(p: &PoolState) -> String {
    let mut b = vec![0u8; POOL_STATE_SIZE];
    p.store(&mut b).unwrap();
    hex(&b)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn layout() -> Value {
    json!({
        "pool_state_size": POOL_STATE_SIZE,
        "brain_header_size": BRAIN_HEADER_SIZE,
        "brain_pda_size": BRAIN_PDA_SIZE,
        "offsets": {
            "discriminator": offset_of!(PoolState, discriminator),
            "authority": offset_of!(PoolState, authority),
            "oracle_keeper": offset_of!(PoolState, oracle_keeper),
            "brain_signer": offset_of!(PoolState, brain_signer),
            "base_mint": offset_of!(PoolState, base_mint),
            "quote_mint": offset_of!(PoolState, quote_mint),
            "base_vault": offset_of!(PoolState, base_vault),
            "quote_vault": offset_of!(PoolState, quote_vault),
            "brains": offset_of!(PoolState, brains),
            "reserve_base": offset_of!(PoolState, reserve_base),
            "reserve_quote": offset_of!(PoolState, reserve_quote),
            "virtual_token_offset": offset_of!(PoolState, virtual_token_offset),
            "min_real_token_floor": offset_of!(PoolState, min_real_token_floor),
            "inventory_anchor_base": offset_of!(PoolState, inventory_anchor_base),
            "oracle_price_q64": offset_of!(PoolState, oracle_price_q64),
            "oracle_updated_slot": offset_of!(PoolState, oracle_updated_slot),
            "twap_q64": offset_of!(PoolState, twap_q64),
            "last_swap_slot": offset_of!(PoolState, last_swap_slot),
            "intra_slot_signed_flow": offset_of!(PoolState, intra_slot_signed_flow),
            "ema4": offset_of!(PoolState, ema4),
            "ema16": offset_of!(PoolState, ema16),
            "ema64": offset_of!(PoolState, ema64),
            "quote_burn_accumulator": offset_of!(PoolState, quote_burn_accumulator),
            "base_burned_total": offset_of!(PoolState, base_burned_total),
            "quote_fees_total": offset_of!(PoolState, quote_fees_total),
            "base_fees_total": offset_of!(PoolState, base_fees_total),
            "swap_count": offset_of!(PoolState, swap_count),
            "pending_activation_slot": offset_of!(PoolState, pending_activation_slot),
            "rotation_nonce": offset_of!(PoolState, rotation_nonce),
            "median_size_bps": offset_of!(PoolState, median_size_bps),
            "intra_slot_fills": offset_of!(PoolState, intra_slot_fills),
            "active_generation": offset_of!(PoolState, active_generation),
            "pending_generation": offset_of!(PoolState, pending_generation),
            "max_oracle_staleness_slots": offset_of!(PoolState, max_oracle_staleness_slots),
            "max_clip_bps": offset_of!(PoolState, max_clip_bps),
            "streak": offset_of!(PoolState, streak),
            "version": offset_of!(PoolState, version),
            "pool_bump": offset_of!(PoolState, pool_bump),
            "active_slot": offset_of!(PoolState, active_slot),
            "pending_slot": offset_of!(PoolState, pending_slot),
            "paused": offset_of!(PoolState, paused),
            "base_decimals": offset_of!(PoolState, base_decimals),
            "quote_decimals": offset_of!(PoolState, quote_decimals),
            "ring_head": offset_of!(PoolState, ring_head),
            "last_dir": offset_of!(PoolState, last_dir),
            "brain_bumps": offset_of!(PoolState, brain_bumps),
            "ring": offset_of!(PoolState, ring),
            "virtual_quote_offset": offset_of!(PoolState, virtual_quote_offset),
            "min_real_quote_floor": offset_of!(PoolState, min_real_quote_floor),
            "last_repeg_slot": offset_of!(PoolState, last_repeg_slot),
            "peg_anchor_q64": offset_of!(PoolState, peg_anchor_q64),
            "repeg_window_start_slot": offset_of!(PoolState, repeg_window_start_slot),
            "repeg_band_bps": offset_of!(PoolState, repeg_band_bps),
            "repeg_step_bps": offset_of!(PoolState, repeg_step_bps),
            "repeg_trigger_bps": offset_of!(PoolState, repeg_trigger_bps),
            "repeg_cooldown_slots": offset_of!(PoolState, repeg_cooldown_slots),
            "repeg_max_staleness_slots": offset_of!(PoolState, repeg_max_staleness_slots),
            "repeg_window_used_bps": offset_of!(PoolState, repeg_window_used_bps),
            "repeg_window_budget_bps": offset_of!(PoolState, repeg_window_budget_bps),
            "reserved2": offset_of!(PoolState, reserved2),
        },
        "brain_header_offsets": {
            "discriminator": offset_of!(BrainHeader, discriminator),
            "pool": offset_of!(BrainHeader, pool),
            "weights_sha256": offset_of!(BrainHeader, weights_sha256),
            "generation": offset_of!(BrainHeader, generation),
            "chunk_bitmap": offset_of!(BrainHeader, chunk_bitmap),
            "slot_index": offset_of!(BrainHeader, slot_index),
            "sealed": offset_of!(BrainHeader, sealed),
            "bump": offset_of!(BrainHeader, bump),
        }
    })
}

/// One standalone case (no state carried forward): features, logits, quote or error, post-pool.
fn case_json(pool: &PoolState, weights: &[u8], brain: &BrainBlob, slot: u64, amount: u64, buy: bool) -> Value {
    let mut f = [0i8; 256];
    let feats_ok = build_features(pool, slot, amount, buy, &mut f).is_ok();
    let logits = if feats_ok { eval_reflex_bitnet(weights, &f).unwrap().to_vec() } else { vec![] };
    let (result, post) = match quote_exact_in(pool, brain, slot, amount, buy) {
        Ok(q) => {
            let mut after = *pool;
            apply_swap(&mut after, slot, &q).unwrap();
            (
                json!({ "ok": {
                    "out_amount": q.out_amount.to_string(),
                    "fee_amount": q.fee_amount.to_string(),
                    "burn_amount": q.burn_amount.to_string(),
                    "retained_fee": q.retained_fee.to_string(),
                    "fee_bps": q.fee_bps,
                    "neural_fee_bps": q.neural_fee_bps,
                    "base_fee_bps": q.terms.base_fee_bps,
                    "surge_bps": q.terms.surge_bps,
                    "slope_q32": q.terms.slope_q32.to_string(),
                    "adverse_oracle_div_bps": q.adverse_oracle_div_bps,
                    "flags": q.flags,
                }}),
                Value::String(pool_bytes(&after)),
            )
        }
        Err(e) => (json!({ "err": format!("{e:?}") }), Value::Null),
    };
    json!({
        "pool_hex": pool_bytes(pool), "slot": slot.to_string(), "in_amount": amount.to_string(),
        "quote_to_base": buy, "features": if feats_ok { Value::from(f.to_vec()) } else { Value::Null },
        "logits": logits, "result": result, "post_pool_hex": post,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).expect("usage: propamm-vectors <out.json> [weights.bin]");
    let (weights, weights_label) = match args.get(2) {
        Some(p) => (std::fs::read(p).expect("read weights"), p.clone()),
        None => {
            let mut w = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
            synthetic_weights(11, &mut w);
            (w, "synthetic_weights(11)".to_string())
        }
    };
    assert_eq!(weights.len(), REFLEX_WEIGHTS_BLOB_SIZE);
    let brain = BrainBlob::from_weights(&weights, 1, [0u8; 32]);

    let mut rng = Rng(0x5EED_0000_DA17_1E55);
    let mut cases = Vec::new();
    for (pool_idx, quote_decimals) in [9u8, 6].into_iter().enumerate() {
        let mut pool = PoolState::zeroed();
        pool.discriminator = POOL_DISCRIMINATOR;
        pool.version = 1;
        pool.pending_slot = NO_PENDING_SLOT;
        pool.base_decimals = 6;
        pool.quote_decimals = quote_decimals;
        pool.reserve_base = 400_000_000_000_000;
        pool.reserve_quote = if quote_decimals == 9 { 50_000_000_000 } else { 8_000_000_000 };
        pool.virtual_token_offset = 600_000_000_000_000;
        pool.min_real_token_floor = 20_000_000_000_000;
        pool.inventory_anchor_base = pool.reserve_base;
        pool.max_clip_bps = DEFAULT_MAX_CLIP_BPS;
        pool.max_oracle_staleness_slots = DEFAULT_MAX_ORACLE_STALENESS_SLOTS;
        pool.active_generation = 1;
        pool.set_twap(pool.spot_q64().unwrap());
        let mut slot = 10_000u64 + pool_idx as u64 * 1_000;
        let mut held = 0u64;
        for step in 0..90u64 {
            match step % 11 {
                0 => {
                    let spot = pool.spot_q64().unwrap();
                    let j = rng.range(0, 80) as i128 - 40;
                    pool.set_oracle_price((spot as i128 + spot as i128 * j / 10_000) as u128);
                    pool.oracle_updated_slot = slot;
                }
                5 => {
                    let spot = pool.spot_q64().unwrap();
                    pool.set_oracle_price(if rng.next() & 1 == 0 { spot - spot / 25 } else { spot + spot / 25 });
                    pool.oracle_updated_slot = slot;
                }
                7 => slot += 160,
                _ => {}
            }
            if step % 4 != 3 {
                slot += rng.range(0, 3);
            }
            let buy = held == 0 || rng.next() % 2 == 0;
            let amount = match step % 13 {
                12 => pool.reserve_quote / 10 + 1, // clip breach
                9 => {
                    let mut p2 = pool;
                    p2.min_real_token_floor = p2.reserve_base - 1_000;
                    // ceiling case recorded against a modified pool
                    let a = p2.reserve_quote / 200;
                    let mut f = [0i8; 256];
                    let pre = build_features(&p2, slot, a, true, &mut f).unwrap();
                    let _ = pre;
                    let logits = eval_reflex_bitnet(&weights, &f).unwrap();
                    let r = quote_exact_in(&p2, &brain, slot, a, true);
                    cases.push(json!({
                        "pool_hex": pool_bytes(&p2), "slot": slot.to_string(), "in_amount": a.to_string(),
                        "quote_to_base": true, "features": f.to_vec(), "logits": logits.to_vec(),
                        "result": { "err": format!("{:?}", r.unwrap_err()) }, "post_pool_hex": Value::Null,
                    }));
                    continue;
                }
                _ if buy => rng.range(pool.reserve_quote / 5_000, pool.reserve_quote / 40),
                _ => rng.range(1, (pool.reserve_base / 12).min(held).max(2)),
            };
            let buy = if step % 13 == 12 { true } else { buy };
            let mut f = [0i8; 256];
            let feats_ok = build_features(&pool, slot, amount, buy, &mut f).is_ok();
            let logits = if feats_ok { eval_reflex_bitnet(&weights, &f).unwrap().to_vec() } else { vec![] };
            let before = pool_bytes(&pool);
            let res = quote_exact_in(&pool, &brain, slot, amount, buy);
            let (result, post) = match res {
                Ok(q) => {
                    apply_swap(&mut pool, slot, &q).unwrap();
                    if buy {
                        held += q.out_amount;
                    } else {
                        held -= amount;
                    }
                    (
                        json!({ "ok": {
                            "out_amount": q.out_amount.to_string(),
                            "fee_amount": q.fee_amount.to_string(),
                            "burn_amount": q.burn_amount.to_string(),
                            "retained_fee": q.retained_fee.to_string(),
                            "fee_bps": q.fee_bps,
                            "neural_fee_bps": q.neural_fee_bps,
                            "base_fee_bps": q.terms.base_fee_bps,
                            "surge_bps": q.terms.surge_bps,
                            "slope_q32": q.terms.slope_q32.to_string(),
                            "adverse_oracle_div_bps": q.adverse_oracle_div_bps,
                            "flags": q.flags,
                        }}),
                        Value::String(pool_bytes(&pool)),
                    )
                }
                Err(e) => (json!({ "err": format!("{e:?}") }), Value::Null),
            };
            cases.push(json!({
                "pool_hex": before, "slot": slot.to_string(), "in_amount": amount.to_string(),
                "quote_to_base": buy, "features": if feats_ok { Value::from(f.to_vec()) } else { Value::Null },
                "logits": logits, "result": result, "post_pool_hex": post,
            }));
        }
        // Oracle-age sweep (no RNG use, so every case above is unchanged): fresh price, staleness
        // floor 900, ages across the healthy range, the 640-slot thermometer step, and past the floor.
        for age in [0u64, 300, 600, 639, 640, 700, 900, 901, 1_500] {
            for buy in [true, false] {
                let mut p = pool;
                p.max_oracle_staleness_slots = 900;
                p.set_oracle_price(p.spot_q64().unwrap());
                let s = slot + 2_000;
                p.oracle_updated_slot = s - age;
                let amount = if buy { p.reserve_quote / 400 } else { (p.reserve_base / 400).max(1) };
                cases.push(case_json(&p, &weights, &brain, s, amount, buy));
            }
        }
    }

    // v2 section: a pool with re-peg params and part of its peg in virtual quote, oracle swings
    // past the breaker in both directions, and a quote floor. Appended after the v1 cases so
    // their indices are unchanged.
    {
        let mut pool = PoolState::zeroed();
        pool.discriminator = POOL_DISCRIMINATOR;
        pool.version = 1;
        pool.pending_slot = NO_PENDING_SLOT;
        pool.base_decimals = 6;
        pool.quote_decimals = 9;
        pool.reserve_base = 1_788_081_438_605;
        pool.reserve_quote = 18_000_283_043;
        pool.virtual_token_offset = 0;
        pool.virtual_quote_offset = 1_800_000_000;
        pool.min_real_token_floor = 89_404_071_930;
        pool.inventory_anchor_base = pool.reserve_base;
        pool.max_clip_bps = DEFAULT_MAX_CLIP_BPS;
        pool.max_oracle_staleness_slots = 900;
        pool.active_generation = 1;
        pool.set_twap(pool.spot_q64().unwrap());
        let params = RepegParams {
            band_bps: 3_000, step_bps: 250, trigger_bps: 300, cooldown_slots: 140,
            max_staleness_slots: 50, window_budget_bps: 6_000, min_real_quote_floor: pool.reserve_quote / 20,
        };
        apply_repeg_params(&mut pool, 50_000, &params).unwrap();
        let mut slot = 50_000u64;
        let mut held = 0u64;
        for step in 0..60u64 {
            let spot = pool.spot_q64().unwrap();
            let rel: i128 = match step % 6 {
                0 => rng.range(0, 60) as i128 - 30,
                1 => 400,
                2 => -400,
                3 => 1_200,
                4 => -1_200,
                _ => rng.range(0, 1_800) as i128 - 900,
            };
            pool.set_oracle_price((spot as i128 + spot as i128 * rel / 10_000) as u128);
            pool.oracle_updated_slot = slot;
            slot += rng.range(1, 3);
            let buy = held == 0 || rng.next() % 2 == 0;
            let amount = if buy {
                rng.range(pool.reserve_quote / 5_000, pool.reserve_quote / 40)
            } else {
                rng.range(1, (pool.reserve_base / 12).min(held).max(2))
            };
            let before = pool;
            let c = case_json(&before, &weights, &brain, slot, amount, buy);
            if let Ok(q) = quote_exact_in(&pool, &brain, slot, amount, buy) {
                apply_swap(&mut pool, slot, &q).unwrap();
                if buy { held += q.out_amount } else { held -= amount }
            }
            cases.push(c);
        }
    }

    // Re-peg plan vectors: random v2 pools, oracles and slots -> plan fields or error.
    let mut repegs = Vec::new();
    for i in 0..300u64 {
        let mut pool = PoolState::zeroed();
        pool.discriminator = POOL_DISCRIMINATOR;
        pool.version = 1;
        pool.reserve_base = rng.range(1_000_000_000, 1u64 << 52);
        pool.reserve_quote = rng.range(1_000_000_000, 1u64 << 50);
        pool.virtual_token_offset = if i % 4 == 0 { 0 } else { rng.range(0, 1u64 << 52) };
        pool.virtual_quote_offset = if i % 4 == 0 { rng.range(0, 1u64 << 48) } else { 0 };
        let params = RepegParams {
            band_bps: [0u16, 400, 3_000, 5_000][(i % 4) as usize],
            step_bps: 250, trigger_bps: 300, cooldown_slots: 140, max_staleness_slots: 50,
            window_budget_bps: [600u16, 6_000, 20_000][(i % 3) as usize], min_real_quote_floor: 0,
        };
        let s0 = 100_000 + rng.range(0, 1_000);
        if apply_repeg_params(&mut pool, s0, &params).is_err() {
            continue;
        }
        // Drift the spot away from the anchor, then pick an oracle around it.
        let spot = pool.spot_q64().unwrap();
        let drift = rng.range(0, 6_000) as i128 - 3_000;
        let target = (spot as i128 + spot as i128 * drift / 10_000) as u128;
        if let Ok((vb, vq)) = solve_offsets(pool.reserve_quote, pool.reserve_base, target) {
            pool.virtual_token_offset = vb;
            pool.virtual_quote_offset = vq;
        }
        let spot = pool.spot_q64().unwrap();
        let rel = rng.range(0, 3_000) as i128 - 1_500;
        pool.set_oracle_price((spot as i128 + spot as i128 * rel / 10_000) as u128);
        let slot = s0 + rng.range(1, 500);
        pool.oracle_updated_slot = slot - rng.range(0, 60);
        pool.last_repeg_slot = if i % 5 == 0 { 0 } else { slot - rng.range(0, 300) };
        pool.repeg_window_used_bps = rng.range(0, 700) as u16;
        if i % 7 == 0 {
            pool.paused = 1;
        }
        let (result, post) = match plan_repeg(&pool, slot) {
            Ok(pl) => {
                let mut after = pool;
                apply_repeg(&mut after, slot, &pl);
                (
                    json!({ "ok": {
                        "target_q64": pl.target_q64.to_string(), "new_spot_q64": pl.new_spot_q64.to_string(),
                        "virtual_token_offset": pl.virtual_token_offset.to_string(),
                        "virtual_quote_offset": pl.virtual_quote_offset.to_string(),
                        "step_bps": pl.step_bps, "window_used_bps": pl.window_used_bps,
                    }}),
                    Value::String(pool_bytes(&after)),
                )
            }
            Err(e) => (json!({ "err": format!("{e:?}") }), Value::Null),
        };
        repegs.push(json!({ "pool_hex": pool_bytes(&pool), "slot": slot.to_string(), "result": result, "post_pool_hex": post }));
    }

    // Scalar helper vectors.
    let mut flogs = Vec::new();
    let mut divs = Vec::new();
    let mut spots = Vec::new();
    for i in 0..200u64 {
        let x = rng.next() >> (i % 64);
        flogs.push(json!([x.to_string(), flog(x)]));
        let r = ((rng.next() as u128) << (rng.next() % 64)) | 1;
        let p = if i % 3 == 0 { r + r / ((rng.next() % 500) as u128 + 1) } else { (rng.next() as u128) << (rng.next() % 70) };
        divs.push(json!([p.to_string(), r.to_string(), div_bps(p, r)]));
        let q = rng.next() >> (rng.next() % 30 + 2);
        let t = (rng.next() >> (rng.next() % 40 + 2)).max(1);
        spots.push(json!([q.to_string(), t.to_string(), spot_q64(q, t).unwrap().to_string()]));
    }

    let doc = json!({
        "version": 2,
        "weights_source": weights_label,
        "weights_hex": hex(&weights),
        "layout": layout(),
        "constants": {
            "MIN_FEE_BPS": MIN_FEE_BPS, "MAX_BASE_FEE_BPS": MAX_BASE_FEE_BPS, "MAX_SURGE_BPS": MAX_SURGE_BPS,
            "MAX_FEE_BPS": MAX_FEE_BPS, "STALE_ORACLE_FEE_FLOOR_BPS": STALE_ORACLE_FEE_FLOOR_BPS,
            "FX_SHIELD_MARGIN_BPS": FX_SHIELD_MARGIN_BPS, "BURN_SHARE_BPS": BURN_SHARE_BPS,
            "SLOPE_MIN_Q32": SLOPE_MIN_Q32.to_string(), "SLOPE_MAX_Q32": SLOPE_MAX_Q32.to_string(),
            "LOGIT_HALF_RANGE": LOGIT_HALF_RANGE, "MAX_EFFECTIVE_RESERVE": MAX_EFFECTIVE_RESERVE.to_string(),
            "DIV_BPS_BITS": DIV_BPS_BITS, "THERMO": THERMO.to_vec(), "ROTATION_TIMELOCK_SLOTS": ROTATION_TIMELOCK_SLOTS,
            "BRAIN_CHUNK_COUNT": BRAIN_CHUNK_COUNT, "BRAIN_CHUNK_BYTES": BRAIN_CHUNK_BYTES,
            "POOL_DISCRIMINATOR": hex(&POOL_DISCRIMINATOR), "BRAIN_DISCRIMINATOR": hex(&BRAIN_DISCRIMINATOR),
            "POOL_SEED_PREFIX": hex(POOL_SEED_PREFIX), "BRAIN_SEED_PREFIX": hex(BRAIN_SEED_PREFIX),
            "ROTATION_DOMAIN": hex(&ROTATION_DOMAIN), "ARK_0001_MANIFEST": hex(&ARK_0001_MANIFEST),
            "ADVERSE_BREAKER_BPS": ADVERSE_BREAKER_BPS, "REPEG_WINDOW_SLOTS": REPEG_WINDOW_SLOTS,
        },
        "repeg": repegs,
        "cases": cases,
        "flog": flogs,
        "div_bps": divs,
        "spot_q64": spots,
    });
    std::fs::write(out, serde_json::to_string(&doc).unwrap()).unwrap();
    let ok = doc["cases"].as_array().unwrap().iter().filter(|c| c["result"].get("ok").is_some()).count();
    eprintln!("wrote {out}: {} cases ({ok} ok)", doc["cases"].as_array().unwrap().len());
}
