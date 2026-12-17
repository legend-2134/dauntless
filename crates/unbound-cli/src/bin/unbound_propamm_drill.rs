//! `unbound-propamm-drill`: end-to-end DAUNTLESS-PROPAMM drill against a local Agave
//! `solana-test-validator` (driven by `scripts/propamm_validator_drill.sh`).
//!
//! Per quote flavour (WSOL-style native mint, USDC-style 6-decimal mint):
//! InitPool + POL deposit -> Gen #0001 upload + 100-slot timelocked activation -> oracle
//! microprice -> retail buy/sell (exact quote == token delta at the landed slot) -> same-slot
//! burst -> atomic 30% $DAUNTLESS SPL burn check -> Gen #0002 18-chunk upload + Ed25519-staged
//! rotation (early activation rejected) -> post-rotation swap -> 100% WithdrawLiquidity.
//!
//! With `--upgrade-cmd`, the pools are first driven on the program as deployed (the v1 binary),
//! then the command upgrades the program in place, and each pool must come through byte-identical
//! before the v2 phase: SetRepegParams, an adverse-gap swap (exact parity with the shield), a
//! `>900 bps` adverse direction rejected while the favourable side still fills, a keeper
//! `[UpdateMicroprice, Repeg]` step plus its cooldown rejection, a `virtual_quote_offset > 0`
//! deposit and swap, then the Gen #0002 rotation and withdrawal.
//! Ephemeral keys only; nothing here reads any real key file.

use anyhow::{bail, Result};
use clap::Parser;
use dauntless_jupiter_sdk::{quote_exact_in, BrainBlob};
use serde_json::{json, Value};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::path::PathBuf;
use unbound_cli::propamm::*;
use unbound_common::onchain::REFLEX_WEIGHTS_BLOB_SIZE;
use unbound_common::propamm::*;

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:18899")]
    rpc: String,
    #[arg(long)]
    program_id: String,
    /// Funded local payer keypair (ephemeral, created by the drill script).
    #[arg(long)]
    payer: PathBuf,
    /// Working directory for ephemeral keys and bundles.
    #[arg(long)]
    work_dir: PathBuf,
    /// Gen #0001 weights (67,648 B). Default: synthetic brain.
    #[arg(long)]
    gen1_weights: Option<PathBuf>,
    /// Gen #0002 standby bundle directory from evolve_propamm.py (must target this pool).
    /// Default: a Rust-built bundle over the synthetic seed-2 brain.
    #[arg(long)]
    gen2_weights: Option<PathBuf>,
    /// Which pools to drill: wsol, usdc or both.
    #[arg(long, default_value = "both")]
    pools: String,
    /// Shell command that upgrades the program in place between the v1 and v2 phases.
    #[arg(long)]
    upgrade_cmd: Option<String>,
}

/// Set while pools run on the pre-upgrade (v1) binary: its fees differ from the current core's
/// quotes, so swaps there are checked against the pool's own fee / burn counters instead.
static ON_V1_BINARY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn on_v1() -> bool {
    ON_V1_BINARY.load(std::sync::atomic::Ordering::Relaxed)
}

struct Actors {
    authority: Keypair,
    keeper: Keypair,
    user: Keypair,
    brain_seed: [u8; 32],
}

#[tokio::main]
async fn main() -> Result<()> {
    let a = Args::parse();
    let program_id = addr(&a.program_id)?;
    let c = Client::local(&a.rpc, program_id);
    let payer = unbound_blaster::load_keypair_file(&a.payer)?;
    std::fs::create_dir_all(&a.work_dir)?;
    let gen1 = load_weights(a.gen1_weights.as_ref(), 1)?;
    let gen2 = load_weights(a.gen2_weights.as_ref(), 2)?;

    let mut reports = vec![];
    let flavours: Vec<(&str, bool)> = match a.pools.as_str() {
        "wsol" => vec![("wsol", true)],
        "usdc" => vec![("usdc", false)],
        _ => vec![("wsol", true), ("usdc", false)],
    };
    let mut ctxs = vec![];
    ON_V1_BINARY.store(a.upgrade_cmd.is_some(), std::sync::atomic::Ordering::Relaxed);
    for (i, (name, wsol)) in flavours.into_iter().enumerate() {
        ctxs.push((name, drill_v1(&c, &payer, &a.work_dir.join(name), wsol, &gen1, i as u8).await?));
    }
    let mut upgrade = Value::Null;
    if let Some(cmd) = &a.upgrade_cmd {
        let before: Vec<Vec<u8>> = {
            let mut v = vec![];
            for (_, ctx) in &ctxs {
                v.push(c.account(&ctx.pool).await?.unwrap());
            }
            v
        };
        let st = std::process::Command::new("sh").arg("-c").arg(cmd).status()?;
        if !st.success() {
            bail!("upgrade command failed: {st}");
        }
        ON_V1_BINARY.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut same = true;
        for ((_, ctx), b) in ctxs.iter().zip(&before) {
            same &= c.account(&ctx.pool).await?.as_deref() == Some(b.as_slice());
        }
        if !same {
            bail!("pool account bytes changed across the in-place upgrade");
        }
        upgrade = json!({ "upgraded_in_place": true, "pool_bytes_identical": true, "v1_pool_version": ctxs[0].1.v1_version });
    }
    for (name, ctx) in ctxs {
        let v2 = if a.upgrade_cmd.is_some() { drill_v2(&c, &ctx).await? } else { Value::Null };
        let mut r = finish_pool(&c, ctx, &gen2).await?;
        r["v2"] = v2;
        reports.push(json!({ "pool_flavour": name, "report": r }));
    }
    println!("{}", serde_json::to_string_pretty(&json!({ "drill": "unbound-propamm-drill", "rpc": a.rpc, "program_id": a.program_id, "upgrade": upgrade, "pools": reports }))?);
    Ok(())
}

struct PoolCtx {
    act: Actors,
    dir: PathBuf,
    pool: Address,
    pol_quote: u64,
    auth_base: Address,
    auth_quote: Address,
    v1_version: u8,
    report: Value,
}

fn prop_err_code(e: &anyhow::Error) -> Option<u32> {
    let s = format!("{e:#}");
    if let Some(i) = s.find("\"Custom\":") {
        return s[i + 9..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok();
    }
    let i = s.find("custom program error: 0x")?;
    u32::from_str_radix(s[i + 24..].chars().take_while(|c| c.is_ascii_hexdigit()).collect::<String>().as_str(), 16).ok()
}

/// Expects `ixs` to fail with PropAMM error `code`.
async fn expect_err(c: &Client, ixs: &[solana_instruction::Instruction], signers: &[&Keypair], cu: u32, code: PropError) -> Result<Value> {
    match c.send(ixs, signers, cu).await {
        Ok(s) => bail!("expected {code:?}, but tx {} landed", s.signature),
        Err(e) if prop_err_code(&e) == Some(code as u32) => Ok(json!({ "rejected_with": format!("{code:?}"), "code": code as u32 })),
        Err(e) => bail!("expected {code:?}, got {e:#}"),
    }
}

/// PropAMM v2 phase on an upgraded pool.
async fn drill_v2(c: &Client, ctx: &PoolCtx) -> Result<Value> {
    let (pool, auth, keeper, user) = (ctx.pool, &ctx.act.authority, &ctx.act.keeper, &ctx.act.user);
    let st = c.pool_state(&pool).await?;
    if st.version != ctx.v1_version || st.virtual_quote_offset != 0 || st.repeg_band_bps != 0 {
        bail!("upgraded pool does not read as an untouched v1 pool");
    }
    // Swaps keep working on the untouched v1 pool after the upgrade.
    let v1_pool_swap = exact_swap(c, &pool, user, true, ctx.pol_quote / 800).await?;

    let params = RepegParams {
        band_bps: 3_000, step_bps: 250, trigger_bps: 300, cooldown_slots: 140, max_staleness_slots: 50, window_budget_bps: 6_000,
        min_real_quote_floor: st.reserve_quote / 20,
    };
    let set = c.send(&[ix_set_repeg_params(&c.program_id, &auth.pubkey(), &pool, &params)], &[auth], ADMIN_CU_LIMIT).await?;
    let st = c.pool_state(&pool).await?;
    if st.version != 2 || st.repeg_band_bps != 3_000 || st.peg_anchor() != st.spot_q64().unwrap() {
        bail!("SetRepegParams did not turn the pool into an anchored v2 pool");
    }
    let spot = st.spot_q64().unwrap();
    let bump = |bps: u128| spot + spot * bps / 10_000;

    // Oracle 8% above the pool: buys are the adverse side and pay >= gap + 15 bps.
    c.send(&[ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, bump(800))], &[keeper], 2_000).await?;
    let adverse_buy = exact_swap(c, &pool, user, true, ctx.pol_quote / 1_000).await?;
    let fee_bps = adverse_buy["fee_bps"].as_u64().unwrap_or(0);
    let favourable_sell = exact_swap(c, &pool, user, false, 1_000_000_000).await?;
    // The gap is div_bps(spot, oracle) = -741 bps for an oracle 8% above; the buy pays >= 741 + 15,
    // i.e. an effective price spot / (1 - fee) above the oracle.
    let gap = (-div_bps(spot, bump(800))) as u64;
    let eff_price_vs_oracle = 1.0 / (1.0 - fee_bps as f64 / 10_000.0) / 1.08;
    if fee_bps < gap + 15 || eff_price_vs_oracle < 1.0 || favourable_sell["fee_bps"].as_u64().unwrap_or(10_000) >= fee_bps {
        bail!("adverse gap fee {fee_bps} bps (gap {gap}, sell {}) does not cover the 8% gap", favourable_sell["fee_bps"]);
    }

    // Keeper re-peg: [UpdateMicroprice, Repeg] in one tx; an immediate second one hits the cooldown.
    let st = c.pool_state(&pool).await?;
    let target = st.spot_q64().unwrap() + st.spot_q64().unwrap() * 800 / 10_000;
    let repeg_ixs = [ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, target), ix_repeg(&c.program_id, &keeper.pubkey(), &pool)];
    let spot0 = st.spot_q64().unwrap();
    let rp = c.send(&repeg_ixs, &[keeper], 12_000).await?;
    let st = c.pool_state(&pool).await?;
    let stepped = div_bps(st.spot_q64().unwrap(), spot0);
    if !(240..=251).contains(&stepped) || st.last_repeg_slot == 0 || st.reserve_quote == 0 {
        bail!("re-peg moved spot {stepped} bps (expected one 250 bps step)");
    }
    let cooldown = expect_err(c, &repeg_ixs, &[keeper], 12_000, PropError::RepegCooldown).await?;

    // Oracle 12% above: buys rejected by the breaker, sells still fill.
    let st = c.pool_state(&pool).await?;
    let s = st.spot_q64().unwrap();
    c.send(&[ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, s + s * 1_200 / 10_000)], &[keeper], 2_000).await?;
    let (bm, qm) = (Address::new_from_array(st.base_mint), Address::new_from_array(st.quote_mint));
    let buy_ix = ix_swap(&c.program_id, &user.pubkey(), &pool, &st, &ata(&user.pubkey(), &qm), &ata(&user.pubkey(), &bm), ctx.pol_quote / 1_000, 1, true);
    let breaker = expect_err(c, &[buy_ix], &[user], SWAP_CU_LIMIT, PropError::AdverseGapBreaker).await?;
    let sell_through_breaker = exact_swap(c, &pool, user, false, 1_000_000_000).await?;

    // virtual_quote_offset > 0 via the 41-byte deposit (no new funds), oracle back at spot.
    let st = c.pool_state(&pool).await?;
    let vq = st.reserve_quote / 10;
    let mut dep = ix_deposit(&c.program_id, &auth.pubkey(), &pool, &st, &ctx.auth_base, &ctx.auth_quote, 0, 0, st.virtual_token_offset, st.min_real_token_floor);
    dep.data.extend_from_slice(&vq.to_le_bytes());
    let dep_s = c.send(&[dep], &[auth], ADMIN_CU_LIMIT).await?;
    let st = c.pool_state(&pool).await?;
    if st.virtual_quote_offset != vq || Ok(st.reserve_quote + vq) != st.effective_quote() {
        bail!("virtual quote offset not applied");
    }
    c.send(&[ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, st.spot_q64().unwrap())], &[keeper], 2_000).await?;
    let vq_buy = exact_swap(c, &pool, user, true, ctx.pol_quote / 1_000).await?;
    let vq_sell = exact_swap(c, &pool, user, false, 1_000_000_000).await?;
    // Back to vq = 0 before the rotation phase (recenter semantics used on Mainnet).
    let st = c.pool_state(&pool).await?;
    let mut dep0 = ix_deposit(&c.program_id, &auth.pubkey(), &pool, &st, &ctx.auth_base, &ctx.auth_quote, 0, 0, st.virtual_token_offset, st.min_real_token_floor);
    dep0.data.extend_from_slice(&0u64.to_le_bytes());
    c.send(&[dep0], &[auth], ADMIN_CU_LIMIT).await?;
    let st = c.pool_state(&pool).await?;
    c.send(&[ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, st.spot_q64().unwrap())], &[keeper], 2_000).await?;

    Ok(json!({
        "v1_pool_swap_after_upgrade": v1_pool_swap,
        "set_repeg_params": { "signature": set.signature, "cu": set.compute_units },
        "adverse_buy_8pct": adverse_buy,
        "favourable_sell_8pct": favourable_sell,
        "repeg": { "signature": rp.signature, "cu": rp.compute_units, "step_bps": stepped },
        "repeg_cooldown": cooldown,
        "breaker_buy_12pct": breaker,
        "sell_through_breaker": sell_through_breaker,
        "virtual_quote_deposit": { "signature": dep_s.signature, "cu": dep_s.compute_units, "virtual_quote_offset": vq.to_string() },
        "vq_buy": vq_buy,
        "vq_sell": vq_sell,
    }))
}

fn load_weights(p: Option<&PathBuf>, seed: u64) -> Result<Vec<u8>> {
    match p {
        Some(p) => {
            let w = std::fs::read(p)?;
            if w.len() != REFLEX_WEIGHTS_BLOB_SIZE {
                bail!("{p:?} is {} bytes, expected {REFLEX_WEIGHTS_BLOB_SIZE}", w.len());
            }
            Ok(w)
        }
        None => {
            let mut w = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
            synthetic_weights(seed, &mut w);
            Ok(w)
        }
    }
}

async fn fund(c: &Client, payer: &Keypair, to: &Address, lamports: u64) -> Result<()> {
    c.send(&[ix_system_transfer(&payer.pubkey(), to, lamports)], &[payer], 10_000).await?;
    Ok(())
}

async fn rent(c: &Client, len: usize) -> Result<u64> {
    Ok(c.call("getMinimumBalanceForRentExemption", json!([len])).await?.as_u64().unwrap_or(10_000_000))
}

async fn create_mint(c: &Client, payer: &Keypair, decimals: u8, authority: &Address) -> Result<Address> {
    let mint = Keypair::new();
    let lamports = rent(c, 82).await?;
    c.send(
        &[ix_create_account(&payer.pubkey(), &mint.pubkey(), lamports, 82, &TOKEN_PROGRAM), ix_initialize_mint2(&mint.pubkey(), decimals, authority)],
        &[payer, &mint],
        50_000,
    )
    .await?;
    Ok(mint.pubkey())
}

#[allow(clippy::too_many_arguments)]
async fn drill_v1(c: &Client, payer: &Keypair, dir: &std::path::Path, wsol: bool, gen1: &[u8], salt: u8) -> Result<PoolCtx> {
    std::fs::create_dir_all(dir)?;
    let mut seed = [0u8; 32];
    seed[..8].copy_from_slice(&(std::process::id() as u64 ^ ((salt as u64) << 40)).to_le_bytes());
    seed[31] = 0xB5 ^ salt;
    let act = Actors { authority: Keypair::new(), keeper: Keypair::new(), user: Keypair::new(), brain_seed: seed };
    // WSOL pool: authority wraps 101 SOL of POL, the user wraps 100 SOL of trading balance.
    fund(c, payer, &act.authority.pubkey(), if wsol { 110_000_000_000 } else { 5_000_000_000 }).await?;
    fund(c, payer, &act.user.pubkey(), if wsol { 105_000_000_000 } else { 2_000_000_000 }).await?;
    fund(c, payer, &act.keeper.pubkey(), 1_000_000_000).await?;
    let mint_auth = &act.authority;
    let base_mint = create_mint(c, payer, 6, &mint_auth.pubkey()).await?;
    let (quote_mint, qdec) = if wsol {
        (Address::new_from_array(WSOL_MINT), 9u8)
    } else {
        (create_mint(c, payer, 6, &mint_auth.pubkey()).await?, 6u8)
    };
    let base_supply = 1_000_000_000_000_000u64; // 1B tokens at 6 dec
    let (pol_base, pol_quote) = (400_000_000_000_000u64, if wsol { 100_000_000_000u64 } else { 20_000_000_000u64 });
    let (offset, floor) = (600_000_000_000_000u64, 20_000_000_000_000u64);

    // Token accounts and balances.
    let auth = &act.authority;
    let user = &act.user;
    let auth_base = ata(&auth.pubkey(), &base_mint);
    let auth_quote = ata(&auth.pubkey(), &quote_mint);
    let user_base = ata(&user.pubkey(), &base_mint);
    let user_quote = ata(&user.pubkey(), &quote_mint);
    let mut ixs = vec![
        ix_create_ata(&auth.pubkey(), &auth.pubkey(), &base_mint),
        ix_create_ata(&auth.pubkey(), &auth.pubkey(), &quote_mint),
        ix_create_ata(&auth.pubkey(), &user.pubkey(), &base_mint),
        ix_create_ata(&auth.pubkey(), &user.pubkey(), &quote_mint),
        ix_mint_to(&base_mint, &auth_base, &auth.pubkey(), base_supply - 50_000_000_000_000),
        ix_mint_to(&base_mint, &user_base, &auth.pubkey(), 50_000_000_000_000),
    ];
    if wsol {
        ixs.push(ix_system_transfer(&auth.pubkey(), &auth_quote, pol_quote + 1_000_000_000));
        ixs.push(ix_sync_native(&auth_quote));
    } else {
        ixs.push(ix_mint_to(&quote_mint, &auth_quote, &auth.pubkey(), 1_000_000_000_000));
        ixs.push(ix_mint_to(&quote_mint, &user_quote, &auth.pubkey(), 200_000_000_000));
    }
    c.send(&ixs, &[auth], 200_000).await?;
    if wsol {
        c.send(&[ix_system_transfer(&user.pubkey(), &user_quote, 100_000_000_000), ix_sync_native(&user_quote)], &[user], 20_000).await?;
    }

    // InitPool + first deposit.
    let brain_signer = ed25519_pubkey_from_seed(&act.brain_seed);
    let plan = InitPlan {
        program_id: c.program_id,
        authority: auth.pubkey(),
        base_mint,
        quote_mint,
        oracle_keeper: act.keeper.pubkey(),
        brain_signer,
        max_clip_bps: DEFAULT_MAX_CLIP_BPS,
        max_oracle_staleness_slots: DEFAULT_MAX_ORACLE_STALENESS_SLOTS,
        base_amount: pol_base,
        quote_amount: pol_quote,
        virtual_token_offset: offset,
        min_real_token_floor: floor,
        src_base: None,
        src_quote: None,
    };
    let pool = plan.pool().0;
    let init = c.send(&plan.instructions(), &[auth], 400_000).await?;
    let st = c.pool_state(&pool).await?;
    if st.reserve_base != pol_base || st.reserve_quote != pol_quote || st.quote_decimals != qdec {
        bail!("pool state after init does not match the deposit");
    }

    // Gen #0001 upload + timelocked activation.
    let b1 = dir.join("gen0001_bundle");
    write_bundle(&b1, gen1, &c.program_id, &pool, st.standby_slot(), 1, st.rotation_nonce, &act.brain_seed)?;
    let rot1 = rotate_brain(c, &pool, auth, &b1, true).await?;

    // Oracle microprice at spot.
    let st = c.pool_state(&pool).await?;
    let spot = st.spot_q64().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let upd = c.send(&[ix_update_microprice(&c.program_id, &act.keeper.pubkey(), &pool, spot)], &[&act.keeper], 1_000).await?;

    // Retail buy and sell with exact quote parity at the landed slot.
    let retail_buy = exact_swap(c, &pool, user, true, pol_quote / 400).await?;
    let bought: u64 = retail_buy["received"].as_str().unwrap().parse()?;
    let supply0 = c.mint_supply(&base_mint).await?;
    let c0 = c.pool_state(&pool).await?;
    let retail_sell = exact_swap(c, &pool, user, false, bought / 2).await?;
    let c1 = c.pool_state(&pool).await?;
    let supply1 = c.mint_supply(&base_mint).await?;
    let (burn, fee) = if on_v1() {
        (c1.base_burned_total - c0.base_burned_total, c1.base_fees_total - c0.base_fees_total)
    } else {
        (retail_sell["burn"].as_u64().unwrap(), retail_sell["fee"].as_u64().unwrap())
    };
    if supply0 - supply1 != burn || burn != fee * 3 / 10 {
        bail!("burn mismatch: supply delta {} burn {} fee {}", supply0 - supply1, burn, fee);
    }

    // Same-slot burst: three buys sent back to back with one blockhash.
    let burst = burst_swaps(c, &pool, user, &[pol_quote / 300, pol_quote / 250, pol_quote / 200]).await?;

    let v1_version = c.pool_state(&pool).await?.version;
    let report = json!({
        "pool": pool.to_string(),
        "base_mint": base_mint.to_string(),
        "quote_mint": quote_mint.to_string(),
        "init_pool": { "signature": init.signature, "cu": init.compute_units },
        "gen0001_rotation": rot1,
        "update_microprice": { "signature": upd.signature, "cu": upd.compute_units },
        "retail_buy": retail_buy,
        "retail_sell": retail_sell,
        "burn_check": { "mint_supply_delta": (supply0 - supply1).to_string(), "burn": burn, "fee": fee, "burn_is_30pct_of_fee": true },
        "burst": burst,
    });
    Ok(PoolCtx { act, dir: dir.to_path_buf(), pool, pol_quote, auth_base, auth_quote, v1_version, report })
}

async fn finish_pool(c: &Client, ctx: PoolCtx, gen2: &[u8]) -> Result<Value> {
    let PoolCtx { act, dir, pool, pol_quote, auth_base, auth_quote, mut report, .. } = ctx;
    let (auth, user) = (&act.authority, &act.user);
    // Gen #0002: 18-chunk upload, Ed25519 stage, early activation rejected, 100-slot wait.
    let st = c.pool_state(&pool).await?;
    let b2 = dir.join("gen0002_bundle");
    write_bundle(&b2, gen2, &c.program_id, &pool, st.standby_slot(), 2, st.rotation_nonce, &act.brain_seed)?;
    let rot2 = rotate_brain(c, &pool, auth, &b2, true).await?;
    if c.pool_state(&pool).await?.active_generation != 2 {
        bail!("Gen #0002 not active after rotation");
    }
    let post_rotation_swap = exact_swap(c, &pool, user, true, pol_quote / 500).await?;

    // 100% WithdrawLiquidity recovery.
    let st = c.pool_state(&pool).await?;
    let (bv, qv) = (Address::new_from_array(st.base_vault), Address::new_from_array(st.quote_vault));
    let vault_base = c.token_amount(&bv).await?;
    let vault_quote = c.token_amount(&qv).await?;
    let ab0 = c.token_amount(&auth_base).await?;
    let aq0 = c.token_amount(&auth_quote).await?;
    let w = c
        .send(&[ix_withdraw(&c.program_id, &auth.pubkey(), &pool, &st, &auth_base, &auth_quote, u64::MAX, u64::MAX)], &[auth], ADMIN_CU_LIMIT)
        .await?;
    let ab1 = c.token_amount(&auth_base).await?;
    let aq1 = c.token_amount(&auth_quote).await?;
    let st_end = c.pool_state(&pool).await?;
    let recovered = ab1 - ab0 == vault_base && aq1 - aq0 == vault_quote && c.token_amount(&bv).await? == 0 && c.token_amount(&qv).await? == 0;
    if !recovered || st_end.paused != 1 {
        bail!("withdraw-all did not recover both vaults");
    }

    report["gen0002_rotation"] = rot2;
    report["post_rotation_swap"] = post_rotation_swap;
    report["withdraw_all"] = json!({ "signature": w.signature, "cu": w.compute_units, "base_recovered": vault_base.to_string(), "quote_recovered": vault_quote.to_string(), "vaults_empty": true, "pool_paused": true });
    Ok(report)
}

/// Swap with the CLI path, then prove parity: the quote recomputed from the pre-swap pool state at
/// the landed slot equals the destination token delta exactly.
async fn exact_swap(c: &Client, pool: &Address, user: &Keypair, buy: bool, amount: u64) -> Result<Value> {
    let pre = c.pool_state(pool).await?;
    let brain = BrainBlob::from_account_data(&c.account(&Address::new_from_array(*pre.active_brain())).await?.unwrap())?;
    let r = swap(c, pool, user, buy, amount, if on_v1() { 1_000 } else { 300 }, false).await?;
    let landed = r["slot"].as_u64().unwrap();
    let delta: u64 = r["received"].as_str().unwrap().parse()?;
    if on_v1() {
        return Ok(json!({
            "signature": r["signature"], "slot": landed, "cu": r["compute_units"], "in": amount.to_string(),
            "received": delta.to_string(), "exact": Value::Null, "note": "pre-upgrade binary: checked by pool counters, not current quote math",
        }));
    }
    let q = quote_exact_in(&pre, &brain, landed, amount, buy).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    if q.out_amount != delta {
        bail!("parity failure: quote at landed slot {} = {}, delta = {}", landed, q.out_amount, delta);
    }
    Ok(json!({
        "signature": r["signature"], "slot": landed, "cu": r["compute_units"], "in": amount.to_string(),
        "received": delta.to_string(), "quote_at_landed_slot": q.out_amount.to_string(), "exact": true,
        "fee_bps": q.fee_bps, "fee": q.fee_amount, "burn": q.burn_amount, "logits": q.logits, "flags": q.flags,
    }))
}

async fn burst_swaps(c: &Client, pool: &Address, user: &Keypair, amounts: &[u64]) -> Result<Value> {
    let st = c.pool_state(pool).await?;
    let (bm, qm) = (Address::new_from_array(st.base_mint), Address::new_from_array(st.quote_mint));
    let (src, dst) = (ata(&user.pubkey(), &qm), ata(&user.pubkey(), &bm));
    let bh = c.blockhash().await?;
    let mut sigs = vec![];
    let wires: Vec<_> = amounts
        .iter()
        .map(|amt| {
            let ix = ix_swap(&c.program_id, &user.pubkey(), pool, &st, &src, &dst, *amt, 1, true);
            c.build_tx(user, &[ix], &[user], SWAP_CU_LIMIT, bh)
        })
        .collect::<Result<_>>()?;
    let mut submitted = vec![];
    for tx in &wires {
        submitted.push(c.submit_tx(tx).await?);
    }
    for sig in submitted {
        let s = c.confirm(&sig).await?;
        sigs.push(json!({ "signature": s.signature, "slot": s.slot, "cu": s.compute_units }));
    }
    let after = c.pool_state(pool).await?;
    let same_slot_fills = after.ring.iter().filter(|e| (e[7] as u8 / 4) & FLAG_SAME_SLOT != 0).count();
    let slots: std::collections::BTreeSet<u64> = sigs.iter().map(|s| s["slot"].as_u64().unwrap()).collect();
    Ok(json!({ "txs": sigs, "distinct_slots": slots.len(), "same_slot_fills_in_ring": same_slot_fills, "intra_slot_fills": after.intra_slot_fills }))
}

