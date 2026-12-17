//! `dauntless propamm ...`: operator CLI for DAUNTLESS-PROPAMM pools.
//!
//! Every mutating command supports `--dry-run` (build, pre-flight and print the plan as JSON
//! without sending). Any RPC URL that looks like Mainnet is refused for live sends unless
//! `--execute-mainnet` is also given.

use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use clap::{Args, Subcommand};
use dauntless_jupiter_sdk::{quote_exact_in, swap_ix_data, BrainBlob};
use serde_json::{json, Value};
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;
use unbound_blaster::load_keypair_file;
use unbound_common::onchain::REFLEX_WEIGHTS_BLOB_SIZE;
use unbound_common::propamm::*;

pub const SWAP_CU_LIMIT: u32 = 280_000;
pub const ADMIN_CU_LIMIT: u32 = 200_000;
pub const SPOT_PREFLIGHT_MAX_BPS: f64 = 40.0;
pub const ATA_PROGRAM: Address = Address::from_str_const("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL");
pub const SYSTEM_PROGRAM: Address = Address::new_from_array([0u8; 32]);
pub const TOKEN_PROGRAM: Address = Address::new_from_array(SPL_TOKEN_PROGRAM_ID);
pub const SYSVAR_IX: Address = Address::new_from_array(SYSVAR_INSTRUCTIONS_ID);
pub const ED25519: Address = Address::new_from_array(ED25519_PROGRAM_ID);

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Args, Clone)]
pub struct Common {
    /// Solana JSON-RPC URL.
    #[arg(long, default_value = "http://127.0.0.1:8899")]
    pub rpc: String,
    /// PROPAMM program id (base58). Defaults to the deployed Mainnet program.
    #[arg(long, default_value = dauntless_jupiter_sdk::PROGRAM_ID_STR)]
    pub program_id: String,
    /// Build, pre-flight and print the plan without sending anything.
    #[arg(long)]
    pub dry_run: bool,
    /// Required (with a Mainnet RPC) to send live transactions.
    #[arg(long)]
    pub execute_mainnet: bool,
}

#[derive(Subcommand, Clone)]
pub enum PropammCmd {
    /// Create the pool PDA + two brain PDAs, then make the first POL deposit.
    InitPool {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        authority_keypair: Option<PathBuf>,
        /// Dry-run only: authority public key instead of a keypair file.
        #[arg(long)]
        authority_pubkey: Option<String>,
        #[arg(long)]
        base_mint: String,
        #[arg(long)]
        quote_mint: String,
        #[arg(long)]
        oracle_keeper: String,
        #[arg(long)]
        brain_signer: String,
        #[arg(long, default_value_t = DEFAULT_MAX_CLIP_BPS)]
        max_clip_bps: u16,
        /// Oracle age (slots) past which swaps pay the 250 bps stale floor. Fixed at InitPool
        /// (Deposit/Recenter do not change it). Pair with the keeper heartbeat: <= 2/3 of this.
        #[arg(long, default_value_t = DEFAULT_MAX_ORACLE_STALENESS_SLOTS)]
        max_oracle_staleness_slots: u32,
        /// Raw base units to deposit (Tranche 1 POL). Derived when --ceiling-multiple is given.
        #[arg(long, required_unless_present = "ceiling_multiple")]
        base_amount: Option<u64>,
        /// Raw quote units to deposit.
        #[arg(long)]
        quote_amount: u64,
        #[arg(long, required_unless_present = "ceiling_multiple")]
        virtual_token_offset: Option<u64>,
        #[arg(long, required_unless_present = "ceiling_multiple")]
        min_real_token_floor: Option<u64>,
        /// Size the pool from --quote-amount and the live mid instead: the constant-product price
        /// at which real $DAUNTLESS reaches the floor is `ceiling_multiple` x spot (a lower bound;
        /// fees only raise it). 1.62 -> ~22.6% real / ~77.4% virtual base.
        #[arg(long, conflicts_with_all = ["base_amount", "virtual_token_offset", "min_real_token_floor"])]
        ceiling_multiple: Option<f64>,
        /// With --ceiling-multiple: the real-token floor as a share of the real base deposit.
        #[arg(long, default_value_t = 500)]
        real_floor_bps: u16,
        #[command(flatten)]
        mid: MidArgs,
        /// Allow quote mints other than WSOL/USDC (local drills only).
        #[arg(long)]
        allow_any_quote_mint: bool,
        /// Source token accounts (default: the authority's ATAs).
        #[arg(long)]
        src_base: Option<String>,
        #[arg(long)]
        src_quote: Option<String>,
    },
    /// Exact-in swap at the on-chain neural quote (explicit 280,000 CU limit).
    Swap {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        user_keypair: PathBuf,
        /// `buy` = quote -> $DAUNTLESS, `sell` = $DAUNTLESS -> quote.
        #[arg(long)]
        side: String,
        /// Raw input units.
        #[arg(long)]
        in_amount: u64,
        #[arg(long, default_value_t = 50)]
        slippage_bps: u64,
        /// Wrap native SOL into the user's WSOL ATA first (WSOL pools, buys).
        #[arg(long)]
        wrap_sol: bool,
    },
    /// Print pool state, brains, oracle, burn totals and rotation countdown as JSON.
    Status {
        #[arg(long, default_value = "http://127.0.0.1:8899")]
        rpc: String,
        #[arg(long)]
        pool: String,
    },
    /// Pause or resume swaps.
    Pause {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        paused: bool,
    },
    /// 100% emergency exit: both vaults to the authority's token accounts, pool paused.
    WithdrawAll {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        #[arg(long)]
        dst_base: Option<String>,
        #[arg(long)]
        dst_quote: Option<String>,
    },
    /// Top up liquidity and re-pin the virtual offset / real floor (40 bps spot pre-flight).
    Recenter {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        #[arg(long, default_value_t = 0)]
        base_amount: u64,
        #[arg(long, default_value_t = 0)]
        quote_amount: u64,
        #[arg(long)]
        virtual_token_offset: u64,
        #[arg(long)]
        min_real_token_floor: u64,
        /// v2: virtual quote offset (sends the 41-byte deposit form). Omitted = 0 (33-byte form).
        #[arg(long)]
        virtual_quote_offset: Option<u64>,
        #[command(flatten)]
        mid: MidArgs,
    },
    /// v2: set the keeper re-peg parameters and the real-quote floor; re-anchors the peg at the
    /// live spot (no reserves move). Turns a v1 pool into v2.
    SetRepegParams {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        /// Max drift of the peg from the authority anchor (0 disables re-pegging).
        #[arg(long, default_value_t = 3_000)]
        band_bps: u16,
        #[arg(long, default_value_t = 250)]
        step_bps: u16,
        #[arg(long, default_value_t = 300)]
        trigger_bps: u16,
        #[arg(long, default_value_t = 140)]
        cooldown_slots: u16,
        #[arg(long, default_value_t = 50)]
        max_staleness_slots: u16,
        /// Total re-peg movement allowed per ~24 h window (400,000 slots).
        #[arg(long, default_value_t = 6_000)]
        window_budget_bps: u16,
        /// Real quote never paid out by sells (raw). Default: 5% of the current real quote.
        #[arg(long)]
        min_real_quote_floor: Option<u64>,
    },
    /// v2: re-anchor the peg band at the live spot with the pool's current parameters (resets the
    /// budget window; no reserves move).
    ResetAnchor {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
    },
    /// v2: rotate the oracle keeper key.
    SetKeeper {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        #[arg(long)]
        new_keeper: String,
    },
    /// v2: one manual re-peg step with the keeper key. With --oracle-mid, posts that oracle price
    /// first in the same transaction.
    Repeg {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        keeper_keypair: PathBuf,
        /// Quote per 1 base token (UI units) to post as the oracle before re-pegging.
        #[arg(long)]
        oracle_mid: Option<f64>,
    },
    /// Upload an evolved brain bundle to the standby slot, stage it with its Ed25519 receipt,
    /// and (with --activate) wait out the 100-slot timelock and flip it live.
    RotateBrain {
        #[command(flatten)]
        common: Common,
        #[arg(long)]
        pool: String,
        #[arg(long)]
        authority_keypair: PathBuf,
        /// Directory with manifest.json + chunk_00.bin..chunk_17.bin (from evolve_propamm.py).
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        activate: bool,
    },
}

#[derive(Args, Clone)]
pub struct MidArgs {
    /// Live DEX mid price in UI units (quote per 1 base token). Required unless --dex-mid-jupiter.
    #[arg(long)]
    pub dex_mid: Option<f64>,
    /// Fetch the mid from Jupiter's public price API (base and quote USD prices).
    #[arg(long)]
    pub dex_mid_jupiter: bool,
    /// Fetch the mid from DexScreener (most liquid pair of exactly base/quote, >= $1K liquidity).
    #[arg(long, conflicts_with = "dex_mid_jupiter")]
    pub dex_mid_dexscreener: bool,
    /// Skip the spot pre-flight (local drills on fresh mints that have no DEX market).
    #[arg(long)]
    pub skip_spot_preflight: bool,
}

pub async fn run(cmd: PropammCmd) -> Result<()> {
    let out = match cmd {
        PropammCmd::InitPool {
            common,
            authority_keypair,
            authority_pubkey,
            base_mint,
            quote_mint,
            oracle_keeper,
            brain_signer,
            max_clip_bps,
            max_oracle_staleness_slots,
            base_amount,
            quote_amount,
            virtual_token_offset,
            min_real_token_floor,
            ceiling_multiple,
            real_floor_bps,
            mid,
            allow_any_quote_mint,
            src_base,
            src_quote,
        } => {
            let c = Client::new(&common)?;
            let quote = addr(&quote_mint)?;
            if !allow_any_quote_mint && quote.as_array() != &WSOL_MINT && quote.as_array() != &USDC_MINT {
                bail!("quote mint must be WSOL or USDC (pass --allow-any-quote-mint for local drills)");
            }
            let (auth_kp, authority) = signer_or_pubkey(authority_keypair.as_deref(), authority_pubkey.as_deref(), common.dry_run)?;
            let base_mint_a = addr(&base_mint)?;
            let decimals = c.mint_decimals_pair(&base_mint_a, &quote, common.dry_run).await?;
            let (base_amount, virtual_token_offset, min_real_token_floor, sizing) = match ceiling_multiple {
                Some(m) => {
                    let mid_ui = resolve_mid(&c, &mid, &base_mint_a, &quote).await?;
                    let z = size_for_ceiling(quote_amount, mid_ui, decimals, m, real_floor_bps)?;
                    (z.base_raw, z.virtual_token_offset, z.min_real_token_floor, Some(z.to_json()))
                }
                None => (base_amount.unwrap(), virtual_token_offset.unwrap(), min_real_token_floor.unwrap(), None),
            };
            let p = InitPlan {
                program_id: c.program_id,
                authority,
                base_mint: base_mint_a,
                quote_mint: quote,
                oracle_keeper: addr(&oracle_keeper)?,
                brain_signer: addr(&brain_signer)?,
                max_clip_bps,
                max_oracle_staleness_slots,
                base_amount,
                quote_amount,
                virtual_token_offset,
                min_real_token_floor,
                src_base: src_base.as_deref().map(addr).transpose()?,
                src_quote: src_quote.as_deref().map(addr).transpose()?,
            };
            let preflight = spot_preflight(
                &c,
                &mid,
                p.base_amount,
                p.quote_amount,
                p.virtual_token_offset,
                decimals,
                &p.base_mint,
                &p.quote_mint,
            )
            .await?;
            let ixs = p.instructions();
            c.execute("init-pool", ixs, auth_kp.as_ref().map(|k| vec![k]), ADMIN_CU_LIMIT, json!({ "preflight": preflight, "sizing": sizing, "max_oracle_staleness_slots": p.max_oracle_staleness_slots, "max_clip_bps": p.max_clip_bps, "pool": p.pool().0.to_string(), "brains": [p.brain(0).0.to_string(), p.brain(1).0.to_string()], "base_vault": p.vaults().0.to_string(), "quote_vault": p.vaults().1.to_string() })).await?
        }
        PropammCmd::Swap { common, pool, user_keypair, side, in_amount, slippage_bps, wrap_sol } => {
            let c = Client::new(&common)?;
            let user = load_keypair_file(&user_keypair)?;
            let buy = match side.as_str() {
                "buy" => true,
                "sell" => false,
                _ => bail!("--side must be buy or sell"),
            };
            swap(&c, &addr(&pool)?, &user, buy, in_amount, slippage_bps, wrap_sol).await?
        }
        PropammCmd::Status { rpc, pool } => {
            let c = Client { rpc, http: reqwest::Client::new(), program_id: Address::default(), dry_run: true };
            status(&c, &addr(&pool)?).await?
        }
        PropammCmd::Pause { common, pool, authority_keypair, paused } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let ix = ix_set_paused(&c.program_id, &auth.pubkey(), &addr(&pool)?, paused);
            c.execute("pause", vec![ix], Some(vec![&auth]), ADMIN_CU_LIMIT, json!({ "paused": paused })).await?
        }
        PropammCmd::WithdrawAll { common, pool, authority_keypair, dst_base, dst_quote } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let pool = addr(&pool)?;
            let st = c.pool_state(&pool).await?;
            let db = match dst_base {
                Some(s) => addr(&s)?,
                None => ata(&auth.pubkey(), &Address::new_from_array(st.base_mint)),
            };
            let dq = match dst_quote {
                Some(s) => addr(&s)?,
                None => ata(&auth.pubkey(), &Address::new_from_array(st.quote_mint)),
            };
            let mut ixs = vec![
                ix_create_ata(&auth.pubkey(), &auth.pubkey(), &Address::new_from_array(st.base_mint)),
                ix_create_ata(&auth.pubkey(), &auth.pubkey(), &Address::new_from_array(st.quote_mint)),
            ];
            ixs.push(ix_withdraw(&c.program_id, &auth.pubkey(), &pool, &st, &db, &dq, u64::MAX, u64::MAX));
            c.execute("withdraw-all", ixs, Some(vec![&auth]), ADMIN_CU_LIMIT, json!({ "dst_base": db.to_string(), "dst_quote": dq.to_string() })).await?
        }
        PropammCmd::Recenter { common, pool, authority_keypair, base_amount, quote_amount, virtual_token_offset, min_real_token_floor, virtual_quote_offset, mid } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let pool = addr(&pool)?;
            let st = c.pool_state(&pool).await?;
            let (bm, qm) = (Address::new_from_array(st.base_mint), Address::new_from_array(st.quote_mint));
            let preflight = spot_preflight(
                &c,
                &mid,
                st.reserve_base + base_amount,
                st.reserve_quote + quote_amount + virtual_quote_offset.unwrap_or(0),
                virtual_token_offset,
                (st.base_decimals, st.quote_decimals),
                &bm,
                &qm,
            )
            .await?;
            let mut ix = ix_deposit(&c.program_id, &auth.pubkey(), &pool, &st, &ata(&auth.pubkey(), &bm), &ata(&auth.pubkey(), &qm), base_amount, quote_amount, virtual_token_offset, min_real_token_floor);
            if let Some(vq) = virtual_quote_offset {
                ix.data.extend_from_slice(&vq.to_le_bytes());
            }
            c.execute("recenter", vec![ix], Some(vec![&auth]), ADMIN_CU_LIMIT, json!({ "preflight": preflight, "virtual_quote_offset": virtual_quote_offset.unwrap_or(0).to_string() })).await?
        }
        PropammCmd::SetRepegParams { common, pool, authority_keypair, band_bps, step_bps, trigger_bps, cooldown_slots, max_staleness_slots, window_budget_bps, min_real_quote_floor } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let pool = addr(&pool)?;
            let st = c.pool_state(&pool).await?;
            let params = RepegParams {
                band_bps, step_bps, trigger_bps, cooldown_slots, max_staleness_slots, window_budget_bps,
                min_real_quote_floor: min_real_quote_floor.unwrap_or(st.reserve_quote / 20),
            };
            params.validate(&st).map_err(|e| anyhow!("rejected by the program's bounds: {e:?}"))?;
            let ix = ix_set_repeg_params(&c.program_id, &auth.pubkey(), &pool, &params);
            c.execute("set-repeg-params", vec![ix], Some(vec![&auth]), ADMIN_CU_LIMIT, repeg_params_json(&params, &st)).await?
        }
        PropammCmd::ResetAnchor { common, pool, authority_keypair } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let pool = addr(&pool)?;
            let st = c.pool_state(&pool).await?;
            if st.version < 2 || st.repeg_band_bps == 0 {
                bail!("pool has no re-peg parameters yet: run set-repeg-params first");
            }
            let params = RepegParams::of(&st);
            let ix = ix_set_repeg_params(&c.program_id, &auth.pubkey(), &pool, &params);
            c.execute("reset-anchor", vec![ix], Some(vec![&auth]), ADMIN_CU_LIMIT, repeg_params_json(&params, &st)).await?
        }
        PropammCmd::SetKeeper { common, pool, authority_keypair, new_keeper } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            let k = addr(&new_keeper)?;
            let ix = ix_set_oracle_keeper(&c.program_id, &auth.pubkey(), &addr(&pool)?, &k);
            c.execute("set-keeper", vec![ix], Some(vec![&auth]), ADMIN_CU_LIMIT, json!({ "new_keeper": k.to_string() })).await?
        }
        PropammCmd::Repeg { common, pool, keeper_keypair, oracle_mid } => {
            let c = Client::new(&common)?;
            let keeper = load_keypair_file(&keeper_keypair)?;
            let pool = addr(&pool)?;
            let mut st = c.pool_state(&pool).await?;
            let slot = c.slot().await?;
            let mut ixs = Vec::new();
            if let Some(m) = oracle_mid {
                let px = ui_to_q64(m, (st.base_decimals, st.quote_decimals))?;
                ixs.push(ix_update_microprice(&c.program_id, &keeper.pubkey(), &pool, px));
                st.set_oracle_price(px);
                st.oracle_updated_slot = slot;
            }
            let plan = plan_repeg(&st, slot).map_err(|e| anyhow!("re-peg not possible now: {e:?}"))?;
            ixs.push(ix_repeg(&c.program_id, &keeper.pubkey(), &pool));
            let d = (st.base_decimals, st.quote_decimals);
            c.execute("repeg", ixs, Some(vec![&keeper]), 20_000, json!({
                "spot_ui_before": q64_to_ui(plan.spot_q64, d), "target_ui": q64_to_ui(plan.target_q64, d),
                "new_spot_ui": q64_to_ui(plan.new_spot_q64, d), "step_bps": plan.step_bps,
                "virtual_token_offset": plan.virtual_token_offset.to_string(), "virtual_quote_offset": plan.virtual_quote_offset.to_string(),
                "window_used_bps": plan.window_used_bps, "window_budget_bps": st.repeg_window_budget_bps,
            })).await?
        }
        PropammCmd::RotateBrain { common, pool, authority_keypair, bundle, activate } => {
            let c = Client::new(&common)?;
            let auth = load_keypair_file(&authority_keypair)?;
            rotate_brain(&c, &addr(&pool)?, &auth, &bundle, activate).await?
        }
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// Addresses and instruction builders
// ---------------------------------------------------------------------------

pub fn addr(s: &str) -> Result<Address> {
    Address::from_str(s).map_err(|e| anyhow!("bad address {s}: {e}"))
}

fn signer_or_pubkey(kp: Option<&Path>, pk: Option<&str>, dry_run: bool) -> Result<(Option<Keypair>, Address)> {
    match (kp, pk) {
        (Some(p), _) => {
            let k = load_keypair_file(p)?;
            let a = k.pubkey();
            Ok((Some(k), a))
        }
        (None, Some(s)) if dry_run => Ok((None, addr(s)?)),
        (None, Some(_)) => bail!("--authority-pubkey is only accepted with --dry-run"),
        (None, None) => bail!("--authority-keypair is required"),
    }
}

pub fn ata(owner: &Address, mint: &Address) -> Address {
    Address::find_program_address(&[owner.as_ref(), TOKEN_PROGRAM.as_ref(), mint.as_ref()], &ATA_PROGRAM).0
}

pub fn pool_pda(program_id: &Address, base: &Address, quote: &Address) -> (Address, u8) {
    Address::find_program_address(&[POOL_SEED_PREFIX, base.as_ref(), quote.as_ref()], program_id)
}

pub fn brain_pda(program_id: &Address, pool: &Address, slot: u8) -> (Address, u8) {
    Address::find_program_address(&[BRAIN_SEED_PREFIX, pool.as_ref(), &[slot]], program_id)
}

pub fn ix_create_ata(payer: &Address, owner: &Address, mint: &Address) -> Instruction {
    Instruction::new_with_bytes(
        ATA_PROGRAM,
        &[1],
        vec![
            AccountMeta::new(*payer, true),
            AccountMeta::new(ata(owner, mint), false),
            AccountMeta::new_readonly(*owner, false),
            AccountMeta::new_readonly(*mint, false),
            AccountMeta::new_readonly(SYSTEM_PROGRAM, false),
            AccountMeta::new_readonly(TOKEN_PROGRAM, false),
        ],
    )
}

pub fn ix_sync_native(account: &Address) -> Instruction {
    Instruction::new_with_bytes(TOKEN_PROGRAM, &[17], vec![AccountMeta::new(*account, false)])
}

pub fn ix_system_transfer(from: &Address, to: &Address, lamports: u64) -> Instruction {
    let mut d = vec![2, 0, 0, 0];
    d.extend_from_slice(&lamports.to_le_bytes());
    Instruction::new_with_bytes(SYSTEM_PROGRAM, &d, vec![AccountMeta::new(*from, true), AccountMeta::new(*to, false)])
}

pub struct InitPlan {
    pub program_id: Address,
    pub authority: Address,
    pub base_mint: Address,
    pub quote_mint: Address,
    pub oracle_keeper: Address,
    pub brain_signer: Address,
    pub max_clip_bps: u16,
    pub max_oracle_staleness_slots: u32,
    pub base_amount: u64,
    pub quote_amount: u64,
    pub virtual_token_offset: u64,
    pub min_real_token_floor: u64,
    pub src_base: Option<Address>,
    pub src_quote: Option<Address>,
}

impl InitPlan {
    pub fn pool(&self) -> (Address, u8) {
        pool_pda(&self.program_id, &self.base_mint, &self.quote_mint)
    }
    pub fn brain(&self, s: u8) -> (Address, u8) {
        brain_pda(&self.program_id, &self.pool().0, s)
    }
    pub fn vaults(&self) -> (Address, Address) {
        let pool = self.pool().0;
        (ata(&pool, &self.base_mint), ata(&pool, &self.quote_mint))
    }
    pub fn instructions(&self) -> Vec<Instruction> {
        let (pool, pool_bump) = self.pool();
        let (b0, bb0) = self.brain(0);
        let (b1, bb1) = self.brain(1);
        let (bv, qv) = self.vaults();
        let mut data = vec![IX_INIT_POOL];
        data.extend_from_slice(&self.max_clip_bps.to_le_bytes());
        data.extend_from_slice(&self.max_oracle_staleness_slots.to_le_bytes());
        data.extend_from_slice(self.oracle_keeper.as_ref());
        data.extend_from_slice(self.brain_signer.as_ref());
        data.extend_from_slice(&[pool_bump, bb0, bb1]);
        let init = Instruction::new_with_bytes(
            self.program_id,
            &data,
            vec![
                AccountMeta::new(self.authority, true),
                AccountMeta::new(pool, false),
                AccountMeta::new(b0, false),
                AccountMeta::new(b1, false),
                AccountMeta::new_readonly(self.base_mint, false),
                AccountMeta::new_readonly(self.quote_mint, false),
                AccountMeta::new_readonly(bv, false),
                AccountMeta::new_readonly(qv, false),
                AccountMeta::new_readonly(SYSTEM_PROGRAM, false),
            ],
        );
        let mut st = PoolState::zeroed();
        st.base_vault = *bv.as_array();
        st.quote_vault = *qv.as_array();
        let sb = self.src_base.unwrap_or_else(|| ata(&self.authority, &self.base_mint));
        let sq = self.src_quote.unwrap_or_else(|| ata(&self.authority, &self.quote_mint));
        let dep = ix_deposit(
            &self.program_id,
            &self.authority,
            &pool,
            &st,
            &sb,
            &sq,
            self.base_amount,
            self.quote_amount,
            self.virtual_token_offset,
            self.min_real_token_floor,
        );
        vec![
            ix_create_ata(&self.authority, &pool, &self.base_mint),
            ix_create_ata(&self.authority, &pool, &self.quote_mint),
            init,
            dep,
        ]
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ix_deposit(
    program_id: &Address,
    authority: &Address,
    pool: &Address,
    st: &PoolState,
    src_base: &Address,
    src_quote: &Address,
    base: u64,
    quote: u64,
    offset: u64,
    floor: u64,
) -> Instruction {
    let mut data = vec![IX_DEPOSIT_AND_RECENTER];
    for v in [base, quote, offset, floor] {
        data.extend_from_slice(&v.to_le_bytes());
    }
    Instruction::new_with_bytes(
        *program_id,
        &data,
        vec![
            AccountMeta::new_readonly(*authority, true),
            AccountMeta::new(*pool, false),
            AccountMeta::new(Address::new_from_array(st.base_vault), false),
            AccountMeta::new(Address::new_from_array(st.quote_vault), false),
            AccountMeta::new(*src_base, false),
            AccountMeta::new(*src_quote, false),
            AccountMeta::new_readonly(TOKEN_PROGRAM, false),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn ix_withdraw(
    program_id: &Address,
    authority: &Address,
    pool: &Address,
    st: &PoolState,
    dst_base: &Address,
    dst_quote: &Address,
    base: u64,
    quote: u64,
) -> Instruction {
    let mut data = vec![IX_WITHDRAW_LIQUIDITY];
    data.extend_from_slice(&base.to_le_bytes());
    data.extend_from_slice(&quote.to_le_bytes());
    Instruction::new_with_bytes(
        *program_id,
        &data,
        vec![
            AccountMeta::new_readonly(*authority, true),
            AccountMeta::new(*pool, false),
            AccountMeta::new(Address::new_from_array(st.base_vault), false),
            AccountMeta::new(Address::new_from_array(st.quote_vault), false),
            AccountMeta::new(*dst_base, false),
            AccountMeta::new(*dst_quote, false),
            AccountMeta::new_readonly(TOKEN_PROGRAM, false),
        ],
    )
}

pub fn ix_repeg(program_id: &Address, keeper: &Address, pool: &Address) -> Instruction {
    Instruction::new_with_bytes(*program_id, &[IX_REPEG], vec![AccountMeta::new_readonly(*keeper, true), AccountMeta::new(*pool, false)])
}

pub fn ix_set_repeg_params(program_id: &Address, authority: &Address, pool: &Address, p: &RepegParams) -> Instruction {
    Instruction::new_with_bytes(*program_id, &p.encode(), vec![AccountMeta::new_readonly(*authority, true), AccountMeta::new(*pool, false)])
}

pub fn ix_set_oracle_keeper(program_id: &Address, authority: &Address, pool: &Address, keeper: &Address) -> Instruction {
    let mut data = vec![IX_SET_ORACLE_KEEPER];
    data.extend_from_slice(keeper.as_ref());
    Instruction::new_with_bytes(*program_id, &data, vec![AccountMeta::new_readonly(*authority, true), AccountMeta::new(*pool, false)])
}

/// UI price (quote per 1 base token) to the raw-unit Q64 cross rate the program stores.
pub fn ui_to_q64(mid_ui: f64, decimals: (u8, u8)) -> Result<u128> {
    if !(mid_ui.is_finite() && mid_ui > 0.0) {
        bail!("price must be positive");
    }
    let raw = mid_ui * 10f64.powi(decimals.1 as i32 - decimals.0 as i32);
    let q = raw * 18_446_744_073_709_551_616.0;
    if !(q >= 1.0 && q < 1.0e37) {
        bail!("price out of range");
    }
    Ok(q as u128)
}

pub fn q64_to_ui(q: u128, decimals: (u8, u8)) -> f64 {
    q as f64 / 18_446_744_073_709_551_616.0 * 10f64.powi(decimals.0 as i32 - decimals.1 as i32)
}

fn repeg_params_json(p: &RepegParams, st: &PoolState) -> Value {
    json!({
        "band_bps": p.band_bps, "step_bps": p.step_bps, "trigger_bps": p.trigger_bps, "cooldown_slots": p.cooldown_slots,
        "max_staleness_slots": p.max_staleness_slots, "window_budget_bps": p.window_budget_bps,
        "min_real_quote_floor": p.min_real_quote_floor.to_string(),
        "anchor_spot_ui": q64_to_ui(st.spot_q64().unwrap_or(0), (st.base_decimals, st.quote_decimals)),
    })
}

pub fn ix_set_paused(program_id: &Address, authority: &Address, pool: &Address, paused: bool) -> Instruction {
    Instruction::new_with_bytes(
        *program_id,
        &[IX_SET_PAUSED, paused as u8],
        vec![AccountMeta::new_readonly(*authority, true), AccountMeta::new(*pool, false)],
    )
}

pub fn ix_update_microprice(program_id: &Address, keeper: &Address, pool: &Address, price_q64: u128) -> Instruction {
    let mut data = vec![IX_UPDATE_MICROPRICE];
    data.extend_from_slice(&price_q64.to_le_bytes());
    Instruction::new_with_bytes(
        *program_id,
        &data,
        vec![AccountMeta::new_readonly(*keeper, true), AccountMeta::new(*pool, false)],
    )
}

pub fn ix_write_chunk(program_id: &Address, authority: &Address, pool: &Address, brain: &Address, idx: u8, bytes: &[u8]) -> Instruction {
    let mut data = vec![IX_WRITE_STANDBY_BRAIN_CHUNK, idx];
    data.extend_from_slice(bytes);
    Instruction::new_with_bytes(
        *program_id,
        &data,
        vec![
            AccountMeta::new_readonly(*authority, true),
            AccountMeta::new_readonly(*pool, false),
            AccountMeta::new(*brain, false),
        ],
    )
}

pub fn ix_stage(program_id: &Address, authority: &Address, pool: &Address, brain: &Address, generation: u32) -> Instruction {
    let mut data = vec![IX_STAGE_BRAIN_ROTATION];
    data.extend_from_slice(&generation.to_le_bytes());
    Instruction::new_with_bytes(
        *program_id,
        &data,
        vec![
            AccountMeta::new_readonly(*authority, true),
            AccountMeta::new(*pool, false),
            AccountMeta::new(*brain, false),
            AccountMeta::new_readonly(SYSVAR_IX, false),
        ],
    )
}

pub fn ix_activate(program_id: &Address, pool: &Address, brain: &Address) -> Instruction {
    Instruction::new_with_bytes(
        *program_id,
        &[IX_ACTIVATE_BRAIN_ROTATION],
        vec![AccountMeta::new(*pool, false), AccountMeta::new_readonly(*brain, false)],
    )
}

/// Ed25519SigVerify instruction (one signature, self-referencing offsets) from raw parts.
pub fn ix_ed25519(pubkey: &[u8; 32], signature: &[u8; 64], msg: &[u8]) -> Instruction {
    let mut d = vec![1u8, 0];
    for v in [48u16, u16::MAX, 16, u16::MAX, 112, msg.len() as u16, u16::MAX] {
        d.extend_from_slice(&v.to_le_bytes());
    }
    d.extend_from_slice(pubkey);
    d.extend_from_slice(signature);
    d.extend_from_slice(msg);
    Instruction::new_with_bytes(ED25519, &d, vec![])
}

pub fn ix_swap(program_id: &Address, user: &Address, pool: &Address, st: &PoolState, src: &Address, dst: &Address, in_amount: u64, min_out: u64, buy: bool) -> Instruction {
    Instruction::new_with_bytes(
        *program_id,
        &swap_ix_data(in_amount, min_out, buy),
        vec![
            AccountMeta::new_readonly(*user, true),
            AccountMeta::new(*pool, false),
            AccountMeta::new_readonly(Address::new_from_array(*st.active_brain()), false),
            AccountMeta::new(*src, false),
            AccountMeta::new(*dst, false),
            AccountMeta::new(Address::new_from_array(st.base_vault), false),
            AccountMeta::new(Address::new_from_array(st.quote_vault), false),
            AccountMeta::new(Address::new_from_array(st.base_mint), false),
            AccountMeta::new_readonly(TOKEN_PROGRAM, false),
        ],
    )
}

// ---------------------------------------------------------------------------
// RPC client
// ---------------------------------------------------------------------------

pub struct Client {
    pub rpc: String,
    pub http: reqwest::Client,
    pub program_id: Address,
    pub dry_run: bool,
}

pub struct Sent {
    pub signature: String,
    pub slot: u64,
    pub compute_units: Option<u64>,
    pub return_data: Option<Vec<u8>>,
}

pub fn is_mainnet_url(url: &str) -> bool {
    let u = url.to_ascii_lowercase();
    u.contains("mainnet") || u.contains("helius-rpc.com") && !u.contains("devnet")
}

impl Client {
    pub fn new(common: &Common) -> Result<Self> {
        if !common.dry_run && is_mainnet_url(&common.rpc) && !common.execute_mainnet {
            bail!("refusing to send to a Mainnet RPC without --execute-mainnet (use --dry-run to preview)");
        }
        Ok(Client { rpc: common.rpc.clone(), http: reqwest::Client::new(), program_id: addr(&common.program_id)?, dry_run: common.dry_run })
    }

    pub fn local(rpc: &str, program_id: Address) -> Self {
        Client { rpc: rpc.to_string(), http: reqwest::Client::new(), program_id, dry_run: false }
    }

    pub async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let body = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        // `without_url`: the RPC URL may carry an API key and must not reach logs.
        let resp: Value = self
            .http
            .post(&self.rpc)
            .json(&body)
            .send()
            .await
            .map_err(|e| anyhow!("RPC {method} transport error: {}", e.without_url()))?
            .json()
            .await
            .map_err(|e| anyhow!("RPC {method} bad response: {}", e.without_url()))?;
        if let Some(e) = resp.get("error") {
            bail!("RPC {method} error: {e}");
        }
        Ok(resp["result"].clone())
    }

    pub async fn account(&self, a: &Address) -> Result<Option<Vec<u8>>> {
        let r = self.call("getAccountInfo", json!([a.to_string(), {"encoding": "base64", "commitment": "confirmed"}])).await?;
        if r["value"].is_null() {
            return Ok(None);
        }
        let b64 = r["value"]["data"][0].as_str().ok_or_else(|| anyhow!("bad account encoding"))?;
        Ok(Some(base64::engine::general_purpose::STANDARD.decode(b64)?))
    }

    pub async fn slot(&self) -> Result<u64> {
        self.call("getSlot", json!([{"commitment": "confirmed"}])).await?.as_u64().ok_or_else(|| anyhow!("bad slot"))
    }

    pub async fn pool_state(&self, pool: &Address) -> Result<PoolState> {
        let d = self.account(pool).await?.ok_or_else(|| anyhow!("pool {pool} not found"))?;
        PoolState::load(&d).map_err(|e| anyhow!("pool decode: {e:?}"))
    }

    pub async fn token_amount(&self, a: &Address) -> Result<u64> {
        let d = self.account(a).await?.ok_or_else(|| anyhow!("token account {a} not found"))?;
        Ok(u64::from_le_bytes(d[64..72].try_into()?))
    }

    pub async fn mint_supply(&self, m: &Address) -> Result<u64> {
        let d = self.account(m).await?.ok_or_else(|| anyhow!("mint {m} not found"))?;
        Ok(u64::from_le_bytes(d[36..44].try_into()?))
    }

    async fn mint_decimals_pair(&self, base: &Address, quote: &Address, dry_run: bool) -> Result<(u8, u8)> {
        let mut out = [6u8, 9u8];
        for (i, m) in [base, quote].iter().enumerate() {
            match self.account(m).await {
                Ok(Some(d)) if d.len() >= 82 => out[i] = d[44],
                _ if dry_run => {
                    out[i] = if m.as_array() == &USDC_MINT { 6 } else if m.as_array() == &WSOL_MINT { 9 } else { out[i] }
                }
                _ => bail!("mint {m} not found"),
            }
        }
        Ok((out[0], out[1]))
    }

    pub async fn blockhash(&self) -> Result<solana_hash::Hash> {
        let r = self.call("getLatestBlockhash", json!([{"commitment": "confirmed"}])).await?;
        let s = r["value"]["blockhash"].as_str().ok_or_else(|| anyhow!("bad blockhash"))?;
        solana_hash::Hash::from_str(s).map_err(|e| anyhow!("blockhash: {e:?}"))
    }

    pub fn build_tx(&self, payer: &Keypair, ixs: &[Instruction], signers: &[&Keypair], cu: u32, bh: solana_hash::Hash) -> Result<VersionedTransaction> {
        let config = TransactionConfig::empty().with_compute_unit_limit(cu).with_loaded_accounts_data_size_limit(1_000_000);
        let msg = V1Message::try_compile_with_config(&payer.pubkey(), ixs, bh, config).map_err(|e| anyhow!("compile: {e:?}"))?;
        VersionedTransaction::try_new(VersionedMessage::V1(msg), signers).map_err(|e| anyhow!("sign: {e:?}"))
    }

    /// Sends and waits for `confirmed`, returning slot, CU and return data.
    pub async fn send(&self, ixs: &[Instruction], signers: &[&Keypair], cu: u32) -> Result<Sent> {
        let bh = self.blockhash().await?;
        let tx = self.build_tx(signers[0], ixs, signers, cu, bh)?;
        self.send_tx(&tx).await
    }

    pub async fn send_tx(&self, tx: &VersionedTransaction) -> Result<Sent> {
        let sig = self.submit_tx(tx).await?;
        self.confirm(&sig).await
    }

    /// `sendTransaction` only (base64 wire, no preflight); returns the signature.
    pub async fn submit_tx(&self, tx: &VersionedTransaction) -> Result<String> {
        let wire = wincode::serialize(tx).map_err(|e| anyhow!("serialize: {e:?}"))?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wire);
        Ok(self
            .call("sendTransaction", json!([b64, {"encoding": "base64", "skipPreflight": true, "maxRetries": 0}]))
            .await?
            .as_str()
            .ok_or_else(|| anyhow!("no signature"))?
            .to_string())
    }

    pub async fn confirm(&self, sig: &str) -> Result<Sent> {
        for _ in 0..240 {
            let r = self.call("getSignatureStatuses", json!([[sig], {"searchTransactionHistory": true}])).await?;
            let st = &r["value"][0];
            if !st.is_null() {
                if !st["err"].is_null() {
                    let logs = self.tx_meta(sig).await.ok().map(|m| m["logMessages"].clone()).unwrap_or(Value::Null);
                    bail!("tx {sig} failed: {} logs={}", st["err"], logs);
                }
                let c = st["confirmationStatus"].as_str().unwrap_or("");
                if c == "confirmed" || c == "finalized" {
                    let meta = self.tx_meta(sig).await.unwrap_or(Value::Null);
                    let rd = meta["meta"]["returnData"]["data"][0]
                        .as_str()
                        .and_then(|s| base64::engine::general_purpose::STANDARD.decode(s).ok());
                    return Ok(Sent {
                        signature: sig.to_string(),
                        slot: meta["slot"].as_u64().unwrap_or(0),
                        compute_units: meta["meta"]["computeUnitsConsumed"].as_u64(),
                        return_data: rd,
                    });
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        bail!("timed out confirming {sig}")
    }

    async fn tx_meta(&self, sig: &str) -> Result<Value> {
        for _ in 0..20 {
            let r = self
                .call("getTransaction", json!([sig, {"encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 1}]))
                .await?;
            if !r.is_null() {
                return Ok(r);
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }
        bail!("transaction {sig} not found")
    }

    /// Dry-run: print the plan. Live: send and report.
    async fn execute(&self, label: &str, ixs: Vec<Instruction>, signers: Option<Vec<&Keypair>>, cu: u32, extra: Value) -> Result<Value> {
        let plan: Vec<Value> = ixs
            .iter()
            .map(|ix| {
                json!({
                    "program": ix.program_id.to_string(),
                    "accounts": ix.accounts.iter().map(|m| json!({"pubkey": m.pubkey.to_string(), "signer": m.is_signer, "writable": m.is_writable})).collect::<Vec<_>>(),
                    "data_hex": hex::encode(&ix.data),
                })
            })
            .collect();
        if self.dry_run {
            return Ok(json!({ "command": label, "dry_run": true, "rpc": self.rpc, "compute_unit_limit": cu, "instructions": plan, "details": extra }));
        }
        let signers = signers.ok_or_else(|| anyhow!("a keypair is required to send"))?;
        let sent = self.send(&ixs, &signers, cu).await?;
        Ok(json!({ "command": label, "signature": sent.signature, "slot": sent.slot, "compute_units": sent.compute_units, "details": extra }))
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

/// UI-unit effective spot of a pool configuration.
pub fn effective_spot_ui(base: u64, quote: u64, offset: u64, decimals: (u8, u8)) -> f64 {
    let b = (base as f64 + offset as f64) / 10f64.powi(decimals.0 as i32);
    let q = quote as f64 / 10f64.powi(decimals.1 as i32);
    q / b
}

#[allow(clippy::too_many_arguments)]
async fn spot_preflight(
    c: &Client,
    mid: &MidArgs,
    base: u64,
    quote: u64,
    offset: u64,
    decimals: (u8, u8),
    base_mint: &Address,
    quote_mint: &Address,
) -> Result<Value> {
    let spot = effective_spot_ui(base, quote, offset, decimals);
    if mid.skip_spot_preflight {
        return Ok(json!({ "effective_spot": spot, "skipped": true }));
    }
    let (dex_mid, source) = match (mid.dex_mid, mid.dex_mid_jupiter, mid.dex_mid_dexscreener) {
        (Some(m), _, _) => (m, "flag".to_string()),
        (None, true, _) => (jupiter_cross_mid(&c.http, base_mint, quote_mint).await?, "jupiter price api".to_string()),
        (None, false, true) => (dexscreener_cross_mid(&c.http, base_mint, quote_mint).await?, "dexscreener".to_string()),
        (None, false, false) => bail!("pass --dex-mid <quote per base>, --dex-mid-jupiter or --dex-mid-dexscreener (or --skip-spot-preflight on local drills)"),
    };
    let dev = (spot / dex_mid - 1.0).abs() * 10_000.0;
    let report = json!({ "effective_spot": spot, "dex_mid": dex_mid, "mid_source": source, "deviation_bps": dev, "max_bps": SPOT_PREFLIGHT_MAX_BPS });
    if !(dev <= SPOT_PREFLIGHT_MAX_BPS) {
        bail!("spot pre-flight failed: effective spot {spot} deviates {dev:.1} bps from DEX mid {dex_mid} (max {SPOT_PREFLIGHT_MAX_BPS} bps): {report}");
    }
    Ok(report)
}

/// Quote per 1 base token (UI units) from `--dex-mid` or the Jupiter price API.
async fn resolve_mid(c: &Client, mid: &MidArgs, base: &Address, quote: &Address) -> Result<f64> {
    match (mid.dex_mid, mid.dex_mid_jupiter, mid.dex_mid_dexscreener) {
        (Some(m), _, _) => Ok(m),
        (None, true, _) => jupiter_cross_mid(&c.http, base, quote).await,
        (None, false, true) => dexscreener_cross_mid(&c.http, base, quote).await,
        (None, false, false) => bail!("--ceiling-multiple needs a mid: pass --dex-mid, --dex-mid-jupiter or --dex-mid-dexscreener"),
    }
}

/// Virtual-reserve sizing for a target price ceiling.
#[derive(Clone, Debug, PartialEq)]
pub struct CeilingSizing {
    pub ceiling_multiple: f64,
    pub mid_ui: f64,
    pub quote_raw: u64,
    pub effective_base_raw: u64,
    pub base_raw: u64,
    pub virtual_token_offset: u64,
    pub min_real_token_floor: u64,
    pub real_share: f64,
    /// Constant-product price (UI) when real base reaches the floor: >= mid * multiple.
    pub ceiling_price_ui: f64,
}

impl CeilingSizing {
    pub fn to_json(&self) -> Value {
        json!({
            "ceiling_multiple": self.ceiling_multiple, "mid_ui": self.mid_ui, "quote_raw": self.quote_raw.to_string(),
            "effective_base_raw": self.effective_base_raw.to_string(), "base_raw": self.base_raw.to_string(),
            "virtual_token_offset": self.virtual_token_offset.to_string(), "min_real_token_floor": self.min_real_token_floor.to_string(),
            "real_share": self.real_share, "virtual_share": 1.0 - self.real_share, "ceiling_price_ui": self.ceiling_price_ui,
            "realised_multiple": self.ceiling_price_ui / self.mid_ui,
        })
    }
}

/// Sizes `(real base R, virtual offset V, floor F)` from the quote deposit and the mid so that the
/// effective base `E = R + V` prices at the mid and the constant-product price at the floor,
/// `spot * (E / (F + V))^2`, equals `ceiling_multiple * spot`:
/// `s = sqrt(m)`, `f = floor share`, `R = E (s - 1) / (s (1 - f))`, `V = E - R`, `F = f R`.
pub fn size_for_ceiling(quote_raw: u64, mid_ui: f64, decimals: (u8, u8), ceiling_multiple: f64, real_floor_bps: u16) -> Result<CeilingSizing> {
    if !(ceiling_multiple.is_finite() && ceiling_multiple > 1.0) {
        bail!("--ceiling-multiple must be > 1");
    }
    if !(mid_ui.is_finite() && mid_ui > 0.0) {
        bail!("mid must be positive");
    }
    if real_floor_bps >= 10_000 {
        bail!("--real-floor-bps must be < 10000");
    }
    let f = real_floor_bps as f64 / 10_000.0;
    let s = ceiling_multiple.sqrt();
    let e = quote_raw as f64 / 10f64.powi(decimals.1 as i32) / mid_ui * 10f64.powi(decimals.0 as i32);
    if !(e >= 1.0 && e < (1u64 << 62) as f64) {
        bail!("effective base {e} out of range");
    }
    let eff = e.round() as u64;
    let base_raw = (e * (s - 1.0) / (s * (1.0 - f))).round() as u64;
    if base_raw == 0 || base_raw > eff {
        bail!("ceiling multiple {ceiling_multiple} gives real base {base_raw} outside (0, {eff}]");
    }
    let virtual_token_offset = eff - base_raw;
    let min_real_token_floor = (base_raw as u128 * real_floor_bps as u128 / 10_000) as u64;
    let at_floor = (min_real_token_floor + virtual_token_offset) as f64;
    let spot_ui = effective_spot_ui(base_raw, quote_raw, virtual_token_offset, decimals);
    let ceiling_price_ui = spot_ui * (eff as f64 / at_floor).powi(2);
    Ok(CeilingSizing {
        ceiling_multiple,
        mid_ui,
        quote_raw,
        effective_base_raw: eff,
        base_raw,
        virtual_token_offset,
        min_real_token_floor,
        real_share: base_raw as f64 / eff as f64,
        ceiling_price_ui,
    })
}

/// `base_usd / quote_usd` from Jupiter's public price API.
pub async fn jupiter_cross_mid(http: &reqwest::Client, base: &Address, quote: &Address) -> Result<f64> {
    let url = format!("https://lite-api.jup.ag/price/v3?ids={base},{quote}");
    let mut last = anyhow!("no attempt");
    // The keyless API rate-limits (HTTP 429): back off and retry.
    for attempt in 0..6u32 {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_secs(5 * attempt as u64)).await;
        }
        let v: Value = match http.get(&url).timeout(Duration::from_secs(10)).send().await {
            Ok(r) => match r.json().await {
                Ok(v) => v,
                Err(e) => {
                    last = e.into();
                    continue;
                }
            },
            Err(e) => {
                last = e.into();
                continue;
            }
        };
        let px = |m: &Address| v[m.to_string()]["usdPrice"].as_f64();
        match (px(base), px(quote)) {
            (Some(b), Some(q)) if q > 0.0 => return Ok(b / q),
            _ => last = anyhow!("no Jupiter price for {base}/{quote}: {}", v.to_string().chars().take(160).collect::<String>()),
        }
    }
    Err(last)
}

/// Quote per 1 base token from DexScreener: the most liquid Solana pair of exactly base/quote
/// (either orientation) with at least $1K liquidity.
pub async fn dexscreener_cross_mid(http: &reqwest::Client, base: &Address, quote: &Address) -> Result<f64> {
    let url = format!("https://api.dexscreener.com/latest/dex/tokens/{base}");
    let v: Value = http.get(&url).timeout(Duration::from_secs(15)).send().await?.json().await?;
    let (b, q) = (base.to_string(), quote.to_string());
    let mut best: Option<(f64, f64)> = None;
    for p in v["pairs"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        if p["chainId"].as_str() != Some("solana") {
            continue;
        }
        let liq = p["liquidity"]["usd"].as_f64().unwrap_or(0.0);
        let native: f64 = match p["priceNative"].as_str().and_then(|x| x.parse().ok()) {
            Some(n) if n > 0.0 => n,
            _ => continue,
        };
        let (pb, pq) = (p["baseToken"]["address"].as_str().unwrap_or(""), p["quoteToken"]["address"].as_str().unwrap_or(""));
        let px = if pb == b && pq == q {
            native
        } else if pb == q && pq == b {
            1.0 / native
        } else {
            continue;
        };
        if liq >= 1_000.0 && best.map_or(true, |(l, _)| liq > l) {
            best = Some((liq, px));
        }
    }
    best.map(|(_, px)| px).ok_or_else(|| anyhow!("no DexScreener pair {b}/{q} with >= $1K liquidity"))
}

pub async fn status(c: &Client, pool: &Address) -> Result<Value> {
    let st = c.pool_state(pool).await?;
    let slot = c.slot().await?;
    let spot = st.spot_q64().unwrap_or(0);
    let oracle = st.oracle_price();
    let brains: Vec<Value> = st
        .brains
        .iter()
        .map(|b| Address::new_from_array(*b))
        .map(|b| json!({ "address": b.to_string() }))
        .collect();
    let mut brains = brains;
    for (i, b) in st.brains.iter().enumerate() {
        if let Ok(Some(d)) = c.account(&Address::new_from_array(*b)).await {
            if let Ok(h) = BrainHeader::load(&d) {
                brains[i]["generation"] = json!(h.generation);
                brains[i]["sealed"] = json!(h.sealed);
                brains[i]["chunk_bitmap"] = json!(format!("{:#07x}", h.chunk_bitmap));
                brains[i]["weights_sha256"] = json!(hex::encode(h.weights_sha256));
                brains[i]["bytes"] = json!(d.len());
            }
        }
    }
    let pending = st.pending_slot != NO_PENDING_SLOT;
    Ok(json!({
        "pool": pool.to_string(),
        "slot": slot,
        "paused": st.paused != 0,
        "base_mint": Address::new_from_array(st.base_mint).to_string(),
        "quote_mint": Address::new_from_array(st.quote_mint).to_string(),
        "decimals": { "base": st.base_decimals, "quote": st.quote_decimals },
        "reserves": { "base": st.reserve_base.to_string(), "quote": st.reserve_quote.to_string() },
        "virtual_token_offset": st.virtual_token_offset.to_string(),
        "min_real_token_floor": st.min_real_token_floor.to_string(),
        "sellable_base_before_ceiling": st.reserve_base.saturating_sub(st.min_real_token_floor).to_string(),
        "spot_q64": spot.to_string(),
        "spot_ui": effective_spot_ui(st.reserve_base, st.reserve_quote + st.virtual_quote_offset, st.virtual_token_offset, (st.base_decimals, st.quote_decimals)),
        "version": st.version,
        "virtual_quote_offset": st.virtual_quote_offset.to_string(),
        "min_real_quote_floor": st.min_real_quote_floor.to_string(),
        "repeg": {
            "enabled": st.version >= 2 && st.repeg_band_bps > 0,
            "band_bps": st.repeg_band_bps, "step_bps": st.repeg_step_bps, "trigger_bps": st.repeg_trigger_bps,
            "cooldown_slots": st.repeg_cooldown_slots, "max_staleness_slots": st.repeg_max_staleness_slots,
            "window_budget_bps": st.repeg_window_budget_bps, "window_used_bps": st.repeg_window_used_bps,
            "window_start_slot": st.repeg_window_start_slot, "last_repeg_slot": st.last_repeg_slot,
            "anchor_ui": q64_to_ui(st.peg_anchor(), (st.base_decimals, st.quote_decimals)),
            "spot_vs_anchor_bps": if st.peg_anchor() == 0 { 0 } else { div_bps(spot, st.peg_anchor()) },
        },
        "breaker": {
            "adverse_breaker_bps": ADVERSE_BREAKER_BPS,
            "oracle_fresh": oracle != 0 && slot.saturating_sub(st.oracle_updated_slot) <= st.max_oracle_staleness_slots as u64,
            "buys_blocked": adverse_gap_bps(div_bps(spot, oracle), oracle == 0 || slot.saturating_sub(st.oracle_updated_slot) > st.max_oracle_staleness_slots as u64, true) > ADVERSE_BREAKER_BPS,
            "sells_blocked": adverse_gap_bps(div_bps(spot, oracle), oracle == 0 || slot.saturating_sub(st.oracle_updated_slot) > st.max_oracle_staleness_slots as u64, false) > ADVERSE_BREAKER_BPS,
        },
        "oracle": { "price_q64": oracle.to_string(), "updated_slot": st.oracle_updated_slot, "staleness_slots": slot.saturating_sub(st.oracle_updated_slot), "spot_div_bps": div_bps(spot, oracle) },
        "active_slot": st.active_slot,
        "active_generation": st.active_generation,
        "rotation": { "pending": pending, "pending_generation": st.pending_generation, "activation_slot": st.pending_activation_slot, "slots_remaining": if pending { st.pending_activation_slot.saturating_sub(slot) } else { 0 }, "nonce": st.rotation_nonce },
        "brains": brains,
        "flywheel": { "base_burned_total": st.base_burned_total.to_string(), "quote_burn_accumulator": st.quote_burn_accumulator.to_string(), "base_fees_total": st.base_fees_total.to_string(), "quote_fees_total": st.quote_fees_total.to_string() },
        "swap_count": st.swap_count,
    }))
}

/// Fetches pool + active brain + slot, quotes exactly, and swaps with the explicit 280,000 CU limit.
pub async fn swap(c: &Client, pool: &Address, user: &Keypair, buy: bool, in_amount: u64, slippage_bps: u64, wrap_sol: bool) -> Result<Value> {
    let st = c.pool_state(pool).await?;
    let brain_data = c.account(&Address::new_from_array(*st.active_brain())).await?.ok_or_else(|| anyhow!("active brain missing"))?;
    let brain = BrainBlob::from_account_data(&brain_data)?;
    let slot = c.slot().await?;
    let q = quote_exact_in(&st, &brain, slot, in_amount, buy).map_err(|e| anyhow!("quote rejected: {e:?}"))?;
    let min_out = q.out_amount - q.out_amount * slippage_bps.min(10_000) / 10_000;
    let (bm, qm) = (Address::new_from_array(st.base_mint), Address::new_from_array(st.quote_mint));
    let (src, dst) = if buy { (ata(&user.pubkey(), &qm), ata(&user.pubkey(), &bm)) } else { (ata(&user.pubkey(), &bm), ata(&user.pubkey(), &qm)) };
    let mut ixs = vec![ix_create_ata(&user.pubkey(), &user.pubkey(), if buy { &bm } else { &qm })];
    if wrap_sol && buy && qm.as_array() == &WSOL_MINT {
        ixs.push(ix_create_ata(&user.pubkey(), &user.pubkey(), &qm));
        ixs.push(ix_system_transfer(&user.pubkey(), &src, in_amount));
        ixs.push(ix_sync_native(&src));
    }
    ixs.push(ix_swap(&c.program_id, &user.pubkey(), pool, &st, &src, &dst, in_amount, min_out, buy));
    let quote_json = json!({
        "quoted_out": q.out_amount.to_string(), "min_out": min_out.to_string(), "fee_bps": q.fee_bps,
        "neural_fee_bps": q.neural_fee_bps, "base_fee_bps": q.terms.base_fee_bps, "surge_bps": q.terms.surge_bps,
        "burn": q.burn_amount.to_string(), "logits": q.logits, "flags": q.flags, "quote_slot": slot,
    });
    if c.dry_run {
        return Ok(json!({ "command": "swap", "dry_run": true, "compute_unit_limit": SWAP_CU_LIMIT, "quote": quote_json }));
    }
    let before = c.token_amount(&dst).await.unwrap_or(0);
    let sent = c.send(&ixs, &[user], SWAP_CU_LIMIT).await?;
    let after = c.token_amount(&dst).await?;
    let delta = after - before;
    Ok(json!({
        "command": "swap", "signature": sent.signature, "slot": sent.slot, "compute_units": sent.compute_units,
        "compute_unit_limit": SWAP_CU_LIMIT, "side": if buy { "buy" } else { "sell" }, "in_amount": in_amount.to_string(),
        "received": delta.to_string(), "quote": quote_json,
        "exact_match_with_quote_slot": sent.slot == slot && delta == q.out_amount,
    }))
}

#[derive(serde::Deserialize)]
pub struct BundleManifest {
    pub generation: u32,
    pub weights_sha256: String,
    pub program_id: String,
    pub pool: String,
    pub standby_slot: u8,
    pub rotation_nonce: u64,
    pub rotation_message_hex: String,
    pub signature_hex: String,
    pub signer_pubkey: String,
}

pub fn load_bundle(dir: &Path) -> Result<(BundleManifest, Vec<Vec<u8>>)> {
    let m: BundleManifest = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).context("manifest.json")?)?;
    let mut chunks = Vec::new();
    let mut all = Vec::new();
    for i in 0..BRAIN_CHUNK_COUNT {
        let c = std::fs::read(dir.join(format!("chunk_{i:02}.bin")))?;
        let (s, e) = brain_chunk_range(i).unwrap();
        if c.len() != e - s {
            bail!("chunk {i} is {} bytes, expected {}", c.len(), e - s);
        }
        all.extend_from_slice(&c);
        chunks.push(c);
    }
    if all.len() != REFLEX_WEIGHTS_BLOB_SIZE {
        bail!("bundle weights are {} bytes", all.len());
    }
    use sha2::Digest;
    let h = hex::encode(sha2::Sha256::digest(&all));
    if h != m.weights_sha256 {
        bail!("bundle weights sha256 {h} != manifest {}", m.weights_sha256);
    }
    Ok((m, chunks))
}

/// Uploads 18 chunks to the standby slot, stages with the bundle's Ed25519 receipt, optionally
/// waits for the 100-slot timelock and activates.
pub async fn rotate_brain(c: &Client, pool: &Address, auth: &Keypair, bundle: &Path, activate: bool) -> Result<Value> {
    let (m, chunks) = load_bundle(bundle)?;
    let st = c.pool_state(pool).await?;
    if m.pool != pool.to_string() || m.program_id != c.program_id.to_string() {
        bail!("bundle is for pool {} / program {}", m.pool, m.program_id);
    }
    if m.standby_slot != st.standby_slot() || m.rotation_nonce != st.rotation_nonce || m.generation != st.active_generation + 1 {
        bail!(
            "bundle targets slot {} nonce {} gen {}, pool expects slot {} nonce {} gen {}",
            m.standby_slot, m.rotation_nonce, m.generation, st.standby_slot(), st.rotation_nonce, st.active_generation + 1
        );
    }
    let mut weights_sha = [0u8; 32];
    weights_sha.copy_from_slice(&hex::decode(&m.weights_sha256)?);
    let msg = rotation_message(c.program_id.as_array(), pool.as_array(), m.standby_slot, m.generation, &weights_sha, m.rotation_nonce);
    if hex::encode(msg) != m.rotation_message_hex {
        bail!("bundle rotation message does not match the on-chain parameters");
    }
    let pk = addr(&m.signer_pubkey)?;
    if pk.as_array() != &st.brain_signer {
        bail!("bundle signer {} is not the pool's brain signer", m.signer_pubkey);
    }
    let sig: [u8; 64] = hex::decode(&m.signature_hex)?.try_into().map_err(|_| anyhow!("bad signature length"))?;
    {
        use ed25519_dalek::{Signature, Verifier, VerifyingKey};
        VerifyingKey::from_bytes(pk.as_array())?.verify(&msg, &Signature::from_bytes(&sig)).context("receipt signature does not verify")?;
    }
    let brain = Address::new_from_array(st.brains[m.standby_slot as usize]);
    let mut plan = vec![];
    for (i, ch) in chunks.iter().enumerate() {
        plan.push(ix_write_chunk(&c.program_id, &auth.pubkey(), pool, &brain, i as u8, ch));
    }
    let stage = vec![ix_ed25519(pk.as_array(), &sig, &msg), ix_stage(&c.program_id, &auth.pubkey(), pool, &brain, m.generation)];
    if c.dry_run {
        return Ok(json!({ "command": "rotate-brain", "dry_run": true, "chunks": plan.len(), "chunk_tx_bytes": plan.iter().map(|ix| ix.data.len()).collect::<Vec<_>>(), "generation": m.generation, "standby_slot": m.standby_slot, "brain": brain.to_string() }));
    }
    let mut chunk_cu = vec![];
    let mut chunk_sigs = vec![];
    for ix in plan {
        let s = c.send(&[ix], &[auth], 60_000).await?;
        chunk_cu.push(s.compute_units);
        chunk_sigs.push(s.signature);
    }
    let staged = c.send(&stage, &[auth], 100_000).await?;
    let st2 = c.pool_state(pool).await?;
    let mut out = json!({
        "command": "rotate-brain", "generation": m.generation, "brain": brain.to_string(), "chunk_txs": chunk_sigs.len(),
        "chunk_cu": chunk_cu, "stage_signature": staged.signature, "stage_cu": staged.compute_units,
        "activation_slot": st2.pending_activation_slot,
    });
    if activate {
        let act = wait_and_activate(c, pool, auth, &st2).await?;
        out["activate"] = act;
    }
    Ok(out)
}

pub async fn wait_and_activate(c: &Client, pool: &Address, payer: &Keypair, st: &PoolState) -> Result<Value> {
    let target = st.pending_activation_slot;
    let brain = Address::new_from_array(st.brains[st.pending_slot as usize]);
    // An early attempt must fail (timelock).
    let early = c.send(&[ix_activate(&c.program_id, pool, &brain)], &[payer], 50_000).await;
    let early_rejected = early.is_err();
    loop {
        let s = c.slot().await?;
        if s >= target {
            break;
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    let sent = c.send(&[ix_activate(&c.program_id, pool, &brain)], &[payer], 50_000).await?;
    let st3 = c.pool_state(pool).await?;
    Ok(json!({ "early_activation_rejected": early_rejected, "activation_slot": target, "landed_slot": sent.slot, "signature": sent.signature, "active_generation": st3.active_generation, "active_slot": st3.active_slot, "cu": sent.compute_units }))
}

// ---------------------------------------------------------------------------
// Bundles (Rust-side builder; the Python evolution pipeline writes the same format)
// ---------------------------------------------------------------------------

/// Writes `manifest.json`, `weights.bin` and `chunk_00..17.bin`, signing the rotation message
/// with the given 32-byte Ed25519 seed.
#[allow(clippy::too_many_arguments)]
pub fn write_bundle(
    dir: &Path,
    weights: &[u8],
    program_id: &Address,
    pool: &Address,
    standby_slot: u8,
    generation: u32,
    rotation_nonce: u64,
    signer_seed: &[u8; 32],
) -> Result<Value> {
    use ed25519_dalek::Signer as _;
    use sha2::Digest;
    if weights.len() != REFLEX_WEIGHTS_BLOB_SIZE {
        bail!("weights must be {REFLEX_WEIGHTS_BLOB_SIZE} bytes");
    }
    std::fs::create_dir_all(dir)?;
    let sha: [u8; 32] = sha2::Sha256::digest(weights).into();
    let msg = rotation_message(program_id.as_array(), pool.as_array(), standby_slot, generation, &sha, rotation_nonce);
    let sk = ed25519_dalek::SigningKey::from_bytes(signer_seed);
    let sig = sk.sign(&msg);
    let signer = Address::new_from_array(sk.verifying_key().to_bytes());
    std::fs::write(dir.join("weights.bin"), weights)?;
    let mut chunks = vec![];
    for i in 0..BRAIN_CHUNK_COUNT {
        let (s, e) = brain_chunk_range(i).unwrap();
        let name = format!("chunk_{i:02}.bin");
        std::fs::write(dir.join(&name), &weights[s..e])?;
        chunks.push(json!({ "index": i, "file": name, "sha256": hex::encode(sha2::Sha256::digest(&weights[s..e])) }));
    }
    let manifest = json!({
        "generation": generation,
        "weights_sha256": hex::encode(sha),
        "program_id": program_id.to_string(),
        "pool": pool.to_string(),
        "standby_slot": standby_slot,
        "rotation_nonce": rotation_nonce,
        "rotation_message_hex": hex::encode(msg),
        "signature_hex": hex::encode(sig.to_bytes()),
        "signer_pubkey": signer.to_string(),
        "chunks": chunks,
    });
    std::fs::write(dir.join("manifest.json"), serde_json::to_vec_pretty(&manifest)?)?;
    Ok(manifest)
}

pub fn ed25519_pubkey_from_seed(seed: &[u8; 32]) -> Address {
    Address::new_from_array(ed25519_dalek::SigningKey::from_bytes(seed).verifying_key().to_bytes())
}

// ---------------------------------------------------------------------------
// SPL Token helpers (local drills)
// ---------------------------------------------------------------------------

pub fn ix_create_account(from: &Address, to: &Address, lamports: u64, space: u64, owner: &Address) -> Instruction {
    let mut d = vec![0, 0, 0, 0];
    d.extend_from_slice(&lamports.to_le_bytes());
    d.extend_from_slice(&space.to_le_bytes());
    d.extend_from_slice(owner.as_ref());
    Instruction::new_with_bytes(SYSTEM_PROGRAM, &d, vec![AccountMeta::new(*from, true), AccountMeta::new(*to, true)])
}

pub fn ix_initialize_mint2(mint: &Address, decimals: u8, authority: &Address) -> Instruction {
    let mut d = vec![20, decimals];
    d.extend_from_slice(authority.as_ref());
    d.push(0);
    Instruction::new_with_bytes(TOKEN_PROGRAM, &d, vec![AccountMeta::new(*mint, false)])
}

pub fn ix_mint_to(mint: &Address, dst: &Address, authority: &Address, amount: u64) -> Instruction {
    let mut d = vec![7];
    d.extend_from_slice(&amount.to_le_bytes());
    Instruction::new_with_bytes(
        TOKEN_PROGRAM,
        &d,
        vec![AccountMeta::new(*mint, false), AccountMeta::new(*dst, false), AccountMeta::new_readonly(*authority, true)],
    )
}

#[cfg(test)]
mod tests {

    #[test]
    fn mainnet_program_id_constants_agree() {
        use std::str::FromStr;
        let a = Address::from_str(dauntless_jupiter_sdk::PROGRAM_ID_STR).unwrap();
        assert_eq!(a, dauntless_jupiter_sdk::PROGRAM_ID);
    }
    use super::*;

    #[test]
    fn mainnet_urls_are_detected() {
        assert!(is_mainnet_url("https://api.mainnet-beta.solana.com"));
        assert!(is_mainnet_url("https://mainnet.helius-rpc.com/?api-key=x"));
        assert!(!is_mainnet_url("https://devnet.helius-rpc.com/?api-key=x"));
        assert!(!is_mainnet_url("http://127.0.0.1:8899"));
        assert!(!is_mainnet_url("https://api.devnet.solana.com"));
    }

    #[test]
    fn live_mainnet_send_requires_explicit_flag() {
        let mut c = Common { rpc: "https://api.mainnet-beta.solana.com".into(), program_id: "11111111111111111111111111111111".into(), dry_run: false, execute_mainnet: false };
        assert!(Client::new(&c).is_err());
        c.dry_run = true;
        assert!(Client::new(&c).is_ok());
    }

    #[test]
    fn bundle_roundtrip_and_tamper_detection() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        synthetic_weights(2, &mut w);
        let (pid, pool) = (Address::new_from_array([1u8; 32]), Address::new_from_array([2u8; 32]));
        let seed = [9u8; 32];
        let m = write_bundle(dir.path(), &w, &pid, &pool, 1, 2, 5, &seed).unwrap();
        assert_eq!(m["chunks"].as_array().unwrap().len(), BRAIN_CHUNK_COUNT);
        let (bm, chunks) = load_bundle(dir.path()).unwrap();
        assert_eq!(chunks.concat(), w);
        assert_eq!(bm.signer_pubkey, ed25519_pubkey_from_seed(&seed).to_string());
        let mut c3 = std::fs::read(dir.path().join("chunk_03.bin")).unwrap();
        c3[0] ^= 1;
        std::fs::write(dir.path().join("chunk_03.bin"), c3).unwrap();
        assert!(load_bundle(dir.path()).is_err());
    }

    #[test]
    fn init_pool_data_layout() {
        let p = InitPlan {
            program_id: Address::new_from_array([4u8; 32]),
            authority: Address::new_from_array([5u8; 32]),
            base_mint: Address::new_from_array(DAUNTLESS_MINT),
            quote_mint: Address::new_from_array(USDC_MINT),
            oracle_keeper: Address::new_from_array([6u8; 32]),
            brain_signer: Address::new_from_array(ARK_0001_MANIFEST),
            max_clip_bps: 1000,
            max_oracle_staleness_slots: 150,
            base_amount: 1,
            quote_amount: 1,
            virtual_token_offset: 0,
            min_real_token_floor: 0,
            src_base: None,
            src_quote: None,
        };
        let ixs = p.instructions();
        assert_eq!(ixs.len(), 4);
        assert_eq!(ixs[2].data.len(), INIT_POOL_DATA_LEN);
        assert_eq!(ixs[3].data.len(), DEPOSIT_DATA_LEN);
        assert_eq!(ixs[0].accounts[1].pubkey, p.vaults().0);
    }

    #[test]
    fn ceiling_sizing_matches_the_closed_form() {
        // $DAUNTLESS at $0.0001384, SOL at $54.17: mid = 2.5549e-6 SOL per token; 18 SOL.
        let mid = 0.0001384 / 54.17;
        let z = size_for_ceiling(18_000_000_000, mid, (6, 9), 1.62, 500).unwrap();
        assert!((z.real_share - 0.2256).abs() < 0.001, "{z:?}");
        assert!((z.ceiling_price_ui / mid - 1.62).abs() < 1e-3, "{z:?}");
        // Pool prices at the mid.
        let spot = effective_spot_ui(z.base_raw, z.quote_raw, z.virtual_token_offset, (6, 9));
        assert!((spot / mid - 1.0).abs() < 1e-9);
        assert_eq!(z.min_real_token_floor, z.base_raw / 20);
        // 1:1 (50/50) with a 5% floor stretches to ~3.63x.
        let s = (1.0f64 / (0.05 * 0.5 + 0.5)).powi(2);
        assert!((s - 3.628).abs() < 0.01);
        assert!(size_for_ceiling(18_000_000_000, mid, (6, 9), 1.0, 500).is_err());
        assert!(size_for_ceiling(18_000_000_000, mid, (6, 9), 1.62, 10_000).is_err());
    }

    #[test]
    fn effective_spot_in_ui_units() {
        // 400M + 600M virtual tokens (6 dec) against 100 SOL (9 dec) = 1e-7 SOL per token.
        let s = effective_spot_ui(400_000_000_000_000, 100_000_000_000, 600_000_000_000_000, (6, 9));
        assert!((s - 1e-7).abs() < 1e-15);
    }
}
