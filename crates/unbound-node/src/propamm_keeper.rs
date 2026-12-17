//! Opt-in DAUNTLESS-PROPAMM keeper (`--enable-propamm-keeper`, OFF by default).
//!
//! Each tick (default 2 s) per configured pool:
//! 1. Fetches the USD prices of the base and quote mints (Jupiter public price API, no key) and
//!    turns them into a raw-unit Q64.64 cross-rate (quote atoms per base atom).
//! 2. Sends `UpdateMicroprice` when the cross-rate moved >= 30 bps from the on-chain oracle, or
//!    when the oracle is older than the heartbeat (so it never trips the 150-slot stale floor).
//! 3. Records every new pool swap into SQLite (`propamm_fills`) and later fills its 2 s / 10 s /
//!    60 s markouts with the cross-rate observed at those horizons. The evolution pipeline
//!    (`python/forge/evolve_propamm.py`) grades fills from this table.
//!
//! v2 re-peg (`--propamm-repeg`): three price sources are sampled every 2 s (Jupiter, with
//! exponential back-off on HTTP 429; DexScreener; and an on-chain read of the Raydium CPMM pool's
//! vault reserves net of accrued fees over the keeper RPC). Each source's value is the median of
//! its last 3 fresh samples, and a mid is *confirmed* only when 2 of the 3 agree within 250 bps.
//! When the confirmed mid is >= the pool's trigger away and the cooldown has passed (checked
//! locally with the exact on-chain `plan_repeg`), the keeper sends `[UpdateMicroprice(mid), Repeg]`
//! in one transaction. Band / budget exhaustion is logged as a WARN for the operator.
//!
//! The keeper key is a dedicated, low-balance key that only holds the oracle-keeper role; it never
//! touches pool funds.

use anyhow::{anyhow, Result};
use rusqlite::{params, Connection};
use serde_json::{json, Value};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};
use base64::Engine as _;
use unbound_cli::propamm::{ix_repeg, ix_update_microprice, Client};
use unbound_common::propamm::{div_bps, plan_repeg, PoolState, PropError, IX_SWAP, SWAP_DATA_LEN};

pub const DEFAULT_SHIFT_BPS: u64 = 30;
pub const DEFAULT_HEARTBEAT_SLOTS: u64 = 100;
pub const MARKOUT_HORIZONS_MS: [u64; 3] = [2_000, 10_000, 60_000];
/// A horizon counts as observed only if the tape holds a sample within this distance of
/// `block_time + horizon`; otherwise it is stored as NULL and flagged in `missed_mask`.
pub const MARKOUT_TOLERANCE_MS: [u64; 3] = [1_500, 3_000, 10_000];
/// Rolling price tape length (covers the 60 s horizon plus its tolerance with room to spare).
pub const PRICE_TAPE_WINDOW_MS: u64 = 180_000;
/// Price tape sampling period.
pub const PRICE_SAMPLE_MS: u64 = 2_000;
/// A fallback (non-Jupiter) price this far from the last tape sample (< 60 s old) is rejected.
pub const FALLBACK_MAX_JUMP_BPS: u64 = 1_000;
/// Fallback pairs thinner than this (USD liquidity) are ignored.
pub const FALLBACK_MIN_LIQUIDITY_USD: f64 = 1_000.0;
/// Two sources must agree within this many bps for a confirmed (re-peg grade) mid.
pub const DEFAULT_AGREE_BPS: u64 = 250;
/// Each source's value is the median of its last `SOURCE_WINDOW` samples, all younger than
/// `SOURCE_MAX_AGE_MS`.
pub const SOURCE_WINDOW: usize = 3;
pub const SOURCE_MAX_AGE_MS: u64 = 20_000;
/// Jupiter back-off after HTTP 429: doubles from the first value up to the cap.
pub const JUPITER_BACKOFF_MS: (u64, u64) = (30_000, 300_000);
/// Re-peg band / budget exhaustion warnings are logged at most this often.
pub const REPEG_WARN_EVERY_MS: u64 = 600_000;
pub const REPEG_TX_CU: u32 = 12_000;
pub const SOURCE_NAMES: [&str; 3] = ["jupiter", "dexscreener", "raydium"];

#[derive(Clone, Debug)]
pub struct PropammKeeperConfig {
    pub rpc_url: String,
    pub program_id: Address,
    pub pools: Vec<Address>,
    pub db_path: PathBuf,
    pub poll_interval: Duration,
    pub shift_bps: u64,
    pub heartbeat_slots: u64,
    /// Price API base URL; `{ids}` is replaced by the comma-joined mint list.
    pub price_url: String,
    /// Fallback pair API (DexScreener shape); `{mint}` is replaced by the base mint.
    pub fallback_price_url: String,
    /// Send `[UpdateMicroprice, Repeg]` on v2 pools when a confirmed mid calls for it.
    pub repeg: bool,
    /// Raydium CPMM pool of the same base/quote pair, read on-chain as the third price source.
    pub raydium_cpmm_pool: Option<Address>,
    pub agree_bps: u64,
}

/// Last samples of one price source, oldest first.
#[derive(Default, Debug, Clone)]
pub struct SourceRing {
    samples: VecDeque<(u64, u128)>,
}

impl SourceRing {
    pub fn push(&mut self, ts_ms: u64, q64: u128) {
        self.samples.push_back((ts_ms, q64));
        while self.samples.len() > SOURCE_WINDOW {
            self.samples.pop_front();
        }
    }

    /// Median of the last `SOURCE_WINDOW` samples if all are younger than `SOURCE_MAX_AGE_MS`.
    pub fn median(&self, now_ms: u64) -> Option<u128> {
        if self.samples.len() < SOURCE_WINDOW || self.samples.iter().any(|&(t, _)| now_ms.saturating_sub(t) > SOURCE_MAX_AGE_MS) {
            return None;
        }
        let mut v: Vec<u128> = self.samples.iter().map(|&(_, q)| q).collect();
        v.sort_unstable();
        Some(v[v.len() / 2])
    }

    pub fn latest(&self, now_ms: u64, max_age_ms: u64) -> Option<u128> {
        self.samples.back().filter(|&&(t, _)| now_ms.saturating_sub(t) <= max_age_ms).map(|&(_, q)| q)
    }
}

/// 2-of-3 agreement: all three valid and pairwise within `max_bps` -> their median; otherwise the
/// closest valid pair if within `max_bps` -> its mean. Returns the mid and the agreeing-source mask.
pub fn agree_2_of_3(vals: [Option<u128>; 3], max_bps: u64) -> Option<(u128, u8)> {
    let ok = |a: u128, b: u128| div_bps(a, b).unsigned_abs() <= max_bps && div_bps(b, a).unsigned_abs() <= max_bps;
    if let [Some(a), Some(b), Some(c)] = vals {
        if ok(a, b) && ok(b, c) && ok(a, c) {
            let mut v = [a, b, c];
            v.sort_unstable();
            return Some((v[1], 0b111));
        }
    }
    let mut best: Option<(u64, u128, u8)> = None;
    for (i, j) in [(0usize, 1usize), (0, 2), (1, 2)] {
        if let (Some(a), Some(b)) = (vals[i], vals[j]) {
            if ok(a, b) {
                let d = div_bps(a, b).unsigned_abs();
                if best.map_or(true, |(bd, _, _)| d < bd) {
                    best = Some((d, a / 2 + b / 2 + (a % 2 + b % 2) / 2, (1 << i) | (1 << j)));
                }
            }
        }
    }
    best.map(|(_, m, mask)| (m, mask))
}

pub fn mask_names(mask: u8) -> String {
    (0..3).filter(|i| mask & (1 << i) != 0).map(|i| SOURCE_NAMES[i]).collect::<Vec<_>>().join("+")
}

/// Raydium CPMM pool fields used for the on-chain price read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpmmPool {
    pub vault0: Address,
    pub vault1: Address,
    pub mint0: Address,
    pub mint1: Address,
}

pub const CPMM_PROGRAM_ID: Address = Address::from_str_const("CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C");
const CPMM_MIN_LEN: usize = 413;

fn rd_u64(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(d[o..o + 8].try_into().unwrap())
}

fn rd_addr(d: &[u8], o: usize) -> Address {
    Address::new_from_array(d[o..o + 32].try_into().unwrap())
}

impl CpmmPool {
    pub fn parse(d: &[u8]) -> Option<Self> {
        (d.len() >= CPMM_MIN_LEN).then(|| CpmmPool { vault0: rd_addr(d, 72), vault1: rd_addr(d, 104), mint0: rd_addr(d, 168), mint1: rd_addr(d, 200) })
    }

    /// Tradable reserves: vault balances minus accrued protocol, fund and creator fees.
    pub fn net_reserves(d: &[u8], vault0_amount: u64, vault1_amount: u64) -> Option<(u64, u64)> {
        if d.len() < CPMM_MIN_LEN {
            return None;
        }
        let r0 = vault0_amount.checked_sub(rd_u64(d, 341))?.checked_sub(rd_u64(d, 357))?.checked_sub(rd_u64(d, 397))?;
        let r1 = vault1_amount.checked_sub(rd_u64(d, 349))?.checked_sub(rd_u64(d, 365))?.checked_sub(rd_u64(d, 405))?;
        Some((r0, r1))
    }

    /// Quote raw per base raw, Q64.64, for the PropAMM pool's (base, quote).
    pub fn cross_q64(&self, base: &Address, quote: &Address, r0: u64, r1: u64) -> Option<u128> {
        let (rb, rq) = if self.mint0 == *base && self.mint1 == *quote {
            (r0, r1)
        } else if self.mint1 == *base && self.mint0 == *quote {
            (r1, r0)
        } else {
            return None;
        };
        if rb == 0 || rq == 0 {
            return None;
        }
        let q = ((rq as u128) << 64) / rb as u128;
        (q > 0).then_some(q)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JupErr {
    Backoff,
    RateLimited,
    Failed,
}

/// First read of a CPMM pool: its vault addresses, to read from the next sample on.
#[derive(Debug)]
struct CpmmLearned(CpmmPool);

impl std::fmt::Display for CpmmLearned {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "raydium vaults learned")
    }
}

impl std::error::Error for CpmmLearned {}

/// Rolling `(unix_ms, quote-per-base Q64.64)` samples, oldest first.
#[derive(Default, Debug)]
pub struct PriceTape {
    samples: VecDeque<(u64, u128)>,
}

impl PriceTape {
    pub fn push(&mut self, ts_ms: u64, q64: u128) {
        if self.samples.back().map(|(t, _)| ts_ms < *t).unwrap_or(false) {
            return; // clocks only move forward on the tape
        }
        self.samples.push_back((ts_ms, q64));
        while self.samples.front().map(|(t, _)| t + PRICE_TAPE_WINDOW_MS < ts_ms).unwrap_or(false) {
            self.samples.pop_front();
        }
    }

    /// The sample closest to `target_ms`, if one lies within `tol_ms`.
    pub fn at(&self, target_ms: u64, tol_ms: u64) -> Option<u128> {
        self.samples
            .iter()
            .filter(|(t, _)| t.abs_diff(target_ms) <= tol_ms)
            .min_by_key(|(t, _)| t.abs_diff(target_ms))
            .map(|(_, q)| *q)
    }

    /// Newest sample not older than `max_age_ms` at `now_ms`.
    pub fn latest(&self, now_ms: u64, max_age_ms: u64) -> Option<u128> {
        self.samples.back().filter(|(t, _)| now_ms.saturating_sub(*t) <= max_age_ms).map(|(_, q)| *q)
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Outcome for one markout horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mark {
    /// `block_time + horizon + tolerance` has not passed yet.
    Pending,
    Observed(u128),
    /// No tape sample near the target (fill detected late or backfilled after a restart).
    Missed,
}

/// Resolves horizon `idx` for a fill at `fill_ms` once its tolerance window has closed.
pub fn resolve_mark(tape: &PriceTape, fill_ms: u64, idx: usize, now_ms: u64) -> Mark {
    let target = fill_ms + MARKOUT_HORIZONS_MS[idx];
    let tol = MARKOUT_TOLERANCE_MS[idx];
    if now_ms < target + tol {
        return Mark::Pending;
    }
    tape.at(target, tol).map(Mark::Observed).unwrap_or(Mark::Missed)
}

/// Picks quote-per-base (UI units) from a DexScreener `pairs` response: the most liquid pair of
/// exactly `base`/`quote` (either orientation) with at least `FALLBACK_MIN_LIQUIDITY_USD`.
pub fn dexscreener_native_price(v: &Value, base: &str, quote: &str) -> Option<f64> {
    let pairs = v["pairs"].as_array().or_else(|| v.as_array())?;
    pairs
        .iter()
        .filter(|p| p["chainId"].as_str().map(|c| c == "solana").unwrap_or(true))
        .filter_map(|p| {
            let liq = p["liquidity"]["usd"].as_f64().unwrap_or(0.0);
            let native: f64 = p["priceNative"].as_str().and_then(|x| x.parse().ok()).or_else(|| p["priceNative"].as_f64())?;
            let (b, q) = (p["baseToken"]["address"].as_str()?, p["quoteToken"]["address"].as_str()?);
            let px = if b == base && q == quote {
                native
            } else if b == quote && q == base && native > 0.0 {
                1.0 / native
            } else {
                return None;
            };
            (liq >= FALLBACK_MIN_LIQUIDITY_USD && px.is_finite() && px > 0.0).then_some((liq, px))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, px)| px)
}

/// Raw-unit Q64.64 cross-rate: quote atoms per base atom.
/// `base_usd / quote_usd * 10^(quote_dec - base_dec) * 2^64`, computed in u128 with checks.
pub fn cross_rate_q64(base_usd: f64, quote_usd: f64, base_dec: u8, quote_dec: u8) -> Option<u128> {
    if !(base_usd.is_finite() && quote_usd.is_finite()) || base_usd <= 0.0 || quote_usd <= 0.0 {
        return None;
    }
    let ratio = base_usd / quote_usd * 10f64.powi(quote_dec as i32 - base_dec as i32);
    // Split into integer and 64-bit fraction so tiny memecoin prices keep their precision.
    if !(ratio > 0.0) || ratio >= 1.8e19 {
        return None;
    }
    let int = ratio.trunc();
    let frac = ratio - int;
    let q = ((int as u128) << 64) + (frac * 18_446_744_073_709_551_616.0) as u128;
    (q > 0).then_some(q)
}

/// Whether to push a new microprice: shift >= `shift_bps` against the on-chain oracle, an unset
/// oracle, or an oracle older than `heartbeat_slots`.
pub fn should_update(onchain_q64: u128, onchain_slot: u64, new_q64: u128, slot: u64, shift_bps: u64, heartbeat_slots: u64) -> bool {
    if onchain_q64 == 0 {
        return true;
    }
    if slot.saturating_sub(onchain_slot) >= heartbeat_slots {
        return true;
    }
    div_bps(new_q64, onchain_q64).unsigned_abs() >= shift_bps
}

/// Idle heartbeat actually used for a pool: the configured value, capped at 2/3 of the pool's
/// on-chain `max_oracle_staleness_slots` so a quiet market can never trip the stale-oracle fee
/// floor (e.g. staleness 900 -> heartbeat <= 600; staleness 150 -> <= 100).
pub fn effective_heartbeat(configured: u64, max_staleness_slots: u32) -> u64 {
    configured.min((max_staleness_slots as u64 * 2 / 3).max(1))
}

/// A swap decoded from a confirmed transaction (`getTransaction`, json encoding).
#[derive(Clone, Debug, PartialEq)]
pub struct Fill {
    pub signature: String,
    pub slot: u64,
    pub ts_ms: u64,
    pub signer: String,
    pub quote_to_base: bool,
    pub in_amount: u64,
    pub out_amount: u64,
    pub fee_bps: u32,
}

/// Decodes the PROPAMM swap in `tx` (top-level instruction to `program_id`, return data 60 B:
/// out u64 | fee u64 | burn u64 | fee_bps u32 | logits [i32;8]... only the first 28 bytes are read).
pub fn decode_fill(tx: &Value, program_id: &Address, signature: &str) -> Option<Fill> {
    if !tx["meta"]["err"].is_null() {
        return None;
    }
    let msg = &tx["transaction"]["message"];
    let keys: Vec<&str> = msg["accountKeys"].as_array()?.iter().filter_map(|k| k.as_str()).collect();
    let pid = program_id.to_string();
    let ix = msg["instructions"].as_array()?.iter().find(|ix| {
        ix["programIdIndex"].as_u64().and_then(|i| keys.get(i as usize)).map(|k| *k == pid).unwrap_or(false)
    })?;
    let data = bs58::decode(ix["data"].as_str()?).into_vec().ok()?;
    if data.len() != SWAP_DATA_LEN || data[0] != IX_SWAP {
        return None;
    }
    use base64::Engine;
    let rd = base64::engine::general_purpose::STANDARD.decode(tx["meta"]["returnData"]["data"][0].as_str()?).ok()?;
    if rd.len() < 28 {
        return None;
    }
    Some(Fill {
        signature: signature.to_string(),
        slot: tx["slot"].as_u64()?,
        ts_ms: tx["blockTime"].as_u64().map(|t| t * 1000).unwrap_or_else(now_ms),
        signer: keys.first()?.to_string(),
        quote_to_base: data[17] != 0,
        in_amount: u64::from_le_bytes(data[1..9].try_into().ok()?),
        out_amount: u64::from_le_bytes(rd[0..8].try_into().ok()?),
        fee_bps: u32::from_le_bytes(rd[24..28].try_into().ok()?),
    })
}

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

pub struct MarkoutDb {
    conn: Mutex<Connection>,
}

impl MarkoutDb {
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS propamm_fills (
                signature TEXT PRIMARY KEY,
                slot INTEGER NOT NULL,
                ts_ms INTEGER NOT NULL,
                pool TEXT NOT NULL,
                signer TEXT NOT NULL,
                quote_to_base INTEGER NOT NULL,
                in_amount TEXT NOT NULL,
                out_amount TEXT NOT NULL,
                fee_bps INTEGER NOT NULL,
                spot_q64_pre TEXT NOT NULL,
                mark_2s_q64 TEXT,
                mark_10s_q64 TEXT,
                mark_60s_q64 TEXT,
                generation INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS propamm_fills_pool_ts ON propamm_fills(pool, ts_ms);",
        )?;
        // v2: bit i set = horizon i was not observed on the price tape (stays NULL, never backfilled).
        let has_mask: bool = conn
            .prepare("SELECT 1 FROM pragma_table_info('propamm_fills') WHERE name = 'missed_mask'")?
            .exists([])?;
        if !has_mask {
            conn.execute_batch("ALTER TABLE propamm_fills ADD COLUMN missed_mask INTEGER NOT NULL DEFAULT 0;")?;
        }
        Ok(MarkoutDb { conn: Mutex::new(conn) })
    }

    pub fn insert_fill(&self, pool: &Address, f: &Fill, spot_q64_pre: u128, generation: u32) -> Result<bool> {
        let n = self.conn.lock().unwrap().execute(
            "INSERT OR IGNORE INTO propamm_fills (signature, slot, ts_ms, pool, signer, quote_to_base, in_amount, out_amount, fee_bps, spot_q64_pre, generation)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![f.signature, f.slot as i64, f.ts_ms as i64, pool.to_string(), f.signer, f.quote_to_base as i64, f.in_amount.to_string(), f.out_amount.to_string(), f.fee_bps as i64, spot_q64_pre.to_string(), generation as i64],
        )?;
        Ok(n == 1)
    }

    /// Fills of `pool` with at least one unresolved horizon: `(signature, ts_ms, resolved[3])`.
    pub fn unresolved(&self, pool: &Address) -> Result<Vec<(String, u64, [bool; 3])>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT signature, ts_ms, mark_2s_q64 IS NOT NULL OR (missed_mask & 1) != 0,
                    mark_10s_q64 IS NOT NULL OR (missed_mask & 2) != 0, mark_60s_q64 IS NOT NULL OR (missed_mask & 4) != 0
             FROM propamm_fills WHERE pool = ?1 AND NOT (
                (mark_2s_q64 IS NOT NULL OR (missed_mask & 1) != 0) AND (mark_10s_q64 IS NOT NULL OR (missed_mask & 2) != 0)
                AND (mark_60s_q64 IS NOT NULL OR (missed_mask & 4) != 0))",
        )?;
        let rows = stmt
            .query_map(params![pool.to_string()], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as u64, [r.get(2)?, r.get(3)?, r.get(4)?])))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Records horizon `idx` of `signature`: a price, or NULL plus the missed bit.
    pub fn set_mark(&self, signature: &str, idx: usize, mark: Option<u128>) -> Result<()> {
        let col = ["mark_2s_q64", "mark_10s_q64", "mark_60s_q64"][idx];
        let conn = self.conn.lock().unwrap();
        match mark {
            Some(q) => conn.execute(&format!("UPDATE propamm_fills SET {col} = ?1 WHERE signature = ?2 AND {col} IS NULL"), params![q.to_string(), signature])?,
            None => conn.execute(
                &format!("UPDATE propamm_fills SET {col} = NULL, missed_mask = missed_mask | ?1 WHERE signature = ?2"),
                params![1i64 << idx, signature],
            )?,
        };
        Ok(())
    }

    /// Resolves every pending horizon of `pool` that the tape can now answer. Returns
    /// `(observed, missed)` cell counts.
    pub fn resolve_marks(&self, pool: &Address, tape: &PriceTape, now_ms: u64) -> Result<(usize, usize)> {
        let (mut obs, mut miss) = (0, 0);
        for (sig, ts, done) in self.unresolved(pool)? {
            for idx in 0..3 {
                if done[idx] {
                    continue;
                }
                match resolve_mark(tape, ts, idx, now_ms) {
                    Mark::Pending => {}
                    Mark::Observed(q) => {
                        self.set_mark(&sig, idx, Some(q))?;
                        obs += 1;
                    }
                    Mark::Missed => {
                        self.set_mark(&sig, idx, None)?;
                        miss += 1;
                    }
                }
            }
        }
        Ok((obs, miss))
    }

    pub fn count(&self) -> Result<i64> {
        Ok(self.conn.lock().unwrap().query_row("SELECT COUNT(*) FROM propamm_fills", [], |r| r.get(0))?)
    }
}

pub struct PropammKeeper {
    cfg: PropammKeeperConfig,
    client: Client,
    keeper: Keypair,
    db: MarkoutDb,
    http: reqwest::Client,
}

/// Mints and decimals of a pool (immutable after InitPool), cached for the price sampler.
#[derive(Clone, Copy, Debug)]
struct PoolMeta {
    base: Address,
    quote: Address,
    base_dec: u8,
    quote_dec: u8,
}

#[derive(Default)]
struct PoolCursor {
    last_signature: Option<String>,
    last_spot: u128,
    warned_heartbeat: bool,
    last_repeg_warn_ms: u64,
}

/// Shared per-pool tape plus rate-limited logging state for the sampler.
#[derive(Default)]
struct TapeState {
    tape: PriceTape,
    rings: [SourceRing; 3],
    /// Last 2-of-3 confirmed mid: (unix ms, Q64.64, agreeing-source mask).
    confirmed: Option<(u64, u128, u8)>,
    last_source: String,
    last_warn_ms: u64,
    jup_backoff_until_ms: u64,
    jup_backoff_ms: u64,
    cpmm: Option<CpmmPool>,
}

impl PropammKeeper {
    pub fn new(cfg: PropammKeeperConfig, keeper: Keypair) -> Result<Self> {
        let db = MarkoutDb::open(&cfg.db_path)?;
        let client = Client::local(&cfg.rpc_url, cfg.program_id);
        Ok(PropammKeeper { cfg, client, keeper, db, http: reqwest::Client::new() })
    }

    pub async fn run_forever(self) {
        let me = Arc::new(self);
        let mut tapes: HashMap<Address, Arc<Mutex<TapeState>>> = HashMap::new();
        let mut metas: HashMap<Address, PoolMeta> = HashMap::new();
        let mut cursors: HashMap<Address, PoolCursor> = HashMap::new();
        loop {
            for pool in me.cfg.pools.clone() {
                // Start the 2 s price sampler as soon as the pool's mints are known.
                if !metas.contains_key(&pool) {
                    match me.client.pool_state(&pool).await {
                        Ok(st) => {
                            let meta = PoolMeta {
                                base: Address::new_from_array(st.base_mint),
                                quote: Address::new_from_array(st.quote_mint),
                                base_dec: st.base_decimals,
                                quote_dec: st.quote_decimals,
                            };
                            metas.insert(pool, meta);
                            let tape = tapes.entry(pool).or_default().clone();
                            tokio::spawn(me.clone().sample_forever(pool, meta, tape));
                        }
                        Err(e) => {
                            warn!(pool = %pool, error = %e, "propamm keeper: pool state unavailable");
                            continue;
                        }
                    }
                }
                let tape = tapes.entry(pool).or_default().clone();
                let cur = cursors.entry(pool).or_default();
                if let Err(e) = me.tick(&pool, cur, &tape).await {
                    warn!(pool = %pool, error = %e, "propamm keeper tick failed");
                }
            }
            tokio::time::sleep(me.cfg.poll_interval).await;
        }
    }

    /// Samples all price sources every `PRICE_SAMPLE_MS`, independent of the tick loop. The tape
    /// (markouts, heartbeat) takes the confirmed 2-of-3 mid when there is one, else the single
    /// off-chain source as before (Jupiter, then DexScreener with the jump guard).
    async fn sample_forever(self: Arc<Self>, pool: Address, meta: PoolMeta, tape: Arc<Mutex<TapeState>>) {
        let mut iv = tokio::time::interval(Duration::from_millis(PRICE_SAMPLE_MS));
        iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            iv.tick().await;
            let (jup_skip, cpmm) = {
                let t = tape.lock().unwrap();
                (now_ms() < t.jup_backoff_until_ms, t.cpmm)
            };
            let (jup, dex, ray) = tokio::join!(
                async { if jup_skip { Err(JupErr::Backoff) } else { self.jupiter_cross(&meta).await } },
                self.dexscreener_cross(&meta),
                self.raydium_cross(&meta, cpmm),
            );
            let now = now_ms();
            let mut t = tape.lock().unwrap();
            match &jup {
                Ok(q) => {
                    t.rings[0].push(now, *q);
                    t.jup_backoff_ms = 0;
                }
                Err(JupErr::RateLimited) => {
                    t.jup_backoff_ms = if t.jup_backoff_ms == 0 { JUPITER_BACKOFF_MS.0 } else { (t.jup_backoff_ms * 2).min(JUPITER_BACKOFF_MS.1) };
                    t.jup_backoff_until_ms = now + t.jup_backoff_ms;
                    info!(pool = %pool, backoff_s = t.jup_backoff_ms / 1000, "jupiter price api 429: backing off, 2-of-3 continues on the other sources");
                }
                Err(_) => {}
            }
            if let Ok(q) = &dex {
                t.rings[1].push(now, *q);
            }
            match ray {
                Ok((q, c)) => {
                    t.rings[2].push(now, q);
                    t.cpmm = Some(c);
                }
                Err(e) if e.downcast_ref::<CpmmLearned>().is_some() => {
                    t.cpmm = e.downcast_ref::<CpmmLearned>().map(|l| l.0);
                }
                Err(e) if self.cfg.raydium_cpmm_pool.is_some() && now.saturating_sub(t.last_warn_ms) >= 60_000 => {
                    warn!(pool = %pool, error = %e, "raydium on-chain price read failed (rate-limited to 1/min)");
                    t.last_warn_ms = now;
                }
                Err(_) => {}
            }
            let meds = [t.rings[0].median(now), t.rings[1].median(now), t.rings[2].median(now)];
            let last = t.tape.latest(now, 60_000);
            let (sample, src) = match agree_2_of_3(meds, self.cfg.agree_bps) {
                Some((mid, mask)) => {
                    t.confirmed = Some((now, mid, mask));
                    (Some(mid), format!("confirmed:{}", mask_names(mask)))
                }
                None => {
                    t.confirmed = None;
                    let single = match (&jup, &dex) {
                        (Ok(q), _) => Some((*q, "jupiter")),
                        (_, Ok(q)) if last.map_or(true, |p| div_bps(*q, p).unsigned_abs() <= FALLBACK_MAX_JUMP_BPS) => Some((*q, "dexscreener")),
                        _ => None,
                    };
                    match single {
                        Some((q, name)) => (Some(q), format!("single:{name}")),
                        None => (None, String::new()),
                    }
                }
            };
            match sample {
                Some(q) => {
                    t.tape.push(now, q);
                    if t.last_source != src {
                        info!(pool = %pool, source = %src, "propamm price source");
                        t.last_source = src;
                    }
                }
                None => {
                    if now.saturating_sub(t.last_warn_ms) >= 60_000 {
                        warn!(pool = %pool, jupiter = ?jup.as_ref().err(), dexscreener = ?dex.as_ref().err().map(|e| e.to_string()), "propamm price sample failed (rate-limited to 1/min)");
                        t.last_warn_ms = now;
                    }
                }
            }
        }
    }

    async fn jupiter_cross(&self, m: &PoolMeta) -> Result<u128, JupErr> {
        let url = self.cfg.price_url.replace("{ids}", &format!("{},{}", m.base, m.quote));
        let r = self.http.get(&url).timeout(Duration::from_secs(5)).send().await.map_err(|_| JupErr::Failed)?;
        if r.status().as_u16() == 429 {
            return Err(JupErr::RateLimited);
        }
        let v: Value = r.json().await.map_err(|_| JupErr::Failed)?;
        let px = |a: &Address| v[a.to_string()]["usdPrice"].as_f64().filter(|p| p.is_finite() && *p > 0.0);
        match (px(&m.base), px(&m.quote)) {
            (Some(b), Some(q)) => cross_rate_q64(b, q, m.base_dec, m.quote_dec).ok_or(JupErr::Failed),
            _ => Err(JupErr::Failed),
        }
    }

    async fn dexscreener_cross(&self, m: &PoolMeta) -> Result<u128> {
        let url = self.cfg.fallback_price_url.replace("{mint}", &m.base.to_string());
        let v: Value = self.http.get(&url).timeout(Duration::from_secs(5)).send().await?.json().await?;
        let native = dexscreener_native_price(&v, &m.base.to_string(), &m.quote.to_string())
            .ok_or_else(|| anyhow!("no liquid {}/{} DexScreener pair", m.base, m.quote))?;
        // priceNative is quote UI per base UI; the same formula with a unit quote price.
        cross_rate_q64(native, 1.0, m.base_dec, m.quote_dec).ok_or_else(|| anyhow!("bad DexScreener price"))
    }

    /// On-chain Raydium CPMM read: pool + both vaults in one `getMultipleAccounts`.
    async fn raydium_cross(&self, m: &PoolMeta, cached: Option<CpmmPool>) -> Result<(u128, CpmmPool)> {
        let pool = self.cfg.raydium_cpmm_pool.ok_or_else(|| anyhow!("no raydium pool configured"))?;
        let mut keys = vec![pool.to_string()];
        if let Some(c) = cached {
            keys.push(c.vault0.to_string());
            keys.push(c.vault1.to_string());
        }
        let v = self.client.call("getMultipleAccounts", json!([keys, {"encoding": "base64", "commitment": "confirmed"}])).await?;
        let data = |i: usize| -> Result<(Vec<u8>, String)> {
            let a = &v["value"][i];
            let raw = a["data"][0].as_str().ok_or_else(|| anyhow!("account {i} missing"))?;
            Ok((base64::engine::general_purpose::STANDARD.decode(raw)?, a["owner"].as_str().unwrap_or("").to_string()))
        };
        let (pd, owner) = data(0)?;
        if owner != CPMM_PROGRAM_ID.to_string() {
            return Err(anyhow!("raydium pool is not owned by the CPMM program"));
        }
        let c = CpmmPool::parse(&pd).ok_or_else(|| anyhow!("raydium pool account too short"))?;
        if c.cross_q64(&m.base, &m.quote, 1, 1).is_none() {
            return Err(anyhow!("raydium pool mints do not match the PropAMM pool"));
        }
        let Some(cached) = cached.filter(|k| *k == c) else {
            return Err(CpmmLearned(c).into());
        };
        let amt = |i: usize| -> Result<u64> {
            let (d, _) = data(i)?;
            if d.len() < 72 {
                return Err(anyhow!("vault {i} too short"));
            }
            Ok(rd_u64(&d, 64))
        };
        let (r0, r1) = CpmmPool::net_reserves(&pd, amt(1)?, amt(2)?).ok_or_else(|| anyhow!("raydium fee counters exceed vaults"))?;
        let q = cached.cross_q64(&m.base, &m.quote, r0, r1).ok_or_else(|| anyhow!("raydium reserves empty"))?;
        Ok((q, cached))
    }

    async fn tick(&self, pool: &Address, cur: &mut PoolCursor, tape: &Arc<Mutex<TapeState>>) -> Result<()> {
        let st: PoolState = self.client.pool_state(pool).await?;
        let slot = self.client.slot().await?;
        // Oracle: only from a fresh tape sample (<= 2 sampling periods old).
        let fresh = 2 * PRICE_SAMPLE_MS + 1_000;
        let (cross, confirmed) = {
            let t = tape.lock().unwrap();
            let now = now_ms();
            (t.tape.latest(now, fresh), t.confirmed.filter(|&(ts, _, _)| now.saturating_sub(ts) <= fresh))
        };
        let mut repegged = false;
        if let Some((_, mid, mask)) = confirmed {
            if self.cfg.repeg && st.paused == 0 && st.version >= 2 && st.repeg_band_bps > 0 {
                let mut sim = st;
                sim.set_oracle_price(mid);
                sim.oracle_updated_slot = slot;
                match plan_repeg(&sim, slot) {
                    Ok(plan) => {
                        let ixs = [
                            ix_update_microprice(&self.cfg.program_id, &self.keeper.pubkey(), pool, mid),
                            ix_repeg(&self.cfg.program_id, &self.keeper.pubkey(), pool),
                        ];
                        match self.client.send(&ixs, &[&self.keeper], REPEG_TX_CU).await {
                            Ok(s) => {
                                repegged = true;
                                info!(pool = %pool, sig = %s.signature, sources = %mask_names(mask), gap_bps = div_bps(plan.target_q64, plan.spot_q64), step_bps = plan.step_bps, window_used_bps = plan.window_used_bps, "propamm v2 re-peg");
                            }
                            Err(e) => warn!(pool = %pool, error = %e, "UpdateMicroprice+Repeg failed"),
                        }
                    }
                    Err(e @ (PropError::RepegBandExhausted | PropError::RepegBudgetExhausted)) => {
                        let now = now_ms();
                        if now.saturating_sub(cur.last_repeg_warn_ms) >= REPEG_WARN_EVERY_MS {
                            warn!(pool = %pool, reason = ?e, gap_bps = div_bps(mid, st.spot_q64().unwrap_or(1)), "re-peg blocked: operator reset-anchor / recenter needed");
                            cur.last_repeg_warn_ms = now;
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        // Plain oracle updates prefer the confirmed mid over a single source.
        let cross = confirmed.map(|(_, m, _)| m).or(cross).filter(|_| !repegged);
        if let Some(cross) = cross {
            let heartbeat = effective_heartbeat(self.cfg.heartbeat_slots, st.max_oracle_staleness_slots);
            if heartbeat < self.cfg.heartbeat_slots && !cur.warned_heartbeat {
                warn!(pool = %pool, configured = self.cfg.heartbeat_slots, staleness = st.max_oracle_staleness_slots, used = heartbeat, "heartbeat capped below the pool's stale-oracle floor");
                cur.warned_heartbeat = true;
            }
            if st.paused == 0 && should_update(st.oracle_price(), st.oracle_updated_slot, cross, slot, self.cfg.shift_bps, heartbeat) {
                let ix = ix_update_microprice(&self.cfg.program_id, &self.keeper.pubkey(), pool, cross);
                match self.client.send(&[ix], &[&self.keeper], 2_000).await {
                    Ok(s) => info!(pool = %pool, sig = %s.signature, shift_bps = div_bps(cross, st.oracle_price()), "propamm microprice updated"),
                    Err(e) => warn!(pool = %pool, error = %e, "UpdateMicroprice failed"),
                }
            }
        }

        // New fills since the cursor (newest first from RPC). Runs whether or not a price exists.
        let mut params = json!({ "limit": 100, "commitment": "confirmed" });
        if let Some(s) = &cur.last_signature {
            params["until"] = json!(s);
        }
        let sigs = self.client.call("getSignaturesForAddress", json!([pool.to_string(), params])).await?;
        let list: Vec<String> = sigs
            .as_array()
            .map(|a| a.iter().filter(|s| s["err"].is_null()).filter_map(|s| s["signature"].as_str().map(String::from)).collect())
            .unwrap_or_default();
        let pre = if cur.last_spot != 0 { cur.last_spot } else { st.spot_q64().unwrap_or(0) };
        for sig in list.iter().rev() {
            let tx = self
                .client
                .call("getTransaction", json!([sig, {"encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 1}]))
                .await?;
            if tx.is_null() {
                // Not served yet at this commitment: leave the cursor so the next tick retries it.
                return Ok(());
            }
            if let Some(f) = decode_fill(&tx, &self.cfg.program_id, sig) {
                if self.db.insert_fill(pool, &f, pre, st.active_generation)? {
                    info!(pool = %pool, sig = %sig, lag_ms = now_ms().saturating_sub(f.ts_ms), "propamm fill recorded");
                }
            }
        }
        if let Some(first) = sigs.as_array().and_then(|a| a.first()).and_then(|s| s["signature"].as_str()) {
            cur.last_signature = Some(first.to_string());
        }
        cur.last_spot = st.spot_q64().unwrap_or(0);
        let t = tape.lock().unwrap();
        let (obs, miss) = self.db.resolve_marks(pool, &t.tape, now_ms())?;
        if miss > 0 {
            info!(pool = %pool, observed = obs, missed = miss, tape_samples = t.tape.len(), "propamm markouts: horizons without a tape sample stored as NULL");
        }
        Ok(())
    }
}

/// Reads `key` from a shell-style env file (`KEY=value`, optional `export `, optional quotes).
/// The value is a secret: errors name the file and key, never the value.
pub fn rpc_from_env_file(path: &std::path::Path, key: &str) -> Result<String> {
    let text = std::fs::read_to_string(path).map_err(|e| anyhow!("read {}: {e}", path.display()))?;
    for line in text.lines() {
        let line = line.trim();
        let line = line.strip_prefix("export ").unwrap_or(line).trim_start();
        if let Some(v) = line.strip_prefix(key).and_then(|r| r.strip_prefix('=')) {
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
            if v.starts_with("http://") || v.starts_with("https://") {
                return Ok(v.to_string());
            }
            return Err(anyhow!("{key} in {} is not an http(s) URL", path.display()));
        }
    }
    Err(anyhow!("{key} not found in {}", path.display()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn two_of_three_agreement() {
        let p = 1u128 << 64;
        let bp = |b: i64| (p as i128 + p as i128 * b as i128 / 10_000) as u128;
        // All three within 250 bps of each other: the median.
        assert_eq!(agree_2_of_3([Some(bp(0)), Some(bp(100)), Some(bp(200))], 250), Some((bp(100), 0b111)));
        // Jupiter in back-off: the other two decide.
        let (m, mask) = agree_2_of_3([None, Some(bp(0)), Some(bp(200))], 250).unwrap();
        assert_eq!(mask, 0b110);
        assert!(div_bps(m, bp(100)).abs() <= 1);
        // One outlier among three: the closest agreeing pair.
        assert_eq!(agree_2_of_3([Some(bp(1_000)), Some(bp(0)), Some(bp(50))], 250).map(|x| x.1), Some(0b110));
        // Two sources that disagree, or only one source: nothing confirmed.
        assert_eq!(agree_2_of_3([Some(bp(0)), Some(bp(400)), None], 250), None);
        assert_eq!(agree_2_of_3([Some(bp(0)), None, None], 250), None);
        assert_eq!(mask_names(0b101), "jupiter+raydium");
    }

    #[test]
    fn source_ring_needs_three_fresh_samples() {
        let mut r = SourceRing::default();
        r.push(1_000, 5);
        r.push(3_000, 9);
        assert_eq!(r.median(4_000), None);
        r.push(5_000, 7);
        assert_eq!(r.median(6_000), Some(7));
        r.push(7_000, 100); // window slides: [9, 7, 100]
        assert_eq!(r.median(8_000), Some(9));
        assert_eq!(r.median(3_000 + SOURCE_MAX_AGE_MS + 1), None);
        assert_eq!(r.latest(8_000, 2_000), Some(100));
    }

    #[test]
    fn cpmm_net_reserves_and_orientation() {
        let mut d = vec![0u8; 637];
        let (v0, v1) = (Address::new_from_array([1; 32]), Address::new_from_array([2; 32]));
        let (sol, tok) = (Address::new_from_array([3; 32]), Address::new_from_array([4; 32]));
        d[72..104].copy_from_slice(v0.as_ref());
        d[104..136].copy_from_slice(v1.as_ref());
        d[168..200].copy_from_slice(sol.as_ref());
        d[200..232].copy_from_slice(tok.as_ref());
        for (o, v) in [(341usize, 10u64), (349, 7_000), (357, 20), (365, 9_000), (397, 70), (405, 0)] {
            d[o..o + 8].copy_from_slice(&v.to_le_bytes());
        }
        let c = CpmmPool::parse(&d).unwrap();
        assert_eq!((c.vault0, c.vault1, c.mint0, c.mint1), (v0, v1, sol, tok));
        let (r0, r1) = CpmmPool::net_reserves(&d, 2_100, 116_000).unwrap();
        assert_eq!((r0, r1), (2_000, 100_000));
        // PropAMM base = token (mint1), quote = SOL (mint0): quote per base = 2000 / 100000.
        assert_eq!(c.cross_q64(&tok, &sol, r0, r1), Some((2_000u128 << 64) / 100_000));
        assert_eq!(c.cross_q64(&sol, &tok, r0, r1), Some((100_000u128 << 64) / 2_000));
        assert_eq!(c.cross_q64(&tok, &v0, r0, r1), None);
        assert_eq!(CpmmPool::net_reserves(&d, 50, 116_000), None);
        assert_eq!(CpmmPool::parse(&d[..400]), None);
    }

    #[test]
    fn rpc_env_file_parsing() {
        let dir = std::env::temp_dir().join(format!("propamm-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("rpc.env");
        std::fs::write(&f, "# c\nMAINNET_RPCS=https://a,https://b\nexport MAINNET_RPC=\"https://rpc.example/?k=1\"\n").unwrap();
        assert_eq!(super::rpc_from_env_file(&f, "MAINNET_RPC").unwrap(), "https://rpc.example/?k=1");
        std::fs::write(&f, "MAINNET_RPC=ftp://x\n").unwrap();
        let e = super::rpc_from_env_file(&f, "MAINNET_RPC").unwrap_err().to_string();
        assert!(!e.contains("ftp://x"));
        std::fs::write(&f, "OTHER=1\n").unwrap();
        assert!(super::rpc_from_env_file(&f, "MAINNET_RPC").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
    use super::*;

    #[test]
    fn cross_rate_matches_spot_convention() {
        // $DAUNTLESS at $0.001 (6 dec) vs SOL at $200 (9 dec): 5e-6 SOL per token
        // = 5e-6 * 1e9 / 1e6 = 0.005 lamports per atom.
        let q = cross_rate_q64(0.001, 200.0, 6, 9).unwrap();
        let expect = (0.005f64 * 18_446_744_073_709_551_616.0) as u128;
        assert!(div_bps(q, expect) == 0, "{q} vs {expect}");
        // USDC pool: 0.001 USDC per token, both 6 dec -> 0.001 atoms per atom.
        let q = cross_rate_q64(0.001, 1.0, 6, 6).unwrap();
        assert!(div_bps(q, (0.001f64 * 18_446_744_073_709_551_616.0) as u128) == 0);
        assert!(cross_rate_q64(0.0, 1.0, 6, 6).is_none());
        assert!(cross_rate_q64(f64::NAN, 1.0, 6, 6).is_none());
        assert!(cross_rate_q64(1.0, 0.0, 6, 6).is_none());
    }

    #[test]
    fn update_threshold_is_30_bps_or_heartbeat() {
        let p = 1u128 << 64;
        let up29 = p + p * 29 / 10_000;
        let up31 = p + p * 31 / 10_000;
        assert!(!should_update(p, 1_000, up29, 1_010, 30, 100));
        assert!(should_update(p, 1_000, up31, 1_010, 30, 100));
        // Downward moves count too (div_bps is signed).
        assert!(!should_update(p, 1_000, p - p * 29 / 10_000, 1_010, 30, 100));
        assert!(should_update(p, 1_000, p - p * 31 / 10_000, 1_010, 30, 100));
        assert!(should_update(p, 1_000, p, 1_100, 30, 100));
        assert!(!should_update(p, 1_000, p, 1_099, 30, 100));
        assert!(should_update(0, 0, p, 5, 30, 100));
    }

    #[test]
    fn heartbeat_is_capped_below_staleness_floor() {
        assert_eq!(effective_heartbeat(600, 900), 600);
        assert_eq!(effective_heartbeat(600, 150), 100);
        assert_eq!(effective_heartbeat(100, 150), 100);
        assert_eq!(effective_heartbeat(1000, 900), 600);
        assert_eq!(effective_heartbeat(50, 1), 1);
    }

    #[test]
    fn decode_fill_reads_ix_and_return_data() {
        use base64::Engine;
        let pid = Address::new_from_array([7u8; 32]);
        let mut d = vec![IX_SWAP];
        d.extend_from_slice(&123_456u64.to_le_bytes());
        d.extend_from_slice(&1u64.to_le_bytes());
        d.push(1);
        let mut rd = vec![];
        rd.extend_from_slice(&999u64.to_le_bytes());
        rd.extend_from_slice(&7u64.to_le_bytes());
        rd.extend_from_slice(&2u64.to_le_bytes());
        rd.extend_from_slice(&42u32.to_le_bytes());
        rd.extend_from_slice(&[0u8; 32]);
        let tx = json!({
            "slot": 77, "blockTime": 1_700_000_000u64,
            "meta": { "err": null, "returnData": { "data": [base64::engine::general_purpose::STANDARD.encode(&rd), "base64"] } },
            "transaction": { "message": {
                "accountKeys": ["11111111111111111111111111111112", pid.to_string()],
                "instructions": [ { "programIdIndex": 1, "data": bs58::encode(&d).into_string(), "accounts": [] } ]
            } }
        });
        let f = decode_fill(&tx, &pid, "sig1").unwrap();
        assert_eq!(f, Fill { signature: "sig1".into(), slot: 77, ts_ms: 1_700_000_000_000, signer: "11111111111111111111111111111112".into(), quote_to_base: true, in_amount: 123_456, out_amount: 999, fee_bps: 42 });
        let mut failed = tx.clone();
        failed["meta"]["err"] = json!({"InstructionError": [0, "Custom"]});
        assert!(decode_fill(&failed, &pid, "sig1").is_none());
        assert!(decode_fill(&tx, &Address::new_from_array([8u8; 32]), "sig1").is_none());
    }

    fn marks(db: &MarkoutDb, sig: &str) -> (Option<String>, Option<String>, Option<String>, i64) {
        db.conn
            .lock()
            .unwrap()
            .query_row("SELECT mark_2s_q64, mark_10s_q64, mark_60s_q64, missed_mask FROM propamm_fills WHERE signature = ?1", [sig], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
            })
            .unwrap()
    }

    fn fill(sig: &str, ts_ms: u64) -> Fill {
        Fill { signature: sig.into(), slot: 1, ts_ms, signer: "s".into(), quote_to_base: false, in_amount: 5, out_amount: 4, fee_bps: 12 }
    }

    #[test]
    fn live_fill_reads_each_horizon_from_the_tape() {
        let dir = tempfile::tempdir().unwrap();
        let db = MarkoutDb::open(&dir.path().join("m.sqlite")).unwrap();
        let pool = Address::new_from_array([3u8; 32]);
        assert!(db.insert_fill(&pool, &fill("a", 100_000), 100, 1).unwrap());
        assert!(!db.insert_fill(&pool, &fill("a", 100_000), 100, 1).unwrap(), "duplicate signature ignored");
        let mut tape = PriceTape::default();
        for k in 0..40u64 {
            tape.push(98_000 + k * 2_000, 1_000 + k as u128); // sample at t-2s, t, t+2s, ...
        }
        // Before t+2s+tol nothing resolves, even though later samples exist.
        assert_eq!(db.resolve_marks(&pool, &tape, 103_000).unwrap(), (0, 0));
        assert_eq!(db.resolve_marks(&pool, &tape, 103_500).unwrap(), (1, 0));
        assert_eq!(db.resolve_marks(&pool, &tape, 113_000).unwrap(), (1, 0));
        assert_eq!(db.resolve_marks(&pool, &tape, 170_000).unwrap(), (1, 0));
        assert_eq!(db.resolve_marks(&pool, &tape, 200_000).unwrap(), (0, 0), "fully resolved rows are not revisited");
        // t+2s = 102_000 -> sample k=2 (1002); t+10s = 110_000 -> k=6; t+60s = 160_000 -> k=31.
        assert_eq!(marks(&db, "a"), (Some("1002".into()), Some("1006".into()), Some("1031".into()), 0));
    }

    #[test]
    fn late_or_backfilled_fill_stores_null_for_unobserved_horizons() {
        let dir = tempfile::tempdir().unwrap();
        let db = MarkoutDb::open(&dir.path().join("m.sqlite")).unwrap();
        let pool = Address::new_from_array([3u8; 32]);
        // Keeper restarted at 150_000: the tape only starts there; a fill at 100_000 is backfilled.
        db.insert_fill(&pool, &fill("old", 100_000), 100, 1).unwrap();
        let mut tape = PriceTape::default();
        for k in 0..20u64 {
            tape.push(150_000 + k * 2_000, 500 + k as u128);
        }
        assert_eq!(db.resolve_marks(&pool, &tape, 190_000).unwrap(), (1, 2));
        // 2 s and 10 s missed (NULL, bits 0 and 1); 60 s (target 160_000) was on the tape.
        assert_eq!(marks(&db, "old"), (None, None, Some("505".into()), 0b011));
        // Missed horizons are final: a later sample near the target never fills them.
        assert_eq!(db.resolve_marks(&pool, &tape, 400_000).unwrap(), (0, 0));
        assert!(db.unresolved(&pool).unwrap().is_empty());
    }

    #[test]
    fn tape_window_tolerance_and_ordering() {
        let mut t = PriceTape::default();
        t.push(0, 1);
        t.push(PRICE_TAPE_WINDOW_MS, 2);
        t.push(PRICE_TAPE_WINDOW_MS + 1, 3);
        assert_eq!(t.len(), 2, "samples older than the window are evicted");
        t.push(5, 9);
        assert_eq!(t.len(), 2, "out-of-order samples are dropped");
        assert_eq!(t.at(PRICE_TAPE_WINDOW_MS + 1_400, 1_500), Some(3));
        assert_eq!(t.at(PRICE_TAPE_WINDOW_MS + 1_600, 1_500), None);
        assert_eq!(t.latest(PRICE_TAPE_WINDOW_MS + 5_000, 4_000), None);
        assert_eq!(t.latest(PRICE_TAPE_WINDOW_MS + 4_001, 4_000), Some(3));
    }

    #[test]
    fn dexscreener_fallback_picks_the_most_liquid_matching_pair() {
        let (base, sol, usdc) = ("BASE", "So11111111111111111111111111111111111111112", "USDC");
        let v = json!({"pairs": [
            {"chainId": "solana", "baseToken": {"address": base}, "quoteToken": {"address": usdc}, "priceNative": "0.0000000265", "liquidity": {"usd": 90000.0}},
            {"chainId": "solana", "baseToken": {"address": base}, "quoteToken": {"address": sol}, "priceNative": "0.000002282", "liquidity": {"usd": 1755.2}},
            {"chainId": "solana", "baseToken": {"address": base}, "quoteToken": {"address": sol}, "priceNative": "0.000002361", "liquidity": {"usd": 25719.1}},
            {"chainId": "solana", "baseToken": {"address": base}, "quoteToken": {"address": sol}, "priceNative": "9.9", "liquidity": {"usd": 50.0}},
            {"chainId": "solana", "baseToken": {"address": sol}, "quoteToken": {"address": base}, "priceNative": "400000", "liquidity": {"usd": 900.0}}
        ]});
        assert_eq!(dexscreener_native_price(&v, base, sol), Some(0.000002361));
        assert_eq!(dexscreener_native_price(&json!({"pairs": []}), base, sol), None);
        // Inverted orientation counts when it is the most liquid one.
        let inv = json!({"pairs": [{"chainId": "solana", "baseToken": {"address": sol}, "quoteToken": {"address": base}, "priceNative": "400000", "liquidity": {"usd": 5000.0}}]});
        assert_eq!(dexscreener_native_price(&inv, base, sol), Some(1.0 / 400000.0));
    }

    #[test]
    fn v1_database_gains_missed_mask_on_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("old.sqlite");
        {
            let c = Connection::open(&path).unwrap();
            c.execute_batch(
                "CREATE TABLE propamm_fills (signature TEXT PRIMARY KEY, slot INTEGER NOT NULL, ts_ms INTEGER NOT NULL, pool TEXT NOT NULL,
                 signer TEXT NOT NULL, quote_to_base INTEGER NOT NULL, in_amount TEXT NOT NULL, out_amount TEXT NOT NULL, fee_bps INTEGER NOT NULL,
                 spot_q64_pre TEXT NOT NULL, mark_2s_q64 TEXT, mark_10s_q64 TEXT, mark_60s_q64 TEXT, generation INTEGER NOT NULL);
                 INSERT INTO propamm_fills VALUES ('x', 1, 1, 'p', 's', 0, '1', '1', 1, '1', '7', '7', '7', 1);",
            )
            .unwrap();
        }
        let db = MarkoutDb::open(&path).unwrap();
        assert_eq!(marks(&db, "x"), (Some("7".into()), Some("7".into()), Some("7".into()), 0));
        drop(db);
        MarkoutDb::open(&path).unwrap(); // idempotent
    }
}
