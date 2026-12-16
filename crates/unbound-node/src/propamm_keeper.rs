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
use unbound_cli::propamm::{ix_update_microprice, Client};
use unbound_common::propamm::{div_bps, PoolState, IX_SWAP, SWAP_DATA_LEN};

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
}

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
}

/// Shared per-pool tape plus rate-limited logging state for the sampler.
#[derive(Default)]
struct TapeState {
    tape: PriceTape,
    last_source: &'static str,
    last_warn_ms: u64,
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

    /// Samples the cross-rate every `PRICE_SAMPLE_MS` into the pool's tape, independent of RPC.
    async fn sample_forever(self: Arc<Self>, pool: Address, meta: PoolMeta, tape: Arc<Mutex<TapeState>>) {
        let mut iv = tokio::time::interval(Duration::from_millis(PRICE_SAMPLE_MS));
        iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            iv.tick().await;
            let last = tape.lock().unwrap().tape.latest(now_ms(), 60_000);
            let got = self.sample_price(&meta, last).await;
            let now = now_ms();
            let mut t = tape.lock().unwrap();
            match got {
                Ok((q, src)) => {
                    t.tape.push(now, q);
                    if t.last_source != src {
                        info!(pool = %pool, source = src, "propamm price source");
                        t.last_source = src;
                    }
                }
                Err(e) => {
                    if now.saturating_sub(t.last_warn_ms) >= 60_000 {
                        warn!(pool = %pool, error = %e, "propamm price sample failed (rate-limited to 1/min)");
                        t.last_warn_ms = now;
                    }
                }
            }
        }
    }

    /// Jupiter USD cross-rate; if Jupiter has no price for either mint, the most liquid
    /// DexScreener pair in the pool's own quote token (guarded against jumps vs the tape).
    async fn sample_price(&self, m: &PoolMeta, last: Option<u128>) -> Result<(u128, &'static str)> {
        if let Ok((Some(b), Some(q))) = self.jupiter_usd(&m.base, &m.quote).await {
            if let Some(x) = cross_rate_q64(b, q, m.base_dec, m.quote_dec) {
                return Ok((x, "jupiter"));
            }
        }
        let url = self.cfg.fallback_price_url.replace("{mint}", &m.base.to_string());
        let v: Value = self.http.get(&url).timeout(Duration::from_secs(5)).send().await?.json().await?;
        let native = dexscreener_native_price(&v, &m.base.to_string(), &m.quote.to_string())
            .ok_or_else(|| anyhow!("no Jupiter price and no liquid {}/{} fallback pair", m.base, m.quote))?;
        // priceNative is quote UI per base UI; the same formula with a unit quote price.
        let x = cross_rate_q64(native, 1.0, m.base_dec, m.quote_dec).ok_or_else(|| anyhow!("bad fallback price"))?;
        if let Some(prev) = last {
            if div_bps(x, prev).unsigned_abs() > FALLBACK_MAX_JUMP_BPS {
                return Err(anyhow!("fallback price {} bps from the tape, rejected", div_bps(x, prev)));
            }
        }
        Ok((x, "dexscreener"))
    }

    async fn jupiter_usd(&self, base: &Address, quote: &Address) -> Result<(Option<f64>, Option<f64>)> {
        let url = self.cfg.price_url.replace("{ids}", &format!("{base},{quote}"));
        let v: Value = self.http.get(&url).timeout(Duration::from_secs(5)).send().await?.json().await?;
        let px = |m: &Address| v[m.to_string()]["usdPrice"].as_f64().filter(|p| p.is_finite() && *p > 0.0);
        Ok((px(base), px(quote)))
    }

    async fn tick(&self, pool: &Address, cur: &mut PoolCursor, tape: &Arc<Mutex<TapeState>>) -> Result<()> {
        let st: PoolState = self.client.pool_state(pool).await?;
        let slot = self.client.slot().await?;
        // Oracle: only from a fresh tape sample (<= 2 sampling periods old).
        let cross = tape.lock().unwrap().tape.latest(now_ms(), 2 * PRICE_SAMPLE_MS + 1_000);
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
