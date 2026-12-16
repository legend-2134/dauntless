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
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::{info, warn};
use unbound_cli::propamm::{ix_update_microprice, Client};
use unbound_common::propamm::{div_bps, PoolState, IX_SWAP, SWAP_DATA_LEN};

pub const DEFAULT_SHIFT_BPS: u64 = 30;
pub const DEFAULT_HEARTBEAT_SLOTS: u64 = 100;
pub const MARKOUT_HORIZONS_MS: [u64; 3] = [2_000, 10_000, 60_000];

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

    /// Fills every markout whose horizon has passed and is still empty, with `mark_q64`.
    /// Returns the number of cells written.
    pub fn fill_markouts(&self, pool: &Address, now_ms: u64, mark_q64: u128) -> Result<usize> {
        let conn = self.conn.lock().unwrap();
        let mut n = 0;
        for (col, h) in ["mark_2s_q64", "mark_10s_q64", "mark_60s_q64"].iter().zip(MARKOUT_HORIZONS_MS) {
            n += conn.execute(
                &format!("UPDATE propamm_fills SET {col} = ?1 WHERE pool = ?2 AND {col} IS NULL AND ts_ms + ?3 <= ?4"),
                params![mark_q64.to_string(), pool.to_string(), h as i64, now_ms as i64],
            )?;
        }
        Ok(n)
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

#[derive(Default)]
struct PoolCursor {
    last_signature: Option<String>,
    last_spot: u128,
    warned_heartbeat: bool,
}

impl PropammKeeper {
    pub fn new(cfg: PropammKeeperConfig, keeper: Keypair) -> Result<Self> {
        let db = MarkoutDb::open(&cfg.db_path)?;
        let client = Client::local(&cfg.rpc_url, cfg.program_id);
        Ok(PropammKeeper { cfg, client, keeper, db, http: reqwest::Client::new() })
    }

    pub async fn run_forever(self) {
        let mut cursors: HashMap<Address, PoolCursor> = HashMap::new();
        loop {
            for pool in self.cfg.pools.clone() {
                let cur = cursors.entry(pool).or_default();
                if let Err(e) = self.tick(&pool, cur).await {
                    warn!(pool = %pool, error = %e, "propamm keeper tick failed");
                }
            }
            tokio::time::sleep(self.cfg.poll_interval).await;
        }
    }

    async fn usd_prices(&self, base: &Address, quote: &Address) -> Result<(f64, f64)> {
        let url = self.cfg.price_url.replace("{ids}", &format!("{base},{quote}"));
        let v: Value = self.http.get(&url).timeout(Duration::from_secs(5)).send().await?.json().await?;
        let px = |m: &Address| v[m.to_string()]["usdPrice"].as_f64().ok_or_else(|| anyhow!("no USD price for {m}"));
        Ok((px(base)?, px(quote)?))
    }

    async fn tick(&self, pool: &Address, cur: &mut PoolCursor) -> Result<()> {
        let st: PoolState = self.client.pool_state(pool).await?;
        let slot = self.client.slot().await?;
        let (bm, qm) = (Address::new_from_array(st.base_mint), Address::new_from_array(st.quote_mint));
        let (busd, qusd) = self.usd_prices(&bm, &qm).await?;
        let cross = cross_rate_q64(busd, qusd, st.base_decimals, st.quote_decimals).ok_or_else(|| anyhow!("bad cross-rate"))?;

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

        // New fills since the cursor (newest first from RPC).
        let mut params = json!({ "limit": 100, "commitment": "confirmed" });
        if let Some(s) = &cur.last_signature {
            params["until"] = json!(s);
        }
        let sigs = self.client.call("getSignaturesForAddress", json!([pool.to_string(), params])).await?;
        let list: Vec<String> = sigs
            .as_array()
            .map(|a| a.iter().filter(|s| s["err"].is_null()).filter_map(|s| s["signature"].as_str().map(String::from)).collect())
            .unwrap_or_default();
        if let Some(first) = sigs.as_array().and_then(|a| a.first()).and_then(|s| s["signature"].as_str()) {
            cur.last_signature = Some(first.to_string());
        }
        let pre = if cur.last_spot != 0 { cur.last_spot } else { st.spot_q64().unwrap_or(0) };
        for sig in list.iter().rev() {
            let tx = self
                .client
                .call("getTransaction", json!([sig, {"encoding": "json", "commitment": "confirmed", "maxSupportedTransactionVersion": 1}]))
                .await?;
            if let Some(f) = decode_fill(&tx, &self.cfg.program_id, sig) {
                self.db.insert_fill(pool, &f, pre, st.active_generation)?;
            }
        }
        cur.last_spot = st.spot_q64().unwrap_or(0);
        self.db.fill_markouts(pool, now_ms(), cross)?;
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

    #[test]
    fn markouts_fill_only_after_each_horizon() {
        let dir = tempfile::tempdir().unwrap();
        let db = MarkoutDb::open(&dir.path().join("m.sqlite")).unwrap();
        let pool = Address::new_from_array([3u8; 32]);
        let f = Fill { signature: "a".into(), slot: 1, ts_ms: 10_000, signer: "s".into(), quote_to_base: false, in_amount: 5, out_amount: 4, fee_bps: 12 };
        assert!(db.insert_fill(&pool, &f, 100, 1).unwrap());
        assert!(!db.insert_fill(&pool, &f, 100, 1).unwrap(), "duplicate signature ignored");
        assert_eq!(db.fill_markouts(&pool, 11_000, 101).unwrap(), 0);
        assert_eq!(db.fill_markouts(&pool, 12_000, 102).unwrap(), 1);
        assert_eq!(db.fill_markouts(&pool, 20_000, 110).unwrap(), 1);
        assert_eq!(db.fill_markouts(&pool, 70_000, 160).unwrap(), 1);
        assert_eq!(db.fill_markouts(&pool, 90_000, 999).unwrap(), 0);
        let conn = db.conn.lock().unwrap();
        let row: (String, String, String) = conn
            .query_row("SELECT mark_2s_q64, mark_10s_q64, mark_60s_q64 FROM propamm_fills", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap();
        assert_eq!(row, ("102".into(), "110".into(), "160".into()));
    }
}
