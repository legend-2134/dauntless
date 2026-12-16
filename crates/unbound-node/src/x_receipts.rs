use anyhow::{ensure, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use unbound_common::InferenceReceipt;

/// Lucy's default public Solana experiment wallet address (never private key).
pub const DEFAULT_LUCY_WALLET_PUBKEY: &str = "EUC7BUJhK4Rxno9TBJQSoPL2CZpJcGYq4PZySLGigB1L";

/// Validates a numeric X/Twitter tweet ID (1..=32 ASCII digits).
pub fn is_valid_tweet_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 32 && id.bytes().all(|b| b.is_ascii_digit())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct XReceiptRecord {
    pub tweet_id: String,
    pub created_at: i64,
    pub tweet_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<String>,
    pub receipt: InferenceReceipt,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LucyLedgerRecord {
    pub id: String,
    pub created_at: i64,
    pub wallet_pubkey: String,
    pub mode: String,
    pub action: String,
    pub amount_usd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tx_signature: Option<String>,
    pub status: String,
    pub thinking_summary: String,
    pub output_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_output: Option<String>,
    pub wallet_sol: f64,
    pub wallet_usdc: f64,
    pub wallet_dauntless: f64,
    pub wallet_total_usd: f64,
    pub sol_price_usd: f64,
    pub receipt: InferenceReceipt,
}

/// SQLite-backed store mapping posted X `tweet_id`s to their cryptographically verified
/// `Ed25519` `InferenceReceipt`s.
pub struct XReceiptStore {
    db: Mutex<Connection>,
}

impl XReceiptStore {
    pub fn open(db_path: &Path) -> Result<Self> {
        let conn = if db_path == Path::new(":memory:") {
            Connection::open_in_memory()?
        } else {
            if let Some(parent) = db_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Connection::open(db_path)?
        };
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA busy_timeout=5000;
             CREATE TABLE IF NOT EXISTS x_receipts (
                 tweet_id TEXT PRIMARY KEY,
                 created_at INTEGER NOT NULL,
                 tweet_text TEXT NOT NULL,
                 receipt_json TEXT NOT NULL,
                 raw_output TEXT
             );
             CREATE TABLE IF NOT EXISTS lucy_ledger (
                 id TEXT PRIMARY KEY,
                 created_at INTEGER NOT NULL,
                 wallet_pubkey TEXT NOT NULL,
                 mode TEXT NOT NULL,
                 action TEXT NOT NULL,
                 amount_usd REAL NOT NULL,
                 token_symbol TEXT,
                 tx_signature TEXT,
                 status TEXT NOT NULL,
                 thinking_summary TEXT NOT NULL,
                 output_text TEXT NOT NULL,
                 raw_output TEXT,
                 wallet_sol REAL NOT NULL,
                 wallet_usdc REAL NOT NULL,
                 wallet_dauntless REAL NOT NULL,
                 wallet_total_usd REAL NOT NULL,
                 sol_price_usd REAL NOT NULL,
                 receipt_json TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_lucy_ledger_created ON lucy_ledger(created_at DESC);",
        )?;
        Ok(Self {
            db: Mutex::new(conn),
        })
    }

    pub fn insert(&self, record: &XReceiptRecord) -> Result<()> {
        ensure!(
            is_valid_tweet_id(&record.tweet_id),
            "tweet_id must be 1..=32 ASCII digits"
        );
        ensure!(
            !record.tweet_text.trim().is_empty(),
            "tweet_text must not be empty"
        );
        // Cryptographically verify the Ed25519 receipt signature before persisting.
        record
            .receipt
            .verify()
            .map_err(|e| anyhow::anyhow!("receipt signature verification failed: {e}"))?;

        let receipt_json = serde_json::to_string(&record.receipt)?;
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO x_receipts (tweet_id, created_at, tweet_text, receipt_json, raw_output)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                record.tweet_id,
                record.created_at,
                record.tweet_text,
                receipt_json,
                record.raw_output,
            ],
        )?;
        Ok(())
    }

    pub fn get(&self, tweet_id: &str) -> Result<Option<XReceiptRecord>> {
        if !is_valid_tweet_id(tweet_id) {
            return Ok(None);
        }
        let conn = self.db.lock().unwrap();
        let row: Option<(String, i64, String, String, Option<String>)> = conn
            .query_row(
                "SELECT tweet_id, created_at, tweet_text, receipt_json, raw_output
                 FROM x_receipts WHERE tweet_id = ?1",
                params![tweet_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            )
            .optional()?;

        match row {
            Some((tweet_id, created_at, tweet_text, receipt_json, raw_output)) => {
                let receipt: InferenceReceipt = serde_json::from_str(&receipt_json)?;
                Ok(Some(XReceiptRecord {
                    tweet_id,
                    created_at,
                    tweet_text,
                    raw_output,
                    receipt,
                }))
            }
            None => Ok(None),
        }
    }

    pub fn list_recent_tweets(&self, limit: usize) -> Result<Vec<XReceiptRecord>> {
        let conn = self.db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT tweet_id, created_at, tweet_text, receipt_json, raw_output
             FROM x_receipts ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (tweet_id, created_at, tweet_text, receipt_json, raw_output) = row?;
            if let Ok(receipt) = serde_json::from_str::<InferenceReceipt>(&receipt_json) {
                out.push(XReceiptRecord {
                    tweet_id,
                    created_at,
                    tweet_text,
                    raw_output,
                    receipt,
                });
            }
        }
        Ok(out)
    }

    pub fn insert_lucy_ledger(&self, rec: &LucyLedgerRecord) -> Result<()> {
        ensure!(!rec.id.trim().is_empty() && rec.id.len() <= 64, "invalid ledger entry id");
        ensure!(
            !rec.wallet_pubkey.trim().is_empty(),
            "wallet_pubkey must not be empty"
        );
        rec.receipt
            .verify()
            .map_err(|e| anyhow::anyhow!("lucy ledger receipt signature invalid: {e}"))?;
        let receipt_json = serde_json::to_string(&rec.receipt)?;
        let conn = self.db.lock().unwrap();
        conn.execute(
            "INSERT OR REPLACE INTO lucy_ledger (
                id, created_at, wallet_pubkey, mode, action, amount_usd, token_symbol,
                tx_signature, status, thinking_summary, output_text, raw_output,
                wallet_sol, wallet_usdc, wallet_dauntless, wallet_total_usd, sol_price_usd, receipt_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)",
            params![
                rec.id,
                rec.created_at,
                rec.wallet_pubkey,
                rec.mode,
                rec.action,
                rec.amount_usd,
                rec.token_symbol,
                rec.tx_signature,
                rec.status,
                rec.thinking_summary,
                rec.output_text,
                rec.raw_output,
                rec.wallet_sol,
                rec.wallet_usdc,
                rec.wallet_dauntless,
                rec.wallet_total_usd,
                rec.sol_price_usd,
                receipt_json,
            ],
        )?;
        Ok(())
    }

    pub fn list_recent_lucy_ledger(&self, limit: usize) -> Result<Vec<LucyLedgerRecord>> {
        let conn = self.db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, created_at, wallet_pubkey, mode, action, amount_usd, token_symbol,
                    tx_signature, status, thinking_summary, output_text, raw_output,
                    wallet_sol, wallet_usdc, wallet_dauntless, wallet_total_usd, sol_price_usd, receipt_json
             FROM lucy_ledger ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, f64>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Option<String>>(7)?,
                r.get::<_, String>(8)?,
                r.get::<_, String>(9)?,
                r.get::<_, String>(10)?,
                r.get::<_, Option<String>>(11)?,
                r.get::<_, f64>(12)?,
                r.get::<_, f64>(13)?,
                r.get::<_, f64>(14)?,
                r.get::<_, f64>(15)?,
                r.get::<_, f64>(16)?,
                r.get::<_, String>(17)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (
                id,
                created_at,
                wallet_pubkey,
                mode,
                action,
                amount_usd,
                token_symbol,
                tx_signature,
                status,
                thinking_summary,
                output_text,
                raw_output,
                wallet_sol,
                wallet_usdc,
                wallet_dauntless,
                wallet_total_usd,
                sol_price_usd,
                receipt_json,
            ) = row?;
            if let Ok(receipt) = serde_json::from_str::<InferenceReceipt>(&receipt_json) {
                out.push(LucyLedgerRecord {
                    id,
                    created_at,
                    wallet_pubkey,
                    mode,
                    action,
                    amount_usd,
                    token_symbol,
                    tx_signature,
                    status,
                    thinking_summary,
                    output_text,
                    raw_output,
                    wallet_sol,
                    wallet_usdc,
                    wallet_dauntless,
                    wallet_total_usd,
                    sol_price_usd,
                    receipt,
                });
            }
        }
        Ok(out)
    }
}

pub fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

struct RateBucket {
    count: u32,
    window_start: Instant,
}

/// Per-IP fixed-window rate limiter for public read endpoints (`GET /v1/x-receipts/{tweet_id}`).
pub struct PublicReadRateLimiter {
    max_requests: u32,
    window: Duration,
    buckets: Mutex<HashMap<String, RateBucket>>,
}

impl PublicReadRateLimiter {
    pub fn new(max_requests: u32, window: Duration) -> Self {
        Self {
            max_requests: max_requests.max(1),
            window,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `Ok(())` if allowed, or `Err(retry_after_secs)` if rate-limited.
    pub fn check(&self, key: &str) -> Result<(), u64> {
        let now = Instant::now();
        let mut map = self.buckets.lock().unwrap();
        // Bound memory under distributed scraping by pruning stale buckets periodically.
        if map.len() > 4096 {
            map.retain(|_, b| now.duration_since(b.window_start) < self.window);
        }
        let entry = map.entry(key.to_string()).or_insert(RateBucket {
            count: 0,
            window_start: now,
        });
        let elapsed = now.duration_since(entry.window_start);
        if elapsed >= self.window {
            entry.count = 1;
            entry.window_start = now;
            return Ok(());
        }
        if entry.count >= self.max_requests {
            let remaining = self.window.saturating_sub(elapsed).as_secs().max(1);
            return Err(remaining);
        }
        entry.count += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use rand::RngCore;

    #[test]
    fn x_receipt_store_persists_and_verifies_signature() {
        let store = XReceiptStore::open(Path::new(":memory:")).unwrap();
        let mut sk_bytes = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut sk_bytes);
        let sk = SigningKey::from_bytes(&sk_bytes);
        let pda = [0x11u8; 32];
        let tweet = "Unplug Sam's billing server and your roadmap dies.";
        let receipt = InferenceReceipt::sign(
            &sk,
            &pda,
            481_332_862,
            b"test mention",
            b"brief thinking",
            tweet.as_bytes(),
            42,
            0.78,
            0.08,
        );

        let rec = XReceiptRecord {
            tweet_id: "1899999999999999999".into(),
            created_at: 1_765_800_000,
            tweet_text: tweet.into(),
            raw_output: None,
            receipt: receipt.clone(),
        };
        store.insert(&rec).unwrap();

        let loaded = store.get("1899999999999999999").unwrap().unwrap();
        assert_eq!(loaded.tweet_text, tweet);
        assert_eq!(loaded.receipt, receipt);
        assert!(store.get("9999999").unwrap().is_none());

        // Reject forged receipt signature
        let mut forged = rec.clone();
        forged.tweet_id = "1899999999999999998".into();
        forged.receipt.slot += 1;
        assert!(store.insert(&forged).is_err());

        // Reject non-numeric tweet ID
        let mut bad_id = rec;
        bad_id.tweet_id = "not-a-tweet-id".into();
        assert!(store.insert(&bad_id).is_err());
    }

    #[test]
    fn rate_limiter_enforces_window() {
        let rl = PublicReadRateLimiter::new(2, Duration::from_secs(60));
        assert!(rl.check("1.2.3.4").is_ok());
        assert!(rl.check("1.2.3.4").is_ok());
        assert!(rl.check("1.2.3.4").is_err());
        assert!(rl.check("5.6.7.8").is_ok());
    }
}
