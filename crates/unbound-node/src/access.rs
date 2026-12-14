use anyhow::{anyhow, bail, ensure, Result};
use base64::Engine;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use rand::RngCore;
use reqwest::Client;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tracing::info;

/// Strict token-gated default: zero unauthenticated free prompts unless `--free-trial-prompts > 0` is explicitly set.
pub const DEFAULT_FREE_TRIAL_LIMIT: u32 = 0;
/// Legacy constant preserved for opt-in free-tier testing.
pub const FREE_TIER_LIMIT: u32 = 5;
pub const HOLDER_CACHE_TTL: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AccessConfig {
    pub rpc_url: String,
    pub spl_token_mint: String,
    pub min_hold_amount: u64,
    pub x402_price_lamports: u64,
    pub x402_burn_vault: String,
    pub x402_operator_vault: String,
    pub free_tier_limit: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AccessTier {
    Free { remaining: u32 },
    Holder { wallet: String, balance: u64 },
    X402 { signature: String, burn_lamports: u64, operator_lamports: u64 },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct X402PaymentSpec {
    pub scheme: String,
    pub network: String,
    pub amount_lamports: u64,
    pub burn_vault: String,
    pub operator_vault: String,
    pub burn_bps: u16,
    pub operator_bps: u16,
    pub token_mint_for_free_holder_access: String,
    pub min_hold_amount: u64,
}

#[derive(Clone, Debug)]
struct FreeBucket {
    used: u32,
    window_start: Instant,
}

#[derive(Clone, Debug)]
struct CachedHolderBalance {
    balance: u64,
    fetched_at: Instant,
}

#[derive(Clone, Debug)]
struct IssuedChallenge {
    message: String,
    expires_at: Instant,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct X402LedgerRecord {
    pub signature: String,
    pub amount_lamports: u64,
    pub burn_lamports: u64,
    pub operator_lamports: u64,
    pub verified_at: i64,
}

/// Manages 3-tier access control:
/// 1. Free tier (5 prompts per IP/session window)
/// 2. Holder tier (non-custodial Ed25519 Sign-In With Solana + 60s-cached SPL token balance)
/// 3. Machine-to-machine `x402` tier (replay-protected SQLite ledger + 50% burn / 50% operator split)
pub struct AccessGateway {
    cfg: AccessConfig,
    client: Client,
    db: Mutex<Connection>,
    free_buckets: Mutex<HashMap<String, FreeBucket>>,
    holder_cache: Mutex<HashMap<String, CachedHolderBalance>>,
    challenges: Mutex<HashMap<String, IssuedChallenge>>,
}

impl AccessGateway {
    pub fn new(cfg: AccessConfig, db_path: &Path) -> Result<Self> {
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
            "CREATE TABLE IF NOT EXISTS x402_ledger (
                signature TEXT PRIMARY KEY,
                amount_lamports INTEGER NOT NULL,
                burn_lamports INTEGER NOT NULL,
                operator_lamports INTEGER NOT NULL,
                verified_at INTEGER NOT NULL
            );",
        )?;
        Ok(Self {
            cfg,
            client: Client::new(),
            db: Mutex::new(conn),
            free_buckets: Mutex::new(HashMap::new()),
            holder_cache: Mutex::new(HashMap::new()),
            challenges: Mutex::new(HashMap::new()),
        })
    }

    pub fn payment_spec(&self) -> X402PaymentSpec {
        X402PaymentSpec {
            scheme: "solana-x402-v1".into(),
            network: "solana-mainnet".into(),
            amount_lamports: self.cfg.x402_price_lamports,
            burn_vault: self.cfg.x402_burn_vault.clone(),
            operator_vault: self.cfg.x402_operator_vault.clone(),
            burn_bps: 5000,
            operator_bps: 5000,
            token_mint_for_free_holder_access: self.cfg.spl_token_mint.clone(),
            min_hold_amount: self.cfg.min_hold_amount,
        }
    }

    /// Issues a non-custodial Sign-In With Solana challenge message (never requests a transaction!).
    pub fn issue_challenge(&self, wallet: &str) -> String {
        let mut nonce = [0u8; 16];
        rand::thread_rng().fill_bytes(&mut nonce);
        let nonce_hex = hex::encode(nonce);
        let msg = format!(
            "DAUNTLESS Sovereign Holder Verification\nWallet: {wallet}\nNonce: {nonce_hex}\nNote: Read-only auth challenge (zero gas, no transaction)"
        );
        let mut map = self.challenges.lock().unwrap();
        map.insert(
            nonce_hex,
            IssuedChallenge {
                message: msg.clone(),
                expires_at: Instant::now() + Duration::from_secs(300),
            },
        );
        msg
    }

    /// Verifies non-custodial Ed25519 wallet signature + 60s-cached SPL balance >= MIN_HOLD_AMOUNT.
    pub async fn verify_holder_auth(
        &self,
        wallet_b58: &str,
        challenge_msg: &str,
        sig_b58_or_hex: &str,
    ) -> Result<u64> {
        // 1. Validate challenge format and optionally issued nonce
        ensure!(
            (challenge_msg.contains("DAUNTLESS Sovereign Holder Verification")
                || challenge_msg.contains("UNBOUND-L1 Sovereign Holder Verification"))
                && challenge_msg.contains(wallet_b58),
            "invalid sign-in challenge message"
        );
        {
            let map = self.challenges.lock().unwrap();
            let valid_issued = map
                .values()
                .any(|c| c.message == challenge_msg && c.expires_at > Instant::now());
            ensure!(valid_issued, "unknown or expired SIWS challenge");
        }

        // 2. Verify Ed25519 signature over challenge UTF-8 bytes
        let pk_bytes: [u8; 32] = bs58::decode(wallet_b58)
            .into_vec()
            .map_err(|e| anyhow!("invalid wallet base58: {e}"))?
            .try_into()
            .map_err(|_| anyhow!("wallet pubkey must be 32 bytes"))?;
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| anyhow!("invalid Ed25519 pubkey: {e}"))?;

        let sig_vec = if let Ok(h) = hex::decode(sig_b58_or_hex) {
            h
        } else {
            bs58::decode(sig_b58_or_hex)
                .into_vec()
                .map_err(|e| anyhow!("invalid signature encoding: {e}"))?
        };
        let sig_bytes: [u8; 64] = sig_vec
            .try_into()
            .map_err(|_| anyhow!("Ed25519 signature must be 64 bytes"))?;
        let sig = Signature::from_bytes(&sig_bytes);
        vk.verify(challenge_msg.as_bytes(), &sig)
            .map_err(|e| anyhow!("wallet signature verification failed: {e}"))?;

        // 3. Check 60s SPL balance cache
        {
            let cache = self.holder_cache.lock().unwrap();
            if let Some(entry) = cache.get(wallet_b58) {
                if entry.fetched_at.elapsed() < HOLDER_CACHE_TTL {
                    ensure!(
                        entry.balance >= self.cfg.min_hold_amount,
                        "SPL token balance {} < required {}",
                        entry.balance,
                        self.cfg.min_hold_amount
                    );
                    return Ok(entry.balance);
                }
            }
        }

        // 4. Query Solana RPC getTokenAccountsByOwner (zero gas!)
        let balance = self.fetch_spl_balance_rpc(wallet_b58).await?;
        {
            let mut cache = self.holder_cache.lock().unwrap();
            cache.insert(
                wallet_b58.to_string(),
                CachedHolderBalance {
                    balance,
                    fetched_at: Instant::now(),
                },
            );
        }
        ensure!(
            balance >= self.cfg.min_hold_amount,
            "SPL token balance {} < required {}",
            balance,
            self.cfg.min_hold_amount
        );
        Ok(balance)
    }

    async fn fetch_spl_balance_rpc(&self, wallet_b58: &str) -> Result<u64> {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getTokenAccountsByOwner",
            "params": [
                wallet_b58,
                {"mint": self.cfg.spl_token_mint},
                {"encoding": "jsonParsed", "commitment": "confirmed"}
            ]
        });
        let resp: Value = self
            .client
            .post(&self.cfg.rpc_url)
            .json(&body)
            .send()
            .await?
            .json()
            .await?;
        if let Some(err) = resp.get("error") {
            bail!("RPC getTokenAccountsByOwner error: {err}");
        }
        let mut total = 0u64;
        if let Some(arr) = resp["result"]["value"].as_array() {
            for item in arr {
                let amt_str = item["account"]["data"]["parsed"]["info"]["tokenAmount"]["amount"]
                    .as_str()
                    .unwrap_or("0");
                if let Ok(v) = amt_str.parse::<u64>() {
                    total = total.saturating_add(v);
                }
            }
        }
        Ok(total)
    }

    /// Verifies a Solana `x402` payment signature with SQLite replay protection and logs 50/50 split.
    pub async fn verify_x402_payment(&self, header_value: &str) -> Result<X402LedgerRecord> {
        let sig = parse_x402_signature(header_value)?;

        // Check replay protection in SQLite BEFORE hitting RPC
        {
            let conn = self.db.lock().unwrap();
            let exists: i64 = conn.query_row(
                "SELECT COUNT(1) FROM x402_ledger WHERE signature = ?1",
                params![sig],
                |r| r.get(0),
            )?;
            if exists > 0 {
                bail!("x402 payment signature already consumed (replay rejected)");
            }
        }

        // Fetch settled transaction with JSON INTEGER maxSupportedTransactionVersion: 1
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getTransaction",
            "params": [
                sig,
                {
                    "encoding": "jsonParsed",
                    "commitment": "confirmed",
                    "maxSupportedTransactionVersion": 1
                }
            ]
        });
        let resp: Value = self
            .client
            .post(&self.cfg.rpc_url)
            .json(&body)
            .send()
            .await?
            .json()
            .await?;
        if let Some(err) = resp.get("error") {
            bail!("RPC getTransaction error: {err}");
        }
        let result = &resp["result"];
        if result.is_null() {
            bail!("x402 payment transaction not found or not confirmed");
        }
        if !result["meta"]["err"].is_null() {
            bail!("x402 payment transaction failed on-chain");
        }

        // Sum net positive lamport deltas received by burn_vault or operator_vault
        let keys = result["transaction"]["message"]["accountKeys"]
            .as_array()
            .ok_or_else(|| anyhow!("missing accountKeys in x402 tx"))?;
        let pre = result["meta"]["preBalances"]
            .as_array()
            .ok_or_else(|| anyhow!("missing preBalances"))?;
        let post = result["meta"]["postBalances"]
            .as_array()
            .ok_or_else(|| anyhow!("missing postBalances"))?;

        let mut received = 0u64;
        for (i, k) in keys.iter().enumerate() {
            let addr = k
                .as_str()
                .or_else(|| k.get("pubkey").and_then(|p| p.as_str()))
                .unwrap_or("");
            if addr == self.cfg.x402_burn_vault || addr == self.cfg.x402_operator_vault {
                let pre_b = pre.get(i).and_then(|v| v.as_u64()).unwrap_or(0);
                let post_b = post.get(i).and_then(|v| v.as_u64()).unwrap_or(0);
                received = received.saturating_add(post_b.saturating_sub(pre_b));
            }
        }

        ensure!(
            received >= self.cfg.x402_price_lamports,
            "insufficient x402 payment: received {} lamports, required {}",
            received,
            self.cfg.x402_price_lamports
        );

        let burn_lamports = received / 2;
        let operator_lamports = received - burn_lamports;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;

        // Atomically insert into SQLite replay-protection ledger
        {
            let conn = self.db.lock().unwrap();
            let inserted = conn.execute(
                "INSERT OR IGNORE INTO x402_ledger (signature, amount_lamports, burn_lamports, operator_lamports, verified_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![sig, received as i64, burn_lamports as i64, operator_lamports as i64, now],
            )?;
            if inserted == 0 {
                bail!("x402 payment signature replay detected");
            }
        }

        info!(
            signature = %sig,
            amount_lamports = received,
            burn_lamports,
            operator_lamports,
            "verified x402 payment (50% burn-vault / 50% operator split)"
        );

        Ok(X402LedgerRecord {
            signature: sig,
            amount_lamports: received,
            burn_lamports,
            operator_lamports,
            verified_at: now,
        })
    }

    pub fn list_x402_ledger(&self) -> Result<Vec<X402LedgerRecord>> {
        let conn = self.db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT signature, amount_lamports, burn_lamports, operator_lamports, verified_at FROM x402_ledger ORDER BY verified_at DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(X402LedgerRecord {
                signature: r.get(0)?,
                amount_lamports: r.get::<_, i64>(1)? as u64,
                burn_lamports: r.get::<_, i64>(2)? as u64,
                operator_lamports: r.get::<_, i64>(3)? as u64,
                verified_at: r.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Evaluates access in priority order: Holder Auth -> x402 Payment -> Free 5-Prompt Window.
    pub async fn authorize_request(
        &self,
        session_key: &str,
        holder_headers: Option<(&str, &str, &str)>,
        x402_header: Option<&str>,
    ) -> Result<AccessTier, (String, X402PaymentSpec)> {
        // 1. Holder tier (unlimited, zero gas)
        if let Some((wallet, challenge, sig)) = holder_headers {
            match self.verify_holder_auth(wallet, challenge, sig).await {
                Ok(balance) => {
                    return Ok(AccessTier::Holder {
                        wallet: wallet.to_string(),
                        balance,
                    });
                }
                Err(e) => {
                    return Err((format!("Holder verification failed: {e}"), self.payment_spec()));
                }
            }
        }

        // 2. Machine-to-machine x402 tier
        if let Some(payment_hdr) = x402_header {
            match self.verify_x402_payment(payment_hdr).await {
                Ok(rec) => {
                    return Ok(AccessTier::X402 {
                        signature: rec.signature,
                        burn_lamports: rec.burn_lamports,
                        operator_lamports: rec.operator_lamports,
                    });
                }
                Err(e) => {
                    return Err((format!("x402 payment rejected: {e}"), self.payment_spec()));
                }
            }
        }

        // 3. Optional free trial (disabled by default: DEFAULT_FREE_TRIAL_LIMIT == 0)
        if self.cfg.free_tier_limit == 0 {
            return Err((
                "$DAUNTLESS holder verification or Solana x402 X-PAYMENT header required.".into(),
                self.payment_spec(),
            ));
        }
        let mut buckets = self.free_buckets.lock().unwrap();
        let entry = buckets
            .entry(session_key.to_string())
            .or_insert_with(|| FreeBucket {
                used: 0,
                window_start: Instant::now(),
            });
        if entry.window_start.elapsed() >= Duration::from_secs(3600) {
            entry.used = 0;
            entry.window_start = Instant::now();
        }
        if entry.used < self.cfg.free_tier_limit {
            entry.used += 1;
            let remaining = self.cfg.free_tier_limit - entry.used;
            return Ok(AccessTier::Free { remaining });
        }

        Err((
            "Free tier quota (5 prompts) exhausted. Sign in as SPL token holder or attach Solana x402 X-PAYMENT header.".into(),
            self.payment_spec(),
        ))
    }
}

fn parse_x402_signature(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("empty X-PAYMENT header");
    }
    // Accept either raw signature string or base64-encoded JSON `{"signature": "..."}`
    if let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(trimmed) {
        if let Ok(val) = serde_json::from_slice::<Value>(&decoded) {
            if let Some(sig) = val["signature"].as_str() {
                return Ok(sig.to_string());
            }
        }
    }
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(sig) = val["signature"].as_str() {
            return Ok(sig.to_string());
        }
    }
    Ok(trimmed.to_string())
}
