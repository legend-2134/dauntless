//! Self-serve pay-with-SOL credit vending ledger for `dauntless-compute-node`.
//!
//! Users send native SOL to the node's payout pubkey on Solana and submit the transaction
//! signature to `POST /v1/credits/claim`. The node verifies the transaction via Solana JSON-RPC
//! (`getTransaction`, `commitment: "confirmed"`, `maxSupportedTransactionVersion: 0`), computes
//! exact net lamports received (`postBalances[idx] - preBalances[idx]`), enforces replay
//! protection persisted atomically to disk, and mints or tops up a `dnt_<32-hex>` Bearer API key.
//!
//! Security notes:
//! - RPC URLs and API keys are NEVER logged.
//! - API keys are stored on disk strictly as SHA-256 hex digests (never plaintext) with `0600`
//!   permissions on Unix.

use crate::solana_ops::rpc_call;
use anyhow::{anyhow, Context, Result};
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default minimum native SOL deposit accepted for self-serve credit claims (0.01 SOL).
pub const DEFAULT_MIN_DEPOSIT_LAMPORTS: u64 = 10_000_000;

/// Prefix for dynamically minted self-serve API keys (`dnt_<32-hex>`).
pub const CREDIT_KEY_PREFIX: &str = "dnt_";

/// Response header exposing remaining token credits for dynamic `dnt_...` keys.
pub const HEADER_TOKENS_REMAINING: &str = "x-dauntless-tokens-remaining";

const LEDGER_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct CreditAccount {
    pub tokens_remaining: u64,
    pub total_tokens_credited: u64,
    pub total_tokens_used: u64,
    pub total_requests: u64,
    pub total_lamports_paid: u64,
    pub created_unix: u64,
    pub updated_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClaimedTxRecord {
    pub api_key_hash: String,
    pub lamports_received: u64,
    pub tokens_credited: u64,
    pub claimed_unix: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreditsLedgerData {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub accounts: HashMap<String, CreditAccount>,
    #[serde(default)]
    pub claimed_txs: HashMap<String, ClaimedTxRecord>,
}

fn default_version() -> u32 {
    LEDGER_VERSION
}

impl Default for CreditsLedgerData {
    fn default() -> Self {
        Self {
            version: LEDGER_VERSION,
            accounts: HashMap::new(),
            claimed_txs: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreditClaimError {
    BadRequest(String),
    NotFound(String),
    Conflict(String),
    ServiceUnavailable(String),
    BadGateway(String),
    Internal(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct CreditClaimOutcome {
    pub api_key: String,
    pub tokens_added: u64,
    pub tokens_remaining: u64,
    pub lamports_received: u64,
    pub tx_signature: String,
    pub price_lamports_per_token: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CreditBalanceView {
    pub tokens_remaining: u64,
    pub total_tokens_used: u64,
    pub total_requests: u64,
    pub total_tokens_credited: u64,
    pub total_lamports_paid: u64,
}

struct LedgerInner {
    data: CreditsLedgerData,
    in_flight_txs: HashSet<String>,
}

/// Thread-safe, atomically persisted credit ledger with replay protection.
pub struct CreditStore {
    path: Option<PathBuf>,
    inner: Mutex<LedgerInner>,
}

impl CreditStore {
    /// Creates an in-memory-only credit store (used in ephemeral/unit tests).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            inner: Mutex::new(LedgerInner {
                data: CreditsLedgerData::default(),
                in_flight_txs: HashSet::new(),
            }),
        }
    }

    /// Loads an existing atomic JSON ledger from `path`, or initializes an empty ledger
    /// if the file does not exist yet.
    pub fn open_or_create(path: PathBuf) -> Result<Self> {
        let data = if path.exists() {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("failed to read credits ledger {}", path.display()))?;
            if raw.trim().is_empty() {
                CreditsLedgerData::default()
            } else {
                serde_json::from_str::<CreditsLedgerData>(&raw)
                    .with_context(|| format!("failed to parse credits ledger {}", path.display()))?
            }
        } else {
            CreditsLedgerData::default()
        };

        Ok(Self {
            path: Some(path),
            inner: Mutex::new(LedgerInner {
                data,
                in_flight_txs: HashSet::new(),
            }),
        })
    }

    /// Looks up a raw Bearer API key by its SHA-256 hash. Returns `(key_hash, account)` if known.
    pub fn lookup_key(&self, raw_key: &str) -> Option<(String, CreditAccount)> {
        let key_hash = hash_api_key(raw_key);
        let guard = self.inner.lock().expect("credit store mutex poisoned");
        guard
            .data
            .accounts
            .get(&key_hash)
            .cloned()
            .map(|acc| (key_hash, acc))
    }

    /// Returns balance stats for a raw Bearer API key, if it exists in the dynamic credit ledger.
    pub fn balance_for_key(&self, raw_key: &str) -> Option<CreditBalanceView> {
        self.lookup_key(raw_key).map(|(_, acc)| CreditBalanceView {
            tokens_remaining: acc.tokens_remaining,
            total_tokens_used: acc.total_tokens_used,
            total_requests: acc.total_requests,
            total_tokens_credited: acc.total_tokens_credited,
            total_lamports_paid: acc.total_lamports_paid,
        })
    }

    /// Deducts `tokens_used` from `key_hash` after request completion, persists atomically,
    /// and returns the updated `tokens_remaining`.
    pub fn deduct_tokens(&self, key_hash: &str, tokens_used: u64) -> Result<u64> {
        let mut guard = self.inner.lock().expect("credit store mutex poisoned");
        let Some(existing) = guard.data.accounts.get(key_hash).cloned() else {
            return Err(anyhow!("credit account disappeared before deduction"));
        };

        let mut updated = existing.clone();
        updated.tokens_remaining = updated.tokens_remaining.saturating_sub(tokens_used);
        updated.total_tokens_used = updated.total_tokens_used.saturating_add(tokens_used);
        updated.total_requests = updated.total_requests.saturating_add(1);
        updated.updated_unix = unix_now();

        guard
            .data
            .accounts
            .insert(key_hash.to_string(), updated.clone());

        if let Some(ref path) = self.path {
            if let Err(e) = persist_ledger_atomic(path, &guard.data) {
                // Roll back in-memory state if disk write fails.
                guard.data.accounts.insert(key_hash.to_string(), existing);
                return Err(e);
            }
        }

        Ok(updated.tokens_remaining)
    }

    /// Returns counts `(accounts_count, claimed_txs_count)` for diagnostics/logging.
    pub fn counts(&self) -> (usize, usize) {
        let guard = self.inner.lock().expect("credit store mutex poisoned");
        (guard.data.accounts.len(), guard.data.claimed_txs.len())
    }

    /// Verifies a Solana transaction via JSON-RPC and credits tokens to a new `dnt_<32-hex>` key
    /// or an existing key, with full concurrency-safe and persisted replay protection.
    #[allow(clippy::too_many_arguments)]
    pub async fn claim_sol_deposit(
        self: &Arc<Self>,
        http: &Client,
        rpc_url: Option<&str>,
        payout_pubkey: &str,
        tx_signature_raw: &str,
        existing_api_key: Option<&str>,
        price_lamports_per_token: u64,
        min_deposit_lamports: u64,
    ) -> std::result::Result<CreditClaimOutcome, CreditClaimError> {
        let rpc_url = rpc_url.ok_or_else(|| {
            CreditClaimError::ServiceUnavailable(
                "Solana RPC is not configured on this node; self-serve claims unavailable"
                    .to_string(),
            )
        })?;

        let canonical_sig = canonicalize_tx_signature(tx_signature_raw)?;
        let existing_key_trimmed = existing_api_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let existing_key_hash = existing_key_trimmed.as_deref().map(hash_api_key);

        // Phase 1: check replay / in-flight / existing key validity under lock before hitting RPC.
        {
            let mut guard = self.inner.lock().expect("credit store mutex poisoned");
            if guard.data.claimed_txs.contains_key(&canonical_sig) {
                return Err(CreditClaimError::Conflict(
                    "tx_signature has already been claimed".to_string(),
                ));
            }
            if guard.in_flight_txs.contains(&canonical_sig) {
                return Err(CreditClaimError::Conflict(
                    "tx_signature claim is already in progress".to_string(),
                ));
            }
            if let Some(ref kh) = existing_key_hash {
                if !guard.data.accounts.contains_key(kh) {
                    return Err(CreditClaimError::NotFound(
                        "existing api_key not found; omit api_key to mint a new dnt_ key"
                            .to_string(),
                    ));
                }
            }
            guard.in_flight_txs.insert(canonical_sig.clone());
        }

        // RAII guard ensures `in_flight_txs` is always cleaned up on any early return or panic.
        let _flight_guard = InFlightGuard {
            store: Arc::clone(self),
            sig: canonical_sig.clone(),
        };

        // Phase 2: query Solana JSON-RPC `getTransaction` (never log `rpc_url`).
        let tx_val = rpc_call(
            http,
            rpc_url,
            "getTransaction",
            json!([
                canonical_sig,
                {
                    "encoding": "json",
                    "commitment": "confirmed",
                    "maxSupportedTransactionVersion": 0
                }
            ]),
        )
        .await
        .map_err(|e| CreditClaimError::BadGateway(format!("Solana RPC lookup failed: {e}")))?;

        let lamports_received = extract_net_lamports_received(&tx_val, payout_pubkey)?;

        if lamports_received < min_deposit_lamports {
            return Err(CreditClaimError::BadRequest(format!(
                "deposit too small: received {lamports_received} lamports, minimum is {min_deposit_lamports} lamports ({:.4} SOL)",
                min_deposit_lamports as f64 / 1e9
            )));
        }

        let effective_price = price_lamports_per_token.max(1);
        let tokens_added = lamports_received / effective_price;
        if tokens_added == 0 {
            return Err(CreditClaimError::BadRequest(format!(
                "deposit of {lamports_received} lamports is below 1 token at {effective_price} lamports/token"
            )));
        }

        // Phase 3: commit credit + replay record atomically under lock.
        let now = unix_now();
        let mut guard = self.inner.lock().expect("credit store mutex poisoned");
        if guard.data.claimed_txs.contains_key(&canonical_sig) {
            return Err(CreditClaimError::Conflict(
                "tx_signature has already been claimed".to_string(),
            ));
        }

        let (api_key_out, key_hash, prev_account) = match (existing_key_trimmed, existing_key_hash)
        {
            (Some(raw_k), Some(kh)) => {
                let prev = guard.data.accounts.get(&kh).cloned().ok_or_else(|| {
                    CreditClaimError::NotFound(
                        "existing api_key not found; omit api_key to mint a new dnt_ key"
                            .to_string(),
                    )
                })?;
                (raw_k, kh, Some(prev))
            }
            _ => {
                let mut new_key = generate_credit_api_key();
                let mut kh = hash_api_key(&new_key);
                while guard.data.accounts.contains_key(&kh) {
                    new_key = generate_credit_api_key();
                    kh = hash_api_key(&new_key);
                }
                (new_key, kh, None)
            }
        };

        let mut next_account = prev_account.clone().unwrap_or(CreditAccount {
            created_unix: now,
            ..CreditAccount::default()
        });
        next_account.tokens_remaining = next_account.tokens_remaining.saturating_add(tokens_added);
        next_account.total_tokens_credited = next_account
            .total_tokens_credited
            .saturating_add(tokens_added);
        next_account.total_lamports_paid = next_account
            .total_lamports_paid
            .saturating_add(lamports_received);
        next_account.updated_unix = now;

        let tokens_remaining = next_account.tokens_remaining;

        guard
            .data
            .accounts
            .insert(key_hash.clone(), next_account);
        guard.data.claimed_txs.insert(
            canonical_sig.clone(),
            ClaimedTxRecord {
                api_key_hash: key_hash.clone(),
                lamports_received,
                tokens_credited: tokens_added,
                claimed_unix: now,
            },
        );

        if let Some(ref path) = self.path {
            if let Err(e) = persist_ledger_atomic(path, &guard.data) {
                // Roll back in-memory mutations on persistence error.
                guard.data.claimed_txs.remove(&canonical_sig);
                match prev_account {
                    Some(prev) => {
                        guard.data.accounts.insert(key_hash, prev);
                    }
                    None => {
                        guard.data.accounts.remove(&key_hash);
                    }
                }
                return Err(CreditClaimError::Internal(format!(
                    "failed to persist credit ledger: {e}"
                )));
            }
        }

        Ok(CreditClaimOutcome {
            api_key: api_key_out,
            tokens_added,
            tokens_remaining,
            lamports_received,
            tx_signature: canonical_sig,
            price_lamports_per_token: effective_price,
        })
    }
}

struct InFlightGuard {
    store: Arc<CreditStore>,
    sig: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.store.inner.lock() {
            guard.in_flight_txs.remove(&self.sig);
        }
    }
}

/// Computes SHA-256 hex digest of an API key (used as storage key so plaintext keys are never persisted).
pub fn hash_api_key(raw_key: &str) -> String {
    let digest = Sha256::digest(raw_key.as_bytes());
    hex::encode(digest)
}

/// Generates a fresh `dnt_<32-hex>` Bearer API key (128 bits of cryptographic randomness).
pub fn generate_credit_api_key() -> String {
    let mut bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut bytes);
    format!("{CREDIT_KEY_PREFIX}{}", hex::encode(bytes))
}

/// Validates and canonicalizes a base58 Solana 64-byte transaction signature.
pub fn canonicalize_tx_signature(raw: &str) -> std::result::Result<String, CreditClaimError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CreditClaimError::BadRequest(
            "tx_signature must not be empty".to_string(),
        ));
    }
    let decoded = bs58::decode(trimmed).into_vec().map_err(|_| {
        CreditClaimError::BadRequest("tx_signature is not valid base58".to_string())
    })?;
    if decoded.len() != 64 {
        return Err(CreditClaimError::BadRequest(format!(
            "tx_signature must decode to 64 bytes (got {})",
            decoded.len()
        )));
    }
    Ok(bs58::encode(decoded).into_string())
}

/// Parses a Solana `getTransaction` JSON-RPC `result` and returns exact net lamports received
/// (`postBalances[idx] - preBalances[idx]`) by `payout_pubkey`.
/// Supports both legacy and v0 transactions (`meta.loadedAddresses.writable/readonly`), and both
/// `"json"` string accountKeys and `"jsonParsed"` object accountKeys.
pub fn extract_net_lamports_received(
    tx_result: &Value,
    payout_pubkey: &str,
) -> std::result::Result<u64, CreditClaimError> {
    if tx_result.is_null() {
        return Err(CreditClaimError::NotFound(
            "transaction not found or not yet confirmed on Solana; wait a few seconds and retry"
                .to_string(),
        ));
    }

    let meta = tx_result.get("meta").ok_or_else(|| {
        CreditClaimError::BadGateway("Solana RPC getTransaction missing meta field".to_string())
    })?;
    if meta.is_null() {
        return Err(CreditClaimError::BadGateway(
            "Solana RPC getTransaction returned null meta".to_string(),
        ));
    }

    if let Some(err_val) = meta.get("err") {
        if !err_val.is_null() {
            return Err(CreditClaimError::BadRequest(
                "transaction failed on-chain (meta.err is non-null)".to_string(),
            ));
        }
    }

    let msg_keys = tx_result
        .pointer("/transaction/message/accountKeys")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CreditClaimError::BadGateway(
                "Solana RPC getTransaction missing transaction.message.accountKeys".to_string(),
            )
        })?;

    let mut all_keys: Vec<&str> = Vec::with_capacity(msg_keys.len() + 8);
    for entry in msg_keys {
        if let Some(s) = entry.as_str() {
            all_keys.push(s);
        } else if let Some(s) = entry.get("pubkey").and_then(Value::as_str) {
            all_keys.push(s);
        } else {
            return Err(CreditClaimError::BadGateway(
                "unexpected accountKeys entry format in getTransaction".to_string(),
            ));
        }
    }

    // Append v0 address lookup table loaded addresses in canonical Solana order: writable, then readonly.
    if let Some(writable) = meta
        .pointer("/loadedAddresses/writable")
        .and_then(Value::as_array)
    {
        for entry in writable {
            if let Some(s) = entry.as_str() {
                all_keys.push(s);
            }
        }
    }
    if let Some(readonly) = meta
        .pointer("/loadedAddresses/readonly")
        .and_then(Value::as_array)
    {
        for entry in readonly {
            if let Some(s) = entry.as_str() {
                all_keys.push(s);
            }
        }
    }

    let Some(idx) = all_keys.iter().position(|k| *k == payout_pubkey) else {
        return Err(CreditClaimError::BadRequest(format!(
            "transaction does not include node payout pubkey {payout_pubkey}"
        )));
    };

    let pre_balances = meta
        .get("preBalances")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CreditClaimError::BadGateway("Solana RPC getTransaction missing preBalances".to_string())
        })?;
    let post_balances = meta
        .get("postBalances")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CreditClaimError::BadGateway(
                "Solana RPC getTransaction missing postBalances".to_string(),
            )
        })?;

    let pre = pre_balances
        .get(idx)
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CreditClaimError::BadGateway(
                "preBalances index out of bounds for payout pubkey".to_string(),
            )
        })?;
    let post = post_balances
        .get(idx)
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            CreditClaimError::BadGateway(
                "postBalances index out of bounds for payout pubkey".to_string(),
            )
        })?;

    if post <= pre {
        return Err(CreditClaimError::BadRequest(
            "no net SOL received by node payout pubkey in this transaction".to_string(),
        ));
    }

    Ok(post - pre)
}

fn persist_ledger_atomic(path: &Path, data: &CreditsLedgerData) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create credits directory {}", parent.display())
            })?;
        }
    }

    let serialized = serde_json::to_vec_pretty(data).context("failed to serialize credits ledger")?;
    let nonce: u64 = rand::thread_rng().next_u64();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("credits.json");
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{nonce:016x}", std::process::id()));

    {
        let mut f = std::fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        f.write_all(&serialized)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
    }

    std::fs::rename(&tmp_path, path).with_context(|| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;

    Ok(())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_net_lamports_handles_legacy_and_v0_loaded_addresses() {
        let payout = "3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3";

        // Legacy tx
        let legacy = json!({
            "meta": {
                "err": null,
                "preBalances": [500_000_000u64, 100_000_000u64],
                "postBalances": [489_995_000u64, 110_000_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111", payout]
                }
            }
        });
        assert_eq!(extract_net_lamports_received(&legacy, payout).unwrap(), 10_000_000);

        // v0 tx with payout in loadedAddresses.writable
        let v0 = json!({
            "meta": {
                "err": null,
                "preBalances": [500_000_000u64, 200_000_000u64],
                "postBalances": [474_995_000u64, 225_000_000u64],
                "loadedAddresses": {
                    "writable": [payout],
                    "readonly": []
                }
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111"]
                }
            }
        });
        assert_eq!(extract_net_lamports_received(&v0, payout).unwrap(), 25_000_000);

        // Failed tx rejected
        let failed = json!({
            "meta": {
                "err": {"InstructionError": [0, "Custom"]},
                "preBalances": [500_000_000u64, 100_000_000u64],
                "postBalances": [489_995_000u64, 110_000_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111", payout]
                }
            }
        });
        assert!(matches!(
            extract_net_lamports_received(&failed, payout),
            Err(CreditClaimError::BadRequest(_))
        ));
    }

    #[test]
    fn atomic_persistence_roundtrips_without_storing_plaintext_keys() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "dauntless_credits_test_{}_{}",
            std::process::id(),
            rand::thread_rng().next_u64()
        ));
        let path = tmp_dir.join("credits.json");

        let store = CreditStore::open_or_create(path.clone()).unwrap();
        let raw_key = generate_credit_api_key();
        assert!(raw_key.starts_with("dnt_"));
        assert_eq!(raw_key.len(), 36);

        let kh = hash_api_key(&raw_key);
        {
            let mut g = store.inner.lock().unwrap();
            g.data.accounts.insert(
                kh.clone(),
                CreditAccount {
                    tokens_remaining: 500,
                    total_tokens_credited: 500,
                    ..CreditAccount::default()
                },
            );
            persist_ledger_atomic(&path, &g.data).unwrap();
        }

        let remaining = store.deduct_tokens(&kh, 120).unwrap();
        assert_eq!(remaining, 380);

        // Raw key must NEVER appear in the persisted JSON file
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(!on_disk.contains(&raw_key));
        assert!(on_disk.contains(&kh));

        // Reopen from disk and verify state persisted cleanly
        let reopened = CreditStore::open_or_create(path.clone()).unwrap();
        let bal = reopened.balance_for_key(&raw_key).unwrap();
        assert_eq!(bal.tokens_remaining, 380);
        assert_eq!(bal.total_tokens_used, 120);
        assert_eq!(bal.total_requests, 1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
