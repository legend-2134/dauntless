//! Self-serve pay-with-SOL and pay-with-`$DAUNTLESS` credit vending ledger for `dauntless-compute-node`.
//!
//! Users send either:
//! 1. Native SOL to the node's payout pubkey on Solana, OR
//! 2. `$DAUNTLESS` SPL tokens (`EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa`, 6 decimals) to the
//!    node's canonical Associated Token Account (20% discount = 1.25x tokens vs SOL; 30% permanently
//!    burned on-chain via SPL Token `Burn` before credits are minted).
//!
//! Then submit the confirmed transaction signature to `POST /v1/credits/claim`.
//!
//! Security notes:
//! - RPC URLs and API keys are NEVER logged.
//! - API keys are stored on disk strictly as SHA-256 hex digests (never plaintext) with `0600`
//!   permissions on Unix.
//! - Public burn history (`GET /v1/credits/burns`) contains zero API keys or key hashes.

use crate::solana_ops::{
    dauntless_mint_address, rpc_call, DauntlessBurnExecutor, DAUNTLESS_BURN_BPS,
    DAUNTLESS_DECIMALS, DAUNTLESS_DISCOUNT_BPS, DAUNTLESS_MINT, DAUNTLESS_RAW_PER_UNIT,
};
use anyhow::{anyhow, Context, Result};
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use solana_address::Address;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default minimum native SOL deposit accepted for self-serve credit claims (0.01 SOL).
pub const DEFAULT_MIN_DEPOSIT_LAMPORTS: u64 = 10_000_000;

/// Minimum `$DAUNTLESS` UI balance required for a free daily holder API key (`1,000,000 $DAUNTLESS`).
pub const HOLDER_MIN_DAUNTLESS_UI: u64 = 1_000_000;
/// Minimum `$DAUNTLESS` raw 6-decimal balance required for a free daily holder API key (`1e12` raw).
pub const HOLDER_MIN_DAUNTLESS_RAW: u64 = HOLDER_MIN_DAUNTLESS_UI * DAUNTLESS_RAW_PER_UNIT;
/// Free daily compute token allowance for verified `$DAUNTLESS` holders (non-stackable).
pub const HOLDER_DAILY_FREE_TOKENS: u64 = 100_000;
/// Validity window for holder sign-in challenge nonces (5 minutes).
pub const HOLDER_CHALLENGE_TTL_SECS: u64 = 300;
/// Rolling per-wallet cooldown between free holder claims (24 hours).
pub const HOLDER_COOLDOWN_SECS: u64 = 86_400;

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
    #[serde(default)]
    pub total_dauntless_paid_raw: u64,
    #[serde(default)]
    pub total_dauntless_burned_raw: u64,
    pub created_unix: u64,
    pub updated_unix: u64,
}

fn default_payment_asset() -> String {
    "SOL".to_string()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClaimedTxRecord {
    pub api_key_hash: String,
    #[serde(default = "default_payment_asset")]
    pub payment_asset: String,
    pub lamports_received: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dauntless_received_raw: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dauntless_burned_raw: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burn_tx_signature: Option<String>,
    pub tokens_credited: u64,
    pub claimed_unix: u64,
}

/// Public-safe record of a confirmed on-chain `$DAUNTLESS` burn triggered by a credit purchase.
/// Strictly contains ZERO API keys or key hashes.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BurnEventRecord {
    pub burn_tx_signature: String,
    pub deposit_tx_signature: String,
    pub dauntless_received_raw: u64,
    pub dauntless_burned_raw: u64,
    pub burned_at_unix: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct BurnEventView {
    pub burn_tx_signature: String,
    pub deposit_tx_signature: String,
    pub dauntless_received_raw: u64,
    pub dauntless_received_ui: f64,
    pub dauntless_burned_raw: u64,
    pub dauntless_burned_ui: f64,
    pub burned_at_unix: u64,
    pub burn_solscan_url: String,
    pub deposit_solscan_url: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct BurnsSummaryResponse {
    pub mint: &'static str,
    pub decimals: u8,
    pub burn_bps: u16,
    pub discount_bps: u16,
    pub total_dauntless_burned_raw: u64,
    pub total_dauntless_burned_ui: f64,
    pub total_dauntless_purchases: usize,
    pub recent_burns: Vec<BurnEventView>,
}

/// Per-wallet persisted record for free `$DAUNTLESS` holder daily claims.
/// Strictly stores ONLY `last_claim_unix` and the SHA-256 `key_hash` — NEVER plaintext keys.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct HolderClaimRecord {
    pub last_claim_unix: u64,
    pub key_hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CreditsLedgerData {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub accounts: HashMap<String, CreditAccount>,
    #[serde(default)]
    pub claimed_txs: HashMap<String, ClaimedTxRecord>,
    #[serde(default)]
    pub total_dauntless_burned_raw: u64,
    #[serde(default)]
    pub burn_events: Vec<BurnEventRecord>,
    #[serde(default)]
    pub holder_claims: HashMap<String, HolderClaimRecord>,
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
            total_dauntless_burned_raw: 0,
            burn_events: Vec::new(),
            holder_claims: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HolderClaimError {
    NotFound(String),
    TooManyRequests {
        retry_after_secs: u64,
        next_refresh_unix: u64,
    },
    Internal(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct HolderClaimOutcome {
    pub api_key: String,
    pub wallet: String,
    pub dauntless_balance_raw: u64,
    pub dauntless_balance_ui: f64,
    pub tokens_added: u64,
    pub tokens_remaining: u64,
    pub next_refresh_unix: u64,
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
    pub payment_asset: String,
    pub tokens_added: u64,
    pub tokens_remaining: u64,
    pub lamports_received: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lamports_equivalent: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dauntless_received_raw: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dauntless_received_ui: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dauntless_burned_raw: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dauntless_burned_ui: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub burn_bps: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub discount_bps: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub burn_tx_signature: Option<String>,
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
    pub total_dauntless_paid_raw: u64,
    pub total_dauntless_burned_raw: u64,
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
            total_dauntless_paid_raw: acc.total_dauntless_paid_raw,
            total_dauntless_burned_raw: acc.total_dauntless_burned_raw,
        })
    }

    /// Returns public-safe aggregate `$DAUNTLESS` burn statistics & recent burn events (max 50,
    /// newest first). Strictly omits any API keys or key hashes.
    pub fn burns_summary(&self) -> BurnsSummaryResponse {
        let guard = self.inner.lock().expect("credit store mutex poisoned");
        let total_raw = guard.data.total_dauntless_burned_raw;
        let total_purchases = guard.data.burn_events.len();
        let recent_burns = guard
            .data
            .burn_events
            .iter()
            .rev()
            .take(50)
            .map(|ev| BurnEventView {
                burn_solscan_url: format!("https://solscan.io/tx/{}", ev.burn_tx_signature),
                deposit_solscan_url: format!("https://solscan.io/tx/{}", ev.deposit_tx_signature),
                burn_tx_signature: ev.burn_tx_signature.clone(),
                deposit_tx_signature: ev.deposit_tx_signature.clone(),
                dauntless_received_raw: ev.dauntless_received_raw,
                dauntless_received_ui: dauntless_raw_to_ui(ev.dauntless_received_raw),
                dauntless_burned_raw: ev.dauntless_burned_raw,
                dauntless_burned_ui: dauntless_raw_to_ui(ev.dauntless_burned_raw),
                burned_at_unix: ev.burned_at_unix,
            })
            .collect();

        BurnsSummaryResponse {
            mint: DAUNTLESS_MINT,
            decimals: DAUNTLESS_DECIMALS,
            burn_bps: DAUNTLESS_BURN_BPS,
            discount_bps: DAUNTLESS_DISCOUNT_BPS,
            total_dauntless_burned_raw: total_raw,
            total_dauntless_burned_ui: dauntless_raw_to_ui(total_raw),
            total_dauntless_purchases: total_purchases,
            recent_burns,
        }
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

    /// Verifies a confirmed Solana transaction for EITHER:
    /// 1. `$DAUNTLESS` SPL Token deposit to `payout_ata` (executes 30% on-chain SPL `Burn` before
    ///    minting credits with a 20% discount = 1.25x tokens vs SOL), OR
    /// 2. Native SOL deposit to `payout_pubkey` (existing path, 100% preserved).
    ///
    /// Enforces concurrency-safe & persisted replay protection. If the on-chain SPL `Burn` fails,
    /// returns `BadGateway` (HTTP 502) without marking the tx claimed or minting credits so the
    /// caller can safely retry.
    #[allow(clippy::too_many_arguments)]
    pub async fn claim_deposit(
        self: &Arc<Self>,
        http: &Client,
        rpc_url: Option<&str>,
        payout_pubkey: &str,
        payout_ata: &Address,
        tx_signature_raw: &str,
        existing_api_key: Option<&str>,
        price_lamports_per_token: u64,
        min_deposit_lamports: u64,
        lamports_per_dauntless: u64,
        burn_executor: &dyn DauntlessBurnExecutor,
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

        let effective_price = price_lamports_per_token.max(1);
        let payout_ata_str = payout_ata.to_string();

        // Check for `$DAUNTLESS` SPL Token deposit to `payout_ata` first.
        let dauntless_inspection = extract_dauntless_deposit_and_self_burn(
            &tx_val,
            payout_pubkey,
            &payout_ata_str,
            DAUNTLESS_MINT,
        )?;

        enum VerifiedPayment {
            Sol {
                lamports_received: u64,
                tokens_added: u64,
            },
            Dauntless {
                dauntless_received_raw: u64,
                dauntless_burned_raw: u64,
                burn_tx_signature: String,
                lamports_equivalent: u64,
                tokens_added: u64,
            },
        }

        let payment = if let Some(insp) = dauntless_inspection {
            let min_dauntless_raw =
                compute_min_deposit_dauntless_raw(min_deposit_lamports, lamports_per_dauntless);

            // Credit any user-executed on-chain burn in the same tx, capped proportionally so
            // the node always receives at least its 70% compute share alongside the 30% burn.
            let keep_bps = 10_000u128.saturating_sub(u128::from(DAUNTLESS_BURN_BPS)).max(1);
            let max_creditable_self_burn = ((u128::from(insp.received_raw)
                * u128::from(DAUNTLESS_BURN_BPS))
                / keep_bps) as u64;
            let creditable_self_burn = insp.tx_self_burn_raw.min(max_creditable_self_burn);
            let total_dauntless_raw = insp.received_raw.saturating_add(creditable_self_burn);

            if total_dauntless_raw < min_dauntless_raw {
                return Err(CreditClaimError::BadRequest(format!(
                    "$DAUNTLESS deposit too small: received {:.6} $DAUNTLESS ({total_dauntless_raw} raw), minimum is {:.6} $DAUNTLESS ({min_dauntless_raw} raw)",
                    dauntless_raw_to_ui(total_dauntless_raw),
                    dauntless_raw_to_ui(min_dauntless_raw),
                )));
            }

            let required_burn_raw =
                compute_dauntless_burn_raw(total_dauntless_raw, DAUNTLESS_BURN_BPS);
            if required_burn_raw == 0 {
                return Err(CreditClaimError::BadRequest(
                    "$DAUNTLESS deposit is too small to execute a non-zero 30% on-chain burn"
                        .to_string(),
                ));
            }

            let (tokens_added, lamports_equivalent) = compute_dauntless_tokens(
                total_dauntless_raw,
                lamports_per_dauntless,
                effective_price,
                DAUNTLESS_DISCOUNT_BPS,
            );
            if tokens_added == 0 {
                return Err(CreditClaimError::BadRequest(format!(
                    "$DAUNTLESS deposit of {:.6} is below 1 compute token at {effective_price} lamports/token",
                    dauntless_raw_to_ui(total_dauntless_raw)
                )));
            }

            let node_burn_needed_raw = required_burn_raw.saturating_sub(creditable_self_burn);
            let (burn_tx_signature, actual_burned_raw) = if node_burn_needed_raw > 0 {
                let mint_addr = dauntless_mint_address();
                let burn_sig = burn_executor
                    .burn_dauntless(http, rpc_url, *payout_ata, mint_addr, node_burn_needed_raw)
                    .await
                    .map_err(|e| {
                        CreditClaimError::BadGateway(format!(
                            "on-chain 30% $DAUNTLESS SPL Burn failed: {e}; no credits minted and tx was not marked claimed — safe to retry"
                        ))
                    })?;
                (
                    burn_sig,
                    creditable_self_burn.saturating_add(node_burn_needed_raw),
                )
            } else {
                // User's own deposit tx already burned >= 30% of the mint supply on-chain.
                (canonical_sig.clone(), creditable_self_burn)
            };

            VerifiedPayment::Dauntless {
                dauntless_received_raw: total_dauntless_raw,
                dauntless_burned_raw: actual_burned_raw,
                burn_tx_signature,
                lamports_equivalent,
                tokens_added,
            }
        } else {
            let lamports_received = extract_net_lamports_received(&tx_val, payout_pubkey)?;

            if lamports_received < min_deposit_lamports {
                return Err(CreditClaimError::BadRequest(format!(
                    "deposit too small: received {lamports_received} lamports, minimum is {min_deposit_lamports} lamports ({:.4} SOL)",
                    min_deposit_lamports as f64 / 1e9
                )));
            }

            let tokens_added = lamports_received / effective_price;
            if tokens_added == 0 {
                return Err(CreditClaimError::BadRequest(format!(
                    "deposit of {lamports_received} lamports is below 1 token at {effective_price} lamports/token"
                )));
            }

            VerifiedPayment::Sol {
                lamports_received,
                tokens_added,
            }
        };

        // Phase 3: commit credit + replay record (+ burn event for $DAUNTLESS) atomically under lock.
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

        let prev_total_burned = guard.data.total_dauntless_burned_raw;
        let prev_burn_events_len = guard.data.burn_events.len();

        let outcome = match payment {
            VerifiedPayment::Sol {
                lamports_received,
                tokens_added,
            } => {
                next_account.tokens_remaining =
                    next_account.tokens_remaining.saturating_add(tokens_added);
                next_account.total_tokens_credited = next_account
                    .total_tokens_credited
                    .saturating_add(tokens_added);
                next_account.total_lamports_paid = next_account
                    .total_lamports_paid
                    .saturating_add(lamports_received);
                next_account.updated_unix = now;
                let tokens_remaining = next_account.tokens_remaining;

                guard.data.accounts.insert(key_hash.clone(), next_account);
                guard.data.claimed_txs.insert(
                    canonical_sig.clone(),
                    ClaimedTxRecord {
                        api_key_hash: key_hash.clone(),
                        payment_asset: "SOL".to_string(),
                        lamports_received,
                        dauntless_received_raw: None,
                        dauntless_burned_raw: None,
                        burn_tx_signature: None,
                        tokens_credited: tokens_added,
                        claimed_unix: now,
                    },
                );

                CreditClaimOutcome {
                    api_key: api_key_out,
                    payment_asset: "SOL".to_string(),
                    tokens_added,
                    tokens_remaining,
                    lamports_received,
                    lamports_equivalent: None,
                    dauntless_received_raw: None,
                    dauntless_received_ui: None,
                    dauntless_burned_raw: None,
                    dauntless_burned_ui: None,
                    burn_bps: None,
                    discount_bps: None,
                    burn_tx_signature: None,
                    tx_signature: canonical_sig.clone(),
                    price_lamports_per_token: effective_price,
                }
            }
            VerifiedPayment::Dauntless {
                dauntless_received_raw,
                dauntless_burned_raw,
                burn_tx_signature,
                lamports_equivalent,
                tokens_added,
            } => {
                next_account.tokens_remaining =
                    next_account.tokens_remaining.saturating_add(tokens_added);
                next_account.total_tokens_credited = next_account
                    .total_tokens_credited
                    .saturating_add(tokens_added);
                next_account.total_dauntless_paid_raw = next_account
                    .total_dauntless_paid_raw
                    .saturating_add(dauntless_received_raw);
                next_account.total_dauntless_burned_raw = next_account
                    .total_dauntless_burned_raw
                    .saturating_add(dauntless_burned_raw);
                next_account.updated_unix = now;
                let tokens_remaining = next_account.tokens_remaining;

                guard.data.accounts.insert(key_hash.clone(), next_account);
                guard.data.claimed_txs.insert(
                    canonical_sig.clone(),
                    ClaimedTxRecord {
                        api_key_hash: key_hash.clone(),
                        payment_asset: "DAUNTLESS".to_string(),
                        lamports_received: 0,
                        dauntless_received_raw: Some(dauntless_received_raw),
                        dauntless_burned_raw: Some(dauntless_burned_raw),
                        burn_tx_signature: Some(burn_tx_signature.clone()),
                        tokens_credited: tokens_added,
                        claimed_unix: now,
                    },
                );
                guard.data.total_dauntless_burned_raw = guard
                    .data
                    .total_dauntless_burned_raw
                    .saturating_add(dauntless_burned_raw);
                guard.data.burn_events.push(BurnEventRecord {
                    burn_tx_signature: burn_tx_signature.clone(),
                    deposit_tx_signature: canonical_sig.clone(),
                    dauntless_received_raw,
                    dauntless_burned_raw,
                    burned_at_unix: now,
                });

                CreditClaimOutcome {
                    api_key: api_key_out,
                    payment_asset: "DAUNTLESS".to_string(),
                    tokens_added,
                    tokens_remaining,
                    lamports_received: 0,
                    lamports_equivalent: Some(lamports_equivalent),
                    dauntless_received_raw: Some(dauntless_received_raw),
                    dauntless_received_ui: Some(dauntless_raw_to_ui(dauntless_received_raw)),
                    dauntless_burned_raw: Some(dauntless_burned_raw),
                    dauntless_burned_ui: Some(dauntless_raw_to_ui(dauntless_burned_raw)),
                    burn_bps: Some(DAUNTLESS_BURN_BPS),
                    discount_bps: Some(DAUNTLESS_DISCOUNT_BPS),
                    burn_tx_signature: Some(burn_tx_signature),
                    tx_signature: canonical_sig.clone(),
                    price_lamports_per_token: effective_price,
                }
            }
        };

        if let Some(ref path) = self.path {
            if let Err(e) = persist_ledger_atomic(path, &guard.data) {
                // Roll back all in-memory mutations on persistence error.
                guard.data.claimed_txs.remove(&canonical_sig);
                guard.data.total_dauntless_burned_raw = prev_total_burned;
                guard.data.burn_events.truncate(prev_burn_events_len);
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

        Ok(outcome)
    }

    /// Grants a verified `>= 1,000,000 $DAUNTLESS` holder up to `100,000` free compute tokens
    /// once per rolling 24-hour window (non-stackable: refreshes balance to `max(current, 100_000)`).
    /// Persists `holder_claims[wallet]` (pubkey + `last_claim_unix` + `key_hash` only) atomically.
    pub fn claim_holder_tokens(
        &self,
        wallet: &str,
        dauntless_balance_raw: u64,
        existing_api_key: Option<&str>,
    ) -> std::result::Result<HolderClaimOutcome, HolderClaimError> {
        self.claim_holder_tokens_at(wallet, dauntless_balance_raw, existing_api_key, unix_now())
    }

    /// Deterministic-timestamp core for `claim_holder_tokens`.
    pub fn claim_holder_tokens_at(
        &self,
        wallet: &str,
        dauntless_balance_raw: u64,
        existing_api_key: Option<&str>,
        now: u64,
    ) -> std::result::Result<HolderClaimOutcome, HolderClaimError> {
        let existing_key_trimmed = existing_api_key
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let existing_key_hash = existing_key_trimmed.as_deref().map(hash_api_key);

        let mut guard = self.inner.lock().expect("credit store mutex poisoned");

        let prev_holder_record = guard.data.holder_claims.get(wallet).cloned();
        if let Some(ref rec) = prev_holder_record {
            let elapsed = now.saturating_sub(rec.last_claim_unix);
            if elapsed < HOLDER_COOLDOWN_SECS {
                let retry_after_secs = HOLDER_COOLDOWN_SECS - elapsed;
                let next_refresh_unix = rec.last_claim_unix.saturating_add(HOLDER_COOLDOWN_SECS);
                return Err(HolderClaimError::TooManyRequests {
                    retry_after_secs,
                    next_refresh_unix,
                });
            }
        }

        let (api_key_out, key_hash, prev_account) = match (existing_key_trimmed, existing_key_hash)
        {
            (Some(raw_k), Some(kh)) => {
                let prev = guard.data.accounts.get(&kh).cloned().ok_or_else(|| {
                    HolderClaimError::NotFound(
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

        // Prevent farming multiple unspent free keys across days: if this wallet previously held a
        // different free-only key (zero paid SOL / $DAUNTLESS), zero its unspent free balance.
        let mut revoked_prev_key: Option<(String, CreditAccount)> = None;
        if let Some(ref rec) = prev_holder_record {
            if rec.key_hash != key_hash {
                if let Some(old_acc) = guard.data.accounts.get(&rec.key_hash).cloned() {
                    if old_acc.total_lamports_paid == 0 && old_acc.total_dauntless_paid_raw == 0 {
                        let mut zeroed = old_acc.clone();
                        zeroed.tokens_remaining = 0;
                        zeroed.updated_unix = now;
                        guard.data.accounts.insert(rec.key_hash.clone(), zeroed);
                        revoked_prev_key = Some((rec.key_hash.clone(), old_acc));
                    }
                }
            }
        }

        let mut next_account = prev_account.clone().unwrap_or(CreditAccount {
            created_unix: now,
            ..CreditAccount::default()
        });
        let before_tokens = next_account.tokens_remaining;
        let target_tokens = before_tokens.max(HOLDER_DAILY_FREE_TOKENS);
        let tokens_added = target_tokens.saturating_sub(before_tokens);

        next_account.tokens_remaining = target_tokens;
        next_account.total_tokens_credited = next_account
            .total_tokens_credited
            .saturating_add(tokens_added);
        next_account.updated_unix = now;

        guard.data.accounts.insert(key_hash.clone(), next_account);
        guard.data.holder_claims.insert(
            wallet.to_string(),
            HolderClaimRecord {
                last_claim_unix: now,
                key_hash: key_hash.clone(),
            },
        );

        if let Some(ref path) = self.path {
            if let Err(e) = persist_ledger_atomic(path, &guard.data) {
                // Full rollback on disk error.
                match prev_holder_record {
                    Some(prev_rec) => {
                        guard.data.holder_claims.insert(wallet.to_string(), prev_rec);
                    }
                    None => {
                        guard.data.holder_claims.remove(wallet);
                    }
                }
                match prev_account {
                    Some(prev) => {
                        guard.data.accounts.insert(key_hash, prev);
                    }
                    None => {
                        guard.data.accounts.remove(&key_hash);
                    }
                }
                if let Some((old_kh, old_acc)) = revoked_prev_key {
                    guard.data.accounts.insert(old_kh, old_acc);
                }
                return Err(HolderClaimError::Internal(format!(
                    "failed to persist holder claim: {e}"
                )));
            }
        }

        Ok(HolderClaimOutcome {
            api_key: api_key_out,
            wallet: wallet.to_string(),
            dauntless_balance_raw,
            dauntless_balance_ui: dauntless_raw_to_ui(dauntless_balance_raw),
            tokens_added,
            tokens_remaining: target_tokens,
            next_refresh_unix: now.saturating_add(HOLDER_COOLDOWN_SECS),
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

/// Converts raw 6-decimal `$DAUNTLESS` units to UI float.
pub fn dauntless_raw_to_ui(raw: u64) -> f64 {
    raw as f64 / DAUNTLESS_RAW_PER_UNIT as f64
}

/// Computes exact on-chain burn amount (`received_raw * burn_bps / 10_000`) in raw 6-decimal units.
pub fn compute_dauntless_burn_raw(received_raw: u64, burn_bps: u16) -> u64 {
    ((u128::from(received_raw) * u128::from(burn_bps)) / 10_000u128) as u64
}

/// Computes `(compute_tokens_added, sol_equivalent_lamports)` for a `$DAUNTLESS` deposit
/// applying `discount_bps` (2000 bps = 20% off vs SOL, i.e. 1.25x compute tokens).
pub fn compute_dauntless_tokens(
    received_raw: u64,
    lamports_per_dauntless: u64,
    price_lamports_per_token: u64,
    discount_bps: u16,
) -> (u64, u64) {
    let effective_price = u128::from(price_lamports_per_token.max(1));
    let denom_bps = 10_000u128.saturating_sub(u128::from(discount_bps)).max(1);
    let raw_x_lamports = u128::from(received_raw) * u128::from(lamports_per_dauntless);
    let unit = u128::from(DAUNTLESS_RAW_PER_UNIT);
    let sol_equiv_lamports = (raw_x_lamports / unit).min(u128::from(u64::MAX)) as u64;
    let tokens = ((raw_x_lamports * 10_000u128) / (unit * effective_price * denom_bps))
        .min(u128::from(u64::MAX)) as u64;
    (tokens, sol_equiv_lamports)
}

/// Computes the minimum `$DAUNTLESS` raw deposit equivalent to `min_deposit_lamports` at the
/// current live `lamports_per_dauntless` oracle quote.
pub fn compute_min_deposit_dauntless_raw(
    min_deposit_lamports: u64,
    lamports_per_dauntless: u64,
) -> u64 {
    let denom = u128::from(lamports_per_dauntless.max(1));
    let numer = u128::from(min_deposit_lamports) * u128::from(DAUNTLESS_RAW_PER_UNIT);
    numer.div_ceil(denom).clamp(1, u128::from(u64::MAX)) as u64
}

/// Computes how many compute tokens 1,000 `$DAUNTLESS` buys at the current oracle price and discount.
pub fn compute_tokens_per_1000_dauntless(
    lamports_per_dauntless: u64,
    price_lamports_per_token: u64,
    discount_bps: u16,
) -> u64 {
    compute_dauntless_tokens(
        1_000u64.saturating_mul(DAUNTLESS_RAW_PER_UNIT),
        lamports_per_dauntless,
        price_lamports_per_token,
        discount_bps,
    )
    .0
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DauntlessDepositInspection {
    /// Net raw `$DAUNTLESS` increase on `payout_ata` owned by `payout_owner`.
    pub received_raw: u64,
    /// Net `$DAUNTLESS` supply decrease across all token balances in this tx (when user burned
    /// `$DAUNTLESS` directly in the same tx).
    pub tx_self_burn_raw: u64,
}

fn collect_all_tx_account_keys<'a>(
    tx_result: &'a Value,
    meta: &'a Value,
) -> std::result::Result<Vec<&'a str>, CreditClaimError> {
    let msg_keys = tx_result
        .pointer("/transaction/message/accountKeys")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            CreditClaimError::BadGateway(
                "Solana RPC getTransaction missing transaction.message.accountKeys".to_string(),
            )
        })?;

    let mut all_keys: Vec<&'a str> = Vec::with_capacity(msg_keys.len() + 8);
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

    Ok(all_keys)
}

fn validate_tx_meta(tx_result: &Value) -> std::result::Result<&Value, CreditClaimError> {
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

    Ok(meta)
}

fn parse_token_balance_amount(entry: &Value) -> Option<u64> {
    entry
        .pointer("/uiTokenAmount/amount")
        .and_then(Value::as_str)
        .and_then(|s| s.parse::<u64>().ok())
}

/// Inspects a Solana `getTransaction` JSON-RPC `result` for a `$DAUNTLESS` SPL Token deposit
/// to `payout_ata` (owned by `payout_owner`, mint == `mint`), plus any net `$DAUNTLESS` supply
/// burned inside that same transaction.
///
/// Returns `Ok(None)` if the transaction is valid/confirmed but did not increase `payout_ata`'s
/// `$DAUNTLESS` balance (so caller can fall through to native SOL inspection).
pub fn extract_dauntless_deposit_and_self_burn(
    tx_result: &Value,
    payout_owner: &str,
    payout_ata: &str,
    mint: &str,
) -> std::result::Result<Option<DauntlessDepositInspection>, CreditClaimError> {
    let meta = validate_tx_meta(tx_result)?;
    let all_keys = collect_all_tx_account_keys(tx_result, meta)?;

    let empty_vec: Vec<Value> = Vec::new();
    let pre_tb = meta
        .get("preTokenBalances")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    let post_tb = meta
        .get("postTokenBalances")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);

    let mut ata_pre_raw: u64 = 0;
    let mut ata_post_raw: u64 = 0;
    let mut total_pre_mint: u128 = 0;
    let mut total_post_mint: u128 = 0;

    for entry in pre_tb {
        if entry.get("mint").and_then(Value::as_str) != Some(mint) {
            continue;
        }
        let Some(amount) = parse_token_balance_amount(entry) else {
            continue;
        };
        total_pre_mint = total_pre_mint.saturating_add(u128::from(amount));

        let owner_matches = entry.get("owner").and_then(Value::as_str) == Some(payout_owner);
        let acct_matches = entry
            .get("accountIndex")
            .and_then(Value::as_u64)
            .and_then(|i| all_keys.get(i as usize).copied())
            == Some(payout_ata);
        if owner_matches && acct_matches {
            ata_pre_raw = ata_pre_raw.saturating_add(amount);
        }
    }

    for entry in post_tb {
        if entry.get("mint").and_then(Value::as_str) != Some(mint) {
            continue;
        }
        let Some(amount) = parse_token_balance_amount(entry) else {
            continue;
        };
        total_post_mint = total_post_mint.saturating_add(u128::from(amount));

        let owner_matches = entry.get("owner").and_then(Value::as_str) == Some(payout_owner);
        let acct_matches = entry
            .get("accountIndex")
            .and_then(Value::as_u64)
            .and_then(|i| all_keys.get(i as usize).copied())
            == Some(payout_ata);
        if owner_matches && acct_matches {
            ata_post_raw = ata_post_raw.saturating_add(amount);
        }
    }

    if ata_post_raw <= ata_pre_raw {
        return Ok(None);
    }

    let received_raw = ata_post_raw - ata_pre_raw;
    let tx_self_burn_raw = total_pre_mint
        .saturating_sub(total_post_mint)
        .min(u128::from(u64::MAX)) as u64;

    Ok(Some(DauntlessDepositInspection {
        received_raw,
        tx_self_burn_raw,
    }))
}

/// Parses a Solana `getTransaction` JSON-RPC `result` and returns exact net lamports received
/// (`postBalances[idx] - preBalances[idx]`) by `payout_pubkey`.
/// Supports both legacy and v0 transactions (`meta.loadedAddresses.writable/readonly`), and both
/// `"json"` string accountKeys and `"jsonParsed"` object accountKeys.
pub fn extract_net_lamports_received(
    tx_result: &Value,
    payout_pubkey: &str,
) -> std::result::Result<u64, CreditClaimError> {
    let meta = validate_tx_meta(tx_result)?;
    let all_keys = collect_all_tx_account_keys(tx_result, meta)?;

    let Some(idx) = all_keys.iter().position(|k| *k == payout_pubkey) else {
        return Err(CreditClaimError::BadRequest(format!(
            "transaction does not include node payout pubkey {payout_pubkey} or a $DAUNTLESS deposit to the node ATA"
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
            "no net SOL or $DAUNTLESS received by node payout address in this transaction"
                .to_string(),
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

    #[test]
    fn dauntless_burn_and_discount_math_is_exact() {
        // 1,000.000000 $DAUNTLESS = 1_000_000_000 raw
        let received_raw = 1_000_000_000u64;
        // 30% burned on-chain = 300_000_000 raw (300.000000 $DAUNTLESS)
        assert_eq!(
            compute_dauntless_burn_raw(received_raw, DAUNTLESS_BURN_BPS),
            300_000_000
        );

        // At 600 lamports / 1.0 $DAUNTLESS -> 600_000 lamports SOL-equivalent.
        // At 10 lamports / token:
        // - Without discount = 60,000 tokens.
        // - With 20% discount (2000 bps = 1.25x tokens) = 75,000 tokens.
        let (tokens, sol_equiv) =
            compute_dauntless_tokens(received_raw, 600, 10, DAUNTLESS_DISCOUNT_BPS);
        assert_eq!(sol_equiv, 600_000);
        assert_eq!(tokens, 75_000);
        assert_eq!(
            compute_tokens_per_1000_dauntless(600, 10, DAUNTLESS_DISCOUNT_BPS),
            75_000
        );

        // Min deposit for 0.01 SOL (10_000_000 lamports) at 600 lamports / $DAUNTLESS
        let min_raw = compute_min_deposit_dauntless_raw(10_000_000, 600);
        assert_eq!(min_raw, 16_666_666_667);
    }

    #[test]
    fn extract_dauntless_deposit_handles_new_ata_v0_and_self_burn() {
        let owner = "3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3";
        let ata = "6MZSv4G2tE7Xw8AWw1NK71WVuFhi3sSyJYRBB9VxycDw";
        let sender_ata = "SenderATA1111111111111111111111111111111111";

        // Newly created ATA (no preTokenBalances entry for payout ATA) + standard transfer
        let tx_new_ata = json!({
            "meta": {
                "err": null,
                "preBalances": [10_000_000u64, 2_039_280u64, 0u64],
                "postBalances": [7_955_720u64, 2_039_280u64, 2_039_280u64],
                "preTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": "Sender1111111111111111111111111111111111111",
                        "uiTokenAmount": { "amount": "5000000000", "decimals": 6 }
                    }
                ],
                "postTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": "Sender1111111111111111111111111111111111111",
                        "uiTokenAmount": { "amount": "4000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": owner,
                        "uiTokenAmount": { "amount": "1000000000", "decimals": 6 }
                    }
                ]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111", sender_ata, ata]
                }
            }
        });
        let insp = extract_dauntless_deposit_and_self_burn(&tx_new_ata, owner, ata, DAUNTLESS_MINT)
            .unwrap()
            .unwrap();
        assert_eq!(insp.received_raw, 1_000_000_000);
        assert_eq!(insp.tx_self_burn_raw, 0);

        // User-executed self-burn in same tx: sends 700M to payout ATA and burns 300M directly
        let tx_self_burn = json!({
            "meta": {
                "err": null,
                "preTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": "Sender1111111111111111111111111111111111111",
                        "uiTokenAmount": { "amount": "5000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": owner,
                        "uiTokenAmount": { "amount": "100000000", "decimals": 6 }
                    }
                ],
                "postTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": "Sender1111111111111111111111111111111111111",
                        "uiTokenAmount": { "amount": "4000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": owner,
                        "uiTokenAmount": { "amount": "800000000", "decimals": 6 }
                    }
                ]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111", sender_ata]
                }
            }
        });
        // Add v0 loadedAddresses.writable for ata at index 2
        let mut tx_self_burn_v0 = tx_self_burn;
        tx_self_burn_v0["meta"]["loadedAddresses"] = json!({ "writable": [ata], "readonly": [] });
        let insp2 =
            extract_dauntless_deposit_and_self_burn(&tx_self_burn_v0, owner, ata, DAUNTLESS_MINT)
                .unwrap()
                .unwrap();
        assert_eq!(insp2.received_raw, 700_000_000);
        assert_eq!(insp2.tx_self_burn_raw, 300_000_000);
    }

    #[test]
    fn holder_claims_enforce_24h_cooldown_non_stackable_topup_and_no_plaintext_keys() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "dauntless_holder_claim_test_{}_{}",
            std::process::id(),
            rand::thread_rng().next_u64()
        ));
        let path = tmp_dir.join("credits.json");
        let store = CreditStore::open_or_create(path.clone()).unwrap();
        let wallet = "HolderWa11et1111111111111111111111111111111";
        let bal_raw = 2_500_000_000_000u64; // 2.5M $DAUNTLESS

        // First claim at t = 1_000_000
        let first = store
            .claim_holder_tokens_at(wallet, bal_raw, None, 1_000_000)
            .unwrap();
        assert!(first.api_key.starts_with("dnt_"));
        assert_eq!(first.tokens_added, HOLDER_DAILY_FREE_TOKENS);
        assert_eq!(first.tokens_remaining, HOLDER_DAILY_FREE_TOKENS);
        assert_eq!(first.next_refresh_unix, 1_000_000 + HOLDER_COOLDOWN_SECS);

        // Plaintext key must NEVER appear on disk; wallet + key_hash must appear under holder_claims
        let on_disk = std::fs::read_to_string(&path).unwrap();
        assert!(!on_disk.contains(&first.api_key));
        assert!(on_disk.contains(wallet));
        assert!(on_disk.contains(&hash_api_key(&first.api_key)));

        // Within 24h -> TooManyRequests with exact retry_after_secs
        let err = store
            .claim_holder_tokens_at(wallet, bal_raw, Some(&first.api_key), 1_000_000 + 3600)
            .unwrap_err();
        assert_eq!(
            err,
            HolderClaimError::TooManyRequests {
                retry_after_secs: HOLDER_COOLDOWN_SECS - 3600,
                next_refresh_unix: 1_000_000 + HOLDER_COOLDOWN_SECS,
            }
        );

        // Spend 60,000 tokens -> 40,000 remaining
        let kh = hash_api_key(&first.api_key);
        assert_eq!(store.deduct_tokens(&kh, 60_000).unwrap(), 40_000);

        // After 24h, refreshing tops up to max(40_000, 100_000) = 100_000 (non-stackable!)
        let second = store
            .claim_holder_tokens_at(
                wallet,
                bal_raw,
                Some(&first.api_key),
                1_000_000 + HOLDER_COOLDOWN_SECS,
            )
            .unwrap();
        assert_eq!(second.api_key, first.api_key);
        assert_eq!(second.tokens_added, 60_000);
        assert_eq!(second.tokens_remaining, HOLDER_DAILY_FREE_TOKENS);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
