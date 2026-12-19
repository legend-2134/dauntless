//! Solana keypair loading, JSON-RPC queries (`NodeBondAccount` status), and `0x00 RegisterNode`
//! transaction builder/submitter with strict Mainnet safety gates and zero secret/URL logging.

use anyhow::{anyhow, bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ed25519_dalek::SigningKey;
use reqwest::Client;
use serde::Serialize;
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_keypair::Keypair;
use solana_message::{Message as LegacyMessage, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::path::Path;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use unbound_compute_court_prog::{
    state::{
        NodeBondAccount, MIN_NODE_BOND_LAMPORTS, NODE_BOND_SIZE, NODE_STATUS_ACTIVE,
        NODE_STATUS_INACTIVE, NODE_STATUS_SLASHED, NODE_STATUS_UNBONDING,
    },
    watchtower::{find_node_pda, ix_register_node},
};

/// Official Solana Mainnet-Beta genesis hash.
pub const MAINNET_GENESIS_HASH: &str = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
/// Official Solana Devnet genesis hash.
pub const DEVNET_GENESIS_HASH: &str = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG";

/// Live Solana Mainnet contracts monitored by `/v1/network/proofs`.
pub const MAINNET_PROPAMM_POOL: &str = "DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN";
pub const MAINNET_COMPUTE_COURT_PROGRAM: &str = "7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL";
pub const MAINNET_NEURAL_VAULT: &str = "6GhupHd9XAt6a8qHehGwf2jnidHU1R8gpUREiNf4vFtG";

/// Pinned landmark Solana Mainnet verification transaction signatures.
pub const PINNED_INFERSYNC_TX: &str =
    "4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27";
pub const PINNED_ARK0001_FINALIZE_TX: &str =
    "4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3";

fn node_status_label(status: u8) -> &'static str {
    match status {
        NODE_STATUS_ACTIVE => "active",
        NODE_STATUS_UNBONDING => "unbonding",
        NODE_STATUS_SLASHED => "slashed",
        NODE_STATUS_INACTIVE => "inactive",
        _ => "unknown",
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone, Debug, Serialize)]
pub struct BondStatusSummary {
    pub source: String,
    pub registered: bool,
    pub status: String,
    pub bond_lamports: u64,
    pub locked_bond_lamports: u64,
    pub available_bond_lamports: u64,
    pub active_disputes: u32,
    pub slashed_count: u32,
    pub unbond_ready_slot: u64,
}

impl BondStatusSummary {
    pub fn unconfigured() -> Self {
        Self {
            source: "unconfigured".to_string(),
            registered: false,
            status: "unknown".to_string(),
            bond_lamports: 0,
            locked_bond_lamports: 0,
            available_bond_lamports: 0,
            active_disputes: 0,
            slashed_count: 0,
            unbond_ready_slot: 0,
        }
    }

    pub fn from_account(acc: &NodeBondAccount) -> Self {
        let status = match acc.status {
            NODE_STATUS_ACTIVE => "active",
            NODE_STATUS_UNBONDING => "unbonding",
            NODE_STATUS_SLASHED => "slashed",
            NODE_STATUS_INACTIVE => "inactive",
            _ => "unknown",
        };
        Self {
            source: "onchain".to_string(),
            registered: true,
            status: status.to_string(),
            bond_lamports: acc.bond_lamports,
            locked_bond_lamports: acc.locked_bond_lamports,
            available_bond_lamports: acc.available_bond(),
            active_disputes: acc.active_disputes,
            slashed_count: acc.slashed_count,
            unbond_ready_slot: acc.unbond_ready_slot,
        }
    }
}

/// Loads a standard Solana CLI JSON byte-array keypair file without ever logging key bytes.
pub fn load_solana_keypair(path: &Path) -> Result<Keypair> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read keypair file at {}", path.display()))?;
    let bytes: Vec<u8> = serde_json::from_str(&raw)
        .with_context(|| format!("invalid Solana JSON keypair format in {}", path.display()))?;
    if bytes.len() != 64 {
        bail!("expected 64-byte Solana keypair, got {} bytes", bytes.len());
    }
    let arr: [u8; 64] = bytes
        .try_into()
        .map_err(|_| anyhow!("keypair length mismatch"))?;
    Keypair::try_from(&arr[..]).map_err(|_| anyhow!("invalid Ed25519 keypair bytes"))
}

/// Extracts an `ed25519_dalek::SigningKey` from a Solana `Keypair`.
pub fn keypair_to_signing_key(kp: &Keypair) -> SigningKey {
    let bytes = kp.to_bytes();
    let mut secret = [0u8; 32];
    secret.copy_from_slice(&bytes[..32]);
    SigningKey::from_bytes(&secret)
}

/// Reads an env file (`KEY=VALUE`) and extracts a requested variable without logging values.
pub fn read_env_var_from_file(path: &Path, keys: &[&str]) -> Result<Option<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read env file {}", path.display()))?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            let k = k.trim();
            if keys.contains(&k) {
                let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
                if !v.is_empty() {
                    return Ok(Some(v));
                }
            }
        }
    }
    Ok(None)
}

pub(crate) async fn rpc_call(
    http: &Client,
    rpc_url: &str,
    method: &str,
    params: Value,
) -> Result<Value> {
    let resp = http
        .post(rpc_url)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }))
        .send()
        .await
        .map_err(|_| anyhow!("Solana RPC HTTP transport error on `{method}`"))?;

    let status = resp.status();
    if !status.is_success() {
        bail!("Solana RPC `{method}` returned HTTP {status}");
    }
    let body: Value = resp
        .json()
        .await
        .map_err(|_| anyhow!("Solana RPC `{method}` returned non-JSON response"))?;
    if let Some(err) = body.get("error") {
        bail!("Solana RPC `{method}` error: {err}");
    }
    Ok(body["result"].clone())
}

/// Fetches the cluster genesis hash via RPC (`getGenesisHash`).
pub async fn fetch_genesis_hash(http: &Client, rpc_url: &str) -> Result<String> {
    let res = rpc_call(http, rpc_url, "getGenesisHash", json!([])).await?;
    res.as_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow!("missing genesis hash in RPC response"))
}

/// Fetches and decodes on-chain `NodeBondAccount` PDA for `(program_id, node_pubkey)`.
pub async fn fetch_node_bond_status(
    http: &Client,
    rpc_url: &str,
    program_id: &Address,
    node_pubkey: &[u8; 32],
) -> Result<BondStatusSummary> {
    let (node_pda, _) = find_node_pda(program_id, node_pubkey);
    let res = rpc_call(
        http,
        rpc_url,
        "getAccountInfo",
        json!([node_pda.to_string(), {"encoding": "base64", "commitment": "confirmed"}]),
    )
    .await?;

    let value = &res["value"];
    if value.is_null() {
        return Ok(BondStatusSummary {
            source: "onchain".to_string(),
            registered: false,
            status: "unregistered".to_string(),
            bond_lamports: 0,
            locked_bond_lamports: 0,
            available_bond_lamports: 0,
            active_disputes: 0,
            slashed_count: 0,
            unbond_ready_slot: 0,
        });
    }

    let b64_str = value["data"][0]
        .as_str()
        .ok_or_else(|| anyhow!("missing account data in getAccountInfo"))?;
    let raw = B64
        .decode(b64_str)
        .map_err(|_| anyhow!("invalid base64 account data"))?;
    let acc = NodeBondAccount::from_bytes(&raw)
        .map_err(|e| anyhow!("failed to decode NodeBondAccount PDA: {e:?}"))?;
    Ok(BondStatusSummary::from_account(&acc))
}

#[derive(Clone, Debug, Serialize)]
pub struct RegisterNodeReport {
    pub program_id: String,
    pub operator_pubkey: String,
    pub node_pubkey: String,
    pub node_bond_pda: String,
    pub node_bond_bump: u8,
    pub bond_lamports: u64,
    pub bond_sol: f64,
    pub cluster_genesis_hash: Option<String>,
    pub dry_run: bool,
    pub signature: Option<String>,
    pub already_registered: bool,
}

/// Builds and optionally sends `0x00 RegisterNode` (0.10 SOL minimum bond).
/// Enforces explicit `confirm_mainnet == true` before sending any transaction on Mainnet.
#[allow(clippy::too_many_arguments)]
pub async fn register_genesis_node(
    rpc_url: &str,
    program_id: Address,
    operator_kp: &Keypair,
    node_kp: Option<&Keypair>,
    bond_lamports: u64,
    dry_run: bool,
    confirm_mainnet: bool,
) -> Result<RegisterNodeReport> {
    if bond_lamports < MIN_NODE_BOND_LAMPORTS {
        bail!(
            "bond_lamports ({bond_lamports}) is below MIN_NODE_BOND_LAMPORTS ({MIN_NODE_BOND_LAMPORTS} = 0.10 SOL)"
        );
    }

    let effective_node_kp = node_kp.unwrap_or(operator_kp);
    let operator_pk = operator_kp.pubkey();
    let node_pk = effective_node_kp.pubkey();
    let (node_pda, bump) = find_node_pda(&program_id, node_pk.as_array());

    let http = Client::builder().timeout(Duration::from_secs(20)).build()?;
    let genesis_hash = fetch_genesis_hash(&http, rpc_url).await.ok();
    let is_mainnet = genesis_hash.as_deref() == Some(MAINNET_GENESIS_HASH);

    if is_mainnet && !dry_run && !confirm_mainnet {
        bail!(
            "REFUSED: target cluster is Solana Mainnet (genesis {MAINNET_GENESIS_HASH}). Pass --confirm-mainnet after operator approval to send."
        );
    }

    // Check if already registered on-chain
    if let Ok(existing) = fetch_node_bond_status(&http, rpc_url, &program_id, node_pk.as_array()).await
    {
        if existing.registered {
            return Ok(RegisterNodeReport {
                program_id: program_id.to_string(),
                operator_pubkey: operator_pk.to_string(),
                node_pubkey: node_pk.to_string(),
                node_bond_pda: node_pda.to_string(),
                node_bond_bump: bump,
                bond_lamports: existing.bond_lamports,
                bond_sol: existing.bond_lamports as f64 / 1e9,
                cluster_genesis_hash: genesis_hash,
                dry_run,
                signature: None,
                already_registered: true,
            });
        }
    }

    let ix = ix_register_node(program_id, operator_pk, node_pk, bond_lamports);

    if dry_run {
        return Ok(RegisterNodeReport {
            program_id: program_id.to_string(),
            operator_pubkey: operator_pk.to_string(),
            node_pubkey: node_pk.to_string(),
            node_bond_pda: node_pda.to_string(),
            node_bond_bump: bump,
            bond_lamports,
            bond_sol: bond_lamports as f64 / 1e9,
            cluster_genesis_hash: genesis_hash,
            dry_run: true,
            signature: None,
            already_registered: false,
        });
    }

    let bh_res = rpc_call(
        &http,
        rpc_url,
        "getLatestBlockhash",
        json!([{"commitment": "confirmed"}]),
    )
    .await?;
    let bh_str = bh_res["value"]["blockhash"]
        .as_str()
        .ok_or_else(|| anyhow!("missing blockhash in getLatestBlockhash response"))?;
    let blockhash = Hash::from_str(bh_str).map_err(|_| anyhow!("invalid blockhash"))?;

    let msg = LegacyMessage::new_with_blockhash(&[ix], Some(&operator_pk), &blockhash);
    let tx = if operator_pk == node_pk {
        VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[operator_kp])
    } else {
        VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[operator_kp, effective_node_kp])
    }
    .map_err(|e| anyhow!("failed to sign RegisterNode transaction: {e}"))?;

    let raw = wincode::serialize(&tx).map_err(|e| anyhow!("tx serialize failed: {e}"))?;
    let b64 = B64.encode(&raw);

    let sig_val = rpc_call(
        &http,
        rpc_url,
        "sendTransaction",
        json!([b64, {"encoding": "base64", "preflightCommitment": "confirmed", "maxRetries": 3}]),
    )
    .await?;
    let sig = sig_val
        .as_str()
        .ok_or_else(|| anyhow!("missing signature in sendTransaction response"))?
        .to_string();

    // Wait up to 30s for confirmation
    for _ in 0..30 {
        tokio::time::sleep(Duration::from_secs(1)).await;
        if let Ok(st) = rpc_call(
            &http,
            rpc_url,
            "getSignatureStatuses",
            json!([[&sig], {"searchTransactionHistory": true}]),
        )
        .await
        {
            let status_obj = &st["value"][0];
            if !status_obj.is_null() {
                if !status_obj["err"].is_null() {
                    bail!("RegisterNode transaction failed on-chain: {}", status_obj["err"]);
                }
                let conf = status_obj["confirmationStatus"].as_str().unwrap_or("");
                if conf == "confirmed" || conf == "finalized" {
                    break;
                }
            }
        }
    }

    Ok(RegisterNodeReport {
        program_id: program_id.to_string(),
        operator_pubkey: operator_pk.to_string(),
        node_pubkey: node_pk.to_string(),
        node_bond_pda: node_pda.to_string(),
        node_bond_bump: bump,
        bond_lamports,
        bond_sol: bond_lamports as f64 / 1e9,
        cluster_genesis_hash: genesis_hash,
        dry_run: false,
        signature: Some(sig),
        already_registered: false,
    })
}

// ============================================================================
// Live On-Chain GPU Network Directory (`getProgramAccounts`)
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct NetworkNodeEntry {
    pub pda: String,
    pub node_pubkey: String,
    pub status: String,
    pub bond_lamports: u64,
    pub locked_bond_lamports: u64,
    pub active_disputes: u32,
    pub slashed_count: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct NetworkNodesResponse {
    pub program_id: String,
    pub total_nodes: usize,
    pub active_nodes: usize,
    pub total_bonded_lamports: u64,
    pub total_slashed_count: u64,
    pub cached_at_unix: u64,
    pub nodes: Vec<NetworkNodeEntry>,
}

impl NetworkNodesResponse {
    pub fn empty(program_id: &Address) -> Self {
        Self {
            program_id: program_id.to_string(),
            total_nodes: 0,
            active_nodes: 0,
            total_bonded_lamports: 0,
            total_slashed_count: 0,
            cached_at_unix: now_unix_secs(),
            nodes: Vec::new(),
        }
    }
}

/// Queries all `NodeBondAccount` PDAs owned by `program_id` via `getProgramAccounts`
/// using `encoding: "base64"` and decodes each account with `NodeBondAccount::from_bytes`.
/// Never logs or exposes `rpc_url`.
pub async fn fetch_network_nodes(
    http: &Client,
    rpc_url: &str,
    program_id: &Address,
) -> Result<NetworkNodesResponse> {
    let res = rpc_call(
        http,
        rpc_url,
        "getProgramAccounts",
        json!([
            program_id.to_string(),
            {
                "encoding": "base64",
                "commitment": "confirmed",
                "filters": [
                    { "dataSize": NODE_BOND_SIZE }
                ]
            }
        ]),
    )
    .await?;

    let items = res
        .as_array()
        .ok_or_else(|| anyhow!("unexpected getProgramAccounts response shape"))?;

    let mut nodes = Vec::with_capacity(items.len());
    let mut active_nodes = 0usize;
    let mut total_bonded_lamports = 0u64;
    let mut total_slashed_count = 0u64;

    for item in items {
        let Some(pda) = item.get("pubkey").and_then(Value::as_str) else {
            continue;
        };
        let Some(b64_str) = item
            .get("account")
            .and_then(|a| a.get("data"))
            .and_then(|d| d.get(0))
            .and_then(Value::as_str)
        else {
            continue;
        };
        let Ok(raw) = B64.decode(b64_str) else {
            continue;
        };
        let Ok(acc) = NodeBondAccount::from_bytes(&raw) else {
            continue;
        };

        let status = node_status_label(acc.status);
        if acc.status == NODE_STATUS_ACTIVE {
            active_nodes = active_nodes.saturating_add(1);
        }
        total_bonded_lamports = total_bonded_lamports.saturating_add(acc.bond_lamports);
        total_slashed_count = total_slashed_count.saturating_add(u64::from(acc.slashed_count));

        nodes.push(NetworkNodeEntry {
            pda: pda.to_string(),
            node_pubkey: Address::new_from_array(acc.node_pubkey).to_string(),
            status: status.to_string(),
            bond_lamports: acc.bond_lamports,
            locked_bond_lamports: acc.locked_bond_lamports,
            active_disputes: acc.active_disputes,
            slashed_count: acc.slashed_count,
        });
    }

    // Deterministic display ordering: active first, then highest bond, then PDA ascending.
    nodes.sort_by(|a, b| {
        let a_active = a.status == "active";
        let b_active = b.status == "active";
        b_active
            .cmp(&a_active)
            .then_with(|| b.bond_lamports.cmp(&a.bond_lamports))
            .then_with(|| a.pda.cmp(&b.pda))
    });

    Ok(NetworkNodesResponse {
        program_id: program_id.to_string(),
        total_nodes: nodes.len(),
        active_nodes,
        total_bonded_lamports,
        total_slashed_count,
        cached_at_unix: now_unix_secs(),
        nodes,
    })
}

// ============================================================================
// Live Solana Mainnet Proof Feed (`getSignaturesForAddress` + Pinned Proofs)
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct PinnedProof {
    pub id: &'static str,
    pub label: &'static str,
    pub category: &'static str,
    pub signature: &'static str,
    pub solscan_url: String,
    pub detail: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProofTransactionEntry {
    pub signature: String,
    pub slot: u64,
    pub block_time: Option<i64>,
    pub confirmation_status: Option<String>,
    pub ok: bool,
    pub solscan_url: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProofFeedGroup {
    pub id: &'static str,
    pub label: &'static str,
    pub address: &'static str,
    pub solscan_account_url: String,
    pub transactions: Vec<ProofTransactionEntry>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RecentProofTransaction {
    pub feed_id: &'static str,
    pub feed_label: &'static str,
    pub address: &'static str,
    pub signature: String,
    pub slot: u64,
    pub block_time: Option<i64>,
    pub confirmation_status: Option<String>,
    pub ok: bool,
    pub solscan_url: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct NetworkProofsResponse {
    pub cached_at_unix: u64,
    pub pinned_proofs: Vec<PinnedProof>,
    pub feeds: Vec<ProofFeedGroup>,
    pub recent_transactions: Vec<RecentProofTransaction>,
}

pub fn pinned_mainnet_proofs() -> Vec<PinnedProof> {
    vec![
        PinnedProof {
            id: "infersync_sbfv3",
            label: "InferSync In-VM sBPFv3 Proof (227,770 CUs)",
            category: "InferSync",
            signature: PINNED_INFERSYNC_TX,
            solscan_url: format!("https://solscan.io/tx/{PINNED_INFERSYNC_TX}"),
            detail: "Deterministic Q4_K integer inference verified directly inside Solana sBPFv3 VM (227,770 CUs)",
        },
        PinnedProof {
            id: "ark0001_manifest_finalize",
            label: "Frozen ARK #0001 Manifest Finalize Tx",
            category: "ARK #0001",
            signature: PINNED_ARK0001_FINALIZE_TX,
            solscan_url: format!("https://solscan.io/tx/{PINNED_ARK0001_FINALIZE_TX}"),
            detail: "Immutable on-chain model weight Merkle root finalized for ARK #0001",
        },
    ]
}

async fn fetch_recent_signatures_for_address(
    http: &Client,
    rpc_url: &str,
    address: &str,
    limit: usize,
) -> Result<Vec<ProofTransactionEntry>> {
    let res = rpc_call(
        http,
        rpc_url,
        "getSignaturesForAddress",
        json!([
            address,
            {
                "limit": limit,
                "commitment": "confirmed"
            }
        ]),
    )
    .await?;

    let items = res
        .as_array()
        .ok_or_else(|| anyhow!("unexpected getSignaturesForAddress response shape"))?;

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(signature) = item.get("signature").and_then(Value::as_str) else {
            continue;
        };
        let slot = item.get("slot").and_then(Value::as_u64).unwrap_or(0);
        let block_time = item.get("blockTime").and_then(Value::as_i64);
        let confirmation_status = item
            .get("confirmationStatus")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let ok = item.get("err").map(Value::is_null).unwrap_or(true);
        out.push(ProofTransactionEntry {
            signature: signature.to_string(),
            slot,
            block_time,
            confirmation_status,
            ok,
            solscan_url: format!("https://solscan.io/tx/{signature}"),
        });
    }
    Ok(out)
}

/// Fetches the latest 3 signatures for PropAMM Live Pool, ComputeCourt Program, and Neural Vault,
/// alongside the pinned landmark Solana Mainnet verification proofs.
/// Never logs or returns `rpc_url`.
pub async fn fetch_network_proofs(
    http: &Client,
    rpc_url: Option<&str>,
) -> NetworkProofsResponse {
    const TARGETS: [(&str, &str, &str); 3] = [
        ("propamm_pool", "PropAMM Live Pool", MAINNET_PROPAMM_POOL),
        (
            "compute_court",
            "ComputeCourt Program",
            MAINNET_COMPUTE_COURT_PROGRAM,
        ),
        ("neural_vault", "Neural Vault", MAINNET_NEURAL_VAULT),
    ];

    let (txs_0, txs_1, txs_2) = match rpc_url {
        Some(rpc) => {
            let (r0, r1, r2) = tokio::join!(
                fetch_recent_signatures_for_address(http, rpc, TARGETS[0].2, 3),
                fetch_recent_signatures_for_address(http, rpc, TARGETS[1].2, 3),
                fetch_recent_signatures_for_address(http, rpc, TARGETS[2].2, 3),
            );
            (
                r0.unwrap_or_default(),
                r1.unwrap_or_default(),
                r2.unwrap_or_default(),
            )
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };

    let all_txs = [txs_0, txs_1, txs_2];
    let mut feeds = Vec::with_capacity(3);
    let mut recent_transactions = Vec::with_capacity(9);

    for ((id, label, address), txs) in TARGETS.into_iter().zip(all_txs) {
        for tx in &txs {
            recent_transactions.push(RecentProofTransaction {
                feed_id: id,
                feed_label: label,
                address,
                signature: tx.signature.clone(),
                slot: tx.slot,
                block_time: tx.block_time,
                confirmation_status: tx.confirmation_status.clone(),
                ok: tx.ok,
                solscan_url: tx.solscan_url.clone(),
            });
        }
        feeds.push(ProofFeedGroup {
            id,
            label,
            address,
            solscan_account_url: format!("https://solscan.io/account/{address}"),
            transactions: txs,
        });
    }

    recent_transactions.sort_by(|a, b| {
        b.slot
            .cmp(&a.slot)
            .then_with(|| b.block_time.cmp(&a.block_time))
            .then_with(|| a.signature.cmp(&b.signature))
    });

    NetworkProofsResponse {
        cached_at_unix: now_unix_secs(),
        pinned_proofs: pinned_mainnet_proofs(),
        feeds,
        recent_transactions,
    }
}
