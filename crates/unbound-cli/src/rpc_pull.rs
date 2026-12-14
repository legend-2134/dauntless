use crate::car::extract_chunk_from_txv1_wire;
use anyhow::{anyhow, bail, ensure, Result};
use base64::Engine;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use solana_address::Address;
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use tokio::sync::Semaphore;
use unbound_common::{ManifestState, MerkleProof};

async fn rpc_call(client: &Client, rpc_url: &str, method: &str, params: Value) -> Result<Value> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params,
    });
    let resp = client.post(rpc_url).json(&body).send().await?;
    let status = resp.status();
    let val: Value = resp.json().await?;
    if !status.is_success() {
        bail!("RPC HTTP {}: {}", status, val);
    }
    if let Some(err) = val.get("error") {
        bail!("RPC {} error: {}", method, err);
    }
    val.get("result")
        .cloned()
        .ok_or_else(|| anyhow!("RPC {} missing result", method))
}

/// Fetches a 112-byte `ManifestPDA` account from Solana RPC and returns `(ManifestState, owner_program_id)`.
pub async fn fetch_manifest_pda(
    rpc_url: &str,
    manifest_pda: &Address,
) -> Result<(ManifestState, Address)> {
    let client = Client::new();
    let res = rpc_call(
        &client,
        rpc_url,
        "getAccountInfo",
        json!([
            manifest_pda.to_string(),
            {"encoding": "base64", "commitment": "confirmed"}
        ]),
    )
    .await?;

    let value = &res["value"];
    if value.is_null() {
        bail!("ManifestPDA {} not found on-chain", manifest_pda);
    }
    let owner_str = value["owner"]
        .as_str()
        .ok_or_else(|| anyhow!("missing owner on ManifestPDA account"))?;
    let owner = Address::from_str(owner_str)?;

    let data_b64 = value["data"][0]
        .as_str()
        .ok_or_else(|| anyhow!("missing base64 data on ManifestPDA account"))?;
    let raw = base64::engine::general_purpose::STANDARD.decode(data_b64)?;
    let state = *ManifestState::from_bytes(&raw)?;
    ensure!(
        state.is_frozen(),
        "ManifestPDA {} is NOT frozen (frozen={})",
        manifest_pda,
        state.frozen
    );
    Ok((state, owner))
}

/// Pulls all chunks for `manifest` concurrently via Solana JSON-RPC:
/// 1. Paginates `getSignaturesForAddress(program_id)`
/// 2. Concurrently fetches `getTransaction` with JSON INTEGER `"maxSupportedTransactionVersion": 1`
///    and `"encoding": "base64"`, decoding exclusively via `wincode`.
pub async fn pull_chunks_from_rpc(
    rpc_url: &str,
    program_id: &Address,
    manifest: &ManifestState,
    concurrency: usize,
) -> Result<HashMap<u32, Vec<u8>>> {
    let client = Arc::new(
        Client::builder()
            .pool_max_idle_per_host(concurrency.max(16))
            .build()?,
    );

    // Step 1: Collect candidate signatures via paginated getSignaturesForAddress
    let mut signatures: Vec<String> = Vec::new();
    let mut before: Option<String> = None;
    let start_slot = manifest.start_slot();
    let end_slot = manifest.end_slot();

    loop {
        let mut cfg = json!({
            "limit": 1000,
            "commitment": "confirmed"
        });
        if let Some(ref b) = before {
            cfg["before"] = json!(b);
        }

        let res = rpc_call(
            &client,
            rpc_url,
            "getSignaturesForAddress",
            json!([program_id.to_string(), cfg]),
        )
        .await?;
        let arr = res
            .as_array()
            .ok_or_else(|| anyhow!("invalid getSignaturesForAddress response"))?;
        if arr.is_empty() {
            break;
        }

        let mut oldest_slot_in_page = u64::MAX;
        for entry in arr {
            let slot = entry["slot"].as_u64().unwrap_or(0);
            oldest_slot_in_page = oldest_slot_in_page.min(slot);
            if !entry["err"].is_null() {
                continue;
            }
            // Allow +/- 100 slot slack around recorded window in case of confirmation skew
            if slot >= start_slot.saturating_sub(100) && slot <= end_slot.saturating_add(100) {
                if let Some(sig) = entry["signature"].as_str() {
                    signatures.push(sig.to_string());
                }
            }
        }

        before = arr
            .last()
            .and_then(|e| e["signature"].as_str())
            .map(ToString::to_string);
        if arr.len() < 1000 || oldest_slot_in_page < start_slot.saturating_sub(100) {
            break;
        }
    }

    // Step 2: Concurrently fetch each transaction with integer `"maxSupportedTransactionVersion": 1`
    let sem = Arc::new(Semaphore::new(concurrency.max(1)));
    let model_id = manifest.model_id();
    let program = *program_id;
    let mut handles = Vec::with_capacity(signatures.len());

    for sig in signatures {
        let permit = sem.clone().acquire_owned().await?;
        let client = Arc::clone(&client);
        let url = rpc_url.to_string();
        handles.push(tokio::spawn(async move {
            let _p = permit;
            let res = rpc_call(
                &client,
                &url,
                "getTransaction",
                json!([
                    sig,
                    {
                        "encoding": "base64",
                        "commitment": "confirmed",
                        "maxSupportedTransactionVersion": 1
                    }
                ]),
            )
            .await?;
            if res.is_null() {
                return Ok::<Option<(u32, Vec<u8>)>, anyhow::Error>(None);
            }
            if !res["meta"]["err"].is_null() {
                return Ok(None);
            }
            let tx_b64 = res["transaction"][0]
                .as_str()
                .ok_or_else(|| anyhow!("missing base64 tx in getTransaction result"))?;
            let wire = base64::engine::general_purpose::STANDARD.decode(tx_b64)?;
            Ok(extract_chunk_from_txv1_wire(&wire, Some(&program), model_id))
        }));
    }

    let mut chunks = HashMap::new();
    for h in handles {
        if let Some((idx, payload)) = h.await?? {
            chunks.insert(idx, payload);
        }
    }

    Ok(chunks)
}

#[derive(Deserialize)]
struct PeerChunkResponse {
    chunk_idx: u32,
    payload_b64: String,
    proof: MerkleProof,
}

/// Pulls verified compressed chunks + Merkle proofs from an `unbound-node` Hydra seeder mirror
/// (`GET /v1/chunks/:idx`), verifying EVERY chunk against `manifest.merkle_root()`.
pub async fn pull_chunks_from_peer(
    peer_url: &str,
    manifest: &ManifestState,
    concurrency: usize,
) -> Result<HashMap<u32, Vec<u8>>> {
    let client = Arc::new(Client::new());
    let sem = Arc::new(Semaphore::new(concurrency.max(1)));
    let base = peer_url.trim_end_matches('/').to_string();
    let expected_root = manifest.merkle_root();
    let total = manifest.total_chunks();

    let mut handles = Vec::with_capacity(total as usize);
    for idx in 0..total {
        let permit = sem.clone().acquire_owned().await?;
        let client = Arc::clone(&client);
        let url = format!("{base}/v1/chunks/{idx}");
        handles.push(tokio::spawn(async move {
            let _p = permit;
            let resp = client.get(&url).send().await?;
            if !resp.status().is_success() {
                bail!("peer {} returned HTTP {}", url, resp.status());
            }
            let item: PeerChunkResponse = resp.json().await?;
            ensure!(
                item.chunk_idx == idx,
                "peer returned chunk_idx {} for requested {}",
                item.chunk_idx,
                idx
            );
            let payload = base64::engine::general_purpose::STANDARD.decode(&item.payload_b64)?;
            ensure!(
                item.proof.verify(&payload, &expected_root),
                "Merkle proof verification FAILED for peer chunk {}",
                idx
            );
            Ok::<(u32, Vec<u8>), anyhow::Error>((idx, payload))
        }));
    }

    let mut chunks = HashMap::with_capacity(total as usize);
    for h in handles {
        let (idx, data) = h.await??;
        chunks.insert(idx, data);
    }
    Ok(chunks)
}

/// Fetches raw `wincode` wire bytes of a single transaction via `getTransaction`
/// (`"maxSupportedTransactionVersion": 1`, `"encoding": "base64"`).
pub async fn fetch_single_tx_wire(rpc_url: &str, signature: &str) -> Result<Vec<u8>> {
    let client = Client::new();
    let res = rpc_call(
        &client,
        rpc_url,
        "getTransaction",
        json!([
            signature,
            {
                "encoding": "base64",
                "commitment": "confirmed",
                "maxSupportedTransactionVersion": 1
            }
        ]),
    )
    .await?;
    if res.is_null() {
        bail!("transaction {} not found", signature);
    }
    let tx_b64 = res["transaction"][0]
        .as_str()
        .ok_or_else(|| anyhow!("missing base64 transaction data"))?;
    let wire = base64::engine::general_purpose::STANDARD.decode(tx_b64)?;
    Ok(wire)
}
