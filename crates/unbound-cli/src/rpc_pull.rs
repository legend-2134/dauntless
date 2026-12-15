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


/// Redacts credentials, path tokens, and query strings from an RPC URL before logging or errors.
pub fn sanitize_rpc_url(url: &str) -> String {
    let trimmed = url.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://") {
        let authority = rest.split("/").next().unwrap_or("");
        let host = authority.rsplit("@").next().unwrap_or(authority);
        format!("{scheme}://{host}/***")
    } else {
        "<redacted-rpc>".to_string()
    }
}

/// Fetches a frozen `ManifestPDA` trying each configured RPC endpoint in order.
pub async fn fetch_manifest_pda_multi(
    rpc_urls: &[String],
    manifest_pda: &Address,
) -> Result<(ManifestState, Address)> {
    ensure!(!rpc_urls.is_empty(), "at least one --rpc URL is required");
    let mut last_err = None;
    for url in rpc_urls {
        match fetch_manifest_pda(url, manifest_pda).await {
            Ok(v) => return Ok(v),
            Err(e) => {
                tracing::warn!(
                    rpc = %sanitize_rpc_url(url),
                    error = %e,
                    "ManifestPDA fetch attempt failed; trying next RPC"
                );
                last_err = Some(e);
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow!("failed to fetch ManifestPDA")))
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StreamingPullStats {
    pub rpc_endpoints_used: usize,
    pub discovery_mode: String,
    pub start_slot: u64,
    pub end_slot: u64,
    pub expanded_min_slot: u64,
    pub expanded_max_slot: u64,
    pub blocks_listed: u64,
    pub blocks_fetched: u64,
    pub blocks_skipped: u64,
    pub chunks_found: u32,
    pub total_chunks: u32,
    pub duplicate_chunks_skipped: u64,
    pub conflict_chunks: u64,
    pub retries: u64,
    pub elapsed_secs: f64,
}

#[derive(Deserialize)]
struct RpcBlockResponse {
    result: Option<BlockResult>,
    error: Option<RpcErrorObj>,
}

#[derive(Deserialize)]
struct RpcErrorObj {
    code: i64,
    message: String,
}

#[derive(Deserialize)]
struct BlockResult {
    #[serde(default)]
    transactions: Vec<BlockTx>,
}

#[derive(Deserialize)]
struct BlockTx {
    transaction: (String, String),
    meta: Option<BlockTxMeta>,
}

#[derive(Deserialize)]
struct BlockTxMeta {
    err: Option<Value>,
}

async fn fetch_confirmed_slots_range(
    client: &Client,
    rpc_urls: &[String],
    start_slot: u64,
    end_slot: u64,
) -> Result<Vec<u64>> {
    if start_slot > end_slot {
        return Ok(Vec::new());
    }
    let mut all_slots = Vec::new();
    const WINDOW: u64 = 200_000;
    let mut cur = start_slot;
    while cur <= end_slot {
        let win_end = (cur + WINDOW - 1).min(end_slot);
        let mut fetched = None;
        let mut last_err = String::new();
        for attempt in 0..10usize {
            let url = &rpc_urls[attempt % rpc_urls.len()];
            match rpc_call(
                client,
                url,
                "getBlocks",
                json!([cur, win_end, {"commitment": "confirmed"}]),
            )
            .await
            {
                Ok(val) => {
                    let arr = val
                        .as_array()
                        .ok_or_else(|| anyhow!("invalid getBlocks response"))?;
                    let slots: Vec<u64> = arr.iter().filter_map(|v| v.as_u64()).collect();
                    fetched = Some(slots);
                    break;
                }
                Err(e) => {
                    last_err = format!("{} ({})", sanitize_rpc_url(url), e);
                    tokio::time::sleep(std::time::Duration::from_millis(250 * (attempt as u64 + 1)))
                        .await;
                }
            }
        }
        let slots = fetched
            .ok_or_else(|| anyhow!("getBlocks({cur}..={win_end}) failed: {last_err}"))?;
        all_slots.extend(slots);
        cur = win_end.saturating_add(1);
    }
    Ok(all_slots)
}

#[inline]
fn expected_chunk_len(chunk_idx: u32, total_chunks: u32, archive_bytes: u64) -> usize {
    let chunk_size = unbound_common::MAX_CHUNK_PAYLOAD as u64;
    if chunk_idx + 1 < total_chunks {
        unbound_common::MAX_CHUNK_PAYLOAD
    } else {
        archive_bytes.saturating_sub(chunk_idx as u64 * chunk_size) as usize
    }
}

/// Streams all `txv1` weight chunks directly from Solana Mainnet ledger blocks
/// (`getBlock` with JSON integer `"maxSupportedTransactionVersion": 1` and `"encoding": "base64"`),
/// computing domain-separated cloaked Merkle leaf hashes in RAM (~167 MB for 5.23M chunks),
/// uncloaking each chunk in-place with `ManifestPDA.cloak_key()`, and writing the uncloaked
/// `UNB1` archive directly to `archive_path` via `pwrite` (`write_all_at`).
///
/// For sparse slot windows (average `< 30` chunks/slot, e.g. ARK #0002), pipelines active-slot
/// discovery via `getSignaturesForAddress(program_id)` directly into the `getBlock` worker pool,
/// skipping ~80-85% empty slots while falling back to full `getBlocks` scanning if any chunk
/// remains missing. For dense slot windows (e.g. ARK #0001 at ~196 chunks/slot), scans all
/// confirmed slots via `getBlocks` directly.
pub async fn pull_chunks_from_rpc_blocks_to_file(
    rpc_urls: &[String],
    program_id: &Address,
    manifest: &ManifestState,
    archive_path: &std::path::Path,
    concurrency: usize,
) -> Result<(Vec<[u8; 32]>, StreamingPullStats)> {
    use std::collections::HashSet;
    use std::fs::OpenOptions;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    use unbound_common::{cloak_chunk_in_place, hash_leaf, MAX_CHUNK_PAYLOAD, TXV1_PREFIX_BYTE};

    ensure!(!rpc_urls.is_empty(), "at least one --rpc URL is required");
    ensure!(manifest.is_frozen(), "manifest must be frozen");

    let total_chunks = manifest.total_chunks();
    let archive_bytes = manifest.archive_bytes();
    ensure!(total_chunks > 0, "manifest total_chunks must be > 0");

    let archive_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(archive_path)?;
    archive_file.set_len(archive_bytes)?;
    let archive_file = Arc::new(archive_file);

    let workers = concurrency.max(1);
    let client = Arc::new(
        Client::builder()
            .gzip(true)
            .timeout(Duration::from_secs(180))
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(workers.max(32))
            .build()?,
    );

    let start_instant = Instant::now();
    let start_slot = manifest.start_slot();
    let end_slot = manifest.end_slot();
    let slot_span = end_slot.saturating_sub(start_slot).saturating_add(1);
    let model_id = manifest.model_id();
    let cloak_key = manifest.cloak_key();
    let program = *program_id;
    let urls = Arc::new(rpc_urls.to_vec());

    // Heuristic: sparse window (< 30 chunks/slot avg) benefits massively from pipelined
    // active-slot discovery via getSignaturesForAddress; dense windows scan getBlocks directly.
    let use_sparse_sig_filter = (total_chunks as u64) < slot_span.saturating_mul(30);
    let discovery_mode = if use_sparse_sig_filter {
        "pipelined_signatures_active_slots_to_getBlock_txv1".to_string()
    } else {
        "direct_getBlocks_to_getBlock_txv1".to_string()
    };

    struct SharedChunkState {
        leaves: Vec<[u8; 32]>,
        seen: Vec<bool>,
    }

    let shared = Arc::new(Mutex::new(SharedChunkState {
        leaves: vec![[0u8; 32]; total_chunks as usize],
        seen: vec![false; total_chunks as usize],
    }));

    let seen_count = Arc::new(AtomicU32::new(0));
    let blocks_listed = Arc::new(AtomicU64::new(0));
    let blocks_fetched = Arc::new(AtomicU64::new(0));
    let blocks_skipped = Arc::new(AtomicU64::new(0));
    let duplicates = Arc::new(AtomicU64::new(0));
    let conflicts = Arc::new(AtomicU64::new(0));
    let retries = Arc::new(AtomicU64::new(0));
    let last_log_ms = Arc::new(AtomicU64::new(0));
    let mut expanded_min_slot = start_slot;
    let mut expanded_max_slot = end_slot;
    let scanned_slots = Arc::new(Mutex::new(HashSet::<u64>::new()));

    // Helper closure-style async runner that processes slots pushed onto an unbounded/bounded channel
    async fn run_slot_workers(
        rx: Arc<tokio::sync::Mutex<tokio::sync::mpsc::Receiver<(usize, u64)>>>,
        workers: usize,
        client: Arc<Client>,
        urls: Arc<Vec<String>>,
        shared: Arc<Mutex<SharedChunkState>>,
        archive_file: Arc<std::fs::File>,
        program: Address,
        model_id: u16,
        total_chunks: u32,
        archive_bytes: u64,
        cloak_key: [u8; 32],
        seen_count: Arc<AtomicU32>,
        blocks_listed: Arc<AtomicU64>,
        blocks_fetched: Arc<AtomicU64>,
        blocks_skipped: Arc<AtomicU64>,
        duplicates: Arc<AtomicU64>,
        conflicts: Arc<AtomicU64>,
        retries: Arc<AtomicU64>,
        last_log_ms: Arc<AtomicU64>,
        start_instant: Instant,
    ) -> Result<()> {
        let mut handles = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let rx = Arc::clone(&rx);
            let client = Arc::clone(&client);
            let urls = Arc::clone(&urls);
            let shared = Arc::clone(&shared);
            let archive_file = Arc::clone(&archive_file);
            let seen_count = Arc::clone(&seen_count);
            let blocks_listed = Arc::clone(&blocks_listed);
            let blocks_fetched = Arc::clone(&blocks_fetched);
            let blocks_skipped = Arc::clone(&blocks_skipped);
            let duplicates = Arc::clone(&duplicates);
            let conflicts = Arc::clone(&conflicts);
            let retries = Arc::clone(&retries);
            let last_log_ms = Arc::clone(&last_log_ms);

            handles.push(tokio::spawn(async move {
                loop {
                    if seen_count.load(Ordering::Relaxed) >= total_chunks {
                        return Ok::<(), anyhow::Error>(());
                    }
                    let next = {
                        let mut guard = rx.lock().await;
                        guard.recv().await
                    };
                    let Some((seq, slot)) = next else {
                        return Ok(());
                    };
                    if seen_count.load(Ordering::Relaxed) >= total_chunks {
                        return Ok(());
                    }

                    let body = json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "getBlock",
                        "params": [
                            slot,
                            {
                                "encoding": "base64",
                                "transactionDetails": "full",
                                "rewards": false,
                                "commitment": "confirmed",
                                "maxSupportedTransactionVersion": 1
                            }
                        ]
                    });

                    let mut block_opt: Option<BlockResult> = None;
                    let mut last_err = String::new();
                    const MAX_ATTEMPTS: usize = 16;
                    for attempt in 0..MAX_ATTEMPTS {
                        let url = &urls[(seq + worker_id + attempt) % urls.len()];
                        match client.post(url).json(&body).send().await {
                            Ok(resp) => {
                                let status = resp.status();
                                if status.as_u16() == 429 || status.is_server_error() {
                                    retries.fetch_add(1, Ordering::Relaxed);
                                    last_err = format!(
                                        "{} HTTP {}",
                                        sanitize_rpc_url(url),
                                        status.as_u16()
                                    );
                                    let backoff_ms = (200u64 << attempt.min(5)).min(5000);
                                    tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                                    continue;
                                }
                                if !status.is_success() {
                                    retries.fetch_add(1, Ordering::Relaxed);
                                    last_err = format!(
                                        "{} HTTP {}",
                                        sanitize_rpc_url(url),
                                        status.as_u16()
                                    );
                                    tokio::time::sleep(Duration::from_millis(500)).await;
                                    continue;
                                }
                                match resp.bytes().await {
                                    Ok(bytes) => {
                                        match serde_json::from_slice::<RpcBlockResponse>(&bytes) {
                                            Ok(parsed) => {
                                                if let Some(err) = parsed.error {
                                                    if err.code == -32007 || err.code == -32009 {
                                                        blocks_skipped
                                                            .fetch_add(1, Ordering::Relaxed);
                                                        block_opt = None;
                                                        last_err.clear();
                                                        break;
                                                    }
                                                    retries.fetch_add(1, Ordering::Relaxed);
                                                    last_err = format!(
                                                        "{} RPC err {}: {}",
                                                        sanitize_rpc_url(url),
                                                        err.code,
                                                        err.message
                                                    );
                                                    let backoff_ms =
                                                        (250u64 << attempt.min(4)).min(4000);
                                                    tokio::time::sleep(Duration::from_millis(
                                                        backoff_ms,
                                                    ))
                                                    .await;
                                                    continue;
                                                }
                                                block_opt = parsed.result;
                                                last_err.clear();
                                                break;
                                            }
                                            Err(e) => {
                                                retries.fetch_add(1, Ordering::Relaxed);
                                                last_err = format!(
                                                    "{} JSON decode: {e}",
                                                    sanitize_rpc_url(url)
                                                );
                                                tokio::time::sleep(Duration::from_millis(300))
                                                    .await;
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        retries.fetch_add(1, Ordering::Relaxed);
                                        last_err = format!(
                                            "{} body read: {e}",
                                            sanitize_rpc_url(url)
                                        );
                                        tokio::time::sleep(Duration::from_millis(300)).await;
                                    }
                                }
                            }
                            Err(e) => {
                                retries.fetch_add(1, Ordering::Relaxed);
                                last_err = format!("{} net err: {e}", sanitize_rpc_url(url));
                                let backoff_ms = (250u64 << attempt.min(4)).min(4000);
                                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                            }
                        }
                    }

                    if !last_err.is_empty() {
                        bail!(
                            "failed to fetch block {slot} after {MAX_ATTEMPTS} attempts: {last_err}"
                        );
                    }

                    if let Some(block) = block_opt {
                        blocks_fetched.fetch_add(1, Ordering::Relaxed);
                        for tx in block.transactions {
                            let ok = tx.meta.as_ref().map(|m| m.err.is_none()).unwrap_or(false);
                            if !ok {
                                continue;
                            }
                            let Ok(wire) = base64::engine::general_purpose::STANDARD
                                .decode(&tx.transaction.0)
                            else {
                                continue;
                            };
                            if wire.first() != Some(&TXV1_PREFIX_BYTE) {
                                continue;
                            }
                            let Some((chunk_idx, mut payload)) =
                                extract_chunk_from_txv1_wire(&wire, Some(&program), model_id)
                            else {
                                continue;
                            };
                            if chunk_idx >= total_chunks {
                                continue;
                            }
                            let exp_len =
                                expected_chunk_len(chunk_idx, total_chunks, archive_bytes);
                            if payload.len() != exp_len {
                                continue;
                            }

                            let leaf = hash_leaf(chunk_idx, &payload);
                            let should_write = {
                                let mut guard = shared.lock().unwrap();
                                let idx_u = chunk_idx as usize;
                                if guard.seen[idx_u] {
                                    if guard.leaves[idx_u] == leaf {
                                        duplicates.fetch_add(1, Ordering::Relaxed);
                                    } else {
                                        conflicts.fetch_add(1, Ordering::Relaxed);
                                        tracing::warn!(
                                            chunk_idx,
                                            slot,
                                            "conflicting duplicate chunk hash ignored"
                                        );
                                    }
                                    false
                                } else {
                                    guard.seen[idx_u] = true;
                                    guard.leaves[idx_u] = leaf;
                                    seen_count.fetch_add(1, Ordering::Relaxed);
                                    true
                                }
                            };

                            if should_write {
                                cloak_chunk_in_place(&cloak_key, chunk_idx, &mut payload);
                                let offset = chunk_idx as u64 * MAX_CHUNK_PAYLOAD as u64;
                                archive_file.write_all_at(&payload, offset)?;
                            }
                        }
                    }

                    let elapsed_ms = start_instant.elapsed().as_millis() as u64;
                    let prev_ms = last_log_ms.load(Ordering::Relaxed);
                    if elapsed_ms >= prev_ms + 5000
                        && last_log_ms
                            .compare_exchange(
                                prev_ms,
                                elapsed_ms,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            )
                            .is_ok()
                    {
                        let bf = blocks_fetched.load(Ordering::Relaxed);
                        let bl = blocks_listed.load(Ordering::Relaxed);
                        let cf = seen_count.load(Ordering::Relaxed);
                        let ret = retries.load(Ordering::Relaxed);
                        let secs = (elapsed_ms as f64 / 1000.0).max(0.001);
                        let bps = bf as f64 / secs;
                        let pct = (cf as f64 / total_chunks as f64) * 100.0;
                        tracing::info!(
                            blocks_fetched = bf,
                            blocks_discovered = bl,
                            blocks_per_sec = format_args!("{bps:.1}"),
                            chunks = cf,
                            total_chunks,
                            pct = format_args!("{pct:.2}%"),
                            retries = ret,
                            elapsed_secs = format_args!("{secs:.0}"),
                            "pull progress"
                        );
                    }
                }
            }));
        }

        for h in handles {
            h.await??;
        }
        Ok(())
    }

    // Phase 1: Sparse active-slot pipelining via getSignaturesForAddress (skips empty slots!)
    if use_sparse_sig_filter {
        tracing::info!(
            model_id,
            start_slot,
            end_slot,
            slot_span,
            total_chunks,
            rpc_endpoints = urls.len(),
            concurrency = workers,
            "sparse slot window detected; pipelining active slots from getSignaturesForAddress -> getBlock (txv1)"
        );

        let (tx, rx) = tokio::sync::mpsc::channel::<(usize, u64)>(2048);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));

        let sig_client = Arc::clone(&client);
        let sig_urls = Arc::clone(&urls);
        let sig_scanned = Arc::clone(&scanned_slots);
        let sig_listed = Arc::clone(&blocks_listed);
        let sig_seen_count = Arc::clone(&seen_count);
        let sig_min_slot = start_slot.saturating_sub(200);
        let sig_max_slot = end_slot.saturating_add(200);

        let producer = tokio::spawn(async move {
            let mut before: Option<String> = None;
            let mut seq: usize = 0;
            let mut page: usize = 0;
            loop {
                if sig_seen_count.load(Ordering::Relaxed) >= total_chunks {
                    break;
                }
                let mut cfg = json!({
                    "limit": 1000,
                    "commitment": "confirmed"
                });
                if let Some(ref b) = before {
                    cfg["before"] = json!(b);
                }

                let mut arr_opt = None;
                let mut last_err = String::new();
                for attempt in 0..12usize {
                    let url = &sig_urls[(page + attempt) % sig_urls.len()];
                    match rpc_call(
                        &sig_client,
                        url,
                        "getSignaturesForAddress",
                        json!([program.to_string(), cfg]),
                    )
                    .await
                    {
                        Ok(val) => {
                            if let Some(arr) = val.as_array() {
                                arr_opt = Some(arr.clone());
                                break;
                            }
                            last_err = format!("{}: non-array response", sanitize_rpc_url(url));
                        }
                        Err(e) => {
                            last_err = format!("{}: {e}", sanitize_rpc_url(url));
                            tokio::time::sleep(Duration::from_millis(250 * (attempt as u64 + 1)))
                                .await;
                        }
                    }
                }
                let arr = arr_opt.ok_or_else(|| {
                    anyhow!("getSignaturesForAddress page {page} failed: {last_err}")
                })?;
                if arr.is_empty() {
                    break;
                }

                let mut oldest_slot = u64::MAX;
                let mut new_slots = Vec::new();
                for entry in &arr {
                    let slot = entry["slot"].as_u64().unwrap_or(0);
                    oldest_slot = oldest_slot.min(slot);
                    if !entry["err"].is_null() {
                        continue;
                    }
                    if slot >= sig_min_slot && slot <= sig_max_slot {
                        let mut guard = sig_scanned.lock().unwrap();
                        if guard.insert(slot) {
                            new_slots.push(slot);
                        }
                    }
                }

                for slot in new_slots {
                    sig_listed.fetch_add(1, Ordering::Relaxed);
                    if tx.send((seq, slot)).await.is_err() {
                        return Ok::<(), anyhow::Error>(());
                    }
                    seq += 1;
                }

                before = arr
                    .last()
                    .and_then(|e| e["signature"].as_str())
                    .map(ToString::to_string);
                page += 1;

                if arr.len() < 1000 || oldest_slot < sig_min_slot {
                    break;
                }
            }
            tracing::info!(
                pages = page,
                active_slots = sig_listed.load(Ordering::Relaxed),
                "finished active-slot discovery via getSignaturesForAddress"
            );
            Ok(())
        });

        let workers_fut = run_slot_workers(
            rx,
            workers,
            Arc::clone(&client),
            Arc::clone(&urls),
            Arc::clone(&shared),
            Arc::clone(&archive_file),
            program,
            model_id,
            total_chunks,
            archive_bytes,
            cloak_key,
            Arc::clone(&seen_count),
            Arc::clone(&blocks_listed),
            Arc::clone(&blocks_fetched),
            Arc::clone(&blocks_skipped),
            Arc::clone(&duplicates),
            Arc::clone(&conflicts),
            Arc::clone(&retries),
            Arc::clone(&last_log_ms),
            start_instant,
        );

        let (p_res, w_res) = tokio::join!(producer, workers_fut);
        p_res??;
        w_res?;
    }

    // Phase 2: Direct getBlocks scan (primary path for dense windows, automatic fallback for any
    // remaining missing chunks after sparse discovery + outward slack expansion).
    let windows: Vec<(u64, u64)> = vec![
        (start_slot, end_slot),
        (start_slot.saturating_sub(500), start_slot.saturating_sub(1)),
        (end_slot.saturating_add(1), end_slot.saturating_add(500)),
        (start_slot.saturating_sub(2500), start_slot.saturating_sub(501)),
        (end_slot.saturating_add(501), end_slot.saturating_add(2500)),
    ];

    for (win_idx, (w_start, w_end)) in windows.into_iter().enumerate() {
        if seen_count.load(Ordering::Relaxed) >= total_chunks {
            break;
        }
        if w_start > w_end {
            continue;
        }
        if win_idx > 0 || use_sparse_sig_filter {
            let missing = total_chunks.saturating_sub(seen_count.load(Ordering::Relaxed));
            tracing::info!(
                missing,
                w_start,
                w_end,
                "scanning getBlocks window for remaining chunks"
            );
            expanded_min_slot = expanded_min_slot.min(w_start);
            expanded_max_slot = expanded_max_slot.max(w_end);
        }

        let raw_slots = fetch_confirmed_slots_range(&client, &urls, w_start, w_end).await?;
        let slots: Vec<u64> = {
            let mut guard = scanned_slots.lock().unwrap();
            raw_slots
                .into_iter()
                .filter(|s| guard.insert(*s))
                .collect()
        };
        if slots.is_empty() {
            continue;
        }
        blocks_listed.fetch_add(slots.len() as u64, Ordering::Relaxed);
        tracing::info!(
            model_id,
            slot_start = w_start,
            slot_end = w_end,
            confirmed_blocks = slots.len(),
            rpc_endpoints = urls.len(),
            concurrency = workers,
            "scanning confirmed Solana Mainnet blocks (txv1 / maxSupportedTransactionVersion=1)"
        );

        let (tx, rx) = tokio::sync::mpsc::channel::<(usize, u64)>(2048);
        let rx = Arc::new(tokio::sync::Mutex::new(rx));
        let producer = tokio::spawn(async move {
            for (seq, slot) in slots.into_iter().enumerate() {
                if tx.send((seq, slot)).await.is_err() {
                    break;
                }
            }
        });

        let w_res = run_slot_workers(
            rx,
            workers,
            Arc::clone(&client),
            Arc::clone(&urls),
            Arc::clone(&shared),
            Arc::clone(&archive_file),
            program,
            model_id,
            total_chunks,
            archive_bytes,
            cloak_key,
            Arc::clone(&seen_count),
            Arc::clone(&blocks_listed),
            Arc::clone(&blocks_fetched),
            Arc::clone(&blocks_skipped),
            Arc::clone(&duplicates),
            Arc::clone(&conflicts),
            Arc::clone(&retries),
            Arc::clone(&last_log_ms),
            start_instant,
        )
        .await;
        let _ = producer.await;
        w_res?;
    }

    archive_file.sync_all()?;

    let final_seen = seen_count.load(Ordering::Relaxed);
    let guard = Arc::try_unwrap(shared)
        .map_err(|_| anyhow!("internal lock reference still alive"))?
        .into_inner()
        .unwrap();

    if final_seen != total_chunks {
        let missing: Vec<u32> = guard
            .seen
            .iter()
            .enumerate()
            .filter_map(|(idx, &s)| if !s { Some(idx as u32) } else { None })
            .take(10)
            .collect();
        bail!(
            "missing {} of {} chunks after scanning slots {}..={} (first missing: {:?})",
            total_chunks - final_seen,
            total_chunks,
            expanded_min_slot,
            expanded_max_slot,
            missing
        );
    }

    let stats = StreamingPullStats {
        rpc_endpoints_used: urls.len(),
        discovery_mode,
        start_slot,
        end_slot,
        expanded_min_slot,
        expanded_max_slot,
        blocks_listed: blocks_listed.load(Ordering::Relaxed),
        blocks_fetched: blocks_fetched.load(Ordering::Relaxed),
        blocks_skipped: blocks_skipped.load(Ordering::Relaxed),
        chunks_found: final_seen,
        total_chunks,
        duplicate_chunks_skipped: duplicates.load(Ordering::Relaxed),
        conflict_chunks: conflicts.load(Ordering::Relaxed),
        retries: retries.load(Ordering::Relaxed),
        elapsed_secs: start_instant.elapsed().as_secs_f64(),
    };

    Ok((guard.leaves, stats))
}
