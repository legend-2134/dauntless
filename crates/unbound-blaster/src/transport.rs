use crate::quic_tpu::QuicTpuSender;
use anyhow::{anyhow, bail, Result};
use base64::Engine;
use reqwest::Client;
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_signature::Signature;
use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::net::UdpSocket;

/// Confirmation status returned by `getSignatureStatuses`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TxStatus {
    Pending,
    Confirmed { slot: u64 },
    Failed,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Abstract Solana L1 transport (implemented by production Base64 RPC + TPU and test LiteSVM).
pub trait TxTransport: Send + Sync {
    fn get_latest_blockhash(&self) -> BoxFuture<'_, Result<Hash>>;
    fn get_slot(&self) -> BoxFuture<'_, Result<u64>>;
    fn get_balance(&self, pubkey: &Address) -> BoxFuture<'_, Result<u64>>;
    /// Submits raw `wincode`-serialized `txv1` bytes (encoded as `base64` on RPC).
    fn send_txv1_wire(&self, wire: &[u8]) -> BoxFuture<'_, Result<Signature>>;
    fn get_signature_statuses(&self, sigs: &[Signature]) -> BoxFuture<'_, Result<Vec<TxStatus>>>;
    fn get_leader_schedule_slots(
        &self,
        validator_pubkey: &Address,
    ) -> BoxFuture<'_, Result<Option<(u64, Vec<u64>)>>>;
}

/// Production Solana JSON-RPC (`encoding: "base64"`) with round-robin multi-RPC fan-out
/// (comma-separated `--rpc url1,url2,...`), automatic per-endpoint 429 cooldown, optional UDP TPU,
/// and optional direct Mainnet leader QUIC TPU sender (zero HTTP sendTransaction rate limits).
pub struct RpcTransport {
    rpc_urls: Vec<String>,
    cooldown_ms: Vec<AtomicU64>,
    rr: AtomicUsize,
    client: Client,
    tpu_addr: Option<SocketAddr>,
    quic_tpu: Option<Arc<QuicTpuSender>>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl RpcTransport {
    pub fn new(rpc_url: String, tpu_addr: Option<SocketAddr>) -> Self {
        Self::with_quic_tpu(rpc_url, tpu_addr, None)
    }

    pub fn with_quic_tpu(
        rpc_url: String,
        tpu_addr: Option<SocketAddr>,
        quic_tpu: Option<Arc<QuicTpuSender>>,
    ) -> Self {
        let rpc_urls: Vec<String> = rpc_url
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let rpc_urls = if rpc_urls.is_empty() {
            vec![rpc_url]
        } else {
            rpc_urls
        };
        let cooldown_ms = rpc_urls.iter().map(|_| AtomicU64::new(0)).collect();
        let client = Client::builder()
            .pool_max_idle_per_host(512)
            .build()
            .expect("reqwest client");
        Self {
            rpc_urls,
            cooldown_ms,
            rr: AtomicUsize::new(0),
            client,
            tpu_addr,
            quic_tpu,
        }
    }

    fn next_url_idx(&self) -> usize {
        let n = self.rpc_urls.len();
        if n == 1 {
            return 0;
        }
        let now = now_ms();
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
        for step in 0..n {
            let idx = (start + step) % n;
            if self.cooldown_ms[idx].load(Ordering::Relaxed) <= now {
                return idx;
            }
        }
        start
    }

    async fn rpc_call(&self, method: &str, params: Value) -> Result<Value> {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        });
        let idx = self.next_url_idx();
        let url = &self.rpc_urls[idx];
        let resp = self.client.post(url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if status.as_u16() == 429 {
            self.cooldown_ms[idx].store(now_ms().saturating_add(1_500), Ordering::Relaxed);
            bail!("RPC HTTP 429 (endpoint #{}): {}", idx + 1, text.chars().take(120).collect::<String>());
        }
        if !status.is_success() {
            bail!("RPC HTTP {} (endpoint #{}): {}", status, idx + 1, text.chars().take(160).collect::<String>());
        }
        let val: Value = serde_json::from_str(&text)
            .map_err(|e| anyhow!("RPC {} non-JSON (endpoint #{}): {} | body={}", method, idx + 1, e, text.chars().take(120).collect::<String>()))?;
        if let Some(err) = val.get("error") {
            bail!("RPC {} error (endpoint #{}): {}", method, idx + 1, err);
        }
        val.get("result")
            .cloned()
            .ok_or_else(|| anyhow!("RPC {} missing result field", method))
    }
}

impl TxTransport for RpcTransport {
    fn get_latest_blockhash(&self) -> BoxFuture<'_, Result<Hash>> {
        Box::pin(async move {
            let res = self
                .rpc_call("getLatestBlockhash", json!([{"commitment": "confirmed"}]))
                .await?;
            let bh_str = res["value"]["blockhash"]
                .as_str()
                .ok_or_else(|| anyhow!("missing blockhash in response"))?;
            Hash::from_str(bh_str).map_err(|e| anyhow!("invalid blockhash: {e}"))
        })
    }

    fn get_slot(&self) -> BoxFuture<'_, Result<u64>> {
        Box::pin(async move {
            let res = self
                .rpc_call("getSlot", json!([{"commitment": "processed"}]))
                .await?;
            res.as_u64()
                .ok_or_else(|| anyhow!("invalid slot response: {res}"))
        })
    }

    fn get_balance(&self, pubkey: &Address) -> BoxFuture<'_, Result<u64>> {
        let pk = pubkey.to_string();
        Box::pin(async move {
            let res = self
                .rpc_call("getBalance", json!([pk, {"commitment": "confirmed"}]))
                .await?;
            res["value"]
                .as_u64()
                .ok_or_else(|| anyhow!("invalid balance response: {res}"))
        })
    }

    fn send_txv1_wire(&self, wire: &[u8]) -> BoxFuture<'_, Result<Signature>> {
        let wire_vec = wire.to_vec();
        let quic = self.quic_tpu.clone();
        Box::pin(async move {
            // Direct Mainnet leader QUIC TPU mode: zero HTTP sendTransaction calls, zero 429s
            if let Some(q) = quic {
                if wire_vec.len() < 65 || wire_vec[0] != 0x81 {
                    bail!("direct QUIC TPU expects txv1 (0x81) wire bytes");
                }
                q.send_wire(&wire_vec).await?;
                let sig_bytes: [u8; 64] = wire_vec[wire_vec.len() - 64..]
                    .try_into()
                    .map_err(|_| anyhow!("invalid txv1 trailing signature"))?;
                return Ok(Signature::from(sig_bytes));
            }

            // Optional direct TPU forward (for co-located validator / staked QUIC proxy)
            if let Some(tpu) = self.tpu_addr {
                if let Ok(sock) = UdpSocket::bind("0.0.0.0:0").await {
                    let _ = sock.send_to(&wire_vec, tpu).await;
                }
            }

            // HARD PROTOCOL INVARIANT: MUST use encoding: "base64" (base58 caps at 1,232B)
            let b64 = base64::engine::general_purpose::STANDARD.encode(&wire_vec);
            let res = self
                .rpc_call(
                    "sendTransaction",
                    json!([
                        b64,
                        {
                            "encoding": "base64",
                            "skipPreflight": true,
                            "maxRetries": 0
                        }
                    ]),
                )
                .await?;
            let sig_str = res
                .as_str()
                .ok_or_else(|| anyhow!("invalid signature response: {res}"))?;
            Signature::from_str(sig_str).map_err(|e| anyhow!("invalid signature: {e}"))
        })
    }

    fn get_signature_statuses(&self, sigs: &[Signature]) -> BoxFuture<'_, Result<Vec<TxStatus>>> {
        let sig_strs: Vec<String> = sigs.iter().map(|s| s.to_string()).collect();
        Box::pin(async move {
            let total = sig_strs.len();
            if total == 0 {
                return Ok(Vec::new());
            }
            let batches: Vec<(usize, Vec<String>)> = sig_strs
                .chunks(256)
                .enumerate()
                .map(|(i, b)| (i, b.to_vec()))
                .collect();
            let mut results: Vec<Vec<TxStatus>> = vec![Vec::new(); batches.len()];

            // Run up to 16 getSignatureStatuses batches concurrently across our multi-RPC pool
            let mut futs = Vec::with_capacity(batches.len());
            for (batch_idx, batch) in batches {
                futs.push(async move {
                    let res = self
                        .rpc_call(
                            "getSignatureStatuses",
                            json!([batch, {"searchTransactionHistory": false}]),
                        )
                        .await?;
                    let arr = res["value"]
                        .as_array()
                        .ok_or_else(|| anyhow!("invalid getSignatureStatuses response"))?;
                    let mut sub = Vec::with_capacity(arr.len());
                    for item in arr {
                        if item.is_null() {
                            sub.push(TxStatus::Pending);
                        } else if !item["err"].is_null() {
                            sub.push(TxStatus::Failed);
                        } else {
                            let slot = item["slot"].as_u64().unwrap_or(0);
                            let conf = item["confirmationStatus"].as_str().unwrap_or("");
                            if conf == "confirmed" || conf == "finalized" {
                                sub.push(TxStatus::Confirmed { slot });
                            } else {
                                sub.push(TxStatus::Pending);
                            }
                        }
                    }
                    Ok::<(usize, Vec<TxStatus>), anyhow::Error>((batch_idx, sub))
                });
            }

            // Paced & 429-resilient: never discard good batches because 1 batch got 429!
            let is_public_only = self.rpc_urls.len() == 1
                && self.rpc_urls[0].contains("api.mainnet-beta.solana.com");
            let concurrency = if is_public_only { 1 } else { 2 };
            let pace_ms = if is_public_only { 320 } else { 80 };
            let mut out_batches = Vec::with_capacity(futs.len());
            let mut iter = futs.into_iter();
            loop {
                let chunk: Vec<_> = iter.by_ref().take(concurrency).collect();
                if chunk.is_empty() {
                    break;
                }
                let joined = futures_util::future::join_all(chunk).await;
                for item in joined {
                    if let Ok((idx, sub)) = item {
                        out_batches.push((idx, sub));
                    }
                }
                tokio::time::sleep(std::time::Duration::from_millis(pace_ms)).await;
            }
            for (idx, sub) in out_batches {
                results[idx] = sub;
            }
            // Any batch that transiently 429'd stays Pending (never drops confirmed batches!)
            for (idx, slot_vec) in results.iter_mut().enumerate() {
                if slot_vec.is_empty() {
                    let expected = if (idx + 1) * 256 <= total {
                        256
                    } else {
                        total - idx * 256
                    };
                    *slot_vec = vec![TxStatus::Pending; expected];
                }
            }
            Ok(results.into_iter().flatten().collect())
        })
    }

    fn get_leader_schedule_slots(
        &self,
        validator_pubkey: &Address,
    ) -> BoxFuture<'_, Result<Option<(u64, Vec<u64>)>>> {
        let identity = validator_pubkey.to_string();
        Box::pin(async move {
            let epoch_info = self.rpc_call("getEpochInfo", json!([])).await?;
            let abs_slot = epoch_info["absoluteSlot"].as_u64().unwrap_or(0);
            let slot_index = epoch_info["slotIndex"].as_u64().unwrap_or(0);
            let epoch_start = abs_slot.saturating_sub(slot_index);

            let sched = self
                .rpc_call("getLeaderSchedule", json!([null, {"identity": identity}]))
                .await?;
            if sched.is_null() {
                return Ok(None);
            }
            let map: HashMap<String, Vec<u64>> = serde_json::from_value(sched)?;
            let slots = map
                .into_values()
                .next()
                .unwrap_or_default()
                .into_iter()
                .map(|rel| epoch_start + rel)
                .collect();
            Ok(Some((epoch_start, slots)))
        })
    }
}
