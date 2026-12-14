use crate::bitmap::CompletedBitmap;
use crate::transport::{TxStatus, TxTransport};
use crate::txv1::{
    compile_batch_fund_txv1, compile_chunk_txv1_with_cu, compile_finalize_txv1, compile_sweep_txv1,
};
use crate::wallets::{derive_manifest_pda, wallet_for_chunk};
use anyhow::{anyhow, ensure, Result};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signature::Signature;
use solana_signer::Signer;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};
use unbound_common::{FinalizeManifestPayload, DEFAULT_COMPUTE_UNIT_LIMIT};

/// Token-bucket rate limiter controlling max TPS dispatched to Solana L1.
pub struct TokenBucket {
    rate_per_sec: f64,
    capacity: f64,
    state: Mutex<(f64, Instant)>,
}

impl TokenBucket {
    pub fn new(tps: f64) -> Self {
        let rate = tps.max(1.0);
        let cap = (rate * 0.25).clamp(1.0, 512.0);
        Self {
            rate_per_sec: rate,
            capacity: cap,
            state: Mutex::new((cap, Instant::now())),
        }
    }

    pub async fn acquire(&self) {
        loop {
            let wait = {
                let mut guard = self.state.lock().await;
                let now = Instant::now();
                let elapsed = now.duration_since(guard.1).as_secs_f64();
                guard.0 = (guard.0 + elapsed * self.rate_per_sec).min(self.capacity);
                guard.1 = now;
                if guard.0 >= 1.0 {
                    guard.0 -= 1.0;
                    None
                } else {
                    let needed = (1.0 - guard.0) / self.rate_per_sec;
                    Some(Duration::from_secs_f64(needed.max(0.001)))
                }
            };
            match wait {
                None => return,
                Some(d) => tokio::time::sleep(d).await,
            }
        }
    }
}

/// Optional leader-slot sniper: restricts transaction dispatch to partner validator leader windows.
pub struct LeaderSniper {
    validator: Address,
    slots: RwLock<Vec<u64>>,
    lookahead_slots: u64,
}

impl LeaderSniper {
    pub fn new(validator: Address, lookahead_slots: u64) -> Self {
        Self {
            validator,
            slots: RwLock::new(Vec::new()),
            lookahead_slots,
        }
    }

    pub async fn refresh(&self, transport: &dyn TxTransport) -> Result<()> {
        if let Some((_epoch_start, mut list)) =
            transport.get_leader_schedule_slots(&self.validator).await?
        {
            list.sort_unstable();
            *self.slots.write().await = list;
        }
        Ok(())
    }

    pub async fn wait_for_leader_window(&self, transport: &dyn TxTransport) -> Result<()> {
        loop {
            let cur_slot = transport.get_slot().await?;
            let in_window = {
                let slots = self.slots.read().await;
                slots
                    .iter()
                    .any(|&s| cur_slot <= s && s.saturating_sub(cur_slot) <= self.lookahead_slots)
            };
            if in_window {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlasterConfig {
    pub program_id: Address,
    pub model_id: u16,
    pub bitmap_path: PathBuf,
    pub tps: f64,
    pub cu_limit: u32,
    pub priority_microlamports: Option<u64>,
    pub leader_validator: Option<Address>,
    pub blockhash_refresh_interval: Duration,
    pub reconcile_interval: Duration,
    pub tx_expiry_timeout: Duration,
    pub max_in_flight: usize,
    pub max_rounds: usize,
    pub shard_id: usize,
    pub shard_count: usize,
}

impl BlasterConfig {
    pub fn production(program_id: Address, model_id: u16, bitmap_path: PathBuf) -> Self {
        Self {
            program_id,
            model_id,
            bitmap_path,
            tps: 1000.0,
            cu_limit: DEFAULT_COMPUTE_UNIT_LIMIT,
            priority_microlamports: None,
            leader_validator: None,
            blockhash_refresh_interval: Duration::from_secs(8),
            reconcile_interval: Duration::from_secs(8),
            tx_expiry_timeout: Duration::from_secs(45),
            max_in_flight: 12288,
            max_rounds: 10_000_000,
            shard_id: 0,
            shard_count: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlastReport {
    pub total_chunks: u32,
    pub resumed_completed: u32,
    pub newly_inscribed: u32,
    pub retries: u32,
    pub start_slot: u64,
    pub end_slot: u64,
}

#[derive(Clone, Debug)]
struct InFlightEntry {
    sig: Signature,
    sent_at: Instant,
}

/// Funds `wallets` from `master` using batched `txv1` system transfers.
pub async fn fund_ephemeral_wallets(
    transport: &dyn TxTransport,
    master: &Keypair,
    wallets: &[Keypair],
    lamports_each: u64,
) -> Result<Vec<Signature>> {
    ensure!(!wallets.is_empty(), "wallets cannot be empty");
    let mut sigs = Vec::new();
    for batch in wallets.chunks(16) {
        let bh = transport.get_latest_blockhash().await?;
        let recipients: Vec<(Address, u64)> =
            batch.iter().map(|w| (w.pubkey(), lamports_each)).collect();
        let compiled = compile_batch_fund_txv1(master, &recipients, bh)?;
        let sig = transport.send_txv1_wire(&compiled.wire).await?;
        sigs.push(sig);
    }
    Ok(sigs)
}

/// Reclaims all leftover lamports (minus 5,000-lamport base tx fee) from every ephemeral wallet back to `treasury`.
pub async fn sweep_ephemeral_wallets(
    transport: &dyn TxTransport,
    wallets: &[Keypair],
    treasury: &Address,
) -> Result<(u64, usize)> {
    const BASE_FEE: u64 = 5_000;
    let mut total_reclaimed = 0u64;
    let mut swept_count = 0usize;

    let bh = transport.get_latest_blockhash().await?;
    for w in wallets {
        let bal = transport.get_balance(&w.pubkey()).await?;
        if bal > BASE_FEE {
            let sweep_amt = bal - BASE_FEE;
            let compiled = compile_sweep_txv1(w, treasury, sweep_amt, bh)?;
            transport.send_txv1_wire(&compiled.wire).await?;
            total_reclaimed = total_reclaimed.saturating_add(sweep_amt);
            swept_count += 1;
        }
    }
    Ok((total_reclaimed, swept_count))
}

/// Sends `0x01` (`FinalizeManifest`) to permanently freeze the on-chain `ManifestPDA`
/// and publish the ChaCha20 `cloak_key` reveal.
#[allow(clippy::too_many_arguments)]
pub async fn send_finalize_manifest(
    transport: &dyn TxTransport,
    authority: &Keypair,
    program_id: &Address,
    model_id: u16,
    total_chunks: u32,
    archive_bytes: u64,
    start_slot: u64,
    end_slot: u64,
    merkle_root: [u8; 32],
    gguf_sha256: [u8; 32],
    cloak_key: [u8; 32],
) -> Result<(Address, Signature)> {
    let (pda, bump) = derive_manifest_pda(program_id, model_id);
    let payload = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks,
        archive_bytes,
        start_slot,
        end_slot,
        merkle_root,
        gguf_sha256,
        cloak_key,
    };
    let bh = transport.get_latest_blockhash().await?;
    let compiled = compile_finalize_txv1(authority, program_id, &pda, &payload, bh, None)?;
    let sig = transport.send_txv1_wire(&compiled.wire).await?;
    for _ in 0..80 {
        let statuses = transport.get_signature_statuses(&[sig]).await?;
        match statuses.first() {
            Some(TxStatus::Confirmed { .. }) => return Ok((pda, sig)),
            Some(TxStatus::Failed) => {
                return Err(anyhow!("FinalizeManifest tx {sig} failed on-chain"));
            }
            _ => tokio::time::sleep(Duration::from_millis(250)).await,
        }
    }
    Err(anyhow!(
        "FinalizeManifest tx {sig} was not confirmed within 20 seconds"
    ))
}

/// Runs the crash-resilient parallel `txv1` inscription loop across `wallets` (`chunk_idx % N_WALLETS`),
/// backed by `completed.bitmap`, a 2s background blockhash refresher, token-bucket rate limiter,
/// optional leader sniper, and `getSignatureStatuses` reconciler with automatic re-signing.
pub async fn run_blast(
    transport: Arc<dyn TxTransport>,
    wallets: &[Keypair],
    chunks: &[Vec<u8>],
    cfg: &BlasterConfig,
) -> Result<BlastReport> {
    ensure!(!wallets.is_empty(), "must provide >= 1 ephemeral wallet");
    ensure!(!chunks.is_empty(), "must provide >= 1 chunk");

    let total_chunks = chunks.len() as u32;
    let mut bitmap = CompletedBitmap::open_or_create(&cfg.bitmap_path, total_chunks)?;
    let resumed_completed = bitmap.completed_count();

    let shard_count = cfg.shard_count.max(1);
    let shard_id = cfg.shard_id % shard_count;
    let mut queue: VecDeque<u32> = bitmap
        .missing_indices()
        .into_iter()
        .filter(|&idx| shard_count == 1 || (wallet_for_chunk(idx, wallets.len()) % shard_count) == shard_id)
        .collect();
    if queue.is_empty() {
        let slot = transport.get_slot().await?;
        return Ok(BlastReport {
            total_chunks,
            resumed_completed,
            newly_inscribed: 0,
            retries: 0,
            start_slot: slot,
            end_slot: slot,
        });
    }

    // Background 2-second blockhash refresher
    let initial_bh = transport.get_latest_blockhash().await?;
    let shared_bh = Arc::new(RwLock::new(initial_bh));
    let bg_transport = Arc::clone(&transport);
    let bg_bh = Arc::clone(&shared_bh);
    let refresh_interval = cfg.blockhash_refresh_interval;
    let bh_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(refresh_interval);
        loop {
            interval.tick().await;
            if let Ok(fresh) = bg_transport.get_latest_blockhash().await {
                *bg_bh.write().await = fresh;
            }
        }
    });

    let bucket = TokenBucket::new(cfg.tps);
    let sniper = cfg.leader_validator.map(|v| LeaderSniper::new(v, 2));
    if let Some(ref s) = sniper {
        s.refresh(transport.as_ref()).await?;
    }

    let mut in_flight: HashMap<u32, InFlightEntry> = HashMap::new();
    let mut newly_inscribed = 0u32;
    let mut retries = 0u32;
    let mut min_slot = u64::MAX;
    let mut max_slot = 0u64;
    let mut last_reconcile = Instant::now();
    let mut rounds = 0usize;

    let result: Result<BlastReport> = async {
        while !queue.is_empty() || !in_flight.is_empty() {
            rounds += 1;
            if rounds > cfg.max_rounds {
                return Err(anyhow!(
                    "blaster exceeded max_rounds ({}) with {} pending, {} in_flight",
                    cfg.max_rounds,
                    queue.len(),
                    in_flight.len()
                ));
            }

            // Dispatch batch from queue up to max_in_flight concurrently (up to 512 in-flight QUIC sends)
            let slots_avail = cfg.max_in_flight.saturating_sub(in_flight.len());
            let mut dispatch_batch: Vec<(u32, Vec<u8>)> = Vec::with_capacity(slots_avail.min(2048));
            let bh = *shared_bh.read().await;
            while dispatch_batch.len() < slots_avail.min(2048) {
                let Some(chunk_idx) = queue.pop_front() else {
                    break;
                };
                if bitmap.is_completed(chunk_idx) {
                    continue;
                }
                if let Some(ref s) = sniper {
                    s.wait_for_leader_window(transport.as_ref()).await?;
                }
                let wallet = &wallets[wallet_for_chunk(chunk_idx, wallets.len())];
                let compiled = compile_chunk_txv1_with_cu(
                    wallet,
                    &cfg.program_id,
                    cfg.model_id,
                    chunk_idx,
                    &chunks[chunk_idx as usize],
                    bh,
                    cfg.cu_limit,
                    cfg.priority_microlamports,
                )?;
                dispatch_batch.push((chunk_idx, compiled.wire));
            }

            if !dispatch_batch.is_empty() {
                let mut join_set = tokio::task::JoinSet::new();
                let max_conc = 512usize;
                let mut had_err = false;
                for (chunk_idx, wire) in dispatch_batch {
                    bucket.acquire().await;
                    while join_set.len() >= max_conc {
                        if let Some(res) = join_set.join_next().await {
                            match res {
                                Ok((idx, Ok(sig))) => {
                                    in_flight.insert(
                                        idx,
                                        InFlightEntry {
                                            sig,
                                            sent_at: Instant::now(),
                                        },
                                    );
                                }
                                Ok((idx, Err(e))) => {
                                    warn!(chunk_idx = idx, error = %e, "send_txv1_wire failed; re-queuing chunk");
                                    retries += 1;
                                    queue.push_back(idx);
                                    had_err = true;
                                }
                                Err(e) => {
                                    warn!(error = %e, "send task panicked");
                                    had_err = true;
                                }
                            }
                        }
                    }
                    let t = Arc::clone(&transport);
                    join_set.spawn(async move {
                        let r = t.send_txv1_wire(&wire).await;
                        (chunk_idx, r)
                    });
                }
                while let Some(res) = join_set.join_next().await {
                    match res {
                        Ok((idx, Ok(sig))) => {
                            in_flight.insert(
                                idx,
                                InFlightEntry {
                                    sig,
                                    sent_at: Instant::now(),
                                },
                            );
                        }
                        Ok((idx, Err(e))) => {
                            warn!(chunk_idx = idx, error = %e, "send_txv1_wire failed; re-queuing chunk");
                            retries += 1;
                            queue.push_back(idx);
                            had_err = true;
                        }
                        Err(e) => {
                            warn!(error = %e, "send task panicked");
                            had_err = true;
                        }
                    }
                }
                if had_err {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }

            // If in_flight window is full before next reconcile interval, pause briefly instead of tight-looping RPC!
            if !in_flight.is_empty()
                && in_flight.len() >= cfg.max_in_flight
                && last_reconcile.elapsed() < cfg.reconcile_interval
            {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }

            // Reconcile confirmed/dropped/expired signatures strictly on interval or when queue is drained
            if !in_flight.is_empty()
                && (queue.is_empty() || last_reconcile.elapsed() >= cfg.reconcile_interval)
            {
                last_reconcile = Instant::now();
                let entries: Vec<(u32, Signature, Instant)> = in_flight
                    .iter()
                    .map(|(&idx, e)| (idx, e.sig, e.sent_at))
                    .collect();
                let sigs: Vec<Signature> = entries.iter().map(|(_, s, _)| *s).collect();
                let statuses = match transport.get_signature_statuses(&sigs).await {
                    Ok(s) => s,
                    Err(e) => {
                        warn!(error = %e, "get_signature_statuses transient error; backing off 2s");
                        tokio::time::sleep(Duration::from_secs(2)).await;
                        continue;
                    }
                };

                let mut any_confirmed = false;
                for ((chunk_idx, _sig, sent_at), status) in entries.into_iter().zip(statuses) {
                    match status {
                        TxStatus::Confirmed { slot } => {
                            bitmap.mark_completed(chunk_idx)?;
                            in_flight.remove(&chunk_idx);
                            newly_inscribed += 1;
                            min_slot = min_slot.min(slot);
                            max_slot = max_slot.max(slot);
                            any_confirmed = true;
                        }
                        TxStatus::Failed => {
                            in_flight.remove(&chunk_idx);
                            retries += 1;
                            queue.push_back(chunk_idx);
                        }
                        TxStatus::Pending => {
                            if sent_at.elapsed() >= cfg.tx_expiry_timeout {
                                // Expired blockhash -> re-queue to re-sign with fresh blockhash
                                in_flight.remove(&chunk_idx);
                                retries += 1;
                                queue.push_back(chunk_idx);
                            }
                        }
                    }
                }
                if any_confirmed {
                    bitmap.flush()?;
                    info!(
                        completed = bitmap.completed_count(),
                        total = total_chunks,
                        in_flight = in_flight.len(),
                        retries,
                        "reconciled chunk inscriptions"
                    );
                }
                last_reconcile = Instant::now();
                if !in_flight.is_empty() && queue.is_empty() {
                    // Refresh blockhash and wait briefly before next status check
                    if let Ok(fresh) = transport.get_latest_blockhash().await {
                        *shared_bh.write().await = fresh;
                    }
                    tokio::time::sleep(cfg.reconcile_interval.min(Duration::from_millis(50))).await;
                }
            }
        }

        bitmap.flush()?;
        let cur_slot = transport.get_slot().await?;
        let start_slot = if min_slot == u64::MAX {
            cur_slot
        } else {
            min_slot
        };
        let end_slot = max_slot.max(start_slot);

        Ok(BlastReport {
            total_chunks,
            resumed_completed,
            newly_inscribed,
            retries,
            start_slot,
            end_slot,
        })
    }
    .await;

    bh_task.abort();
    result
}
