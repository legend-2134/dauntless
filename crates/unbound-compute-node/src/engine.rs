//! Deterministic `vminfer` integer Q4_K_M inference engine, model weight Merkle registry,
//! bounded session trace cache, and automatic `ComputeCourt` bisection defender.

use crate::binding_receipt::BindingReceipt;
use crate::cuda_ffi::{CudaTileBackend, GpuStatus};
use anyhow::{anyhow, bail, Result};
use ed25519_dalek::SigningKey;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, RwLock,
};
use std::time::Instant;
use unbound_common::vminfer::{
    engine::Sha,
    kernels::{acc_round, Acc},
};
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::MAX_RECEIPT_TOKENS,
    state::{
        ceil_log2_u64, IX_RESOLVE_SINGLE_TILE, STAGE_LAYER, STAGE_PHASE, STAGE_TILE,
    },
    tile::{
        acc_to_bytes, derive_initial_chain_hash, derive_initial_x_q20_bytes, eval_q4k_tile_acc,
        eval_single_tile_expected_hash, next_chain_hash, phase_end_next_x_bytes, state_hash,
        ACC_BYTES, Q4K_BLOCK_BYTES, Q4K_BLOCK_ELEMS, X_Q20_BYTES, X_Q20_MAX_ABS,
    },
    watchtower::{
        boundary_step_for_stage, CommitmentReceipt, ExecutionTrace, TileWitness, WeightMerkleTree,
    },
};

const MODEL_Q4K_SEED_DOMAIN: &[u8] = b"DAUNTLESS_MODEL_Q4K_V1";
const TOKEN_DERIVE_DOMAIN: &[u8] = b"DAUNTLESS_TOKENS_V1";

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub model_id: u32,
    pub name: String,
    pub quantization: String,
    pub layer_count: u16,
    pub phase_count: u16,
    pub tile_count: u16,
    pub round_shift: u8,
    pub total_tiles: u32,
    pub model_weight_root_hex: String,
}

#[derive(Clone)]
pub struct ModelEntry {
    pub info: ModelInfo,
    pub weights: Arc<WeightMerkleTree>,
}

/// Deterministic Q4_K super-block generator (valid non-NaN binary16 `d`/`dmin` scales,
/// full-range 6-bit sub-block scales/mins, and 4-bit nibbles) so watchtowers and nodes
/// derive identical `WeightMerkleTree` roots for each registered `model_id`.
pub fn synthesize_model_q4k_blocks(model_id: u32, total_tiles: usize) -> Vec<[u8; Q4K_BLOCK_BYTES]> {
    let mut blocks = Vec::with_capacity(total_tiles);
    let mid_le = model_id.to_le_bytes();

    for tile_idx in 0..total_tiles {
        let mut block = [0u8; Q4K_BLOCK_BYTES];
        let idx_le = (tile_idx as u32).to_le_bytes();

        // Fill 144 bytes deterministically from chained SHA-256 chunks
        let mut pos = 0usize;
        let mut chunk = 0u32;
        while pos < Q4K_BLOCK_BYTES {
            let h = CourtSha::hashv(&[MODEL_Q4K_SEED_DOMAIN, &mid_le, &idx_le, &chunk.to_le_bytes()]);
            let take = (Q4K_BLOCK_BYTES - pos).min(32);
            block[pos..pos + take].copy_from_slice(&h[..take]);
            pos += take;
            chunk += 1;
        }

        // Clamp binary16 exponent of `d` (bytes 0..2) and `dmin` (bytes 2..4) into normal
        // finite range [10..20] (no Inf/NaN, realistic Q4_K magnitude)
        for off in [0usize, 2usize] {
            let raw = u16::from_le_bytes([block[off], block[off + 1]]);
            let sign = raw & 0x8000;
            let exp = 10u16 + ((raw >> 10) & 0x07); // exponent in 10..=17
            let frac = raw & 0x03FF;
            let clean = sign | (exp << 10) | frac;
            block[off..off + 2].copy_from_slice(&clean.to_le_bytes());
        }

        blocks.push(block);
    }

    blocks
}

/// Minimal metadata recorded on the happy path so full execution traces & Merkle proofs are
/// computed lazily ONLY when a dispute challenge arrives (zero happy-path trace overhead).
#[derive(Clone)]
pub struct LazySessionSeed {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub commitment_seed: [u8; 32],
    pub kv_checkpoint_root: [u8; 32],
    pub prev_receipt_hash: [u8; 32],
    pub max_tokens: usize,
    pub model_weight_root: [u8; 32],
    pub voucher_verified: bool,
}

#[derive(Clone)]
pub struct CachedSession {
    /// Lazily populated (`None` on happy path, `Some(...)` once a dispute challenge triggers).
    pub trace: Option<ExecutionTrace>,
    pub receipt: Option<CommitmentReceipt>,
    pub lazy_seed: Option<LazySessionSeed>,
    pub model_weight_root: [u8; 32],
    pub backend: String,
    pub voucher_verified: bool,
}

/// Output of the lazy bisection commitment hook (`generate_bisection_commitment`).
#[derive(Clone, Debug)]
pub struct BisectionCommitment {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub weights_root: [u8; 32],
    pub total_steps: u64,
    pub max_rounds: u8,
    pub step_index: u64,
    pub step_hash: [u8; 32],
    pub final_root: [u8; 32],
    pub trace_materialized_now: bool,
}

struct SessionCacheInner {
    max_sessions: usize,
    order: VecDeque<[u8; 32]>,
    map: HashMap<[u8; 32], CachedSession>,
}

impl SessionCacheInner {
    fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            order: VecDeque::new(),
            map: HashMap::new(),
        }
    }

    fn insert(&mut self, session_id: [u8; 32], session: CachedSession) {
        if !self.map.contains_key(&session_id) {
            if self.map.len() >= self.max_sessions {
                if let Some(oldest) = self.order.pop_front() {
                    self.map.remove(&oldest);
                }
            }
            self.order.push_back(session_id);
        }
        self.map.insert(session_id, session);
    }

    fn get(&self, session_id: &[u8; 32]) -> Option<CachedSession> {
        self.map.get(session_id).cloned()
    }

    fn len(&self) -> usize {
        self.map.len()
    }
}

#[derive(Clone, Debug)]
pub struct InferOutput {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub model_weight_root: [u8; 32],
    pub receipt: CommitmentReceipt,
    pub layer_count: u16,
    pub phase_count: u16,
    pub tile_count: u16,
    pub round_shift: u8,
    pub backend: String,
    pub voucher_verified: bool,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug)]
pub struct MidpointDefense {
    pub session_id: [u8; 32],
    pub stage: u8,
    pub mid: u16,
    pub boundary_step: usize,
    pub mid_hash: [u8; 32],
    pub left_hash: [u8; 32],
    pub right_hash: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct TileProofDefense {
    pub session_id: [u8; 32],
    pub model_weight_root: [u8; 32],
    pub disputed_layer: u16,
    pub disputed_phase: u16,
    pub disputed_tile: u16,
    pub global_tile_idx: u32,
    pub witness: TileWitness,
    pub left_hash: [u8; 32],
    pub expected_right_hash: [u8; 32],
    pub acc_out: Acc,
    pub y_q24: i64,
    pub resolve_ix_data: Vec<u8>,
}

pub struct ComputeEngine {
    node_sk: SigningKey,
    cuda: CudaTileBackend,
    models: HashMap<u32, ModelEntry>,
    cache: RwLock<SessionCacheInner>,
    lazy_traces_generated: AtomicU64,
}

impl ComputeEngine {
    pub fn new(node_sk: SigningKey, cuda: CudaTileBackend, max_cached_sessions: usize) -> Self {
        let mut models = HashMap::new();
        for (model_id, name) in [
            (1u32, "dauntless-q4km-64t-v1"),
            (42u32, "dauntless-q4km-64t-court-test"),
        ] {
            let (layer_count, phase_count, tile_count, round_shift) = (4u16, 4u16, 4u16, 24u8);
            let total_tiles = (layer_count as u32) * (phase_count as u32) * (tile_count as u32);
            let blocks = synthesize_model_q4k_blocks(model_id, total_tiles as usize);
            let tree = Arc::new(WeightMerkleTree::build(blocks));
            let info = ModelInfo {
                model_id,
                name: name.to_string(),
                quantization: "Q4_K_M".to_string(),
                layer_count,
                phase_count,
                tile_count,
                round_shift,
                total_tiles,
                model_weight_root_hex: hex::encode(tree.root()),
            };
            models.insert(model_id, ModelEntry { info, weights: tree });
        }

        Self {
            node_sk,
            cuda,
            models,
            cache: RwLock::new(SessionCacheInner::new(max_cached_sessions)),
            lazy_traces_generated: AtomicU64::new(0),
        }
    }

    pub fn node_pubkey_bytes(&self) -> [u8; 32] {
        self.node_sk.verifying_key().to_bytes()
    }

    /// Reconstructs a `solana_keypair::Keypair` from the node's Ed25519 signing key
    /// for signing on-chain SPL Token `Burn` transactions (secret bytes are never logged).
    pub(crate) fn node_solana_keypair(&self) -> solana_keypair::Keypair {
        let mut full = [0u8; 64];
        full[..32].copy_from_slice(&self.node_sk.to_bytes());
        full[32..].copy_from_slice(&self.node_sk.verifying_key().to_bytes());
        solana_keypair::Keypair::try_from(&full[..])
            .expect("ed25519 signing key is a valid Solana keypair")
    }

    pub fn gpu_status(&self) -> &GpuStatus {
        self.cuda.status()
    }

    pub fn backend_name(&self) -> &str {
        self.cuda.backend_name()
    }

    pub fn supported_models(&self) -> Vec<ModelInfo> {
        let mut list: Vec<ModelInfo> = self.models.values().map(|m| m.info.clone()).collect();
        list.sort_by_key(|m| m.model_id);
        list
    }

    pub fn get_model(&self, model_id: u32) -> Option<&ModelEntry> {
        self.models.get(&model_id)
    }

    pub fn active_sessions(&self) -> usize {
        self.cache.read().map(|c| c.len()).unwrap_or(0)
    }

    /// Number of execution traces materialized lazily on dispute challenges.
    /// Remains `0` across normal `/v1/chat/completions` happy-path requests.
    pub fn lazy_traces_generated(&self) -> u64 {
        self.lazy_traces_generated.load(Ordering::Relaxed)
    }

    /// Canonical 32-byte `weights_root` for the specified model ID.
    pub fn weights_root_for_model(&self, model_id: u32) -> Result<[u8; 32]> {
        let model = self
            .models
            .get(&model_id)
            .ok_or_else(|| anyhow!("unsupported model_id {model_id}"))?;
        Ok(model.weights.root())
    }

    /// Signs a canonical `DAUNTLESS_RCPT_V2` `BindingReceipt` backed by the node's registered
    /// Solana bond keypair with zero happy-path trace or Solana overhead.
    #[allow(clippy::too_many_arguments)]
    pub fn sign_binding_receipt(
        &self,
        model_name: &str,
        weights_root: [u8; 32],
        prompt_hash: [u8; 32],
        output_hash: [u8; 32],
        kv_checkpoint_hash: [u8; 32],
        prev_receipt_hash: [u8; 32],
        timestamp: u64,
    ) -> BindingReceipt {
        BindingReceipt::sign(
            &self.node_sk,
            model_name,
            weights_root,
            prompt_hash,
            output_hash,
            kv_checkpoint_hash,
            prev_receipt_hash,
            timestamp,
        )
    }

    /// Records minimal session metadata on the happy path WITHOUT building any step-by-step trace
    /// or Merkle proofs. Traces are generated lazily only if a dispute challenge arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn record_lazy_session(
        &self,
        session_id: [u8; 32],
        model_id: u32,
        commitment_seed: [u8; 32],
        kv_checkpoint_root: [u8; 32],
        prev_receipt_hash: [u8; 32],
        max_tokens: usize,
        voucher_verified: bool,
    ) -> Result<[u8; 32]> {
        let model = self
            .models
            .get(&model_id)
            .ok_or_else(|| anyhow!("unsupported model_id {model_id}"))?;
        let model_weight_root = model.weights.root();
        let cached = CachedSession {
            trace: None,
            receipt: None,
            lazy_seed: Some(LazySessionSeed {
                session_id,
                model_id,
                commitment_seed,
                kv_checkpoint_root,
                prev_receipt_hash,
                max_tokens: max_tokens.clamp(1, MAX_RECEIPT_TOKENS),
                model_weight_root,
                voucher_verified,
            }),
            model_weight_root,
            backend: self.backend_name().to_string(),
            voucher_verified,
        };
        if let Ok(mut guard) = self.cache.write() {
            guard.insert(session_id, cached);
        }
        Ok(model_weight_root)
    }

    /// Ensures a cached session's execution trace is materialized, lazily generating it on first
    /// dispute access and incrementing `lazy_traces_generated`.
    fn ensure_trace_materialized(&self, session_id: &[u8; 32]) -> Result<(ExecutionTrace, [u8; 32], bool)> {
        let cached = self
            .cache
            .read()
            .map_err(|_| anyhow!("session cache lock poisoned"))?
            .get(session_id)
            .ok_or_else(|| anyhow!("session not found in cache"))?;

        if let Some(trace) = cached.trace {
            return Ok((trace, cached.model_weight_root, false));
        }

        let seed = cached
            .lazy_seed
            .ok_or_else(|| anyhow!("session missing lazy trace seed"))?;
        let model = self
            .models
            .get(&seed.model_id)
            .ok_or_else(|| anyhow!("model {} not loaded", seed.model_id))?;

        let (trace, backend_used) = self.run_trace_with_context(
            seed.session_id,
            seed.model_id,
            seed.commitment_seed,
            seed.kv_checkpoint_root,
            seed.prev_receipt_hash,
            model.info.layer_count,
            model.info.phase_count,
            model.info.tile_count,
            model.info.round_shift,
            &model.weights,
        )?;
        let output_tokens = derive_output_tokens(&trace.logits_sha256, &trace.settled_q24, seed.max_tokens);
        let receipt = CommitmentReceipt::sign(
            &self.node_sk,
            seed.session_id,
            seed.model_id,
            seed.commitment_seed,
            output_tokens,
            trace.layer_merkle_root(),
            trace.logits_sha256,
        );

        self.lazy_traces_generated.fetch_add(1, Ordering::Relaxed);

        if let Ok(mut guard) = self.cache.write() {
            guard.insert(
                *session_id,
                CachedSession {
                    trace: Some(trace.clone()),
                    receipt: Some(receipt),
                    lazy_seed: Some(seed),
                    model_weight_root: cached.model_weight_root,
                    backend: backend_used,
                    voucher_verified: cached.voucher_verified,
                },
            );
        }

        Ok((trace, cached.model_weight_root, true))
    }

    /// Lazy trace/checkpoint generator hook triggered ONLY when a dispute challenge arrives.
    ///
    /// Computes the exact step commitment at `step_index` for either a cached session (materializing
    /// its trace lazily on first dispute) or a raw `(prompt_bytes, step_index)` replay.
    pub fn generate_bisection_commitment(
        &self,
        session_id: &[u8; 32],
        prompt_bytes: Option<&[u8]>,
        model_id: Option<u32>,
        step_index: u64,
    ) -> Result<BisectionCommitment> {
        let (trace, weights_root, materialized_now) =
            match self.ensure_trace_materialized(session_id) {
                Ok(res) => res,
                Err(_) => {
                    let prompt = prompt_bytes.ok_or_else(|| {
                        anyhow!("session not found in cache and no prompt provided for lazy replay")
                    })?;
                    let mid = model_id.unwrap_or(1);
                    let model = self
                        .models
                        .get(&mid)
                        .ok_or_else(|| anyhow!("unsupported model_id {mid}"))?;
                    let prompt_hash = CourtSha::hashv(&[prompt]);
                    let (trace, backend_used) = self.run_trace(
                        *session_id,
                        mid,
                        prompt_hash,
                        model.info.layer_count,
                        model.info.phase_count,
                        model.info.tile_count,
                        model.info.round_shift,
                        &model.weights,
                    )?;
                    self.lazy_traces_generated.fetch_add(1, Ordering::Relaxed);
                    let root = model.weights.root();
                    if let Ok(mut guard) = self.cache.write() {
                        guard.insert(
                            *session_id,
                            CachedSession {
                                trace: Some(trace.clone()),
                                receipt: None,
                                lazy_seed: None,
                                model_weight_root: root,
                                backend: backend_used,
                                voucher_verified: false,
                            },
                        );
                    }
                    (trace, root, true)
                }
            };

        let total_steps = (trace.layer_count as u64)
            * (trace.phase_count as u64)
            * (trace.tile_count as u64);
        if step_index > total_steps {
            bail!("step_index {step_index} exceeds total_steps {total_steps}");
        }

        Ok(BisectionCommitment {
            session_id: *session_id,
            model_id: trace.model_id,
            weights_root,
            total_steps,
            max_rounds: ceil_log2_u64(total_steps),
            step_index,
            step_hash: trace.boundary_hashes[step_index as usize],
            final_root: trace.layer_merkle_root(),
            trace_materialized_now: materialized_now,
        })
    }

    /// Executes a full 64-tile deterministic `vminfer` integer forward trace (using RTX 3090
    /// `libvminfer_int_tile.so` via FFI when active, or bit-identical CPU fallback), signs the
    /// `DAUNTLESS_CC_R01` `CommitmentReceipt`, and caches the trace for bisection defense.
    pub fn infer(
        &self,
        session_id: [u8; 32],
        model_id: u32,
        prompt: &str,
        max_tokens: usize,
        voucher_verified: bool,
    ) -> Result<InferOutput> {
        let prompt_hash = CourtSha::hashv(&[prompt.as_bytes()]);
        self.infer_with_prompt_hash(session_id, model_id, prompt_hash, max_tokens, voucher_verified)
    }

    /// Executes a full 64-tile deterministic `vminfer` integer forward trace seeded from a
    /// caller-supplied 32-byte `prompt_hash` (e.g. `sha256(prompt_hash || completion_sha256)` for
    /// OpenAI `/v1/chat/completions`), signs the `DAUNTLESS_CC_R01` `CommitmentReceipt`, and caches
    /// the trace for bisection defense.
    pub fn infer_with_prompt_hash(
        &self,
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        max_tokens: usize,
        voucher_verified: bool,
    ) -> Result<InferOutput> {
        let started = Instant::now();
        let model = self
            .models
            .get(&model_id)
            .ok_or_else(|| anyhow!("unsupported model_id {model_id}"))?;

        let n_tokens = max_tokens.clamp(1, MAX_RECEIPT_TOKENS);

        let (trace, backend_used) = self.run_trace(
            session_id,
            model_id,
            prompt_hash,
            model.info.layer_count,
            model.info.phase_count,
            model.info.tile_count,
            model.info.round_shift,
            &model.weights,
        )?;

        let output_tokens = derive_output_tokens(&trace.logits_sha256, &trace.settled_q24, n_tokens);

        let receipt = CommitmentReceipt::sign(
            &self.node_sk,
            session_id,
            model_id,
            prompt_hash,
            output_tokens,
            trace.layer_merkle_root(),
            trace.logits_sha256,
        );

        let model_weight_root = model.weights.root();
        let cached = CachedSession {
            trace: Some(trace),
            receipt: Some(receipt.clone()),
            lazy_seed: None,
            model_weight_root,
            backend: backend_used.clone(),
            voucher_verified,
        };
        if let Ok(mut guard) = self.cache.write() {
            guard.insert(session_id, cached);
        }

        let elapsed_us = started.elapsed().as_micros() as u64;
        Ok(InferOutput {
            session_id,
            model_id,
            model_weight_root,
            receipt,
            layer_count: model.info.layer_count,
            phase_count: model.info.phase_count,
            tile_count: model.info.tile_count,
            round_shift: model.info.round_shift,
            backend: backend_used,
            voucher_verified,
            elapsed_us,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trace(
        &self,
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        layer_count: u16,
        phase_count: u16,
        tile_count: u16,
        round_shift: u8,
        weights: &WeightMerkleTree,
    ) -> Result<(ExecutionTrace, String)> {
        self.run_trace_with_context(
            session_id,
            model_id,
            prompt_hash,
            [0u8; 32],
            [0u8; 32],
            layer_count,
            phase_count,
            tile_count,
            round_shift,
            weights,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trace_with_context(
        &self,
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        kv_checkpoint_root: [u8; 32],
        prev_receipt_hash: [u8; 32],
        layer_count: u16,
        phase_count: u16,
        tile_count: u16,
        round_shift: u8,
        weights: &WeightMerkleTree,
    ) -> Result<(ExecutionTrace, String)> {
        let total_tiles = (layer_count as usize) * (phase_count as usize) * (tile_count as usize);
        if weights.blocks.len() != total_tiles {
            bail!(
                "weight tree tile count mismatch: {} != {total_tiles}",
                weights.blocks.len()
            );
        }

        let use_cuda = self.cuda.is_cuda_active();
        let backend_used = if use_cuda {
            self.cuda.backend_name().to_string()
        } else {
            "cpu-ref".to_string()
        };

        let mut chain_cur =
            derive_initial_chain_hash::<CourtSha>(&kv_checkpoint_root, &prev_receipt_hash);
        let mut x_cur = [0u8; X_Q20_BYTES];
        derive_initial_x_q20_bytes::<CourtSha>(&prompt_hash, &mut x_cur);
        let mut acc_cur: Acc = [0, 0];

        let mut chain_states = Vec::with_capacity(total_tiles + 1);
        let mut x_states = Vec::with_capacity(total_tiles + 1);
        let mut acc_states = Vec::with_capacity(total_tiles + 1);
        let mut settled_q24 = Vec::with_capacity(total_tiles);
        let mut boundary_hashes = Vec::with_capacity(total_tiles + 1);

        chain_states.push(chain_cur);
        x_states.push(x_cur);
        acc_states.push(acc_cur);
        boundary_hashes.push(state_hash::<CourtSha>(
            &session_id,
            model_id,
            0,
            &chain_cur,
            &x_cur,
            &acc_to_bytes(acc_cur),
        ));

        let mut logits_hash = [0u8; 32];
        let mut x_i32 = [0i32; Q4K_BLOCK_ELEMS];

        let num_phases = (layer_count as usize) * (phase_count as usize);
        let tile_count_usize = tile_count as usize;

        let fused_out = if use_cuda
            && self
                .cuda
                .supports_fused_court_trace(num_phases, tile_count_usize)
        {
            unpack_x_q20(&x_cur, &mut x_i32)?;
            match self.cuda.eval_court_trace_cuda(
                weights.root(),
                &weights.blocks,
                &x_i32,
                num_phases,
                tile_count_usize,
                round_shift,
                true,
            ) {
                Ok(out) => Some(out),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "fused CUDA court trace failed; falling back to single-tile evaluation"
                    );
                    None
                }
            }
        } else {
            None
        };

        if let Some(fused) = fused_out {
            for phase in 0..num_phases {
                for t in 0..tile_count_usize {
                    let step = phase * tile_count_usize + t;
                    let acc_out = fused.acc_out[step];
                    let y_q24 = fused.y_q24[step];

                    settled_q24.push(y_q24);
                    logits_hash = CourtSha::hashv(&[&logits_hash, &y_q24.to_le_bytes()]);
                    let acc_out_bytes = acc_to_bytes(acc_out);
                    chain_cur = next_chain_hash::<CourtSha>(&chain_cur, &acc_out_bytes, y_q24);

                    if t + 1 == tile_count_usize {
                        pack_x_q20(&fused.x_phases[phase], &mut x_cur);
                        acc_cur = [0, 0];
                    } else {
                        acc_cur = acc_out;
                    }

                    chain_states.push(chain_cur);
                    x_states.push(x_cur);
                    acc_states.push(acc_cur);
                    boundary_hashes.push(state_hash::<CourtSha>(
                        &session_id,
                        model_id,
                        (step + 1) as u64,
                        &chain_cur,
                        &x_cur,
                        &acc_to_bytes(acc_cur),
                    ));
                }
            }
        } else {
            let mut single_tile_cuda = use_cuda;
            for (step, block) in weights.blocks.iter().enumerate().take(total_tiles) {
                let (acc_out, y_q24) = if single_tile_cuda {
                    unpack_x_q20(&x_cur, &mut x_i32)?;
                    match self
                        .cuda
                        .eval_tile_cuda(block, &x_i32, acc_cur, round_shift)
                    {
                        Ok(res) => res,
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                step,
                                "single-tile CUDA evaluation failed; falling back to CPU reference"
                            );
                            single_tile_cuda = false;
                            let acc = eval_q4k_tile_acc(&x_cur, block, acc_cur)
                                .map_err(|e| anyhow!("eval_q4k_tile_acc failed: {e:?}"))?;
                            let y = acc_round(&acc, round_shift as u32);
                            (acc, y)
                        }
                    }
                } else {
                    let acc = eval_q4k_tile_acc(&x_cur, block, acc_cur)
                        .map_err(|e| anyhow!("eval_q4k_tile_acc failed: {e:?}"))?;
                    let y = acc_round(&acc, round_shift as u32);
                    (acc, y)
                };

                settled_q24.push(y_q24);
                logits_hash = CourtSha::hashv(&[&logits_hash, &y_q24.to_le_bytes()]);
                let acc_out_bytes = acc_to_bytes(acc_out);
                chain_cur = next_chain_hash::<CourtSha>(&chain_cur, &acc_out_bytes, y_q24);

                let is_phase_end = (step + 1).is_multiple_of(tile_count_usize);
                if is_phase_end {
                    let mut x_next = [0u8; X_Q20_BYTES];
                    phase_end_next_x_bytes(&x_cur, y_q24, &mut x_next);
                    x_cur = x_next;
                    acc_cur = [0, 0];
                } else {
                    acc_cur = acc_out;
                }

                chain_states.push(chain_cur);
                x_states.push(x_cur);
                acc_states.push(acc_cur);
                boundary_hashes.push(state_hash::<CourtSha>(
                    &session_id,
                    model_id,
                    (step + 1) as u64,
                    &chain_cur,
                    &x_cur,
                    &acc_to_bytes(acc_cur),
                ));
            }
        }

        Ok((
            ExecutionTrace {
                session_id,
                model_id,
                prompt_hash,
                kv_checkpoint_root,
                prev_receipt_hash,
                layer_count,
                phase_count,
                tile_count,
                round_shift,
                chain_states,
                x_states,
                acc_states,
                settled_q24,
                boundary_hashes,
                logits_sha256: logits_hash,
            },
            backend_used,
        ))
    }

    /// Computes the exact defender bisection midpoint hash for any cached session (lazily
    /// materializing the trace if it has not been built yet). Supports both legacy staged
    /// coordinates (`stage` 0/1/2) and flat parameterized `[range_lo, range_hi)` ranges (`stage == 255`).
    pub fn defender_midpoint(
        &self,
        session_id: &[u8; 32],
        stage: u8,
        range_lo: u16,
        range_hi: u16,
        disputed_layer: u16,
        disputed_phase: u16,
    ) -> Result<MidpointDefense> {
        let (trace, _weight_root, _lazy) = self.ensure_trace_materialized(session_id)?;
        let total_steps =
            (trace.layer_count as usize) * (trace.phase_count as usize) * (trace.tile_count as usize);

        if stage == u8::MAX {
            let lo = range_lo as usize;
            let hi = range_hi as usize;
            if lo >= hi || hi > total_steps || (hi - lo) < 2 {
                bail!("invalid flat bisection bracket [{lo}, {hi}) (limit {total_steps})");
            }
            let mid = lo + (hi - lo) / 2;
            return Ok(MidpointDefense {
                session_id: *session_id,
                stage,
                mid: mid as u16,
                boundary_step: mid,
                mid_hash: trace.boundary_hashes[mid],
                left_hash: trace.boundary_hashes[lo],
                right_hash: trace.boundary_hashes[hi],
            });
        }

        if stage > STAGE_TILE {
            bail!("invalid bisection stage {stage} (expected 0=layer, 1=phase, 2=tile, 255=flat)");
        }
        let stage_limit = match stage {
            STAGE_LAYER => trace.layer_count,
            STAGE_PHASE => trace.phase_count,
            _ => trace.tile_count,
        };
        if range_lo >= range_hi || range_hi > stage_limit || (range_hi - range_lo) < 2 {
            bail!(
                "invalid bisection bracket [{range_lo}, {range_hi}) for stage {stage} (limit {stage_limit})"
            );
        }
        if disputed_layer >= trace.layer_count {
            bail!("disputed_layer {disputed_layer} out of bounds");
        }
        if disputed_phase >= trace.phase_count {
            bail!("disputed_phase {disputed_phase} out of bounds");
        }

        let mid = range_lo + (range_hi - range_lo) / 2;
        let left_step = boundary_step_for_stage(
            stage,
            range_lo,
            disputed_layer,
            disputed_phase,
            trace.phase_count,
            trace.tile_count,
        );
        let mid_step = boundary_step_for_stage(
            stage,
            mid,
            disputed_layer,
            disputed_phase,
            trace.phase_count,
            trace.tile_count,
        );
        let right_step = boundary_step_for_stage(
            stage,
            range_hi,
            disputed_layer,
            disputed_phase,
            trace.phase_count,
            trace.tile_count,
        );

        Ok(MidpointDefense {
            session_id: *session_id,
            stage,
            mid,
            boundary_step: mid_step,
            mid_hash: trace.boundary_hashes[mid_step],
            left_hash: trace.boundary_hashes[left_step],
            right_hash: trace.boundary_hashes[right_step],
        })
    }

    /// Builds and self-verifies the single-tile Q4_K Merkle proof & pre-state witness
    /// for `0x07 ResolveSingleTile` on any cached session (lazily materializing trace on demand).
    pub fn defender_tile_proof(
        &self,
        session_id: &[u8; 32],
        disputed_layer: u16,
        disputed_phase: u16,
        disputed_tile: u16,
    ) -> Result<TileProofDefense> {
        let (trace, model_weight_root, _lazy) = self.ensure_trace_materialized(session_id)?;
        if disputed_layer >= trace.layer_count
            || disputed_phase >= trace.phase_count
            || disputed_tile >= trace.tile_count
        {
            bail!(
                "tile coordinate ({disputed_layer}, {disputed_phase}, {disputed_tile}) out of bounds ({}, {}, {})",
                trace.layer_count,
                trace.phase_count,
                trace.tile_count
            );
        }

        let model = self
            .models
            .get(&trace.model_id)
            .ok_or_else(|| anyhow!("model {} not loaded", trace.model_id))?;

        let global_tile_idx = ((disputed_layer as u32) * (trace.phase_count as u32)
            + (disputed_phase as u32))
            * (trace.tile_count as u32)
            + (disputed_tile as u32);
        let idx = global_tile_idx as usize;

        let witness = TileWitness {
            proof_depth: model.weights.depth(),
            proof_nodes: model.weights.proof_bytes(global_tile_idx as u64),
            chain_in: trace.chain_states[idx],
            x_q20_bytes: trace.x_states[idx],
            acc_in_bytes: acc_to_bytes(trace.acc_states[idx]),
            q4k_block: model.weights.blocks[idx],
        };

        let (expected_right_hash, acc_out, y_q24) = eval_single_tile_expected_hash::<CourtSha>(
            session_id,
            trace.model_id,
            global_tile_idx as u64,
            trace.tile_count as u32,
            trace.round_shift,
            &witness.chain_in,
            &witness.x_q20_bytes,
            trace.acc_states[idx],
            &witness.q4k_block,
        )
        .map_err(|e| anyhow!("tile proof self-check failed: {e:?}"))?;

        if expected_right_hash != trace.boundary_hashes[idx + 1] {
            bail!("internal invariant failure: tile proof right hash mismatch");
        }

        let mut resolve_ix_data = Vec::with_capacity(
            2 + witness.proof_nodes.len() + 32 + X_Q20_BYTES + ACC_BYTES + Q4K_BLOCK_BYTES,
        );
        resolve_ix_data.push(IX_RESOLVE_SINGLE_TILE);
        resolve_ix_data.push(witness.proof_depth);
        resolve_ix_data.extend_from_slice(&witness.proof_nodes);
        resolve_ix_data.extend_from_slice(&witness.chain_in);
        resolve_ix_data.extend_from_slice(&witness.x_q20_bytes);
        resolve_ix_data.extend_from_slice(&witness.acc_in_bytes);
        resolve_ix_data.extend_from_slice(&witness.q4k_block);

        Ok(TileProofDefense {
            session_id: *session_id,
            model_weight_root,
            disputed_layer,
            disputed_phase,
            disputed_tile,
            global_tile_idx,
            witness,
            left_hash: trace.boundary_hashes[idx],
            expected_right_hash,
            acc_out,
            y_q24,
            resolve_ix_data,
        })
    }
}

fn unpack_x_q20(x_bytes: &[u8; X_Q20_BYTES], out: &mut [i32; Q4K_BLOCK_ELEMS]) -> Result<()> {
    for (i, slot) in out.iter_mut().enumerate() {
        let off = i * 4;
        let v = i32::from_le_bytes([
            x_bytes[off],
            x_bytes[off + 1],
            x_bytes[off + 2],
            x_bytes[off + 3],
        ]);
        if !(-X_Q20_MAX_ABS..=X_Q20_MAX_ABS).contains(&v) {
            bail!("x_q20[{i}] = {v} out of 20-bit range");
        }
        *slot = v;
    }
    Ok(())
}

fn pack_x_q20(x: &[i32; Q4K_BLOCK_ELEMS], out: &mut [u8; X_Q20_BYTES]) {
    for (i, &v) in x.iter().enumerate() {
        let off = i * 4;
        out[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn derive_output_tokens(logits_sha256: &[u8; 32], settled_q24: &[i64], count: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(count);
    for i in 0..count {
        let idx = (i as u32).to_le_bytes();
        let q = settled_q24
            .get(i % settled_q24.len().max(1))
            .copied()
            .unwrap_or(0)
            .to_le_bytes();
        let h = CourtSha::hashv(&[TOKEN_DERIVE_DOMAIN, logits_sha256, &idx, &q]);
        let raw = u32::from_le_bytes([h[0], h[1], h[2], h[3]]);
        // Map cleanly into a standard LLM vocab range [1..=32000]
        tokens.push(1 + (raw % 32_000));
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn cuda_lib_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/cuda/libvminfer_int_tile.so")
    }

    #[test]
    fn fused_cuda_court_trace_bit_identical_to_rust_cpu_trace() {
        let lib = cuda_lib_path();
        let cuda_backend = CudaTileBackend::try_init(&lib, 0, false);
        let cpu_backend = CudaTileBackend::try_init(&lib, 0, true);

        let sk_bytes = [0x42u8; 32];
        let gpu_engine = ComputeEngine::new(SigningKey::from_bytes(&sk_bytes), cuda_backend, 16);
        let cpu_engine = ComputeEngine::new(SigningKey::from_bytes(&sk_bytes), cpu_backend, 16);

        let gpu_active = gpu_engine.cuda.is_cuda_active();
        if gpu_active {
            assert!(
                gpu_engine.cuda.has_fused_court_trace(),
                "expected fused court trace symbols in {}",
                lib.display()
            );
        }

        // 1. Verify full 64-tile court traces across both registered models (switching resident
        //    weights back and forth + interleaved single-tile eval to verify buffer isolation!)
        for (idx, (model_id, prompt)) in [
            (1u32, "dauntless fused cuda parity prompt alpha"),
            (42u32, "dauntless fused cuda parity prompt beta"),
            (1u32, "dauntless fused cuda parity prompt gamma"),
        ]
        .iter()
        .enumerate()
        {
            let session_id = CourtSha::hashv(&[b"FUSED_PARITY_SESS", &(idx as u32).to_le_bytes()]);
            let prompt_hash = CourtSha::hashv(&[prompt.as_bytes()]);
            let model = cpu_engine.get_model(*model_id).unwrap();

            let (cpu_trace, cpu_be) = cpu_engine
                .run_trace(
                    session_id,
                    *model_id,
                    prompt_hash,
                    model.info.layer_count,
                    model.info.phase_count,
                    model.info.tile_count,
                    model.info.round_shift,
                    &model.weights,
                )
                .unwrap();
            assert_eq!(cpu_be, "cpu-ref");

            // Cross-check against canonical watchtower reference trace as well
            let ref_trace = ExecutionTrace::run(
                session_id,
                *model_id,
                prompt_hash,
                model.info.layer_count,
                model.info.phase_count,
                model.info.tile_count,
                model.info.round_shift,
                &model.weights,
                None,
            );
            assert_eq!(cpu_trace.boundary_hashes, ref_trace.boundary_hashes);
            assert_eq!(cpu_trace.settled_q24, ref_trace.settled_q24);
            assert_eq!(cpu_trace.acc_states, ref_trace.acc_states);
            assert_eq!(cpu_trace.layer_merkle_root(), ref_trace.layer_merkle_root());

            let (gpu_trace, gpu_be) = gpu_engine
                .run_trace(
                    session_id,
                    *model_id,
                    prompt_hash,
                    model.info.layer_count,
                    model.info.phase_count,
                    model.info.tile_count,
                    model.info.round_shift,
                    &model.weights,
                )
                .unwrap();

            if gpu_active {
                assert!(gpu_be.starts_with("cuda-sm"), "unexpected backend {gpu_be}");
            }

            // Bit-identical check across EVERY tile commitment, acc, y_q24, x_state, and final_root!
            assert_eq!(gpu_trace.acc_states, cpu_trace.acc_states, "acc_states mismatch on case {idx}");
            assert_eq!(gpu_trace.settled_q24, cpu_trace.settled_q24, "y_q24 mismatch on case {idx}");
            assert_eq!(gpu_trace.x_states, cpu_trace.x_states, "x_states mismatch on case {idx}");
            assert_eq!(gpu_trace.chain_states, cpu_trace.chain_states, "chain_states mismatch on case {idx}");
            assert_eq!(gpu_trace.boundary_hashes, cpu_trace.boundary_hashes, "boundary_hashes mismatch on case {idx}");
            assert_eq!(gpu_trace.logits_sha256, cpu_trace.logits_sha256, "logits_sha256 mismatch on case {idx}");
            assert_eq!(gpu_trace.layer_merkle_root(), cpu_trace.layer_merkle_root(), "final_root mismatch on case {idx}");

            // Interleave an accelerated single-tile CUDA evaluation and verify bit-identity
            // AND verify it does not corrupt resident weights for the next fused call!
            if gpu_active {
                let mut x_i32 = [0i32; Q4K_BLOCK_ELEMS];
                unpack_x_q20(&cpu_trace.x_states[5], &mut x_i32).unwrap();
                let (tile_acc, tile_y) = gpu_engine
                    .cuda
                    .eval_tile_cuda(
                        &model.weights.blocks[5],
                        &x_i32,
                        cpu_trace.acc_states[5],
                        model.info.round_shift,
                    )
                    .unwrap();
                assert_eq!(tile_acc, cpu_trace.acc_states[6], "single-tile acc mismatch");
                assert_eq!(tile_y, cpu_trace.settled_q24[5], "single-tile y_q24 mismatch");
            }
        }

        // 2. Verify arbitrary non-default geometries (layers/phases/tiles/round_shift) AND
        //    both non-graph and CUDA Graph fused paths match CPU bit-for-bit!
        if gpu_active {
            // 2a. Power-of-two WeightMerkleTree geometries via full `ComputeEngine::run_trace`
            for (layers, phases, tiles, shift) in [
                (1u16, 2u16, 8u16, 20u8),
                (2u16, 2u16, 8u16, 28u8),
                (4u16, 4u16, 4u16, 16u8),
                (2u16, 4u16, 16u16, 24u8),
            ] {
                let total = (layers as usize) * (phases as usize) * (tiles as usize);
                let blocks = synthesize_model_q4k_blocks(99 + u32::from(shift), total);
                let tree = WeightMerkleTree::build(blocks);
                let session_id = [0xA5u8; 32];
                let prompt_hash = CourtSha::hashv(&[b"ARB_GEOM", &[shift, tiles as u8]]);

                let (cpu_t, _) = cpu_engine
                    .run_trace(session_id, 99, prompt_hash, layers, phases, tiles, shift, &tree)
                    .unwrap();
                let (gpu_t, _) = gpu_engine
                    .run_trace(session_id, 99, prompt_hash, layers, phases, tiles, shift, &tree)
                    .unwrap();

                assert_eq!(gpu_t.acc_states, cpu_t.acc_states);
                assert_eq!(gpu_t.settled_q24, cpu_t.settled_q24);
                assert_eq!(gpu_t.boundary_hashes, cpu_t.boundary_hashes);
                assert_eq!(gpu_t.layer_merkle_root(), cpu_t.layer_merkle_root());

                // Also verify direct non-graph fused path (`use_cuda_graph = false`)
                let mut x0 = [0i32; Q4K_BLOCK_ELEMS];
                unpack_x_q20(&cpu_t.x_states[0], &mut x0).unwrap();
                let direct = gpu_engine
                    .cuda
                    .eval_court_trace_cuda(
                        tree.root(),
                        &tree.blocks,
                        &x0,
                        (layers as usize) * (phases as usize),
                        tiles as usize,
                        shift,
                        false,
                    )
                    .unwrap();
                assert_eq!(direct.y_q24, cpu_t.settled_q24);
            }

            // 2b. Non-power-of-two `(num_phases, tile_count, round_shift)` directly on fused CUDA
            for (num_phases, tile_count, shift) in [(3usize, 3usize, 20u8), (5usize, 6usize, 28u8)] {
                let total = num_phases * tile_count;
                let blocks = synthesize_model_q4k_blocks(200 + total as u32, total);
                let mut x_cur = [0u8; X_Q20_BYTES];
                derive_initial_x_q20_bytes::<CourtSha>(&[0x5Au8; 32], &mut x_cur);
                let mut x0 = [0i32; Q4K_BLOCK_ELEMS];
                unpack_x_q20(&x_cur, &mut x0).unwrap();

                let fused = gpu_engine
                    .cuda
                    .eval_court_trace_cuda(
                        [total as u8; 32],
                        &blocks,
                        &x0,
                        num_phases,
                        tile_count,
                        shift,
                        true,
                    )
                    .unwrap();

                for phase in 0..num_phases {
                    let mut acc: Acc = [0, 0];
                    let mut last_y = 0i64;
                    for t in 0..tile_count {
                        let step = phase * tile_count + t;
                        acc = eval_q4k_tile_acc(&x_cur, &blocks[step], acc).unwrap();
                        last_y = acc_round(&acc, u32::from(shift));
                        assert_eq!(fused.acc_out[step], acc);
                        assert_eq!(fused.y_q24[step], last_y);
                    }
                    let mut x_next = [0u8; X_Q20_BYTES];
                    phase_end_next_x_bytes(&x_cur, last_y, &mut x_next);
                    let mut gpu_x_next = [0u8; X_Q20_BYTES];
                    pack_x_q20(&fused.x_phases[phase], &mut gpu_x_next);
                    assert_eq!(gpu_x_next, x_next);
                    x_cur = x_next;
                }
            }

            // 3. Quick warm latency measurement of the fused 64-tile GPU court trace
            let model = gpu_engine.get_model(1).unwrap();
            let mut x0 = [0i32; Q4K_BLOCK_ELEMS];
            let mut x0_bytes = [0u8; X_Q20_BYTES];
            derive_initial_x_q20_bytes::<CourtSha>(&[0x77u8; 32], &mut x0_bytes);
            unpack_x_q20(&x0_bytes, &mut x0).unwrap();

            // Warmup (uploads weights + captures CUDA Graph)
            for _ in 0..5 {
                let _ = gpu_engine
                    .cuda
                    .eval_court_trace_cuda(model.weights.root(), &model.weights.blocks, &x0, 16, 4, 24, true)
                    .unwrap();
            }
            let iters = 100u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = gpu_engine
                    .cuda
                    .eval_court_trace_cuda(model.weights.root(), &model.weights.blocks, &x0, 16, 4, 24, true)
                    .unwrap();
            }
            let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iters);
            eprintln!(
                "[fused-cuda-bench] 64-tile GPU court trace avg = {:.1} us ({:.4} ms) over {} iters",
                avg_us,
                avg_us / 1000.0,
                iters
            );
        }
    }
}
