//! Deterministic `vminfer` integer Q4_K_M inference engine, model weight Merkle registry,
//! bounded session trace cache, and automatic `ComputeCourt` bisection defender.

use crate::cuda_ffi::{CudaTileBackend, GpuStatus};
use anyhow::{anyhow, bail, Result};
use ed25519_dalek::SigningKey;
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, RwLock};
use std::time::Instant;
use unbound_common::vminfer::{
    engine::Sha,
    kernels::{acc_round, Acc},
};
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::MAX_RECEIPT_TOKENS,
    state::{
        DisputeAccount, DISPUTE_STATUS_ACTIVE, IX_RESOLVE_SINGLE_TILE, MIN_NODE_BOND_LAMPORTS,
        STAGE_LAYER, STAGE_PHASE, STAGE_TILE, TURN_DEFENDER,
    },
    tile::{
        acc_to_bytes, derive_initial_x_q20_bytes, eval_q4k_tile_acc,
        eval_single_tile_expected_hash, next_chain_hash, phase_end_next_x_bytes, state_hash,
        ACC_BYTES, Q4K_BLOCK_BYTES, Q4K_BLOCK_ELEMS, X_Q20_BYTES, X_Q20_MAX_ABS,
    },
    watchtower::{
        boundary_step_for_mid, CommitmentReceipt, ExecutionTrace, TileWitness, WeightMerkleTree,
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

#[derive(Clone)]
pub struct CachedSession {
    pub trace: ExecutionTrace,
    pub receipt: CommitmentReceipt,
    pub model_weight_root: [u8; 32],
    pub backend: String,
    pub voucher_verified: bool,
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
        }
    }

    pub fn node_pubkey_bytes(&self) -> [u8; 32] {
        self.node_sk.verifying_key().to_bytes()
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
            trace,
            receipt: receipt.clone(),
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

        let mut chain_cur = [0u8; 32];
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

        for (step, block) in weights.blocks.iter().enumerate().take(total_tiles) {
            let (acc_out, y_q24) = if use_cuda {
                unpack_x_q20(&x_cur, &mut x_i32)?;
                self.cuda
                    .eval_tile_cuda(block, &x_i32, acc_cur, round_shift)?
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

            let is_phase_end = (step + 1).is_multiple_of(tile_count as usize);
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
                (step + 1) as u32,
                &chain_cur,
                &x_cur,
                &acc_to_bytes(acc_cur),
            ));
        }

        Ok((
            ExecutionTrace {
                session_id,
                model_id,
                prompt_hash,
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

    /// Computes the exact defender bisection midpoint hash for any cached session.
    pub fn defender_midpoint(
        &self,
        session_id: &[u8; 32],
        stage: u8,
        range_lo: u16,
        range_hi: u16,
        disputed_layer: u16,
        disputed_phase: u16,
    ) -> Result<MidpointDefense> {
        let cached = self
            .cache
            .read()
            .map_err(|_| anyhow!("session cache lock poisoned"))?
            .get(session_id)
            .ok_or_else(|| anyhow!("session not found in cache"))?;

        if stage > STAGE_TILE {
            bail!("invalid bisection stage {stage} (expected 0=layer, 1=phase, 2=tile)");
        }
        let stage_limit = match stage {
            STAGE_LAYER => cached.trace.layer_count,
            STAGE_PHASE => cached.trace.phase_count,
            _ => cached.trace.tile_count,
        };
        if range_lo >= range_hi || range_hi > stage_limit || (range_hi - range_lo) < 2 {
            bail!(
                "invalid bisection bracket [{range_lo}, {range_hi}) for stage {stage} (limit {stage_limit})"
            );
        }
        if disputed_layer >= cached.trace.layer_count {
            bail!("disputed_layer {disputed_layer} out of bounds");
        }
        if disputed_phase >= cached.trace.phase_count {
            bail!("disputed_phase {disputed_phase} out of bounds");
        }

        let dummy_dispute = DisputeAccount {
            session_id: *session_id,
            node_pubkey: self.node_pubkey_bytes(),
            challenger: [0u8; 32],
            model_weight_root: cached.model_weight_root,
            prompt_hash: cached.trace.prompt_hash,
            logits_sha256: cached.trace.logits_sha256,
            left_hash: [0u8; 32],
            right_hash: [0u8; 32],
            pending_mid_hash: [0u8; 32],
            slash_stake: MIN_NODE_BOND_LAMPORTS,
            deadline_slot: 0,
            model_id: cached.trace.model_id,
            layer_count: cached.trace.layer_count,
            phase_count: cached.trace.phase_count,
            tile_count: cached.trace.tile_count,
            range_lo,
            range_hi,
            disputed_layer,
            disputed_phase,
            disputed_tile: 0,
            stage,
            round: 0,
            turn: TURN_DEFENDER,
            status: DISPUTE_STATUS_ACTIVE,
            round_shift: cached.trace.round_shift,
            bump: 0,
        };

        let mid = range_lo + (range_hi - range_lo) / 2;
        let left_step = boundary_step_for_mid(&dummy_dispute, range_lo);
        let mid_step = boundary_step_for_mid(&dummy_dispute, mid);
        let right_step = boundary_step_for_mid(&dummy_dispute, range_hi);

        Ok(MidpointDefense {
            session_id: *session_id,
            stage,
            mid,
            boundary_step: mid_step,
            mid_hash: cached.trace.boundary_hashes[mid_step],
            left_hash: cached.trace.boundary_hashes[left_step],
            right_hash: cached.trace.boundary_hashes[right_step],
        })
    }

    /// Builds and self-verifies the single-tile Q4_K Merkle proof & pre-state witness
    /// for `0x07 ResolveSingleTile` on any cached session.
    pub fn defender_tile_proof(
        &self,
        session_id: &[u8; 32],
        disputed_layer: u16,
        disputed_phase: u16,
        disputed_tile: u16,
    ) -> Result<TileProofDefense> {
        let cached = self
            .cache
            .read()
            .map_err(|_| anyhow!("session cache lock poisoned"))?
            .get(session_id)
            .ok_or_else(|| anyhow!("session not found in cache"))?;

        let trace = &cached.trace;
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
            proof_nodes: model.weights.proof_bytes(global_tile_idx),
            chain_in: trace.chain_states[idx],
            x_q20_bytes: trace.x_states[idx],
            acc_in_bytes: acc_to_bytes(trace.acc_states[idx]),
            q4k_block: model.weights.blocks[idx],
        };

        // Self-verify against the exact sBPFv3 `ResolveSingleTile` math
        let (expected_right_hash, acc_out, y_q24) = eval_single_tile_expected_hash::<CourtSha>(
            session_id,
            trace.model_id,
            global_tile_idx,
            trace.tile_count,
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
            model_weight_root: cached.model_weight_root,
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
