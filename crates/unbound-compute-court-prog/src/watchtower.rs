//! Rust Watchtower, Parameterized `ceil(log2(total_steps))` Interactive Bisection Simulator,
//! Dense & Sparse Trace Builders (64-step, 660K-step, 660M-step), and Solana Instruction Builders
//! for `ComputeCourt`.
//!
//! Host-only (`#[cfg(not(any(target_os = "solana", target_arch = "bpf")))]`).

use crate::processor::{CourtSha, LOTTERY_COMMIT_DOMAIN, OPEN_DISPUTE_HEADER_LEN};
use crate::receipt::{ChunkVoucherView, RECEIPT_DOMAIN, RECEIPT_HEADER_LEN};
use crate::state::*;
use crate::tile::{
    acc_to_bytes, compute_contextual_initial_state_hash, court_weight_leaf,
    derive_initial_chain_hash, derive_initial_x_q20_bytes, eval_q4k_tile_acc,
    eval_single_tile_expected_hash, next_chain_hash, phase_end_next_x_bytes, state_hash,
    ACC_BYTES, Q4K_BLOCK_BYTES, X_Q20_BYTES,
};
use ed25519_dalek::{Signature, Signer as DalekSigner, SigningKey, VerifyingKey};
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use unbound_common::onchain::{CANONICAL_BURN_VAULT, CANONICAL_TREASURY};
use unbound_common::vminfer::{
    engine::{node_hash, Sha},
    kernels::{acc_round, Acc},
};

// ============================================================================
// Off-Chain Signed Commitment Receipt & Payment Voucher
// ============================================================================

/// Off-chain signed Commitment Receipt:
/// `(session_id, model_id, prompt_hash, output_tokens, layer_merkle_root, logits_sha256, node_pubkey, ed25519_sig)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitmentReceipt {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub prompt_hash: [u8; 32],
    pub output_tokens: Vec<u32>,
    pub layer_merkle_root: [u8; 32],
    pub logits_sha256: [u8; 32],
    pub node_pubkey: [u8; 32],
    pub ed25519_sig: [u8; 64],
}

impl CommitmentReceipt {
    pub fn encode_preimage(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(RECEIPT_HEADER_LEN + self.output_tokens.len() * 4);
        out.extend_from_slice(&RECEIPT_DOMAIN);
        out.extend_from_slice(&self.session_id);
        out.extend_from_slice(&self.model_id.to_le_bytes());
        out.extend_from_slice(&self.prompt_hash);
        out.extend_from_slice(&self.layer_merkle_root);
        out.extend_from_slice(&self.logits_sha256);
        out.extend_from_slice(&self.node_pubkey);
        out.extend_from_slice(&(self.output_tokens.len() as u16).to_le_bytes());
        for &tok in &self.output_tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        out
    }

    pub fn sign(
        node_sk: &SigningKey,
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        output_tokens: Vec<u32>,
        layer_merkle_root: [u8; 32],
        logits_sha256: [u8; 32],
    ) -> Self {
        let node_pubkey = node_sk.verifying_key().to_bytes();
        let mut r = Self {
            session_id,
            model_id,
            prompt_hash,
            output_tokens,
            layer_merkle_root,
            logits_sha256,
            node_pubkey,
            ed25519_sig: [0u8; 64],
        };
        let preimage = r.encode_preimage();
        let sig: Signature = node_sk.sign(&preimage);
        r.ed25519_sig = sig.to_bytes();
        r
    }

    pub fn verify_strict(&self) -> bool {
        let Ok(vk) = VerifyingKey::from_bytes(&self.node_pubkey) else {
            return false;
        };
        let sig = Signature::from_bytes(&self.ed25519_sig);
        vk.verify_strict(&self.encode_preimage(), &sig).is_ok()
    }

    pub fn sha256(&self) -> [u8; 32] {
        CourtSha::hashv(&[&self.encode_preimage(), &self.ed25519_sig])
    }
}

/// Off-chain user-signed Per-Chunk Payment Voucher.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignedChunkVoucher {
    pub voucher: ChunkVoucherView,
    pub ed25519_sig: [u8; 64],
}

impl SignedChunkVoucher {
    pub fn sign(user_sk: &SigningKey, voucher: ChunkVoucherView) -> Self {
        let preimage = voucher.encode();
        let sig: Signature = user_sk.sign(&preimage);
        Self {
            voucher,
            ed25519_sig: sig.to_bytes(),
        }
    }

    pub fn verify_strict(&self) -> bool {
        let Ok(vk) = VerifyingKey::from_bytes(&self.voucher.user_pubkey) else {
            return false;
        };
        let sig = Signature::from_bytes(&self.ed25519_sig);
        vk.verify_strict(&self.voucher.encode(), &sig).is_ok()
    }
}

// ============================================================================
// Deterministic Q4_K Model Weight Merkle Tree & Execution Traces
// ============================================================================

/// Balanced binary Merkle tree over Q4_K tile blocks matching `court_weight_leaf` + `climb_u64`.
#[derive(Clone, Debug)]
pub struct WeightMerkleTree {
    pub blocks: Vec<[u8; Q4K_BLOCK_BYTES]>,
    levels: Vec<Vec<[u8; 32]>>,
}

impl WeightMerkleTree {
    pub fn build(blocks: Vec<[u8; Q4K_BLOCK_BYTES]>) -> Self {
        assert!(!blocks.is_empty() && blocks.len().is_power_of_two());
        let mut level: Vec<[u8; 32]> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| court_weight_leaf::<CourtSha>(i as u64, b))
            .collect();
        let mut levels = vec![level.clone()];
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len() / 2);
            for pair in level.as_chunks::<2>().0 {
                next.push(node_hash::<CourtSha>(&pair[0], &pair[1]));
            }
            levels.push(next.clone());
            level = next;
        }
        Self { blocks, levels }
    }

    pub fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }

    pub fn depth(&self) -> u8 {
        ceil_log2_u64(self.blocks.len() as u64)
    }

    pub fn proof_bytes(&self, tile_idx: u64) -> Vec<u8> {
        let d = self.depth() as usize;
        let mut out = Vec::with_capacity(d * 32);
        let mut idx = tile_idx as usize;
        for level in &self.levels[..d] {
            let sib = idx ^ 1;
            out.extend_from_slice(&level[sib]);
            idx >>= 1;
        }
        out
    }
}

/// Optional fault injection targeting a single step (e.g., 1-bit flip in the tile's accumulator).
#[derive(Clone, Copy, Debug)]
pub struct TileCorruption {
    pub global_tile_idx: u32,
    pub flip_bit_mask: u64,
}

/// Complete deterministic execution trace over `(layer_count * phase_count * tile_count)` Q4_K tiles.
#[derive(Clone, Debug)]
pub struct ExecutionTrace {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub prompt_hash: [u8; 32],
    pub kv_checkpoint_root: [u8; 32],
    pub prev_receipt_hash: [u8; 32],
    pub layer_count: u16,
    pub phase_count: u16,
    pub tile_count: u16,
    pub round_shift: u8,
    /// Rolling commitment chain `chain[0..=total_tiles]`.
    pub chain_states: Vec<[u8; 32]>,
    /// `x_q20` bytes entering each step `0..=total_tiles`.
    pub x_states: Vec<[u8; X_Q20_BYTES]>,
    /// `Acc` (`[u64; 2]`) entering each step `0..=total_tiles`.
    pub acc_states: Vec<Acc>,
    /// Settled Q24 outputs per tile `0..total_tiles`.
    pub settled_q24: Vec<i64>,
    /// Boundary hashes `H[0..=total_tiles]`, where `H[total_tiles] == layer_merkle_root`.
    pub boundary_hashes: Vec<[u8; 32]>,
    pub logits_sha256: [u8; 32],
}

impl ExecutionTrace {
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        layer_count: u16,
        phase_count: u16,
        tile_count: u16,
        round_shift: u8,
        weights: &WeightMerkleTree,
        corruption: Option<TileCorruption>,
    ) -> Self {
        Self::run_with_context(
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
            corruption,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_with_context(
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
        corruption: Option<TileCorruption>,
    ) -> Self {
        let total_tiles =
            (layer_count as usize) * (phase_count as usize) * (tile_count as usize);
        assert_eq!(weights.blocks.len(), total_tiles);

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
        for (step, block) in weights.blocks.iter().enumerate().take(total_tiles) {
            let mut acc_out =
                eval_q4k_tile_acc(&x_cur, block, acc_cur).expect("valid 20-bit x_q20");
            if let Some(c) = corruption {
                if c.global_tile_idx == step as u32 {
                    acc_out[0] ^= c.flip_bit_mask;
                }
            }
            let y_q24 = acc_round(&acc_out, round_shift as u32);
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
                (step + 1) as u64,
                &chain_cur,
                &x_cur,
                &acc_to_bytes(acc_cur),
            ));
        }

        Self {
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
        }
    }

    pub fn layer_merkle_root(&self) -> [u8; 32] {
        *self.boundary_hashes.last().unwrap()
    }
}

/// Sparse large-scale trace oracle for testing 20-round (~660K-step), 30-round (~660M-step),
/// and 32+-round frontier traces in milliseconds while running the 100% real Q4_K_M single-step
/// `eval_single_tile_expected_hash` + real weight Merkle proof at the disputed leaf step `pivot_step`.
#[derive(Clone, Debug)]
pub struct SparseLargeTraceOracle {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub prompt_hash: [u8; 32],
    pub kv_checkpoint_root: [u8; 32],
    pub prev_receipt_hash: [u8; 32],
    pub total_steps: u64,
    pub phase_stride: u32,
    pub round_shift: u8,
    pub pivot_step: u64,
    pub pivot_chain_in: [u8; 32],
    pub pivot_x_q20: [u8; X_Q20_BYTES],
    pub pivot_acc_in: Acc,
    pub pivot_left_hash: [u8; 32],
    pub honest_pivot_right_hash: [u8; 32],
    pub corrupt_pivot_right_hash: [u8; 32],
    pub initial_hash: [u8; 32],
}

impl SparseLargeTraceOracle {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        session_id: [u8; 32],
        model_id: u32,
        prompt_hash: [u8; 32],
        kv_checkpoint_root: [u8; 32],
        prev_receipt_hash: [u8; 32],
        total_steps: u64,
        phase_stride: u32,
        round_shift: u8,
        pivot_step: u64,
        weights: &WeightMerkleTree,
        flip_bit_mask: Option<u64>,
    ) -> Self {
        assert!(total_steps >= 1 && pivot_step < total_steps);
        let initial_hash = compute_contextual_initial_state_hash::<CourtSha>(
            &session_id,
            model_id,
            &prompt_hash,
            &kv_checkpoint_root,
            &prev_receipt_hash,
        );

        let mut pivot_x_q20 = [0u8; X_Q20_BYTES];
        derive_initial_x_q20_bytes::<CourtSha>(&prompt_hash, &mut pivot_x_q20);
        let (pivot_chain_in, pivot_acc_in) = if pivot_step == 0 {
            (
                derive_initial_chain_hash::<CourtSha>(&kv_checkpoint_root, &prev_receipt_hash),
                [0u64, 0u64],
            )
        } else {
            let chain = CourtSha::hashv(&[
                b"SPARSE_PIVOT_CHAIN",
                &session_id,
                &kv_checkpoint_root,
                &prev_receipt_hash,
                &pivot_step.to_le_bytes(),
            ]);
            let acc = if pivot_step.is_multiple_of(phase_stride as u64) {
                [0u64, 0u64]
            } else {
                [0x0000_0000_0012_3456u64, 0u64]
            };
            (chain, acc)
        };

        let pivot_left_hash = state_hash::<CourtSha>(
            &session_id,
            model_id,
            pivot_step,
            &pivot_chain_in,
            &pivot_x_q20,
            &acc_to_bytes(pivot_acc_in),
        );

        let weight_idx = (pivot_step % (weights.blocks.len() as u64)) as usize;
        let q4k_block = &weights.blocks[weight_idx];

        let (honest_pivot_right_hash, acc_out, _) = eval_single_tile_expected_hash::<CourtSha>(
            &session_id,
            model_id,
            pivot_step,
            phase_stride,
            round_shift,
            &pivot_chain_in,
            &pivot_x_q20,
            pivot_acc_in,
            q4k_block,
        )
        .expect("valid pivot step eval");

        let corrupt_pivot_right_hash = if let Some(mask) = flip_bit_mask {
            let mut bad_acc = acc_out;
            bad_acc[0] ^= mask;
            let bad_y = acc_round(&bad_acc, round_shift as u32);
            let bad_acc_bytes = acc_to_bytes(bad_acc);
            let bad_chain = next_chain_hash::<CourtSha>(&pivot_chain_in, &bad_acc_bytes, bad_y);
            if (pivot_step + 1).is_multiple_of(phase_stride as u64) {
                crate::tile::phase_end_requantize_and_hash::<CourtSha>(
                    &session_id,
                    model_id,
                    pivot_step + 1,
                    &bad_chain,
                    &pivot_x_q20,
                    bad_y,
                )
            } else {
                state_hash::<CourtSha>(
                    &session_id,
                    model_id,
                    pivot_step + 1,
                    &bad_chain,
                    &pivot_x_q20,
                    &bad_acc_bytes,
                )
            }
        } else {
            honest_pivot_right_hash
        };

        Self {
            session_id,
            model_id,
            prompt_hash,
            kv_checkpoint_root,
            prev_receipt_hash,
            total_steps,
            phase_stride,
            round_shift,
            pivot_step,
            pivot_chain_in,
            pivot_x_q20,
            pivot_acc_in,
            pivot_left_hash,
            honest_pivot_right_hash,
            corrupt_pivot_right_hash,
            initial_hash,
        }
    }

    pub fn honest_hash_at(&self, step: u64) -> [u8; 32] {
        if step == 0 {
            return self.initial_hash;
        }
        if step == self.pivot_step {
            return self.pivot_left_hash;
        }
        if step == self.pivot_step + 1 {
            return self.honest_pivot_right_hash;
        }
        CourtSha::hashv(&[
            b"SPARSE_HONEST_STEP",
            &self.session_id,
            &self.initial_hash,
            &step.to_le_bytes(),
        ])
    }

    pub fn defender_hash_at(&self, step: u64) -> [u8; 32] {
        if step <= self.pivot_step {
            return self.honest_hash_at(step);
        }
        if step == self.pivot_step + 1 {
            return self.corrupt_pivot_right_hash;
        }
        CourtSha::hashv(&[
            b"SPARSE_DEFENDER_STEP",
            &self.session_id,
            &self.corrupt_pivot_right_hash,
            &step.to_le_bytes(),
        ])
    }

    pub fn defender_final_root(&self) -> [u8; 32] {
        self.defender_hash_at(self.total_steps)
    }

    pub fn honest_final_root(&self) -> [u8; 32] {
        self.honest_hash_at(self.total_steps)
    }

    pub fn build_pivot_witness(&self, weights: &WeightMerkleTree) -> TileWitness {
        let weight_idx = self.pivot_step % (weights.blocks.len() as u64);
        TileWitness {
            proof_depth: weights.depth(),
            proof_nodes: weights.proof_bytes(weight_idx),
            chain_in: self.pivot_chain_in,
            x_q20_bytes: self.pivot_x_q20,
            acc_in_bytes: acc_to_bytes(self.pivot_acc_in),
            q4k_block: weights.blocks[weight_idx as usize],
        }
    }
}

/// Legacy staged coordinate helper mapping `(stage, mid, disputed_layer, disputed_phase)` into a
/// global step index for backward-compatible HTTP defender routes.
pub fn boundary_step_for_stage(
    stage: u8,
    mid: u16,
    disputed_layer: u16,
    disputed_phase: u16,
    phase_count: u16,
    tile_count: u16,
) -> usize {
    let tiles_per_phase = tile_count as usize;
    let tiles_per_layer = (phase_count as usize) * tiles_per_phase;
    match stage {
        STAGE_LAYER => (mid as usize) * tiles_per_layer,
        STAGE_PHASE => {
            (disputed_layer as usize) * tiles_per_layer + (mid as usize) * tiles_per_phase
        }
        _ => {
            (disputed_layer as usize) * tiles_per_layer
                + (disputed_phase as usize) * tiles_per_phase
                + (mid as usize)
        }
    }
}

/// Witness payload needed to resolve a single disputed tile on-chain via `ResolveSingleTile`.
#[derive(Clone, Debug)]
pub struct TileWitness {
    pub proof_depth: u8,
    pub proof_nodes: Vec<u8>,
    pub chain_in: [u8; 32],
    pub x_q20_bytes: [u8; X_Q20_BYTES],
    pub acc_in_bytes: [u8; ACC_BYTES],
    pub q4k_block: [u8; Q4K_BLOCK_BYTES],
}

/// Interactive Watchtower & Defender Bisection Simulator over arbitrary parameterized `DisputeAccount`.
pub struct WatchtowerSimulator<'a> {
    pub weights: &'a WeightMerkleTree,
    pub honest_trace: &'a ExecutionTrace,
    pub defender_trace: &'a ExecutionTrace,
}

impl<'a> WatchtowerSimulator<'a> {
    pub fn new(
        weights: &'a WeightMerkleTree,
        honest_trace: &'a ExecutionTrace,
        defender_trace: &'a ExecutionTrace,
    ) -> Self {
        Self {
            weights,
            honest_trace,
            defender_trace,
        }
    }

    pub fn defender_mid_hash(&self, dispute: &DisputeAccount) -> [u8; 32] {
        let mid = dispute.current_mid() as usize;
        self.defender_trace.boundary_hashes[mid]
    }

    pub fn challenger_choose_right(&self, dispute: &DisputeAccount, defender_mid: [u8; 32]) -> bool {
        let mid = dispute.current_mid() as usize;
        self.honest_trace.boundary_hashes[mid] == defender_mid
    }

    pub fn build_tile_witness(&self, dispute: &DisputeAccount) -> TileWitness {
        let idx = dispute.disputed_step as usize;
        let weight_idx = dispute.weight_tile_idx();
        TileWitness {
            proof_depth: self.weights.depth(),
            proof_nodes: self.weights.proof_bytes(weight_idx),
            chain_in: self.honest_trace.chain_states[idx],
            x_q20_bytes: self.honest_trace.x_states[idx],
            acc_in_bytes: acc_to_bytes(self.honest_trace.acc_states[idx]),
            q4k_block: self.weights.blocks[weight_idx as usize],
        }
    }

    /// Simulates all `ceil(log2(total_steps))` bisection rounds purely off-chain and returns the
    /// isolated `(layer, phase, tile, global_idx)` coordinate.
    pub fn simulate_offchain_bisection(&self) -> (u16, u16, u16, u32) {
        let total_steps = (self.honest_trace.layer_count as u64)
            * (self.honest_trace.phase_count as u64)
            * (self.honest_trace.tile_count as u64);
        let mut disp = DisputeAccount {
            session_id: self.honest_trace.session_id,
            node_pubkey: [0u8; 32],
            challenger: [0u8; 32],
            weights_root: self.weights.root(),
            prompt_hash: self.honest_trace.prompt_hash,
            logits_sha256: self.defender_trace.logits_sha256,
            kv_checkpoint_root: self.honest_trace.kv_checkpoint_root,
            prev_receipt_hash: self.honest_trace.prev_receipt_hash,
            left_hash: self.honest_trace.boundary_hashes[0],
            right_hash: self.defender_trace.layer_merkle_root(),
            pending_mid_hash: [0u8; 32],
            slash_stake: MIN_NODE_BOND_LAMPORTS,
            deadline_slot: BISECTION_TIMEOUT_SLOTS,
            total_steps,
            weight_tile_count: self.weights.blocks.len() as u64,
            range_lo: 0,
            range_hi: total_steps,
            disputed_step: 0,
            model_id: self.honest_trace.model_id,
            phase_stride: self.honest_trace.tile_count as u32,
            max_rounds: ceil_log2_u64(total_steps),
            round: 0,
            turn: TURN_DEFENDER,
            status: if total_steps == 1 {
                DISPUTE_STATUS_READY_TO_RESOLVE
            } else {
                DISPUTE_STATUS_ACTIVE
            },
            round_shift: self.honest_trace.round_shift,
            bump: 0,
        };

        while disp.status == DISPUTE_STATUS_ACTIVE {
            let mid_hash = self.defender_mid_hash(&disp);
            let choose_right = self.challenger_choose_right(&disp, mid_hash);
            let mid = disp.current_mid();
            if choose_right {
                disp.range_lo = mid;
                disp.left_hash = mid_hash;
            } else {
                disp.range_hi = mid;
                disp.right_hash = mid_hash;
            }
            disp.round += 1;
            if disp.range_hi - disp.range_lo == 1 {
                disp.disputed_step = disp.range_lo;
                disp.status = DISPUTE_STATUS_READY_TO_RESOLVE;
            }
        }
        assert!(disp.round <= disp.max_rounds);
        let global_idx = disp.disputed_step as u32;
        let tpc = self.honest_trace.tile_count as u32;
        let ppl = self.honest_trace.phase_count as u32;
        let l = (global_idx / (ppl * tpc)) as u16;
        let p = ((global_idx % (ppl * tpc)) / tpc) as u16;
        let t = (global_idx % tpc) as u16;
        (l, p, t, global_idx)
    }
}

// ============================================================================
// PDA Derivations & Solana Instruction Builders
// ============================================================================

fn addr_from_pinocchio(a: pinocchio::Address) -> Address {
    Address::new_from_array(*a.as_array())
}

pub fn find_node_pda(program_id: &Address, node_pubkey: &[u8; 32]) -> (Address, u8) {
    Address::find_program_address(&[NODE_SEED, node_pubkey], program_id)
}

pub fn find_dispute_pda(program_id: &Address, session_id: &[u8; 32]) -> (Address, u8) {
    Address::find_program_address(&[DISPUTE_SEED, session_id], program_id)
}

pub fn find_escrow_pda(program_id: &Address, session_id: &[u8; 32]) -> (Address, u8) {
    Address::find_program_address(&[ESCROW_SEED, session_id], program_id)
}

pub fn find_lottery_pda(program_id: &Address) -> (Address, u8) {
    Address::find_program_address(&[LOTTERY_SEED], program_id)
}

pub fn compute_lottery_commit_hash(
    watchtower: &Address,
    session_id: &[u8; 32],
    secret_nonce: &[u8; 32],
) -> [u8; 32] {
    CourtSha::hashv(&[
        LOTTERY_COMMIT_DOMAIN,
        watchtower.as_ref(),
        session_id,
        secret_nonce,
    ])
}

/// Builds a canonical native Solana `Ed25519SigVerify` precompile instruction.
pub fn build_ed25519_precompile_ix(
    pubkey: &[u8; 32],
    signature: &[u8; 64],
    message: &[u8],
) -> Instruction {
    let pk_off: u16 = 16;
    let sig_off: u16 = 16 + 32;
    let msg_off: u16 = 16 + 32 + 64;
    let msg_size: u16 = message.len() as u16;

    let mut data = Vec::with_capacity(112 + message.len());
    data.push(1u8);
    data.push(0u8);
    data.extend_from_slice(&sig_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&pk_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&msg_off.to_le_bytes());
    data.extend_from_slice(&msg_size.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(pubkey);
    data.extend_from_slice(signature);
    data.extend_from_slice(message);

    Instruction {
        program_id: addr_from_pinocchio(ED25519_PROGRAM_ID),
        accounts: vec![],
        data,
    }
}

pub fn ix_register_node(
    program_id: Address,
    operator: Address,
    node_pubkey: Address,
    bond_lamports: u64,
) -> Instruction {
    let (node_pda, bump) = find_node_pda(&program_id, node_pubkey.as_array());
    let mut data = Vec::with_capacity(10);
    data.push(IX_REGISTER_NODE);
    data.push(bump);
    data.extend_from_slice(&bond_lamports.to_le_bytes());
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(operator, true),
            AccountMeta::new_readonly(node_pubkey, true),
            AccountMeta::new(node_pda, false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSTEM_PROGRAM_ID), false),
        ],
        data,
    }
}

pub fn ix_top_up_bond(
    program_id: Address,
    funder: Address,
    node_pubkey: &[u8; 32],
    amount_lamports: u64,
) -> Instruction {
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    let mut data = Vec::with_capacity(9);
    data.push(IX_TOP_UP_BOND);
    data.extend_from_slice(&amount_lamports.to_le_bytes());
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(funder, true),
            AccountMeta::new(node_pda, false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSTEM_PROGRAM_ID), false),
        ],
        data,
    }
}

pub fn ix_request_unbond(
    program_id: Address,
    operator: Address,
    node_pubkey: &[u8; 32],
) -> Instruction {
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(operator, true),
            AccountMeta::new(node_pda, false),
        ],
        data: vec![IX_REQUEST_UNBOND],
    }
}

pub fn ix_withdraw_bond(
    program_id: Address,
    operator: Address,
    node_pubkey: &[u8; 32],
) -> Instruction {
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(operator, true),
            AccountMeta::new(node_pda, false),
        ],
        data: vec![IX_WITHDRAW_BOND],
    }
}

/// Parameterized `0x04 OpenDispute` instruction builder supporting arbitrary `total_steps: u64`,
/// canonical `weights_root`, and optional multi-turn `kv_checkpoint_root` + `prev_receipt_hash`.
#[allow(clippy::too_many_arguments)]
pub fn ix_open_dispute_parameterized(
    program_id: Address,
    challenger: Address,
    receipt: &CommitmentReceipt,
    slash_stake: u64,
    total_steps: u64,
    weight_tile_count: u64,
    phase_stride: u32,
    round_shift: u8,
    weights_root: [u8; 32],
    kv_checkpoint_root: [u8; 32],
    prev_receipt_hash: [u8; 32],
) -> [Instruction; 2] {
    let preimage = receipt.encode_preimage();
    let ed_ix = build_ed25519_precompile_ix(&receipt.node_pubkey, &receipt.ed25519_sig, &preimage);
    let (node_pda, _) = find_node_pda(&program_id, &receipt.node_pubkey);
    let (dispute_pda, bump) = find_dispute_pda(&program_id, &receipt.session_id);

    let mut data = Vec::with_capacity(OPEN_DISPUTE_HEADER_LEN + preimage.len());
    data.push(IX_OPEN_DISPUTE);
    data.push(bump);
    data.extend_from_slice(&slash_stake.to_le_bytes());
    data.extend_from_slice(&total_steps.to_le_bytes());
    data.extend_from_slice(&weight_tile_count.to_le_bytes());
    data.extend_from_slice(&phase_stride.to_le_bytes());
    data.push(round_shift);
    data.extend_from_slice(&weights_root);
    data.extend_from_slice(&kv_checkpoint_root);
    data.extend_from_slice(&prev_receipt_hash);
    data.extend_from_slice(&(preimage.len() as u16).to_le_bytes());
    data.extend_from_slice(&preimage);

    let court_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(challenger, true),
            AccountMeta::new(node_pda, false),
            AccountMeta::new(dispute_pda, false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSVAR_INSTRUCTIONS_ID), false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSTEM_PROGRAM_ID), false),
        ],
        data,
    };
    [ed_ix, court_ix]
}

/// Legacy-signature helper delegating to `ix_open_dispute_parameterized` for `(L, P, T)` geometries.
#[allow(clippy::too_many_arguments)]
pub fn ix_open_dispute(
    program_id: Address,
    challenger: Address,
    receipt: &CommitmentReceipt,
    slash_stake: u64,
    layer_count: u16,
    phase_count: u16,
    tile_count: u16,
    round_shift: u8,
    weights_root: [u8; 32],
) -> [Instruction; 2] {
    let total_steps = (layer_count as u64) * (phase_count as u64) * (tile_count as u64);
    ix_open_dispute_parameterized(
        program_id,
        challenger,
        receipt,
        slash_stake,
        total_steps,
        total_steps,
        tile_count as u32,
        round_shift,
        weights_root,
        [0u8; 32],
        [0u8; 32],
    )
}

pub fn ix_bisect_defender(
    program_id: Address,
    node_pubkey: Address,
    session_id: &[u8; 32],
    mid_hash: [u8; 32],
) -> Instruction {
    let (dispute_pda, _) = find_dispute_pda(&program_id, session_id);
    let mut data = Vec::with_capacity(33);
    data.push(IX_BISECT_STEP);
    data.extend_from_slice(&mid_hash);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(node_pubkey, true),
            AccountMeta::new(dispute_pda, false),
        ],
        data,
    }
}

pub fn ix_bisect_challenger(
    program_id: Address,
    challenger: Address,
    session_id: &[u8; 32],
    choose_right: bool,
) -> Instruction {
    let (dispute_pda, _) = find_dispute_pda(&program_id, session_id);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(challenger, true),
            AccountMeta::new(dispute_pda, false),
        ],
        data: vec![IX_BISECT_STEP, u8::from(choose_right)],
    }
}

pub fn ix_timeout_slash(
    program_id: Address,
    caller: Address,
    session_id: &[u8; 32],
    node_pubkey: &[u8; 32],
    challenger: Address,
) -> Instruction {
    let (dispute_pda, _) = find_dispute_pda(&program_id, session_id);
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(caller, true),
            AccountMeta::new(dispute_pda, false),
            AccountMeta::new(node_pda, false),
            AccountMeta::new(challenger, false),
            AccountMeta::new(burn_vault, false),
        ],
        data: vec![IX_TIMEOUT_SLASH],
    }
}

pub fn ix_resolve_single_tile(
    program_id: Address,
    caller: Address,
    session_id: &[u8; 32],
    node_pubkey: &[u8; 32],
    challenger: Address,
    witness: &TileWitness,
) -> Instruction {
    let (dispute_pda, _) = find_dispute_pda(&program_id, session_id);
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);

    let mut data = Vec::with_capacity(
        2 + witness.proof_nodes.len() + 32 + X_Q20_BYTES + ACC_BYTES + Q4K_BLOCK_BYTES,
    );
    data.push(IX_RESOLVE_SINGLE_TILE);
    data.push(witness.proof_depth);
    data.extend_from_slice(&witness.proof_nodes);
    data.extend_from_slice(&witness.chain_in);
    data.extend_from_slice(&witness.x_q20_bytes);
    data.extend_from_slice(&witness.acc_in_bytes);
    data.extend_from_slice(&witness.q4k_block);

    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(caller, true),
            AccountMeta::new(dispute_pda, false),
            AccountMeta::new(node_pda, false),
            AccountMeta::new(challenger, false),
            AccountMeta::new(burn_vault, false),
        ],
        data,
    }
}

/// `0x0D CloseDispute`: reclaims 100% of temporary `DisputeAccount` rent after resolution.
pub fn ix_close_dispute(
    program_id: Address,
    caller: Address,
    session_id: &[u8; 32],
    rent_recipient: Address,
) -> Instruction {
    let (dispute_pda, _) = find_dispute_pda(&program_id, session_id);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(caller, true),
            AccountMeta::new(dispute_pda, false),
            AccountMeta::new(rent_recipient, false),
        ],
        data: vec![IX_CLOSE_DISPUTE],
    }
}

pub fn ix_open_session_escrow(
    program_id: Address,
    user: Address,
    node_pubkey: &[u8; 32],
    session_id: [u8; 32],
    deposit_lamports: u64,
    protocol_fee_bps: u16,
    ttl_slots: u64,
) -> Instruction {
    let (node_pda, _) = find_node_pda(&program_id, node_pubkey);
    let (escrow_pda, escrow_bump) = find_escrow_pda(&program_id, &session_id);
    let (lottery_pda, lottery_bump) = find_lottery_pda(&program_id);

    let mut data = Vec::with_capacity(53);
    data.push(IX_OPEN_SESSION_ESCROW);
    data.push(escrow_bump);
    data.push(lottery_bump);
    data.extend_from_slice(&session_id);
    data.extend_from_slice(&deposit_lamports.to_le_bytes());
    data.extend_from_slice(&protocol_fee_bps.to_le_bytes());
    data.extend_from_slice(&ttl_slots.to_le_bytes());

    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(user, true),
            AccountMeta::new_readonly(node_pda, false),
            AccountMeta::new(escrow_pda, false),
            AccountMeta::new(lottery_pda, false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSTEM_PROGRAM_ID), false),
        ],
        data,
    }
}

pub fn ix_settle_chunk_voucher(
    program_id: Address,
    node_signer: Address,
    node_payout: Address,
    signed_voucher: &SignedChunkVoucher,
) -> [Instruction; 2] {
    let preimage = signed_voucher.voucher.encode();
    let ed_ix = build_ed25519_precompile_ix(
        &signed_voucher.voucher.user_pubkey,
        &signed_voucher.ed25519_sig,
        &preimage,
    );
    let (escrow_pda, _) = find_escrow_pda(&program_id, &signed_voucher.voucher.session_id);
    let (lottery_pda, _) = find_lottery_pda(&program_id);
    let treasury = Address::new_from_array(CANONICAL_TREASURY);

    let mut data = Vec::with_capacity(1 + preimage.len());
    data.push(IX_SETTLE_CHUNK_VOUCHER);
    data.extend_from_slice(&preimage);

    let settle_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(node_signer, true),
            AccountMeta::new(escrow_pda, false),
            AccountMeta::new(node_payout, false),
            AccountMeta::new(treasury, false),
            AccountMeta::new(lottery_pda, false),
            AccountMeta::new_readonly(addr_from_pinocchio(SYSVAR_INSTRUCTIONS_ID), false),
        ],
        data,
    };
    [ed_ix, settle_ix]
}

pub fn ix_close_session_escrow(
    program_id: Address,
    user: Address,
    session_id: &[u8; 32],
) -> Instruction {
    let (escrow_pda, _) = find_escrow_pda(&program_id, session_id);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(user, true),
            AccountMeta::new(escrow_pda, false),
        ],
        data: vec![IX_CLOSE_SESSION_ESCROW],
    }
}

pub fn ix_lottery_commit(
    program_id: Address,
    watchtower: Address,
    commit_hash: [u8; 32],
) -> Instruction {
    let (lottery_pda, _) = find_lottery_pda(&program_id);
    let mut data = Vec::with_capacity(33);
    data.push(IX_LOTTERY_COMMIT);
    data.extend_from_slice(&commit_hash);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(watchtower, true),
            AccountMeta::new(lottery_pda, false),
        ],
        data,
    }
}

pub fn ix_lottery_reveal(
    program_id: Address,
    watchtower: Address,
    session_id: [u8; 32],
    secret_nonce: [u8; 32],
) -> Instruction {
    let (lottery_pda, _) = find_lottery_pda(&program_id);
    let mut data = Vec::with_capacity(65);
    data.push(IX_LOTTERY_REVEAL);
    data.extend_from_slice(&session_id);
    data.extend_from_slice(&secret_nonce);
    Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(watchtower, true),
            AccountMeta::new(lottery_pda, false),
        ],
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipt::CommitmentReceiptView;
    use crate::tile::{climb_u64, court_weight_leaf, eval_single_tile_expected_hash};
    use ed25519_dalek::SigningKey;

    fn deterministic_q4k_block(seed: u64) -> [u8; Q4K_BLOCK_BYTES] {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        let mut next_u8 = || -> u8 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        };
        let mut b = [0u8; Q4K_BLOCK_BYTES];
        let d_exp = 10u16 + (next_u8() as u16 % 10);
        let d_sign = ((next_u8() & 1) as u16) << 15;
        let d_mant = ((next_u8() as u16) << 2) & 0x3ff;
        let d_bits = d_sign | (d_exp << 10) | d_mant;

        let m_exp = 10u16 + (next_u8() as u16 % 10);
        let m_sign = ((next_u8() & 1) as u16) << 15;
        let m_mant = ((next_u8() as u16) << 2) & 0x3ff;
        let m_bits = m_sign | (m_exp << 10) | m_mant;

        b[0..2].copy_from_slice(&d_bits.to_le_bytes());
        b[2..4].copy_from_slice(&m_bits.to_le_bytes());
        for byte in &mut b[4..] {
            *byte = next_u8();
        }
        b
    }

    #[test]
    fn ceil_log2_parameterization_exact_across_scales() {
        assert_eq!(ceil_log2_u64(1), 0);
        assert_eq!(ceil_log2_u64(2), 1);
        assert_eq!(ceil_log2_u64(64), 6);
        assert_eq!(ceil_log2_u64(65), 7);
        assert_eq!(ceil_log2_u64(660_000), 20);
        assert_eq!(ceil_log2_u64(660_000_000), 30);
        assert_eq!(ceil_log2_u64(1u64 << 32), 32);
        assert_eq!(ceil_log2_u64((1u64 << 32) + 1), 33);
    }

    #[test]
    fn exhaustive_64_tile_1bit_corruption_isolated_in_6_rounds() {
        let blocks: Vec<[u8; Q4K_BLOCK_BYTES]> =
            (0..64u64).map(|i| deterministic_q4k_block(i + 100)).collect();
        let weights = WeightMerkleTree::build(blocks);
        let session_id = [0x11u8; 32];
        let prompt_hash = [0x22u8; 32];
        let honest = ExecutionTrace::run(session_id, 7, prompt_hash, 4, 4, 4, 24, &weights, None);

        for idx in 0..64u64 {
            let leaf = court_weight_leaf::<CourtSha>(idx, &weights.blocks[idx as usize]);
            let proof = weights.proof_bytes(idx);
            assert_eq!(climb_u64::<CourtSha>(leaf, idx, &proof), weights.root());
        }

        for target in 0..64u32 {
            let corrupt = ExecutionTrace::run(
                session_id,
                7,
                prompt_hash,
                4,
                4,
                4,
                24,
                &weights,
                Some(TileCorruption {
                    global_tile_idx: target,
                    flip_bit_mask: 1u64,
                }),
            );
            assert_ne!(honest.layer_merkle_root(), corrupt.layer_merkle_root());

            let sim = WatchtowerSimulator::new(&weights, &honest, &corrupt);
            let (l, p, t, global_idx) = sim.simulate_offchain_bisection();
            assert_eq!(global_idx, target);
            assert_eq!(l, (target / 16) as u16);
            assert_eq!(p, ((target % 16) / 4) as u16);
            assert_eq!(t, (target % 4) as u16);

            let (expected_next, _, _) = eval_single_tile_expected_hash::<CourtSha>(
                &session_id,
                7,
                target as u64,
                4,
                24,
                &honest.chain_states[target as usize],
                &honest.x_states[target as usize],
                honest.acc_states[target as usize],
                &weights.blocks[target as usize],
            )
            .unwrap();
            assert_eq!(expected_next, honest.boundary_hashes[target as usize + 1]);
            assert_ne!(expected_next, corrupt.boundary_hashes[target as usize + 1]);
        }
    }

    #[test]
    fn commitment_receipt_and_voucher_roundtrip_strict_ed25519() {
        let node_sk = SigningKey::from_bytes(&[0x42u8; 32]);
        let user_sk = SigningKey::from_bytes(&[0x55u8; 32]);
        let receipt = CommitmentReceipt::sign(
            &node_sk,
            [0xAA; 32],
            99,
            [0xBB; 32],
            vec![101, 202, 303, 404],
            [0xCC; 32],
            [0xDD; 32],
        );
        assert!(receipt.verify_strict());
        let preimage = receipt.encode_preimage();
        let parsed = CommitmentReceiptView::parse(&preimage).unwrap();
        assert_eq!(parsed.session_id, [0xAA; 32]);
        assert_eq!(parsed.model_id, 99);
        assert_eq!(parsed.output_tokens_len, 4);

        let mut tampered = receipt.clone();
        tampered.model_id += 1;
        assert!(!tampered.verify_strict());

        let voucher = SignedChunkVoucher::sign(
            &user_sk,
            ChunkVoucherView {
                session_id: [0xAA; 32],
                user_pubkey: user_sk.verifying_key().to_bytes(),
                node_pubkey: node_sk.verifying_key().to_bytes(),
                chunk_index: 1,
                chunk_tokens: 24,
                cumulative_tokens: 24,
                cumulative_lamports: 100_000,
                chunk_receipt_hash: receipt.sha256(),
            },
        );
        assert!(voucher.verify_strict());
    }
}
