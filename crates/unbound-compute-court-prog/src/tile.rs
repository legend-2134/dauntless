//! Bit-exact 20-bit integer Q4_K_M tile accumulator math shared across CPU, CUDA
//! (`kernels/vminfer_int_tile.cu`), and Solana sBPFv3 (`ResolveSingleTile`).
//!
//! Zero floating-point operations: delegates the Q4_K dot product directly to
//! `unbound_common::vminfer::kernels::tile_dot` and `acc_round` so that any single-tile
//! fraud-proof verification on-chain is 100% bit-identical to `unbound-vminfer-prog`.

use crate::state::CourtError;
use unbound_common::vminfer::{
    engine::Sha,
    fx::{norm_shift, shift},
    kernels::{acc_round, tile_dot, Acc, Q4_K},
};

/// Number of weights per GGUF Q4_K super-block.
pub const Q4K_BLOCK_ELEMS: usize = 256;
/// Byte length of one GGUF Q4_K super-block (2B d + 2B dmin + 12B scales + 128B nibbles).
pub const Q4K_BLOCK_BYTES: usize = 144;
/// Byte length of packed 20-bit signed activations (`256 * i32` LE).
pub const X_Q20_BYTES: usize = Q4K_BLOCK_ELEMS * 4;
/// Byte length of a 128-bit two's-complement row accumulator (`[u64; 2]` LE).
pub const ACC_BYTES: usize = 16;
/// Signed 20-bit magnitude ceiling (`|x| <= 2^20`), matching `vminfer::engine::quantize`.
pub const X_Q20_MAX_ABS: i32 = 1 << 20;

pub const STATE_HASH_DOMAIN: &[u8; 12] = b"CC_STATE_V1\0";
pub const CHAIN_HASH_DOMAIN: &[u8; 12] = b"CC_CHAIN_V1\0";
pub const INIT_X_DOMAIN: &[u8; 12] = b"CC_INITX_V1\0";

/// Encodes an `Acc` (`[u64; 2]`) to 16 little-endian bytes.
#[inline(always)]
pub fn acc_to_bytes(acc: Acc) -> [u8; ACC_BYTES] {
    let mut out = [0u8; ACC_BYTES];
    out[0..8].copy_from_slice(&acc[0].to_le_bytes());
    out[8..16].copy_from_slice(&acc[1].to_le_bytes());
    out
}

/// Decodes an `Acc` (`[u64; 2]`) from 16 little-endian bytes.
#[inline(always)]
pub fn acc_from_bytes(b: &[u8]) -> Acc {
    let lo = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let hi = u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    [lo, hi]
}

/// Canonical boundary state hash committing to `(session_id, model_id, step_idx, chain_hash, x_q20, acc)`.
///
/// Chaining `chain_hash` absorbs every single bit of every tile's 128-bit accumulator `acc_out`
/// and settled `y_q24` into `H[t+1]` through `H[total_tiles] == layer_merkle_root`, guaranteeing
/// that even a 1-bit flip in bit 0 of any tile cannot be masked by phase rounding or resets.
#[inline(never)]
pub fn state_hash<S: Sha>(
    session_id: &[u8; 32],
    model_id: u32,
    step_idx: u32,
    chain_hash: &[u8; 32],
    x_q20_bytes: &[u8],
    acc_bytes: &[u8; ACC_BYTES],
) -> [u8; 32] {
    let mid = model_id.to_le_bytes();
    let step = step_idx.to_le_bytes();
    S::hashv(&[
        STATE_HASH_DOMAIN,
        session_id,
        &mid,
        &step,
        chain_hash,
        x_q20_bytes,
        acc_bytes,
    ])
}

/// Advances the rolling per-tile commitment chain by absorbing all 128 bits of `acc_out` and `y_q24`.
#[inline(never)]
pub fn next_chain_hash<S: Sha>(
    prev_chain: &[u8; 32],
    acc_out_bytes: &[u8; ACC_BYTES],
    y_q24: i64,
) -> [u8; 32] {
    let y_bytes = y_q24.to_le_bytes();
    S::hashv(&[CHAIN_HASH_DOMAIN, prev_chain, acc_out_bytes, &y_bytes])
}

/// Deterministically derives the initial 20-bit activation vector `x_0` (`[i32; 256]` packed as
/// 1024 LE bytes) from `prompt_hash`, guaranteeing every entry lies in `[-2^20, 2^20 - 1]`.
///
/// Stack budget: ~1,100 bytes (well within sBPFv3 4KB stack frame limit).
#[inline(never)]
pub fn derive_initial_x_q20_bytes<S: Sha>(prompt_hash: &[u8; 32], out: &mut [u8; X_Q20_BYTES]) {
    let mut blk = 0u32;
    while blk < 32 {
        let ctr = blk.to_le_bytes();
        let digest = S::hashv(&[INIT_X_DOMAIN, prompt_hash, &ctr]);
        let mut lane = 0usize;
        while lane < 8 {
            let off = lane * 4;
            let raw = u32::from_le_bytes([
                digest[off],
                digest[off + 1],
                digest[off + 2],
                digest[off + 3],
            ]);
            // Map uniformly into [-2^20, 2^20 - 1], strictly within signed 20-bit range.
            let val: i32 = ((raw & 0x001F_FFFF) as i32) - X_Q20_MAX_ABS;
            let dst_off = (blk as usize * 8 + lane) * 4;
            out[dst_off..dst_off + 4].copy_from_slice(&val.to_le_bytes());
            lane += 1;
        }
        blk += 1;
    }
}

/// Computes `H[0]` on-chain in a dedicated stack frame (~1.2 KB total).
#[inline(never)]
pub fn compute_initial_state_hash<S: Sha>(
    session_id: &[u8; 32],
    model_id: u32,
    prompt_hash: &[u8; 32],
) -> [u8; 32] {
    let mut x0 = [0u8; X_Q20_BYTES];
    derive_initial_x_q20_bytes::<S>(prompt_hash, &mut x0);
    let zero_chain = [0u8; 32];
    let zero_acc = [0u8; ACC_BYTES];
    state_hash::<S>(session_id, model_id, 0, &zero_chain, &x0, &zero_acc)
}

/// Executes one exact 20-bit integer Q4_K_M tile dot-product using `unbound-vminfer-prog`'s
/// `kernels::tile_dot(Q4_K, ...)`.
///
/// Validates that every `x_q20` entry lies within `[-2^20, 2^20]` and computes the 16-element
/// block sums `bs[0..16]` directly from `x_q20` so `bs` can never be spoofed.
///
/// Stack budget: `x_i64` (2048B) + `bs` (128B) + locals (~128B) = ~2.3 KB (< 4KB sBPFv3 limit).
#[inline(never)]
pub fn eval_q4k_tile_acc(
    x_q20_bytes: &[u8],
    q4k_block: &[u8],
    acc_in: Acc,
) -> Result<Acc, CourtError> {
    if x_q20_bytes.len() != X_Q20_BYTES || q4k_block.len() != Q4K_BLOCK_BYTES {
        return Err(CourtError::ActivationOutOf20BitRange);
    }
    let mut x_i64 = [0i64; Q4K_BLOCK_ELEMS];
    let mut bs = [0i64; 16];
    let mut g = 0usize;
    while g < 16 {
        let mut sum = 0i64;
        let mut j = 0usize;
        while j < 16 {
            let idx = g * 16 + j;
            let off = idx * 4;
            let v = i32::from_le_bytes([
                x_q20_bytes[off],
                x_q20_bytes[off + 1],
                x_q20_bytes[off + 2],
                x_q20_bytes[off + 3],
            ]);
            if !(-X_Q20_MAX_ABS..=X_Q20_MAX_ABS).contains(&v) {
                return Err(CourtError::ActivationOutOf20BitRange);
            }
            let v64 = v as i64;
            x_i64[idx] = v64;
            sum += v64;
            j += 1;
        }
        bs[g] = sum;
        g += 1;
    }

    let mut acc = [acc_in];
    tile_dot(Q4_K, q4k_block, 0, 1, false, &x_i64, &bs, &mut acc);
    Ok(acc[0])
}

/// Pure-integer phase-boundary residual update and 20-bit requantization (`norm_shift(max_abs, 20)`).
///
/// Settled Q24 output `y_q24 = acc_round(&acc_out, round_shift)` is mixed deterministically into
/// `x_q20` (zero floating point, identical across CPU/CUDA/sBPFv3) and requantized back into
/// signed 20-bit range `[-2^20, 2^20]`.
///
/// Stack budget: ~1.1 KB (no 2KB `i64` array on stack).
#[inline(never)]
pub fn phase_end_requantize_and_hash<S: Sha>(
    session_id: &[u8; 32],
    model_id: u32,
    next_step_idx: u32,
    next_chain: &[u8; 32],
    x_q20_bytes: &[u8],
    y_q24: i64,
) -> [u8; 32] {
    // Pass 1: find max_abs of updated Q24 residual values
    let mut max_a = 0i64;
    let mut i = 0usize;
    while i < Q4K_BLOCK_ELEMS {
        let off = i * 4;
        let xi = i32::from_le_bytes([
            x_q20_bytes[off],
            x_q20_bytes[off + 1],
            x_q20_bytes[off + 2],
            x_q20_bytes[off + 3],
        ]) as i64;
        let delta = if (i & 1) == 0 {
            y_q24 >> 4
        } else {
            -(y_q24 >> 4)
        };
        let v = (xi << 4).wrapping_add(delta);
        let a = if v < 0 { v.saturating_neg() } else { v };
        if a > max_a {
            max_a = a;
        }
        i += 1;
    }

    let left = if max_a == 0 {
        0
    } else {
        norm_shift(max_a, 20)
    };

    // Pass 2: requantize each entry into [-2^20, 2^20] and pack as LE i32
    let mut x_next = [0u8; X_Q20_BYTES];
    let mut j = 0usize;
    while j < Q4K_BLOCK_ELEMS {
        let off = j * 4;
        let xi = i32::from_le_bytes([
            x_q20_bytes[off],
            x_q20_bytes[off + 1],
            x_q20_bytes[off + 2],
            x_q20_bytes[off + 3],
        ]) as i64;
        let delta = if (j & 1) == 0 {
            y_q24 >> 4
        } else {
            -(y_q24 >> 4)
        };
        let v = (xi << 4).wrapping_add(delta);
        let q = shift(v, left).clamp(-(X_Q20_MAX_ABS as i64), X_Q20_MAX_ABS as i64) as i32;
        x_next[off..off + 4].copy_from_slice(&q.to_le_bytes());
        j += 1;
    }

    let zero_acc = [0u8; ACC_BYTES];
    state_hash::<S>(session_id, model_id, next_step_idx, next_chain, &x_next, &zero_acc)
}

/// Evaluates one complete tile transition `(chain_in, x_q20, acc_in, q4k_block) -> expected_right_hash`.
///
/// Used identically by both the host/watchtower reference engine and the on-chain sBPFv3
/// `ResolveSingleTile` instruction handler.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn eval_single_tile_expected_hash<S: Sha>(
    session_id: &[u8; 32],
    model_id: u32,
    step_idx: u32,
    tile_count: u16,
    round_shift: u8,
    chain_in: &[u8; 32],
    x_q20_bytes: &[u8],
    acc_in: Acc,
    q4k_block: &[u8],
) -> Result<([u8; 32], Acc, i64), CourtError> {
    if round_shift == 0 || round_shift >= 64 {
        return Err(CourtError::InvalidRoundShift);
    }
    let acc_out = eval_q4k_tile_acc(x_q20_bytes, q4k_block, acc_in)?;
    let y_q24 = acc_round(&acc_out, round_shift as u32);
    let acc_out_bytes = acc_to_bytes(acc_out);
    let chain_out = next_chain_hash::<S>(chain_in, &acc_out_bytes, y_q24);
    let is_phase_end = (step_idx + 1).is_multiple_of(tile_count as u32);
    let next_hash = if is_phase_end {
        phase_end_requantize_and_hash::<S>(
            session_id,
            model_id,
            step_idx + 1,
            &chain_out,
            x_q20_bytes,
            y_q24,
        )
    } else {
        state_hash::<S>(
            session_id,
            model_id,
            step_idx + 1,
            &chain_out,
            x_q20_bytes,
            &acc_out_bytes,
        )
    };
    Ok((next_hash, acc_out, y_q24))
}

/// Computes `x_next` bytes after a phase boundary (used by host trace builders to step through
/// all layers/phases/tiles cleanly without duplicating the requantization formula).
#[inline(never)]
pub fn phase_end_next_x_bytes(x_q20_bytes: &[u8], y_q24: i64, out: &mut [u8; X_Q20_BYTES]) {
    let mut max_a = 0i64;
    let mut i = 0usize;
    while i < Q4K_BLOCK_ELEMS {
        let off = i * 4;
        let xi = i32::from_le_bytes([
            x_q20_bytes[off],
            x_q20_bytes[off + 1],
            x_q20_bytes[off + 2],
            x_q20_bytes[off + 3],
        ]) as i64;
        let delta = if (i & 1) == 0 {
            y_q24 >> 4
        } else {
            -(y_q24 >> 4)
        };
        let v = (xi << 4).wrapping_add(delta);
        let a = if v < 0 { v.saturating_neg() } else { v };
        if a > max_a {
            max_a = a;
        }
        i += 1;
    }
    let left = if max_a == 0 {
        0
    } else {
        norm_shift(max_a, 20)
    };
    let mut j = 0usize;
    while j < Q4K_BLOCK_ELEMS {
        let off = j * 4;
        let xi = i32::from_le_bytes([
            x_q20_bytes[off],
            x_q20_bytes[off + 1],
            x_q20_bytes[off + 2],
            x_q20_bytes[off + 3],
        ]) as i64;
        let delta = if (j & 1) == 0 {
            y_q24 >> 4
        } else {
            -(y_q24 >> 4)
        };
        let v = (xi << 4).wrapping_add(delta);
        let q = shift(v, left).clamp(-(X_Q20_MAX_ABS as i64), X_Q20_MAX_ABS as i64) as i32;
        out[off..off + 4].copy_from_slice(&q.to_le_bytes());
        j += 1;
    }
}
