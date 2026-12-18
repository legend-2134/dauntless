//! Canonical `#![no_std]` binary formats for:
//! 1. Off-chain signed Commitment Receipts:
//!    `(session_id, model_id, prompt_hash, output_tokens, layer_merkle_root, logits_sha256, node_pubkey, ed25519_sig)`
//! 2. Monotonic off-chain signed Per-Chunk Payment Vouchers (16-32 token granularity).

use crate::state::{read_32, read_u16, read_u32, read_u64, CourtError};

/// Domain separator for off-chain GPU node Commitment Receipts.
pub const RECEIPT_DOMAIN: [u8; 16] = *b"DAUNTLESS_CC_R01";
/// Fixed header size before variable `output_tokens` array.
pub const RECEIPT_HEADER_LEN: usize = 182;
/// Maximum output tokens carried in a single on-chain-verifiable commitment receipt.
pub const MAX_RECEIPT_TOKENS: usize = 64;

/// Domain separator for off-chain user-signed Per-Chunk Payment Vouchers.
pub const VOUCHER_DOMAIN: [u8; 16] = *b"DAUNTLESS_CC_V01";
/// Fixed canonical preimage length for a Per-Chunk Payment Voucher.
pub const VOUCHER_PREIMAGE_LEN: usize = 164;

/// Zero-copy parsed view of a canonical Commitment Receipt preimage.
///
/// Wire layout (little-endian):
/// - `[0..16]`   `RECEIPT_DOMAIN` (`"DAUNTLESS_CC_R01"`)
/// - `[16..48]`  `session_id: [u8; 32]`
/// - `[48..52]`  `model_id: u32`
/// - `[52..84]`  `prompt_hash: [u8; 32]`
/// - `[84..116]` `layer_merkle_root: [u8; 32]`
/// - `[116..148]` `logits_sha256: [u8; 32]`
/// - `[148..180]` `node_pubkey: [u8; 32]`
/// - `[180..182]` `output_tokens_len: u16` (`1..=MAX_RECEIPT_TOKENS`)
/// - `[182..182 + 4 * n]` `output_tokens: [u32; n]`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitmentReceiptView<'a> {
    pub session_id: [u8; 32],
    pub model_id: u32,
    pub prompt_hash: [u8; 32],
    pub layer_merkle_root: [u8; 32],
    pub logits_sha256: [u8; 32],
    pub node_pubkey: [u8; 32],
    pub output_tokens_len: u16,
    pub output_tokens_bytes: &'a [u8],
}

impl<'a> CommitmentReceiptView<'a> {
    pub fn parse(preimage: &'a [u8]) -> Result<Self, CourtError> {
        if preimage.len() < RECEIPT_HEADER_LEN || preimage[0..16] != RECEIPT_DOMAIN {
            return Err(CourtError::InvalidReceiptFormat);
        }
        let output_tokens_len = read_u16(preimage, 180);
        if output_tokens_len == 0 || (output_tokens_len as usize) > MAX_RECEIPT_TOKENS {
            return Err(CourtError::InvalidReceiptFormat);
        }
        let expected_len = RECEIPT_HEADER_LEN + (output_tokens_len as usize) * 4;
        if preimage.len() != expected_len {
            return Err(CourtError::InvalidReceiptFormat);
        }
        Ok(Self {
            session_id: read_32(preimage, 16),
            model_id: read_u32(preimage, 48),
            prompt_hash: read_32(preimage, 52),
            layer_merkle_root: read_32(preimage, 84),
            logits_sha256: read_32(preimage, 116),
            node_pubkey: read_32(preimage, 148),
            output_tokens_len,
            output_tokens_bytes: &preimage[RECEIPT_HEADER_LEN..],
        })
    }
}

/// Zero-copy parsed view of a canonical Per-Chunk Payment Voucher preimage (164 bytes).
///
/// Wire layout (little-endian):
/// - `[0..16]`    `VOUCHER_DOMAIN` (`"DAUNTLESS_CC_V01"`)
/// - `[16..48]`   `session_id: [u8; 32]`
/// - `[48..80]`   `user_pubkey: [u8; 32]`
/// - `[80..112]`  `node_pubkey: [u8; 32]`
/// - `[112..116]` `chunk_index: u32`
/// - `[116..120]` `chunk_tokens: u32` (must be in `16..=32`)
/// - `[120..124]` `cumulative_tokens: u32`
/// - `[124..132]` `cumulative_lamports: u64`
/// - `[132..164]` `chunk_receipt_hash: [u8; 32]`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkVoucherView {
    pub session_id: [u8; 32],
    pub user_pubkey: [u8; 32],
    pub node_pubkey: [u8; 32],
    pub chunk_index: u32,
    pub chunk_tokens: u32,
    pub cumulative_tokens: u32,
    pub cumulative_lamports: u64,
    pub chunk_receipt_hash: [u8; 32],
}

impl ChunkVoucherView {
    pub fn parse(preimage: &[u8]) -> Result<Self, CourtError> {
        if preimage.len() != VOUCHER_PREIMAGE_LEN || preimage[0..16] != VOUCHER_DOMAIN {
            return Err(CourtError::InvalidVoucherFormat);
        }
        Ok(Self {
            session_id: read_32(preimage, 16),
            user_pubkey: read_32(preimage, 48),
            node_pubkey: read_32(preimage, 80),
            chunk_index: read_u32(preimage, 112),
            chunk_tokens: read_u32(preimage, 116),
            cumulative_tokens: read_u32(preimage, 120),
            cumulative_lamports: read_u64(preimage, 124),
            chunk_receipt_hash: read_32(preimage, 132),
        })
    }

    pub fn encode(&self) -> [u8; VOUCHER_PREIMAGE_LEN] {
        let mut out = [0u8; VOUCHER_PREIMAGE_LEN];
        out[0..16].copy_from_slice(&VOUCHER_DOMAIN);
        out[16..48].copy_from_slice(&self.session_id);
        out[48..80].copy_from_slice(&self.user_pubkey);
        out[80..112].copy_from_slice(&self.node_pubkey);
        out[112..116].copy_from_slice(&self.chunk_index.to_le_bytes());
        out[116..120].copy_from_slice(&self.chunk_tokens.to_le_bytes());
        out[120..124].copy_from_slice(&self.cumulative_tokens.to_le_bytes());
        out[124..132].copy_from_slice(&self.cumulative_lamports.to_le_bytes());
        out[132..164].copy_from_slice(&self.chunk_receipt_hash);
        out
    }
}
