//! `#![no_std]` zero-copy wire types & deterministic 1.58-bit Ternary BitNet kernel
//! shared across sBPFv3 Solana programs (`unbound-reflex-prog`, `unbound-oracle-prog`),
//! Python distiller, `unbound-node` oracle worker, and `unbound-cli`.
//!
//! INVARIANTS:
//! - Zero floating-point instructions (`f32`/`f64` banned)
//! - Zero heap allocations
//! - Every layer kernel is `#[inline(never)]` with local stack < 1,024 bytes (sBPFv3 4KB frame limit)

/// Canonical Solana Mainnet protocol authority / registrar / treasury (`95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`).
pub const CANONICAL_PROTOCOL_AUTHORITY: [u8; 32] = [
    119, 238, 86, 240, 245, 255, 44, 1, 69, 44, 4, 205, 190, 130, 11, 131, 119, 214, 172, 150, 174,
    185, 167, 2, 40, 170, 13, 247, 151, 185, 202, 110,
];

/// Canonical Solana Mainnet `unbound-manifest-prog` program ID (`AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`).
pub const CANONICAL_MANIFEST_PROGRAM_ID: [u8; 32] = [
    147, 24, 181, 149, 191, 39, 142, 150, 202, 19, 99, 15, 44, 183, 56, 252, 25, 239, 39, 252, 55,
    248, 63, 16, 190, 210, 204, 44, 231, 74, 69, 15,
];

/// Canonical Solana burn vault incinerator (`1nc1nerator11111111111111111111111111111111`).
pub const CANONICAL_BURN_VAULT: [u8; 32] = [
    0, 51, 144, 114, 141, 52, 17, 96, 121, 189, 201, 17, 191, 255, 0, 219, 212, 77, 46, 205, 204,
    247, 156, 166, 225, 0, 56, 225, 0, 0, 0, 0,
];

/// Canonical Solana Mainnet protocol treasury receiving the 50% Reflex toll split (`95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`).
pub const CANONICAL_TREASURY: [u8; 32] = CANONICAL_PROTOCOL_AUTHORITY;

/// Reflex Weights PDA constants (`256 -> 512 -> 256 -> 8` = 264,192 ternary weights).
/// All discriminators and PDA seeds are opaque SHA-256 byte arrays (zero ASCII in `.rodata`).
pub const REFLEX_DISCRIMINATOR: [u8; 8] = [0x4a, 0x80, 0x4b, 0x6b, 0x24, 0xa8, 0xab, 0xec];
pub const REFLEX_SEED_PREFIX: &[u8] = &[0xf2, 0xab, 0x23, 0x1f, 0xf3, 0xda, 0x92, 0xe2];
pub const REFLEX_HEADER_SIZE: usize = 128;

pub const REFLEX_IN_DIM: usize = 256;
pub const REFLEX_H1_DIM: usize = 512;
pub const REFLEX_H2_DIM: usize = 256;
pub const REFLEX_OUT_DIM: usize = 8;

pub const REFLEX_IN_WORDS: usize = REFLEX_IN_DIM / 64; // 4 u64 words
pub const REFLEX_H1_WORDS: usize = REFLEX_H1_DIM / 64; // 8 u64 words
pub const REFLEX_H2_WORDS: usize = REFLEX_H2_DIM / 64; // 4 u64 words

/// Layer 1: 512 neurons * (4 pos + 4 neg u64 = 64B) + 512 i16 thresholds (1024B)
pub const L1_WEIGHTS_OFFSET: usize = 0;
pub const L1_WEIGHTS_BYTES: usize = REFLEX_H1_DIM * (REFLEX_IN_WORDS * 8 * 2); // 32,768
pub const L1_THRESH_OFFSET: usize = L1_WEIGHTS_OFFSET + L1_WEIGHTS_BYTES; // 32,768
pub const L1_THRESH_BYTES: usize = REFLEX_H1_DIM * 2; // 1,024

/// Layer 2: 256 neurons * (8 pos + 8 neg u64 = 128B) + 256 i16 thresholds (512B)
pub const L2_WEIGHTS_OFFSET: usize = L1_THRESH_OFFSET + L1_THRESH_BYTES; // 33,792
pub const L2_WEIGHTS_BYTES: usize = REFLEX_H2_DIM * (REFLEX_H1_WORDS * 8 * 2); // 32,768
pub const L2_THRESH_OFFSET: usize = L2_WEIGHTS_OFFSET + L2_WEIGHTS_BYTES; // 66,560
pub const L2_THRESH_BYTES: usize = REFLEX_H2_DIM * 2; // 512

/// Layer 3: 8 outputs * (4 pos + 4 neg u64 = 64B) + 8 i32 scales (32B) + 8 i32 biases (32B)
pub const L3_WEIGHTS_OFFSET: usize = L2_THRESH_OFFSET + L2_THRESH_BYTES; // 67,072
pub const L3_WEIGHTS_BYTES: usize = REFLEX_OUT_DIM * (REFLEX_H2_WORDS * 8 * 2); // 512
pub const L3_SCALES_OFFSET: usize = L3_WEIGHTS_OFFSET + L3_WEIGHTS_BYTES; // 67,584
pub const L3_SCALES_BYTES: usize = REFLEX_OUT_DIM * 4; // 32
pub const L3_BIASES_OFFSET: usize = L3_SCALES_OFFSET + L3_SCALES_BYTES; // 67,616
pub const L3_BIASES_BYTES: usize = REFLEX_OUT_DIM * 4; // 32

pub const REFLEX_WEIGHTS_BLOB_SIZE: usize = L3_BIASES_OFFSET + L3_BIASES_BYTES; // 67,648
pub const REFLEX_PDA_SIZE: usize = REFLEX_HEADER_SIZE + REFLEX_WEIGHTS_BLOB_SIZE; // 67,776
pub const REFLEX_TOTAL_PARAMS: usize =
    REFLEX_IN_DIM * REFLEX_H1_DIM + REFLEX_H1_DIM * REFLEX_H2_DIM + REFLEX_H2_DIM * REFLEX_OUT_DIM;

/// Deadzone threshold for quantizing `[i8; 256]` input features into ternary bitplanes.
pub const REFLEX_INPUT_DEADZONE: i8 = 16;

/// Safety floor CU limit for `unbound-reflex-prog::InferSync` (measured 227,883 direct /
/// 229,493 CPI in LiteSVM; 280,000 guarantees live RPC calls never hit a 200K default ceiling).
pub const REFLEX_INFER_DEFAULT_CU_LIMIT: u32 = 280_000;

/// Reflex program instruction discriminators.
pub const IX_REFLEX_INIT: u8 = 0x00;
pub const IX_REFLEX_WRITE_CHUNK: u8 = 0x01;
pub const IX_REFLEX_FREEZE: u8 = 0x02;
pub const IX_REFLEX_INFER_SYNC: u8 = 0x03;

/// Oracle program constants & discriminators (opaque SHA-256 byte arrays, zero ASCII).
pub const ENCLAVE_DISCRIMINATOR: [u8; 8] = [0xa2, 0xd6, 0x6d, 0x66, 0xf0, 0xcf, 0xfd, 0xe6];
pub const ENCLAVE_SEED_PREFIX: &[u8] = &[0x63, 0x90, 0x16, 0x55, 0x93, 0xd7, 0x71, 0xef];
pub const ENCLAVE_RECORD_SIZE: usize = 168;

pub const REQUEST_DISCRIMINATOR: [u8; 8] = [0xab, 0xec, 0x41, 0xe8, 0x4b, 0x8c, 0xfc, 0xc4];
pub const REQUEST_SEED_PREFIX: &[u8] = &[0x70, 0x53, 0x9c, 0x20, 0x33, 0x4c, 0x6a, 0x36];
pub const REQUEST_HEADER_SIZE: usize = 216;
pub const ORACLE_AUTH_SEED_PREFIX: &[u8] = &[0xb3, 0x13, 0x52, 0xc8, 0x9b, 0xdb, 0x57, 0xe5];

pub const ORACLE_MAX_PROMPT_BYTES: usize = 2048;
pub const ORACLE_MIN_FEE_LAMPORTS: u64 = 2_000_000; // 0.002 SOL
pub const ORACLE_DEFAULT_TIMEOUT_SLOTS: u64 = 150;

pub const ORACLE_FULFILL_DOMAIN: [u8; 16] = [
    0xa2, 0xba, 0x8a, 0x8b, 0xbf, 0xd0, 0x7e, 0xf7, 0xc9, 0x44, 0x70, 0x41, 0x90, 0xde, 0x20, 0xbd,
];
pub const ORACLE_FULFILL_MSG_LEN: usize = 184;

pub const IX_ORACLE_REGISTER_ENCLAVE: u8 = 0x00;
pub const IX_ORACLE_REQUEST_INFERENCE: u8 = 0x01;
pub const IX_ORACLE_FULFILL_INFERENCE: u8 = 0x02;
pub const IX_ORACLE_CANCEL_EXPIRED: u8 = 0x03;
pub const IX_ORACLE_REVOKE_ENCLAVE: u8 = 0x04;

pub const HW_TYPE_DETERMINISTIC_OPTIMISTIC: u8 = 0;
pub const HW_TYPE_AMD_SEV_SNP: u8 = 1;
pub const HW_TYPE_INTEL_TDX: u8 = 2;

const _: () = {
    assert!(REFLEX_WEIGHTS_BLOB_SIZE == 67_648);
    assert!(REFLEX_PDA_SIZE == 67_776);
    assert!(REFLEX_TOTAL_PARAMS == 264_192);
    assert!(core::mem::size_of::<ReflexWeightsHeader>() == REFLEX_HEADER_SIZE);
    assert!(core::mem::size_of::<EnclaveRecordState>() == ENCLAVE_RECORD_SIZE);
    assert!(core::mem::size_of::<PromptRequestHeader>() == REQUEST_HEADER_SIZE);
    assert!(ORACLE_FULFILL_MSG_LEN == 184);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflexError {
    InvalidWeightsLength,
    InvalidHeaderLength,
    InvalidDiscriminator,
}

/// 128-byte packed header at offset `0..128` of `ReflexWeightsPDA`.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReflexWeightsHeader {
    pub discriminator: [u8; 8],
    pub model_id: u16,
    pub frozen: u8,
    pub bump: u8,
    pub parent_manifest_pda: [u8; 32],
    pub distill_sha256: [u8; 32],
    pub uploaded_bytes: u32,
    pub authority: [u8; 32],
    pub toll_lamports: u64,
    pub reserved: [u8; 8],
}

impl ReflexWeightsHeader {
    pub fn from_bytes(bytes: &[u8]) -> Result<&Self, ReflexError> {
        if bytes.len() < REFLEX_HEADER_SIZE {
            return Err(ReflexError::InvalidHeaderLength);
        }
        if bytes[0..8] != REFLEX_DISCRIMINATOR {
            return Err(ReflexError::InvalidDiscriminator);
        }
        Ok(unsafe { &*(bytes.as_ptr() as *const Self) })
    }

    pub fn model_id(&self) -> u16 {
        u16::from_le(self.model_id)
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen == 1
    }

    pub fn uploaded_bytes(&self) -> u32 {
        u32::from_le(self.uploaded_bytes)
    }

    pub fn toll_lamports(&self) -> u64 {
        u64::from_le(self.toll_lamports)
    }

    pub fn to_bytes(&self) -> [u8; REFLEX_HEADER_SIZE] {
        let mut out = [0u8; REFLEX_HEADER_SIZE];
        out[0..8].copy_from_slice(&self.discriminator);
        out[8..10].copy_from_slice(&self.model_id().to_le_bytes());
        out[10] = self.frozen;
        out[11] = self.bump;
        out[12..44].copy_from_slice(&self.parent_manifest_pda);
        out[44..76].copy_from_slice(&self.distill_sha256);
        out[76..80].copy_from_slice(&self.uploaded_bytes().to_le_bytes());
        out[80..112].copy_from_slice(&self.authority);
        out[112..120].copy_from_slice(&self.toll_lamports().to_le_bytes());
        out[120..128].copy_from_slice(&self.reserved);
        out
    }
}

/// 168-byte packed `EnclaveRecordPDA` binding an operator Ed25519 signing key to a frozen `ManifestPDA`.
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnclaveRecordState {
    pub discriminator: [u8; 8],
    pub signing_key: [u8; 32],
    pub payout_authority: [u8; 32],
    pub manifest_pda: [u8; 32],
    pub gguf_sha256: [u8; 32],
    pub enclave_measurement: [u8; 16],
    pub expires_at_slot: u64,
    pub hw_type: u8,
    pub active: u8,
    pub bump: u8,
    pub reserved: [u8; 5],
}

impl EnclaveRecordState {
    pub fn from_bytes(bytes: &[u8]) -> Result<&Self, ReflexError> {
        if bytes.len() < ENCLAVE_RECORD_SIZE {
            return Err(ReflexError::InvalidHeaderLength);
        }
        if bytes[0..8] != ENCLAVE_DISCRIMINATOR {
            return Err(ReflexError::InvalidDiscriminator);
        }
        Ok(unsafe { &*(bytes.as_ptr() as *const Self) })
    }

    pub fn expires_at_slot(&self) -> u64 {
        u64::from_le(self.expires_at_slot)
    }

    pub fn is_active(&self) -> bool {
        self.active == 1
    }

    pub fn to_bytes(&self) -> [u8; ENCLAVE_RECORD_SIZE] {
        let mut out = [0u8; ENCLAVE_RECORD_SIZE];
        out[0..8].copy_from_slice(&self.discriminator);
        out[8..40].copy_from_slice(&self.signing_key);
        out[40..72].copy_from_slice(&self.payout_authority);
        out[72..104].copy_from_slice(&self.manifest_pda);
        out[104..136].copy_from_slice(&self.gguf_sha256);
        out[136..152].copy_from_slice(&self.enclave_measurement);
        out[152..160].copy_from_slice(&self.expires_at_slot().to_le_bytes());
        out[160] = self.hw_type;
        out[161] = self.active;
        out[162] = self.bump;
        out[163..168].copy_from_slice(&self.reserved);
        out
    }
}

/// 216-byte packed header of `PromptRequestPDA` (followed by `prompt_len` UTF-8 bytes).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptRequestHeader {
    pub discriminator: [u8; 8],
    pub requester: [u8; 32],
    pub refund_to: [u8; 32],
    pub callback_program_id: [u8; 32],
    pub callback_discriminator: [u8; 8],
    pub prompt_sha256: [u8; 32],
    pub nonce: u64,
    pub fee_lamports: u64,
    pub expires_at_slot: u64,
    pub seed: u64,
    pub max_tokens: u16,
    pub prompt_len: u16,
    pub bump: u8,
    pub fulfilled: u8,
    pub reserved: [u8; 2],
    /// Authorized `EnclaveRecordPDA` bound at `RequestInference` time; only this enclave may fulfill.
    pub target_enclave_pda: [u8; 32],
}

impl PromptRequestHeader {
    pub fn from_bytes(bytes: &[u8]) -> Result<&Self, ReflexError> {
        if bytes.len() < REQUEST_HEADER_SIZE {
            return Err(ReflexError::InvalidHeaderLength);
        }
        if bytes[0..8] != REQUEST_DISCRIMINATOR {
            return Err(ReflexError::InvalidDiscriminator);
        }
        Ok(unsafe { &*(bytes.as_ptr() as *const Self) })
    }

    pub fn nonce(&self) -> u64 {
        u64::from_le(self.nonce)
    }

    pub fn fee_lamports(&self) -> u64 {
        u64::from_le(self.fee_lamports)
    }

    pub fn expires_at_slot(&self) -> u64 {
        u64::from_le(self.expires_at_slot)
    }

    pub fn seed(&self) -> u64 {
        u64::from_le(self.seed)
    }

    pub fn max_tokens(&self) -> u16 {
        u16::from_le(self.max_tokens)
    }

    pub fn prompt_len(&self) -> u16 {
        u16::from_le(self.prompt_len)
    }
}

/// Canonical 184-byte message signed by `EnclaveRecordPDA.signing_key` and verified by the
/// native Solana Ed25519 precompile in Instruction `0` of every `FulfillInference` transaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OracleFulfillMessage {
    pub request_pda: [u8; 32],
    pub manifest_pda: [u8; 32],
    pub prompt_sha256: [u8; 32],
    pub thinking_sha256: [u8; 32],
    pub output_sha256: [u8; 32],
    pub seed: u64,
}

impl OracleFulfillMessage {
    pub fn encode(&self) -> [u8; ORACLE_FULFILL_MSG_LEN] {
        let mut out = [0u8; ORACLE_FULFILL_MSG_LEN];
        out[0..16].copy_from_slice(&ORACLE_FULFILL_DOMAIN);
        out[16..48].copy_from_slice(&self.request_pda);
        out[48..80].copy_from_slice(&self.manifest_pda);
        out[80..112].copy_from_slice(&self.prompt_sha256);
        out[112..144].copy_from_slice(&self.thinking_sha256);
        out[144..176].copy_from_slice(&self.output_sha256);
        out[176..184].copy_from_slice(&self.seed.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ReflexError> {
        if bytes.len() != ORACLE_FULFILL_MSG_LEN {
            return Err(ReflexError::InvalidHeaderLength);
        }
        if bytes[0..16] != ORACLE_FULFILL_DOMAIN {
            return Err(ReflexError::InvalidDiscriminator);
        }
        let mut request_pda = [0u8; 32];
        let mut manifest_pda = [0u8; 32];
        let mut prompt_sha256 = [0u8; 32];
        let mut thinking_sha256 = [0u8; 32];
        let mut output_sha256 = [0u8; 32];
        request_pda.copy_from_slice(&bytes[16..48]);
        manifest_pda.copy_from_slice(&bytes[48..80]);
        prompt_sha256.copy_from_slice(&bytes[80..112]);
        thinking_sha256.copy_from_slice(&bytes[112..144]);
        output_sha256.copy_from_slice(&bytes[144..176]);
        let seed = u64::from_le_bytes([
            bytes[176], bytes[177], bytes[178], bytes[179], bytes[180], bytes[181], bytes[182],
            bytes[183],
        ]);
        Ok(Self {
            request_pda,
            manifest_pda,
            prompt_sha256,
            thinking_sha256,
            output_sha256,
            seed,
        })
    }
}

// ---------------------------------------------------------------------------
// Deterministic SWAR BitNet 1.58-Bit Ternary MLP Kernel (256 -> 512 -> 256 -> 8)
// ---------------------------------------------------------------------------

const M1: u64 = 0x5555_5555_5555_5555;
const M2: u64 = 0x3333_3333_3333_3333;
const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const M16_MASK: u64 = 0x00FF_00FF_00FF_00FF;
const M16_MUL: u64 = 0x0001_0001_0001_0001;

#[inline(always)]
fn read_u64_le(buf: &[u8], off: usize) -> u64 {
    // SAFETY: Caller bounds-checks `buf.len() >= REFLEX_WEIGHTS_BLOB_SIZE`.
    // Using unaligned LE read keeps sBPF register pressure minimal.
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline(always)]
fn read_i16_le(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline(always)]
fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Reduces a single `u64` to 16 4-bit nibbles (each 0..=4).
#[inline(always)]
fn swar_nibbles(mut x: u64) -> u64 {
    x = x - ((x >> 1) & M1);
    (x & M2) + ((x >> 2) & M2)
}

/// Exact SWAR popcount sum across 4 `u64` words (0..=256) using a 16-bit lane reduction (zero overflow).
#[inline(always)]
fn popcount_4words(x0: u64, x1: u64, x2: u64, x3: u64) -> i32 {
    let s01 = swar_nibbles(x0) + swar_nibbles(x1); // nibbles in 0..=8
    let s23 = swar_nibbles(x2) + swar_nibbles(x3); // nibbles in 0..=8
    let b01 = (s01 & M4) + ((s01 >> 4) & M4); // bytes in 0..=16
    let b23 = (s23 & M4) + ((s23 >> 4) & M4); // bytes in 0..=16
    let bytes = b01 + b23; // bytes in 0..=32
    let u16s = (bytes & M16_MASK) + ((bytes >> 8) & M16_MASK); // u16 lanes in 0..=64
    ((u16s.wrapping_mul(M16_MUL)) >> 48) as i32
}

/// Exact SWAR popcount sum across 8 `u64` words (0..=512) using a 16-bit lane reduction (zero overflow).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn popcount_8words(
    x0: u64,
    x1: u64,
    x2: u64,
    x3: u64,
    x4: u64,
    x5: u64,
    x6: u64,
    x7: u64,
) -> i32 {
    let s01 = swar_nibbles(x0) + swar_nibbles(x1);
    let s23 = swar_nibbles(x2) + swar_nibbles(x3);
    let s45 = swar_nibbles(x4) + swar_nibbles(x5);
    let s67 = swar_nibbles(x6) + swar_nibbles(x7);
    let b01 = (s01 & M4) + ((s01 >> 4) & M4);
    let b23 = (s23 & M4) + ((s23 >> 4) & M4);
    let b45 = (s45 & M4) + ((s45 >> 4) & M4);
    let b67 = (s67 & M4) + ((s67 >> 4) & M4);
    let bytes = b01 + b23 + b45 + b67; // bytes in 0..=64
    let u16s = (bytes & M16_MASK) + ((bytes >> 8) & M16_MASK); // u16 lanes in 0..=128
    ((u16s.wrapping_mul(M16_MUL)) >> 48) as i32
}

/// Computes ternary dot product across 4 `u64` words (256 ternary weights).
#[inline(always)]
fn dot_ternary_4words(weights: &[u8], base_off: usize, a_pos: &[u64; 4], a_neg: &[u64; 4]) -> i32 {
    let wp0 = read_u64_le(weights, base_off);
    let wp1 = read_u64_le(weights, base_off + 8);
    let wp2 = read_u64_le(weights, base_off + 16);
    let wp3 = read_u64_le(weights, base_off + 24);

    let wn0 = read_u64_le(weights, base_off + 32);
    let wn1 = read_u64_le(weights, base_off + 40);
    let wn2 = read_u64_le(weights, base_off + 48);
    let wn3 = read_u64_le(weights, base_off + 56);

    let pos_cnt = popcount_4words(
        (wp0 & a_pos[0]) | (wn0 & a_neg[0]),
        (wp1 & a_pos[1]) | (wn1 & a_neg[1]),
        (wp2 & a_pos[2]) | (wn2 & a_neg[2]),
        (wp3 & a_pos[3]) | (wn3 & a_neg[3]),
    );
    let neg_cnt = popcount_4words(
        (wp0 & a_neg[0]) | (wn0 & a_pos[0]),
        (wp1 & a_neg[1]) | (wn1 & a_pos[1]),
        (wp2 & a_neg[2]) | (wn2 & a_pos[2]),
        (wp3 & a_neg[3]) | (wn3 & a_pos[3]),
    );
    pos_cnt - neg_cnt
}

/// Computes ternary dot product across 8 `u64` words (512 ternary weights).
#[inline(always)]
fn dot_ternary_8words(weights: &[u8], base_off: usize, a_pos: &[u64; 8], a_neg: &[u64; 8]) -> i32 {
    let wp0 = read_u64_le(weights, base_off);
    let wp1 = read_u64_le(weights, base_off + 8);
    let wp2 = read_u64_le(weights, base_off + 16);
    let wp3 = read_u64_le(weights, base_off + 24);
    let wp4 = read_u64_le(weights, base_off + 32);
    let wp5 = read_u64_le(weights, base_off + 40);
    let wp6 = read_u64_le(weights, base_off + 48);
    let wp7 = read_u64_le(weights, base_off + 56);

    let wn0 = read_u64_le(weights, base_off + 64);
    let wn1 = read_u64_le(weights, base_off + 72);
    let wn2 = read_u64_le(weights, base_off + 80);
    let wn3 = read_u64_le(weights, base_off + 88);
    let wn4 = read_u64_le(weights, base_off + 96);
    let wn5 = read_u64_le(weights, base_off + 104);
    let wn6 = read_u64_le(weights, base_off + 112);
    let wn7 = read_u64_le(weights, base_off + 120);

    let pos_cnt = popcount_8words(
        (wp0 & a_pos[0]) | (wn0 & a_neg[0]),
        (wp1 & a_pos[1]) | (wn1 & a_neg[1]),
        (wp2 & a_pos[2]) | (wn2 & a_neg[2]),
        (wp3 & a_pos[3]) | (wn3 & a_neg[3]),
        (wp4 & a_pos[4]) | (wn4 & a_neg[4]),
        (wp5 & a_pos[5]) | (wn5 & a_neg[5]),
        (wp6 & a_pos[6]) | (wn6 & a_neg[6]),
        (wp7 & a_pos[7]) | (wn7 & a_neg[7]),
    );
    let neg_cnt = popcount_8words(
        (wp0 & a_neg[0]) | (wn0 & a_pos[0]),
        (wp1 & a_neg[1]) | (wn1 & a_pos[1]),
        (wp2 & a_neg[2]) | (wn2 & a_pos[2]),
        (wp3 & a_neg[3]) | (wn3 & a_pos[3]),
        (wp4 & a_neg[4]) | (wn4 & a_pos[4]),
        (wp5 & a_neg[5]) | (wn5 & a_pos[5]),
        (wp6 & a_neg[6]) | (wn6 & a_pos[6]),
        (wp7 & a_neg[7]) | (wn7 & a_pos[7]),
    );
    pos_cnt - neg_cnt
}

/// Quantizes `[i8; 256]` features into ternary input bitplanes `(in_pos, in_neg)` using deadzone `16`.
#[inline(never)]
pub fn quantize_features_i8(
    features: &[i8; REFLEX_IN_DIM],
    in_pos: &mut [u64; REFLEX_IN_WORDS],
    in_neg: &mut [u64; REFLEX_IN_WORDS],
) {
    *in_pos = [0u64; REFLEX_IN_WORDS];
    *in_neg = [0u64; REFLEX_IN_WORDS];
    let mut i = 0usize;
    while i < REFLEX_IN_DIM {
        let v = features[i];
        let word = i >> 6;
        let bit = 1u64 << (i & 63);
        if v > REFLEX_INPUT_DEADZONE {
            in_pos[word] |= bit;
        } else if v < -REFLEX_INPUT_DEADZONE {
            in_neg[word] |= bit;
        }
        i += 1;
    }
}

/// Layer 1 (`256 -> 512`): `#[inline(never)]` with < 256 bytes local stack frame.
#[inline(never)]
fn eval_reflex_layer1(
    weights_blob: &[u8],
    in_pos: &[u64; REFLEX_IN_WORDS],
    in_neg: &[u64; REFLEX_IN_WORDS],
    h1_pos: &mut [u64; REFLEX_H1_WORDS],
    h1_neg: &mut [u64; REFLEX_H1_WORDS],
) {
    *h1_pos = [0u64; REFLEX_H1_WORDS];
    *h1_neg = [0u64; REFLEX_H1_WORDS];
    let mut n = 0usize;
    while n < REFLEX_H1_DIM {
        let acc = dot_ternary_4words(weights_blob, L1_WEIGHTS_OFFSET + (n << 6), in_pos, in_neg);
        let thresh = read_i16_le(weights_blob, L1_THRESH_OFFSET + (n << 1)) as i32;
        let word = n >> 6;
        let bit = 1u64 << (n & 63);
        if acc > thresh {
            h1_pos[word] |= bit;
        } else if acc < -thresh {
            h1_neg[word] |= bit;
        }
        n += 1;
    }
}

/// Layer 2 (`512 -> 256`): `#[inline(never)]` with < 256 bytes local stack frame.
#[inline(never)]
fn eval_reflex_layer2(
    weights_blob: &[u8],
    h1_pos: &[u64; REFLEX_H1_WORDS],
    h1_neg: &[u64; REFLEX_H1_WORDS],
    h2_pos: &mut [u64; REFLEX_H2_WORDS],
    h2_neg: &mut [u64; REFLEX_H2_WORDS],
) {
    *h2_pos = [0u64; REFLEX_H2_WORDS];
    *h2_neg = [0u64; REFLEX_H2_WORDS];
    let mut n = 0usize;
    while n < REFLEX_H2_DIM {
        let acc = dot_ternary_8words(weights_blob, L2_WEIGHTS_OFFSET + (n << 7), h1_pos, h1_neg);
        let thresh = read_i16_le(weights_blob, L2_THRESH_OFFSET + (n << 1)) as i32;
        let word = n >> 6;
        let bit = 1u64 << (n & 63);
        if acc > thresh {
            h2_pos[word] |= bit;
        } else if acc < -thresh {
            h2_neg[word] |= bit;
        }
        n += 1;
    }
}

/// Layer 3 (`256 -> 8`): `#[inline(never)]` returning canonical 8-logit `[i32; 8]` array:
/// `[safe_score, rug_risk, honeypot_risk, drainer_hook_risk, lp_pull_risk, wash_volume_risk, alpha_signal, confidence]`.
#[inline(never)]
fn eval_reflex_layer3(
    weights_blob: &[u8],
    h2_pos: &[u64; REFLEX_H2_WORDS],
    h2_neg: &[u64; REFLEX_H2_WORDS],
) -> [i32; REFLEX_OUT_DIM] {
    let mut logits = [0i32; REFLEX_OUT_DIM];
    let mut k = 0usize;
    while k < REFLEX_OUT_DIM {
        let acc = dot_ternary_4words(weights_blob, L3_WEIGHTS_OFFSET + (k << 6), h2_pos, h2_neg);
        let scale = read_i32_le(weights_blob, L3_SCALES_OFFSET + (k << 2));
        let bias = read_i32_le(weights_blob, L3_BIASES_OFFSET + (k << 2));
        logits[k] = acc.saturating_mul(scale).saturating_add(bias);
        k += 1;
    }
    logits
}

/// Pure `#![no_std]` deterministic forward pass for the 264,192-parameter 3-Layer Ternary
/// BitNet MLP (`256 -> 512 -> 256 -> 8`).
///
/// Total local stack usage: `in_pos(32) + in_neg(32) + h1_pos(64) + h1_neg(64) + h2_pos(32) + h2_neg(32) = 256 bytes`
/// (well under the 1,024-byte target and 4,096-byte sBPFv3 fixed frame limit).
#[inline(never)]
pub fn eval_reflex_bitnet(
    weights_blob: &[u8],
    features_i8: &[i8; REFLEX_IN_DIM],
) -> Result<[i32; REFLEX_OUT_DIM], ReflexError> {
    if weights_blob.len() < REFLEX_WEIGHTS_BLOB_SIZE {
        return Err(ReflexError::InvalidWeightsLength);
    }

    let mut in_pos = [0u64; REFLEX_IN_WORDS];
    let mut in_neg = [0u64; REFLEX_IN_WORDS];
    quantize_features_i8(features_i8, &mut in_pos, &mut in_neg);

    let mut h1_pos = [0u64; REFLEX_H1_WORDS];
    let mut h1_neg = [0u64; REFLEX_H1_WORDS];
    eval_reflex_layer1(weights_blob, &in_pos, &in_neg, &mut h1_pos, &mut h1_neg);

    let mut h2_pos = [0u64; REFLEX_H2_WORDS];
    let mut h2_neg = [0u64; REFLEX_H2_WORDS];
    eval_reflex_layer2(weights_blob, &h1_pos, &h1_neg, &mut h2_pos, &mut h2_neg);

    Ok(eval_reflex_layer3(weights_blob, &h2_pos, &h2_neg))
}

// ---------------------------------------------------------------------------
// Aligned fast path (bit-identical to `eval_reflex_bitnet`)
// ---------------------------------------------------------------------------

/// Same forward pass as [`eval_reflex_bitnet`], reading weights as aligned `u64` words
/// (one `ldxdw` each instead of eight bounds-checked byte loads). Used when the blob starts on
/// an 8-byte boundary, which holds for account data at offset 128 in the SVM input region;
/// any other alignment falls back to the reference kernel. Results are identical bit for bit
/// (`fast_kernel_matches_reference` checks this over random brains and inputs).
#[inline(never)]
pub fn eval_reflex_bitnet_fast(
    weights_blob: &[u8],
    features_i8: &[i8; REFLEX_IN_DIM],
) -> Result<[i32; REFLEX_OUT_DIM], ReflexError> {
    if weights_blob.len() < REFLEX_WEIGHTS_BLOB_SIZE {
        return Err(ReflexError::InvalidWeightsLength);
    }
    if (weights_blob.as_ptr() as usize) & 7 != 0 {
        return eval_reflex_bitnet(weights_blob, features_i8);
    }
    // SAFETY: length >= REFLEX_WEIGHTS_BLOB_SIZE (a multiple of 8) and the pointer is 8-aligned,
    // so the first REFLEX_WEIGHTS_BLOB_SIZE / 8 words are in bounds and aligned; u64 has no
    // invalid bit patterns and the slice is only read while `weights_blob` is borrowed.
    let words: &[u64] = unsafe {
        core::slice::from_raw_parts(weights_blob.as_ptr() as *const u64, REFLEX_WEIGHTS_BLOB_SIZE / 8)
    };
    let mut in_pos = [0u64; REFLEX_IN_WORDS];
    let mut in_neg = [0u64; REFLEX_IN_WORDS];
    quantize_features_swar(features_i8, &mut in_pos, &mut in_neg);
    let mut h1_pos = [0u64; REFLEX_H1_WORDS];
    let mut h1_neg = [0u64; REFLEX_H1_WORDS];
    fast_layer1(words, weights_blob, &in_pos, &in_neg, &mut h1_pos, &mut h1_neg);
    let mut h2_pos = [0u64; REFLEX_H2_WORDS];
    let mut h2_neg = [0u64; REFLEX_H2_WORDS];
    fast_layer2(words, weights_blob, &h1_pos, &h1_neg, &mut h2_pos, &mut h2_neg);
    Ok(eval_reflex_layer3(weights_blob, &h2_pos, &h2_neg))
}

const BYTE_HI: u64 = 0x8080_8080_8080_8080;
const BYTE_LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

/// Gathers bit 7 of each byte of `m` into bits 0..8 (byte k -> bit k). The partial products
/// land on distinct bit positions, so there are no carries.
#[inline(always)]
fn gather_byte_flags(m: u64) -> u64 {
    ((m >> 7).wrapping_mul(0x0102_0408_1020_4080)) >> 56
}

/// Same bitplanes as [`quantize_features_i8`], eight features per step: with `b = x ^ 0x80`
/// (signed order -> unsigned), `x > 16` iff `b >= 0x91` and `x < -16` iff `b < 0x70`.
#[inline(never)]
fn quantize_features_swar(
    features: &[i8; REFLEX_IN_DIM],
    in_pos: &mut [u64; REFLEX_IN_WORDS],
    in_neg: &mut [u64; REFLEX_IN_WORDS],
) {
    let mut w = 0usize;
    while w < REFLEX_IN_WORDS {
        let mut pos = 0u64;
        let mut neg = 0u64;
        let mut c = 0usize;
        while c < 8 {
            let o = w * 64 + c * 8;
            let mut raw = [0u8; 8];
            let mut k = 0usize;
            while k < 8 {
                raw[k] = features[o + k] as u8;
                k += 1;
            }
            let b = u64::from_le_bytes(raw) ^ BYTE_HI;
            let hb = b & BYTE_HI;
            let lo = b & BYTE_LO7;
            let p = hb & ((lo + 0x6F6F_6F6F_6F6F_6F6F) & BYTE_HI);
            let n = !(hb | ((lo + 0x1010_1010_1010_1010) & BYTE_HI)) & BYTE_HI;
            pos |= gather_byte_flags(p) << (c * 8);
            neg |= gather_byte_flags(n) << (c * 8);
            c += 1;
        }
        in_pos[w] = pos;
        in_neg[w] = neg;
        w += 1;
    }
}

#[inline(always)]
fn word(words: &[u64], i: usize) -> u64 {
    // SAFETY: every caller indexes below REFLEX_WEIGHTS_BLOB_SIZE / 8 (static layout bounds).
    u64::from_le(unsafe { *words.get_unchecked(i) })
}

#[inline(never)]
fn fast_layer1(
    words: &[u64],
    blob: &[u8],
    in_pos: &[u64; REFLEX_IN_WORDS],
    in_neg: &[u64; REFLEX_IN_WORDS],
    h1_pos: &mut [u64; REFLEX_H1_WORDS],
    h1_neg: &mut [u64; REFLEX_H1_WORDS],
) {
    *h1_pos = [0u64; REFLEX_H1_WORDS];
    *h1_neg = [0u64; REFLEX_H1_WORDS];
    let (ap0, ap1, ap2, ap3) = (in_pos[0], in_pos[1], in_pos[2], in_pos[3]);
    let (an0, an1, an2, an3) = (in_neg[0], in_neg[1], in_neg[2], in_neg[3]);
    let mut n = 0usize;
    while n < REFLEX_H1_DIM {
        let b = (L1_WEIGHTS_OFFSET >> 3) + (n << 3);
        let (wp0, wp1, wp2, wp3) = (word(words, b), word(words, b + 1), word(words, b + 2), word(words, b + 3));
        let (wn0, wn1, wn2, wn3) = (word(words, b + 4), word(words, b + 5), word(words, b + 6), word(words, b + 7));
        let pos = popcount_4words(
            (wp0 & ap0) | (wn0 & an0),
            (wp1 & ap1) | (wn1 & an1),
            (wp2 & ap2) | (wn2 & an2),
            (wp3 & ap3) | (wn3 & an3),
        );
        let neg = popcount_4words(
            (wp0 & an0) | (wn0 & ap0),
            (wp1 & an1) | (wn1 & ap1),
            (wp2 & an2) | (wn2 & ap2),
            (wp3 & an3) | (wn3 & ap3),
        );
        let acc = pos - neg;
        let t = L1_THRESH_OFFSET + (n << 1);
        // SAFETY: t + 1 < REFLEX_WEIGHTS_BLOB_SIZE <= blob.len().
        let thresh = unsafe { i16::from_le_bytes([*blob.get_unchecked(t), *blob.get_unchecked(t + 1)]) } as i32;
        let bit = 1u64 << (n & 63);
        if acc > thresh {
            h1_pos[n >> 6] |= bit;
        } else if acc < -thresh {
            h1_neg[n >> 6] |= bit;
        }
        n += 1;
    }
}

#[inline(never)]
fn fast_layer2(
    words: &[u64],
    blob: &[u8],
    a_pos: &[u64; REFLEX_H1_WORDS],
    a_neg: &[u64; REFLEX_H1_WORDS],
    h2_pos: &mut [u64; REFLEX_H2_WORDS],
    h2_neg: &mut [u64; REFLEX_H2_WORDS],
) {
    *h2_pos = [0u64; REFLEX_H2_WORDS];
    *h2_neg = [0u64; REFLEX_H2_WORDS];
    let mut n = 0usize;
    while n < REFLEX_H2_DIM {
        let b = (L2_WEIGHTS_OFFSET >> 3) + (n << 4);
        let mut pos_w = [0u64; 8];
        let mut neg_w = [0u64; 8];
        let mut i = 0usize;
        while i < 8 {
            let wp = word(words, b + i);
            let wn = word(words, b + 8 + i);
            pos_w[i] = (wp & a_pos[i]) | (wn & a_neg[i]);
            neg_w[i] = (wp & a_neg[i]) | (wn & a_pos[i]);
            i += 1;
        }
        let pos = popcount_8words(pos_w[0], pos_w[1], pos_w[2], pos_w[3], pos_w[4], pos_w[5], pos_w[6], pos_w[7]);
        let neg = popcount_8words(neg_w[0], neg_w[1], neg_w[2], neg_w[3], neg_w[4], neg_w[5], neg_w[6], neg_w[7]);
        let acc = pos - neg;
        let t = L2_THRESH_OFFSET + (n << 1);
        // SAFETY: t + 1 < REFLEX_WEIGHTS_BLOB_SIZE <= blob.len().
        let thresh = unsafe { i16::from_le_bytes([*blob.get_unchecked(t), *blob.get_unchecked(t + 1)]) } as i32;
        let bit = 1u64 << (n & 63);
        if acc > thresh {
            h2_pos[n >> 6] |= bit;
        } else if acc < -thresh {
            h2_neg[n >> 6] |= bit;
        }
        n += 1;
    }
}

/// Encodes `[i32; 8]` logits into canonical 32-byte little-endian return data.
pub fn encode_reflex_logits(logits: &[i32; REFLEX_OUT_DIM]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let mut i = 0usize;
    while i < REFLEX_OUT_DIM {
        let b = logits[i].to_le_bytes();
        out[i * 4] = b[0];
        out[i * 4 + 1] = b[1];
        out[i * 4 + 2] = b[2];
        out[i * 4 + 3] = b[3];
        i += 1;
    }
    out
}

/// Decodes 32-byte little-endian return data into `[i32; 8]` logits.
pub fn decode_reflex_logits(bytes: &[u8]) -> Result<[i32; REFLEX_OUT_DIM], ReflexError> {
    if bytes.len() != 32 {
        return Err(ReflexError::InvalidHeaderLength);
    }
    let mut out = [0i32; REFLEX_OUT_DIM];
    let mut i = 0usize;
    while i < REFLEX_OUT_DIM {
        out[i] = read_i32_le(bytes, i * 4);
        i += 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swar_popcount_matches_count_ones_exact() {
        let samples: [u64; 8] = [
            0,
            u64::MAX,
            0xAAAA_5555_0F0F_F0F0,
            0x0123_4567_89AB_CDEF,
            0x8000_0000_0000_0001,
            0x7FFF_FFFF_FFFF_FFFE,
            0x1111_2222_3333_4444,
            0xDEAD_BEEF_CAFE_BABE,
        ];
        let expected4: i32 = samples[0..4].iter().map(|x| x.count_ones() as i32).sum();
        assert_eq!(
            popcount_4words(samples[0], samples[1], samples[2], samples[3]),
            expected4
        );
        let expected8: i32 = samples.iter().map(|x| x.count_ones() as i32).sum();
        assert_eq!(
            popcount_8words(
                samples[0], samples[1], samples[2], samples[3], samples[4], samples[5], samples[6],
                samples[7]
            ),
            expected8
        );
    }

    #[test]
    fn oracle_fulfill_message_184_bytes_exact_roundtrip() {
        let msg = OracleFulfillMessage {
            request_pda: [0x11; 32],
            manifest_pda: [0x22; 32],
            prompt_sha256: [0x33; 32],
            thinking_sha256: [0x44; 32],
            output_sha256: [0x55; 32],
            seed: 0x0102_0304_0506_0708,
        };
        let enc = msg.encode();
        assert_eq!(enc.len(), 184);
        assert_eq!(&enc[0..16], &ORACLE_FULFILL_DOMAIN);
        let dec = OracleFulfillMessage::decode(&enc).unwrap();
        assert_eq!(dec, msg);
    }

    #[test]
    fn reflex_bitnet_forward_pass_matches_naive_reference() {
        let mut blob = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        // Populate deterministic pseudo-random non-overlapping ternary weights
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        // Layer 1 weights (512 * 64B)
        for n in 0..REFLEX_H1_DIM {
            let base = L1_WEIGHTS_OFFSET + n * 64;
            for w in 0..4 {
                let p = next_u64();
                let q = next_u64() & !p; // mutually exclusive pos/neg masks
                blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
                blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
            }
            let thresh = ((next_u64() % 12) as i16).to_le_bytes();
            blob[L1_THRESH_OFFSET + n * 2..L1_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&thresh);
        }
        // Layer 2 weights (256 * 128B)
        for n in 0..REFLEX_H2_DIM {
            let base = L2_WEIGHTS_OFFSET + n * 128;
            for w in 0..8 {
                let p = next_u64();
                let q = next_u64() & !p;
                blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
                blob[base + 64 + w * 8..base + 64 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
            }
            let thresh = ((next_u64() % 16) as i16).to_le_bytes();
            blob[L2_THRESH_OFFSET + n * 2..L2_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&thresh);
        }
        // Layer 3 weights (8 * 64B) + scales + biases
        for k in 0..REFLEX_OUT_DIM {
            let base = L3_WEIGHTS_OFFSET + k * 64;
            for w in 0..4 {
                let p = next_u64();
                let q = next_u64() & !p;
                blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
                blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
            }
            let scale: i32 = 3 + (k as i32);
            let bias: i32 = -50 + (k as i32) * 17;
            blob[L3_SCALES_OFFSET + k * 4..L3_SCALES_OFFSET + k * 4 + 4]
                .copy_from_slice(&scale.to_le_bytes());
            blob[L3_BIASES_OFFSET + k * 4..L3_BIASES_OFFSET + k * 4 + 4]
                .copy_from_slice(&bias.to_le_bytes());
        }

        let mut features = [0i8; REFLEX_IN_DIM];
        for (i, f) in features.iter_mut().enumerate() {
            *f = ((i as i32 * 29 - 120) % 127) as i8;
        }

        let got = eval_reflex_bitnet(&blob, &features).unwrap();

        // Compute naive scalar ternary reference
        let mut x0 = [0i32; REFLEX_IN_DIM];
        for i in 0..REFLEX_IN_DIM {
            x0[i] = if features[i] > REFLEX_INPUT_DEADZONE {
                1
            } else if features[i] < -REFLEX_INPUT_DEADZONE {
                -1
            } else {
                0
            };
        }
        let mut x1 = [0i32; REFLEX_H1_DIM];
        for n in 0..REFLEX_H1_DIM {
            let base = L1_WEIGHTS_OFFSET + n * 64;
            let mut acc = 0i32;
            for i in 0..REFLEX_IN_DIM {
                let wp = (read_u64_le(&blob, base + (i / 64) * 8) >> (i % 64)) & 1;
                let wn = (read_u64_le(&blob, base + 32 + (i / 64) * 8) >> (i % 64)) & 1;
                let w = (wp as i32) - (wn as i32);
                acc += w * x0[i];
            }
            let t = read_i16_le(&blob, L1_THRESH_OFFSET + n * 2) as i32;
            x1[n] = if acc > t {
                1
            } else if acc < -t {
                -1
            } else {
                0
            };
        }
        let mut x2 = [0i32; REFLEX_H2_DIM];
        for n in 0..REFLEX_H2_DIM {
            let base = L2_WEIGHTS_OFFSET + n * 128;
            let mut acc = 0i32;
            for i in 0..REFLEX_H1_DIM {
                let wp = (read_u64_le(&blob, base + (i / 64) * 8) >> (i % 64)) & 1;
                let wn = (read_u64_le(&blob, base + 64 + (i / 64) * 8) >> (i % 64)) & 1;
                let w = (wp as i32) - (wn as i32);
                acc += w * x1[i];
            }
            let t = read_i16_le(&blob, L2_THRESH_OFFSET + n * 2) as i32;
            x2[n] = if acc > t {
                1
            } else if acc < -t {
                -1
            } else {
                0
            };
        }
        let mut expected = [0i32; REFLEX_OUT_DIM];
        for k in 0..REFLEX_OUT_DIM {
            let base = L3_WEIGHTS_OFFSET + k * 64;
            let mut acc = 0i32;
            for i in 0..REFLEX_H2_DIM {
                let wp = (read_u64_le(&blob, base + (i / 64) * 8) >> (i % 64)) & 1;
                let wn = (read_u64_le(&blob, base + 32 + (i / 64) * 8) >> (i % 64)) & 1;
                let w = (wp as i32) - (wn as i32);
                acc += w * x2[i];
            }
            let scale = read_i32_le(&blob, L3_SCALES_OFFSET + k * 4);
            let bias = read_i32_le(&blob, L3_BIASES_OFFSET + k * 4);
            expected[k] = acc * scale + bias;
        }
        assert_eq!(got, expected);
        assert_eq!(decode_reflex_logits(&encode_reflex_logits(&got)).unwrap(), got);
    }

    #[test]
    fn swar_quantize_matches_reference() {
        let mut f = [0i8; REFLEX_IN_DIM];
        // Every byte value at every lane position.
        for round in 0..256usize {
            for (i, v) in f.iter_mut().enumerate() {
                *v = (round.wrapping_add(i * 37) & 0xFF) as u8 as i8;
            }
            let (mut a, mut b, mut c, mut d) = ([0u64; 4], [0u64; 4], [0u64; 4], [0u64; 4]);
            quantize_features_i8(&f, &mut a, &mut b);
            quantize_features_swar(&f, &mut c, &mut d);
            assert_eq!((a, b), (c, d), "round {round}");
        }
    }

    #[test]
    fn fast_kernel_matches_reference() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Backing store of u64 guarantees 8-byte alignment; +1 byte gives a misaligned view.
        let mut store = vec![0u64; REFLEX_WEIGHTS_BLOB_SIZE / 8 + 2];
        for case in 0..64 {
            for w in store.iter_mut() {
                let a = next();
                *w = if case % 3 == 0 { a } else { a & next() };
            }
            let bytes: &mut [u8] = unsafe {
                core::slice::from_raw_parts_mut(store.as_mut_ptr() as *mut u8, store.len() * 8)
            };
            for k in 0..REFLEX_OUT_DIM {
                let s = ((next() % 64) as i32 - 32).to_le_bytes();
                bytes[L3_SCALES_OFFSET + k * 4..L3_SCALES_OFFSET + k * 4 + 4].copy_from_slice(&s);
            }
            for t in 0..(REFLEX_H1_DIM + REFLEX_H2_DIM) {
                let v = ((next() % 24) as i16 - 4).to_le_bytes();
                let off = if t < REFLEX_H1_DIM { L1_THRESH_OFFSET + t * 2 } else { L2_THRESH_OFFSET + (t - REFLEX_H1_DIM) * 2 };
                bytes[off..off + 2].copy_from_slice(&v);
            }
            let mut f = [0i8; REFLEX_IN_DIM];
            for v in f.iter_mut() {
                *v = next() as i8;
            }
            let aligned = &bytes[..REFLEX_WEIGHTS_BLOB_SIZE];
            assert_eq!(aligned.as_ptr() as usize % 8, 0);
            let r = eval_reflex_bitnet(aligned, &f).unwrap();
            assert_eq!(eval_reflex_bitnet_fast(aligned, &f).unwrap(), r, "case {case}");
            let mis = &bytes[1..1 + REFLEX_WEIGHTS_BLOB_SIZE];
            assert_eq!(eval_reflex_bitnet_fast(mis, &f).unwrap(), eval_reflex_bitnet(mis, &f).unwrap());
        }
    }
}
