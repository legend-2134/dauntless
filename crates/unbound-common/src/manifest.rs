use crate::error::CommonError;
use serde::{Deserialize, Serialize};

/// Opaque 8-byte discriminator stored at offset 0 of `ManifestState` (zero ASCII in `.rodata`).
pub const MANIFEST_DISCRIMINATOR: [u8; 8] = [0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e];

/// Opaque 8-byte PDA seed prefix for `ManifestState` accounts (zero ASCII in `.rodata`).
pub const MANIFEST_SEED_PREFIX: &[u8] = &[0xc5, 0xda, 0x46, 0xcc, 0x43, 0x0e, 0xcb, 0x0d];

/// Exact on-chain byte size of `ManifestState` (144 bytes including 32B ChaCha20 `cloak_key`).
pub const MANIFEST_SIZE: usize = 144;

/// Instruction tag for zero-account calldata chunk inscription (`0x00`).
pub const IX_INSCRIBE_CHUNK: u8 = 0x00;

/// Instruction tag for finalizing and permanently freezing the manifest PDA (`0x01`).
pub const IX_FINALIZE_MANIFEST: u8 = 0x01;

/// Header bytes for `InscribeChunk`: `[0x00, model_id: u16 LE, chunk_idx: u32 LE]`.
pub const CHUNK_HEADER_SIZE: usize = 7;

/// Maximum weight payload bytes per `txv1` chunk transaction.
pub const MAX_CHUNK_PAYLOAD: usize = 3904;

/// Exact byte length of `FinalizeManifest` instruction data (128 bytes including 32B `cloak_key`).
pub const FINALIZE_IX_DATA_LEN: usize = 128;

/// On-chain 144-byte packed `ManifestState` anchored in Solana AccountsDB.
///
/// Layout (all multi-byte integers little-endian):
/// - `0..8`    `discriminator`: opaque 8-byte constant
/// - `8..10`   `model_id`: `u16`
/// - `10..11`  `frozen`: `u8` (`0` = mutable, `1` = permanently frozen)
/// - `11..12`  `bump`: `u8` (PDA canonical bump)
/// - `12..16`  `total_chunks`: `u32`
/// - `16..24`  `archive_bytes`: `u64`
/// - `24..32`  `start_slot`: `u64`
/// - `32..40`  `end_slot`: `u64`
/// - `40..72`  `merkle_root`: `[u8; 32]` (over cloaked on-chain chunks)
/// - `72..104` `gguf_sha256`: `[u8; 32]`
/// - `104..136` `cloak_key`: `[u8; 32]` (ChaCha20 pre-reveal stream key; `[0u8; 32]` = uncloaked)
/// - `136..144` `reserved`: `[u8; 8]` (zeroed)
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifestState {
    pub discriminator: [u8; 8],
    pub model_id: u16,
    pub frozen: u8,
    pub bump: u8,
    pub total_chunks: u32,
    pub archive_bytes: u64,
    pub start_slot: u64,
    pub end_slot: u64,
    pub merkle_root: [u8; 32],
    pub gguf_sha256: [u8; 32],
    pub cloak_key: [u8; 32],
    pub reserved: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<ManifestState>() == MANIFEST_SIZE);

impl ManifestState {
    #[allow(clippy::too_many_arguments)]
    pub const fn new_frozen(
        model_id: u16,
        bump: u8,
        total_chunks: u32,
        archive_bytes: u64,
        start_slot: u64,
        end_slot: u64,
        merkle_root: [u8; 32],
        gguf_sha256: [u8; 32],
    ) -> Self {
        Self::new_frozen_with_cloak(
            model_id,
            bump,
            total_chunks,
            archive_bytes,
            start_slot,
            end_slot,
            merkle_root,
            gguf_sha256,
            [0u8; 32],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub const fn new_frozen_with_cloak(
        model_id: u16,
        bump: u8,
        total_chunks: u32,
        archive_bytes: u64,
        start_slot: u64,
        end_slot: u64,
        merkle_root: [u8; 32],
        gguf_sha256: [u8; 32],
        cloak_key: [u8; 32],
    ) -> Self {
        Self {
            discriminator: MANIFEST_DISCRIMINATOR,
            model_id: model_id.to_le(),
            frozen: 1,
            bump,
            total_chunks: total_chunks.to_le(),
            archive_bytes: archive_bytes.to_le(),
            start_slot: start_slot.to_le(),
            end_slot: end_slot.to_le(),
            merkle_root,
            gguf_sha256,
            cloak_key,
            reserved: [0u8; 8],
        }
    }

    /// Zero-copy view over a raw account byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<&Self, CommonError> {
        if bytes.len() < MANIFEST_SIZE {
            return Err(CommonError::InvalidManifestLength {
                expected: MANIFEST_SIZE,
                actual: bytes.len(),
            });
        }
        let disc: [u8; 8] = bytes[0..8].try_into().unwrap();
        if disc != MANIFEST_DISCRIMINATOR {
            return Err(CommonError::InvalidManifestDiscriminator(disc));
        }
        // SAFETY: `ManifestState` is `#[repr(C, packed)]` (align = 1) with size == 144
        // and all bit patterns are valid for its primitive fields.
        let state = unsafe { &*(bytes.as_ptr() as *const ManifestState) };
        Ok(state)
    }

    /// Serializes this `ManifestState` to its exact 144-byte canonical representation.
    pub fn to_bytes(&self) -> [u8; MANIFEST_SIZE] {
        let mut out = [0u8; MANIFEST_SIZE];
        out[0..8].copy_from_slice(&self.discriminator);
        out[8..10].copy_from_slice(&self.model_id().to_le_bytes());
        out[10] = self.frozen;
        out[11] = self.bump;
        out[12..16].copy_from_slice(&self.total_chunks().to_le_bytes());
        out[16..24].copy_from_slice(&self.archive_bytes().to_le_bytes());
        out[24..32].copy_from_slice(&self.start_slot().to_le_bytes());
        out[32..40].copy_from_slice(&self.end_slot().to_le_bytes());
        out[40..72].copy_from_slice(&self.merkle_root);
        out[72..104].copy_from_slice(&self.gguf_sha256);
        out[104..136].copy_from_slice(&self.cloak_key);
        out[136..144].copy_from_slice(&self.reserved);
        out
    }

    pub fn model_id(&self) -> u16 {
        u16::from_le(self.model_id)
    }

    pub fn is_frozen(&self) -> bool {
        self.frozen == 1
    }

    pub fn bump(&self) -> u8 {
        self.bump
    }

    pub fn total_chunks(&self) -> u32 {
        u32::from_le(self.total_chunks)
    }

    pub fn archive_bytes(&self) -> u64 {
        u64::from_le(self.archive_bytes)
    }

    pub fn start_slot(&self) -> u64 {
        u64::from_le(self.start_slot)
    }

    pub fn end_slot(&self) -> u64 {
        u64::from_le(self.end_slot)
    }

    pub fn merkle_root(&self) -> [u8; 32] {
        self.merkle_root
    }

    pub fn gguf_sha256(&self) -> [u8; 32] {
        self.gguf_sha256
    }

    pub fn cloak_key(&self) -> [u8; 32] {
        self.cloak_key
    }

    pub fn to_json_summary(&self) -> ManifestSummary {
        ManifestSummary {
            model_id: self.model_id(),
            frozen: self.is_frozen(),
            bump: self.bump(),
            total_chunks: self.total_chunks(),
            archive_bytes: self.archive_bytes(),
            start_slot: self.start_slot(),
            end_slot: self.end_slot(),
            merkle_root: hex::encode(self.merkle_root()),
            gguf_sha256: hex::encode(self.gguf_sha256()),
            cloak_key: hex::encode(self.cloak_key()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ManifestSummary {
    pub model_id: u16,
    pub frozen: bool,
    pub bump: u8,
    pub total_chunks: u32,
    pub archive_bytes: u64,
    pub start_slot: u64,
    pub end_slot: u64,
    pub merkle_root: String,
    pub gguf_sha256: String,
    pub cloak_key: String,
}

/// Encodes `0x00` (`InscribeChunk`) instruction calldata:
/// `[0x00, model_id: u16 LE, chunk_idx: u32 LE, payload: 1..=3904B]`.
pub fn encode_inscribe_chunk_ix(
    model_id: u16,
    chunk_idx: u32,
    payload: &[u8],
) -> Result<Vec<u8>, CommonError> {
    if payload.is_empty() || payload.len() > MAX_CHUNK_PAYLOAD {
        return Err(CommonError::InvalidInstructionData(format!(
            "chunk payload length {} out of bounds (1..={})",
            payload.len(),
            MAX_CHUNK_PAYLOAD
        )));
    }
    let mut data = Vec::with_capacity(CHUNK_HEADER_SIZE + payload.len());
    data.push(IX_INSCRIBE_CHUNK);
    data.extend_from_slice(&model_id.to_le_bytes());
    data.extend_from_slice(&chunk_idx.to_le_bytes());
    data.extend_from_slice(payload);
    Ok(data)
}

/// Decodes `0x00` (`InscribeChunk`) instruction calldata into `(model_id, chunk_idx, payload)`.
pub fn decode_inscribe_chunk_ix(data: &[u8]) -> Result<(u16, u32, &[u8]), CommonError> {
    if data.len() <= CHUNK_HEADER_SIZE || data.len() > CHUNK_HEADER_SIZE + MAX_CHUNK_PAYLOAD {
        return Err(CommonError::InvalidInstructionData(format!(
            "invalid chunk instruction length {}",
            data.len()
        )));
    }
    if data[0] != IX_INSCRIBE_CHUNK {
        return Err(CommonError::InvalidInstructionData(format!(
            "expected tag 0x00, got 0x{:02x}",
            data[0]
        )));
    }
    let model_id = u16::from_le_bytes([data[1], data[2]]);
    let chunk_idx = u32::from_le_bytes([data[3], data[4], data[5], data[6]]);
    Ok((model_id, chunk_idx, &data[7..]))
}

/// Payload for `0x01` (`FinalizeManifest`) instruction (128 bytes total, including 32B `cloak_key`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalizeManifestPayload {
    pub model_id: u16,
    pub bump: u8,
    pub total_chunks: u32,
    pub archive_bytes: u64,
    pub start_slot: u64,
    pub end_slot: u64,
    pub merkle_root: [u8; 32],
    pub gguf_sha256: [u8; 32],
    pub cloak_key: [u8; 32],
}

impl FinalizeManifestPayload {
    pub fn encode(&self) -> [u8; FINALIZE_IX_DATA_LEN] {
        let mut out = [0u8; FINALIZE_IX_DATA_LEN];
        out[0] = IX_FINALIZE_MANIFEST;
        out[1..3].copy_from_slice(&self.model_id.to_le_bytes());
        out[3] = self.bump;
        out[4..8].copy_from_slice(&self.total_chunks.to_le_bytes());
        out[8..16].copy_from_slice(&self.archive_bytes.to_le_bytes());
        out[16..24].copy_from_slice(&self.start_slot.to_le_bytes());
        out[24..32].copy_from_slice(&self.end_slot.to_le_bytes());
        out[32..64].copy_from_slice(&self.merkle_root);
        out[64..96].copy_from_slice(&self.gguf_sha256);
        out[96..128].copy_from_slice(&self.cloak_key);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, CommonError> {
        if data.len() != FINALIZE_IX_DATA_LEN {
            return Err(CommonError::InvalidInstructionData(format!(
                "expected {} bytes for FinalizeManifest, got {}",
                FINALIZE_IX_DATA_LEN,
                data.len()
            )));
        }
        if data[0] != IX_FINALIZE_MANIFEST {
            return Err(CommonError::InvalidInstructionData(format!(
                "expected tag 0x01, got 0x{:02x}",
                data[0]
            )));
        }
        Ok(Self {
            model_id: u16::from_le_bytes([data[1], data[2]]),
            bump: data[3],
            total_chunks: u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
            archive_bytes: u64::from_le_bytes(data[8..16].try_into().unwrap()),
            start_slot: u64::from_le_bytes(data[16..24].try_into().unwrap()),
            end_slot: u64::from_le_bytes(data[24..32].try_into().unwrap()),
            merkle_root: data[32..64].try_into().unwrap(),
            gguf_sha256: data[64..96].try_into().unwrap(),
            cloak_key: data[96..128].try_into().unwrap(),
        })
    }
}
