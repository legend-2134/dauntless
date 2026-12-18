use thiserror::Error;

#[derive(Debug, Error)]
pub enum CommonError {
    #[error("invalid manifest length: expected at least {expected} bytes, got {actual}")]
    InvalidManifestLength { expected: usize, actual: usize },

    #[error("invalid manifest discriminator: expected UNBOUND4, got {0:?}")]
    InvalidManifestDiscriminator([u8; 8]),

    #[error("invalid instruction data: {0}")]
    InvalidInstructionData(String),

    #[error("merkle tree cannot be built from zero chunks")]
    EmptyMerkleTree,

    #[error("merkle chunk index {idx} out of bounds for {len} leaves")]
    MerkleIndexOutOfBounds { idx: u32, len: usize },

    #[error("invalid archive format: {0}")]
    InvalidArchive(String),

    #[error("invalid GGUF binary: {0}")]
    InvalidGguf(String),

    #[error("zstd error: {0}")]
    Zstd(String),

    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    Sha256Mismatch { expected: String, actual: String },

    #[error("invalid reasoning effort '{0}': valid Qwen4 values are off, low, high, xhigh")]
    InvalidReasoningEffort(String),

    #[error("invalid cryptographic key or signature: {0}")]
    Crypto(String),

    #[error("dead-drop encryption/decryption failed: {0}")]
    DeadDrop(String),

    #[error("vminfer: {0}")]
    Vminfer(String),
}
