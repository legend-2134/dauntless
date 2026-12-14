use crate::error::CommonError;
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 16-byte canonical signing domain prefix for `InferenceReceipt`.
pub const RECEIPT_DOMAIN: [u8; 16] = *b"UNBOUND_RCPT_V1\0";

/// Total byte length of the canonical signed preimage.
pub const RECEIPT_PREIMAGE_LEN: usize = 168;

/// Computes raw SHA-256 bytes of arbitrary data.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Cryptographically attested inference receipt attached to every `unbound-node` response.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InferenceReceipt {
    /// Base58-encoded Solana `ManifestPDA` address (32 bytes).
    pub manifest_pda: String,
    /// Solana slot observed at attestation time.
    pub slot: u64,
    /// Hex-encoded SHA-256 of canonical prompt bytes.
    pub prompt_sha256: String,
    /// Hex-encoded SHA-256 of `<think>` reasoning trace bytes (empty string hash if none).
    pub thinking_sha256: String,
    /// Hex-encoded SHA-256 of final output bytes.
    pub output_sha256: String,
    /// Sampling RNG seed.
    pub seed: u64,
    /// IEEE-754 bit pattern of `temperature: f32`.
    pub temp_bits: u32,
    /// IEEE-754 bit pattern of `min_p: f32`.
    pub min_p_bits: u32,
    /// Base58-encoded Ed25519 public key of the signing `unbound-node`.
    pub node_pubkey: String,
    /// Hex-encoded 64-byte Ed25519 signature over [`canonical_preimage`].
    pub signature: String,
}

impl InferenceReceipt {
    /// Constructs and signs a canonical `InferenceReceipt`.
    #[allow(clippy::too_many_arguments)]
    pub fn sign(
        signing_key: &SigningKey,
        manifest_pda: &[u8; 32],
        slot: u64,
        prompt_bytes: &[u8],
        thinking_bytes: &[u8],
        output_bytes: &[u8],
        seed: u64,
        temperature: f32,
        min_p: f32,
    ) -> Self {
        let prompt_sha256 = sha256_bytes(prompt_bytes);
        let thinking_sha256 = sha256_bytes(thinking_bytes);
        let output_sha256 = sha256_bytes(output_bytes);
        let temp_bits = temperature.to_bits();
        let min_p_bits = min_p.to_bits();

        let preimage = build_canonical_preimage(
            manifest_pda,
            slot,
            &prompt_sha256,
            &thinking_sha256,
            &output_sha256,
            seed,
            temp_bits,
            min_p_bits,
        );
        let sig = signing_key.sign(&preimage);
        let verifying_key = signing_key.verifying_key();

        Self {
            manifest_pda: bs58::encode(manifest_pda).into_string(),
            slot,
            prompt_sha256: hex::encode(prompt_sha256),
            thinking_sha256: hex::encode(thinking_sha256),
            output_sha256: hex::encode(output_sha256),
            seed,
            temp_bits,
            min_p_bits,
            node_pubkey: bs58::encode(verifying_key.to_bytes()).into_string(),
            signature: hex::encode(sig.to_bytes()),
        }
    }

    /// Reconstructs the exact 168-byte canonical signing preimage from this receipt's fields.
    pub fn canonical_preimage(&self) -> Result<[u8; RECEIPT_PREIMAGE_LEN], CommonError> {
        let pda_vec = bs58::decode(&self.manifest_pda)
            .into_vec()
            .map_err(|e| CommonError::Crypto(format!("invalid base58 manifest_pda: {e}")))?;
        let manifest_pda: [u8; 32] = pda_vec
            .try_into()
            .map_err(|_| CommonError::Crypto("manifest_pda must be 32 bytes".into()))?;

        let prompt_sha256 = decode_hex32(&self.prompt_sha256, "prompt_sha256")?;
        let thinking_sha256 = decode_hex32(&self.thinking_sha256, "thinking_sha256")?;
        let output_sha256 = decode_hex32(&self.output_sha256, "output_sha256")?;

        Ok(build_canonical_preimage(
            &manifest_pda,
            self.slot,
            &prompt_sha256,
            &thinking_sha256,
            &output_sha256,
            self.seed,
            self.temp_bits,
            self.min_p_bits,
        ))
    }

    /// Verifies the Ed25519 signature embedded in this receipt.
    pub fn verify(&self) -> Result<(), CommonError> {
        let pk_vec = bs58::decode(&self.node_pubkey)
            .into_vec()
            .map_err(|e| CommonError::Crypto(format!("invalid base58 node_pubkey: {e}")))?;
        let pk_bytes: [u8; 32] = pk_vec
            .try_into()
            .map_err(|_| CommonError::Crypto("node_pubkey must be 32 bytes".into()))?;
        let verifying_key = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| CommonError::Crypto(format!("invalid Ed25519 pubkey: {e}")))?;

        let sig_vec = hex::decode(&self.signature)
            .map_err(|e| CommonError::Crypto(format!("invalid hex signature: {e}")))?;
        let sig_bytes: [u8; 64] = sig_vec
            .try_into()
            .map_err(|_| CommonError::Crypto("Ed25519 signature must be 64 bytes".into()))?;
        let signature = Signature::from_bytes(&sig_bytes);

        let preimage = self.canonical_preimage()?;
        verifying_key
            .verify(&preimage, &signature)
            .map_err(|e| CommonError::Crypto(format!("receipt signature verification failed: {e}")))
    }

    /// Verifies the receipt signature AND checks prompt, thinking, and output contents match their hashes.
    pub fn verify_with_content(
        &self,
        prompt_bytes: &[u8],
        thinking_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(), CommonError> {
        self.verify()?;
        let p = hex::encode(sha256_bytes(prompt_bytes));
        if p != self.prompt_sha256 {
            return Err(CommonError::Sha256Mismatch {
                expected: self.prompt_sha256.clone(),
                actual: p,
            });
        }
        let t = hex::encode(sha256_bytes(thinking_bytes));
        if t != self.thinking_sha256 {
            return Err(CommonError::Sha256Mismatch {
                expected: self.thinking_sha256.clone(),
                actual: t,
            });
        }
        let o = hex::encode(sha256_bytes(output_bytes));
        if o != self.output_sha256 {
            return Err(CommonError::Sha256Mismatch {
                expected: self.output_sha256.clone(),
                actual: o,
            });
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_canonical_preimage(
    manifest_pda: &[u8; 32],
    slot: u64,
    prompt_sha256: &[u8; 32],
    thinking_sha256: &[u8; 32],
    output_sha256: &[u8; 32],
    seed: u64,
    temp_bits: u32,
    min_p_bits: u32,
) -> [u8; RECEIPT_PREIMAGE_LEN] {
    let mut buf = [0u8; RECEIPT_PREIMAGE_LEN];
    buf[0..16].copy_from_slice(&RECEIPT_DOMAIN);
    buf[16..48].copy_from_slice(manifest_pda);
    buf[48..56].copy_from_slice(&slot.to_le_bytes());
    buf[56..88].copy_from_slice(prompt_sha256);
    buf[88..120].copy_from_slice(thinking_sha256);
    buf[120..152].copy_from_slice(output_sha256);
    buf[152..160].copy_from_slice(&seed.to_le_bytes());
    buf[160..164].copy_from_slice(&temp_bits.to_le_bytes());
    buf[164..168].copy_from_slice(&min_p_bits.to_le_bytes());
    buf
}

fn decode_hex32(s: &str, field: &str) -> Result<[u8; 32], CommonError> {
    let raw = hex::decode(s)
        .map_err(|e| CommonError::Crypto(format!("invalid hex in {field}: {e}")))?;
    raw.try_into()
        .map_err(|_| CommonError::Crypto(format!("{field} must be 32 bytes")))
}
