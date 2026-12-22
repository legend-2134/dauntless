//! Canonical Ed25519-signed Binding Receipt (`DAUNTLESS_RCPT_V2`) attached to every inference
//! node completion response with zero happy-path trace or Solana overhead.
//!
//! Schema:
//! `{ version, model_id, weights_root, prompt_hash, output_hash, kv_checkpoint_hash,
//!    prev_receipt_hash, timestamp, node_pubkey, signature }`
//!
//! Canonical signing preimage (little-endian, exact parity with `@dauntless/sdk` and `/verify`):
//! - `[0..16]`   `"DAUNTLESS_RCPT2\0"`
//! - `u16 LE`    `version.len()` + `version.as_bytes()`
//! - `u16 LE`    `model_id.len()` + `model_id.as_bytes()`
//! - `32 B`      `weights_root`
//! - `32 B`      `prompt_hash`
//! - `32 B`      `output_hash`
//! - `32 B`      `kv_checkpoint_hash`
//! - `32 B`      `prev_receipt_hash`
//! - `u64 LE`    `timestamp` (unix seconds)
//! - `32 B`      `node_pubkey` (raw Ed25519 / Solana pubkey bytes)

use anyhow::{anyhow, bail, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 16-byte canonical domain prefix for `BindingReceipt` (`version = "2"`).
pub const BINDING_RECEIPT_DOMAIN: [u8; 16] = *b"DAUNTLESS_RCPT2\0";
pub const BINDING_RECEIPT_VERSION: &str = "2";
pub const ZERO_HASH_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Deterministic Ed25519-signed binding receipt returned on every node completion.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BindingReceipt {
    pub version: String,
    pub model_id: String,
    pub weights_root: String,
    pub prompt_hash: String,
    pub output_hash: String,
    pub kv_checkpoint_hash: String,
    pub prev_receipt_hash: String,
    pub timestamp: u64,
    pub node_pubkey: String,
    pub signature: String,
}

impl BindingReceipt {
    #[allow(clippy::too_many_arguments)]
    pub fn sign(
        node_sk: &SigningKey,
        model_id: impl Into<String>,
        weights_root: [u8; 32],
        prompt_hash: [u8; 32],
        output_hash: [u8; 32],
        kv_checkpoint_hash: [u8; 32],
        prev_receipt_hash: [u8; 32],
        timestamp: u64,
    ) -> Self {
        let model_id = model_id.into();
        let node_pubkey_bytes = node_sk.verifying_key().to_bytes();
        let preimage = build_binding_preimage(
            BINDING_RECEIPT_VERSION,
            &model_id,
            &weights_root,
            &prompt_hash,
            &output_hash,
            &kv_checkpoint_hash,
            &prev_receipt_hash,
            timestamp,
            &node_pubkey_bytes,
        );
        let sig = node_sk.sign(&preimage);
        Self {
            version: BINDING_RECEIPT_VERSION.to_string(),
            model_id,
            weights_root: hex::encode(weights_root),
            prompt_hash: hex::encode(prompt_hash),
            output_hash: hex::encode(output_hash),
            kv_checkpoint_hash: hex::encode(kv_checkpoint_hash),
            prev_receipt_hash: hex::encode(prev_receipt_hash),
            timestamp,
            node_pubkey: bs58::encode(node_pubkey_bytes).into_string(),
            signature: hex::encode(sig.to_bytes()),
        }
    }

    pub fn canonical_preimage(&self) -> Result<Vec<u8>> {
        let weights_root = decode_hex_32(&self.weights_root, "weights_root")?;
        let prompt_hash = decode_hex_32(&self.prompt_hash, "prompt_hash")?;
        let output_hash = decode_hex_32(&self.output_hash, "output_hash")?;
        let kv_checkpoint_hash = decode_hex_32(&self.kv_checkpoint_hash, "kv_checkpoint_hash")?;
        let prev_receipt_hash = decode_hex_32(&self.prev_receipt_hash, "prev_receipt_hash")?;
        let pk_vec = bs58::decode(&self.node_pubkey)
            .into_vec()
            .map_err(|e| anyhow!("invalid base58 node_pubkey: {e}"))?;
        let node_pubkey: [u8; 32] = pk_vec
            .try_into()
            .map_err(|_| anyhow!("node_pubkey must be 32 bytes"))?;
        Ok(build_binding_preimage(
            &self.version,
            &self.model_id,
            &weights_root,
            &prompt_hash,
            &output_hash,
            &kv_checkpoint_hash,
            &prev_receipt_hash,
            self.timestamp,
            &node_pubkey,
        ))
    }

    pub fn verify_strict(&self) -> Result<()> {
        let pk_vec = bs58::decode(&self.node_pubkey)
            .into_vec()
            .map_err(|e| anyhow!("invalid base58 node_pubkey: {e}"))?;
        let pk_bytes: [u8; 32] = pk_vec
            .try_into()
            .map_err(|_| anyhow!("node_pubkey must be 32 bytes"))?;
        let vk = VerifyingKey::from_bytes(&pk_bytes)
            .map_err(|e| anyhow!("invalid Ed25519 pubkey: {e}"))?;

        let sig_vec = hex::decode(&self.signature)
            .map_err(|e| anyhow!("invalid hex signature: {e}"))?;
        let sig_bytes: [u8; 64] = sig_vec
            .try_into()
            .map_err(|_| anyhow!("Ed25519 signature must be 64 bytes"))?;
        let sig = Signature::from_bytes(&sig_bytes);

        let preimage = self.canonical_preimage()?;
        vk.verify_strict(&preimage, &sig)
            .map_err(|e| anyhow!("binding receipt Ed25519 signature verification failed: {e}"))
    }

    /// Computes the canonical 32-byte receipt digest `SHA-256(preimage || sig)`.
    pub fn receipt_hash(&self) -> Result<[u8; 32]> {
        let preimage = self.canonical_preimage()?;
        let sig_vec = hex::decode(&self.signature)
            .map_err(|e| anyhow!("invalid hex signature: {e}"))?;
        if sig_vec.len() != 64 {
            bail!("signature must be 64 bytes");
        }
        let mut h = Sha256::new();
        h.update(&preimage);
        h.update(&sig_vec);
        Ok(h.finalize().into())
    }
}

/// Computes the canonical hash-chained agent session digest:
/// `receipt_hash_n = SHA-256(prev_receipt_hash || tool_output_hash || output_hash)`.
pub fn chain_session_receipt_hash(
    prev_receipt_hash: &[u8; 32],
    tool_output_hash: &[u8; 32],
    output_hash: &[u8; 32],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev_receipt_hash);
    h.update(tool_output_hash);
    h.update(output_hash);
    h.finalize().into()
}

#[allow(clippy::too_many_arguments)]
pub fn build_binding_preimage(
    version: &str,
    model_id: &str,
    weights_root: &[u8; 32],
    prompt_hash: &[u8; 32],
    output_hash: &[u8; 32],
    kv_checkpoint_hash: &[u8; 32],
    prev_receipt_hash: &[u8; 32],
    timestamp: u64,
    node_pubkey: &[u8; 32],
) -> Vec<u8> {
    let v_bytes = version.as_bytes();
    let m_bytes = model_id.as_bytes();
    let mut out = Vec::with_capacity(16 + 2 + v_bytes.len() + 2 + m_bytes.len() + 32 * 6 + 8);
    out.extend_from_slice(&BINDING_RECEIPT_DOMAIN);
    out.extend_from_slice(&(v_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(v_bytes);
    out.extend_from_slice(&(m_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(m_bytes);
    out.extend_from_slice(weights_root);
    out.extend_from_slice(prompt_hash);
    out.extend_from_slice(output_hash);
    out.extend_from_slice(kv_checkpoint_hash);
    out.extend_from_slice(prev_receipt_hash);
    out.extend_from_slice(&timestamp.to_le_bytes());
    out.extend_from_slice(node_pubkey);
    out
}

fn decode_hex_32(s: &str, field: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(s).map_err(|e| anyhow!("invalid hex in {field}: {e}"))?;
    raw.try_into()
        .map_err(|_| anyhow!("{field} must be 32 bytes"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_receipt_sign_verify_and_tamper_detection() {
        let sk = SigningKey::from_bytes(&[0x33u8; 32]);
        let r = BindingReceipt::sign(
            &sk,
            "unbound-35b-q4_k_m",
            [0x11; 32],
            [0x22; 32],
            [0x33; 32],
            [0x44; 32],
            [0x55; 32],
            1_797_900_000,
        );
        assert_eq!(r.version, "2");
        assert!(r.verify_strict().is_ok());

        let mut tampered = r.clone();
        tampered.output_hash = hex::encode([0x34; 32]);
        assert!(tampered.verify_strict().is_err());

        let mut tampered_kv = r.clone();
        tampered_kv.kv_checkpoint_hash = hex::encode([0x45; 32]);
        assert!(tampered_kv.verify_strict().is_err());
    }
}
