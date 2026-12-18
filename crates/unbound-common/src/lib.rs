#![cfg_attr(not(feature = "std"), no_std)]

pub mod onchain;
pub mod propamm;
#[cfg(feature = "vminfer")]
pub mod vminfer;

#[cfg(feature = "std")]
pub mod archive;
#[cfg(feature = "std")]
pub mod deaddrop;
#[cfg(feature = "std")]
pub mod error;
#[cfg(feature = "std")]
pub mod manifest;
#[cfg(feature = "std")]
pub mod merkle;
#[cfg(feature = "std")]
pub mod receipt;

#[cfg(feature = "std")]
pub use archive::{
    chacha20_xor_rfc8439, cloak_chunk_in_place, pack_gguf_to_archive, parse_gguf_tensor_entries,
    plane_block_size, split_and_cloak_chunks, split_into_chunks, transpose_planes_forward,
    transpose_planes_inverse, uncloak_chunks_in_place, unpack_archive_file_to_gguf_file, unpack_archive_to_gguf, TensorPlaneEntry,
    ARCHIVE_MAGIC, DEFAULT_SEGMENT_SIZE, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, TPRT_MAGIC,
};
#[cfg(feature = "std")]
pub use deaddrop::{decrypt_dead_drop, encrypt_dead_drop, x25519_public_from_secret, DEADDROP_MAGIC};
#[cfg(feature = "std")]
pub use error::CommonError;
#[cfg(feature = "std")]
pub use manifest::{
    decode_inscribe_chunk_ix, encode_inscribe_chunk_ix, FinalizeManifestPayload, ManifestState,
    ManifestSummary, CHUNK_HEADER_SIZE, FINALIZE_IX_DATA_LEN, IX_FINALIZE_MANIFEST,
    IX_INSCRIBE_CHUNK, MANIFEST_DISCRIMINATOR, MANIFEST_SEED_PREFIX, MANIFEST_SIZE,
    MAX_CHUNK_PAYLOAD,
};
#[cfg(feature = "std")]
pub use merkle::{hash_leaf, hash_node, MerkleProof, MerkleTree};
#[cfg(feature = "std")]
pub use receipt::{build_canonical_preimage, sha256_bytes, InferenceReceipt, RECEIPT_DOMAIN};

#[cfg(feature = "std")]
use serde::{Deserialize, Serialize};

/// SIMD-0385 `txv1` hard protocol limits.
pub const TXV1_MAX_SIZE: usize = 4096;
pub const TXV1_PREFIX_BYTE: u8 = 0x81;
/// Measured `0x00 InscribeChunk` cost is 28 CUs in LiteSVM; 96 CUs gives >3.4x headroom
/// while maximizing zero-priority-fee per-block scheduler packing density.
pub const DEFAULT_COMPUTE_UNIT_LIMIT: u32 = 96;
pub const DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT: u32 = 16_384;

/// Default Qwen4-35B-A3B inference sampling parameters.
pub const DEFAULT_TEMPERATURE: f32 = 0.7;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_MIN_P: f32 = 0.08;
pub const DEFAULT_TOP_K: u32 = 20;

/// Strict Qwen4 `reasoning_effort` enum — `"medium"` is explicitly forbidden.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    Xhigh,
}

#[cfg(feature = "std")]
impl ReasoningEffort {
    pub fn parse_strict(value: &str) -> Result<Self, CommonError> {
        match value {
            "off" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            other => Err(CommonError::InvalidReasoningEffort(other.to_string())),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

#[cfg(feature = "std")]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub reasoning_effort: ReasoningEffort,
}

#[cfg(feature = "std")]
impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            min_p: DEFAULT_MIN_P,
            top_k: DEFAULT_TOP_K,
            reasoning_effort: ReasoningEffort::High,
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use ed25519_dalek::SigningKey;
    use rand::RngCore;

    fn build_synthetic_gguf() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes()); // version 3
        let tensor_specs: &[(&str, &[u64], u32)] = &[
            ("blk.0.attn_q.weight", &[256, 4], GGML_TYPE_Q4_K),
            ("blk.0.ffn_down.weight", &[256, 3], GGML_TYPE_Q6_K),
            ("blk.0.ffn_gate.weight", &[256, 2], GGML_TYPE_Q5_K),
            ("blk.0.attn_k.weight", &[32, 8], GGML_TYPE_Q8_0),
            ("blk.0.attn_norm.weight", &[128], GGML_TYPE_F32),
            ("blk.0.ffn_norm.weight", &[128], GGML_TYPE_BF16),
            ("token_embd.weight", &[64, 4], GGML_TYPE_F16),
        ];
        out.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes()); // 2 KV entries

        // KV 1: general.architecture = "qwen4moe"
        let k1 = b"general.architecture";
        let v1 = b"qwen4moe";
        out.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        out.extend_from_slice(k1);
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        out.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        out.extend_from_slice(v1);

        // KV 2: general.alignment = 32
        let k2 = b"general.alignment";
        out.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        out.extend_from_slice(k2);
        out.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        out.extend_from_slice(&32u32.to_le_bytes());

        // Compute relative offsets and payloads
        let mut rel_offset = 0u64;
        let mut payloads = Vec::new();
        let mut rng = rand::thread_rng();
        for (name, dims, gtype) in tensor_specs {
            let elems: u64 = dims.iter().product();
            let (be, bb) = archive::ggml_type_layout(*gtype).unwrap();
            let n_bytes = (elems / be) * bb;

            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in *dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&gtype.to_le_bytes());
            out.extend_from_slice(&rel_offset.to_le_bytes());

            let mut data = vec![0u8; n_bytes as usize];
            rng.fill_bytes(&mut data);
            payloads.push((rel_offset, data));

            let next = rel_offset + n_bytes;
            let rem = next % 32;
            rel_offset = if rem == 0 { next } else { next + (32 - rem) };
        }

        // Pad header to 32-byte alignment
        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        let data_start = out.len();
        for (rel, data) in payloads {
            let target = data_start + rel as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(&data);
        }
        out
    }

    #[test]
    fn manifest_state_exact_144_bytes_zero_copy_with_cloak_key() {
        assert_eq!(core::mem::size_of::<ManifestState>(), 144);
        let cloak_key = [0xCC; 32];
        let state = ManifestState::new_frozen_with_cloak(
            7,
            253,
            4_800_000,
            18_200_000_000,
            310_000_000,
            310_004_200,
            [0xAA; 32],
            [0xBB; 32],
            cloak_key,
        );
        let bytes = state.to_bytes();
        assert_eq!(bytes.len(), 144);
        assert_eq!(&bytes[0..8], &MANIFEST_DISCRIMINATOR);

        let decoded = ManifestState::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.model_id(), 7);
        assert!(decoded.is_frozen());
        assert_eq!(decoded.bump(), 253);
        assert_eq!(decoded.total_chunks(), 4_800_000);
        assert_eq!(decoded.archive_bytes(), 18_200_000_000);
        assert_eq!(decoded.start_slot(), 310_000_000);
        assert_eq!(decoded.end_slot(), 310_004_200);
        assert_eq!(decoded.merkle_root(), [0xAA; 32]);
        assert_eq!(decoded.gguf_sha256(), [0xBB; 32]);
        assert_eq!(decoded.cloak_key(), cloak_key);

        let mut bad = bytes;
        bad[0] ^= 0xFF;
        assert!(ManifestState::from_bytes(&bad).is_err());

        // Verify ChaCha20 RFC 8439 cloak round-trip & passthrough on zero key
        let mut payload = b"GGUF_SENSITIVE_HEADER_BYTES".to_vec();
        let orig = payload.clone();
        cloak_chunk_in_place(&[0u8; 32], 0, &mut payload);
        assert_eq!(payload, orig, "zero cloak_key must be uncloaked passthrough");
        cloak_chunk_in_place(&cloak_key, 42, &mut payload);
        assert_ne!(payload, orig, "non-zero cloak_key must encrypt chunk bytes");
        cloak_chunk_in_place(&cloak_key, 42, &mut payload);
        assert_eq!(payload, orig, "ChaCha20 cloak must invert symmetrically");
    }

    #[test]
    fn merkle_tree_exhaustive_odd_and_even_leaf_counts() {
        for n in 1usize..=65 {
            let chunks: Vec<Vec<u8>> = (0..n)
                .map(|i| format!("chunk-payload-{i}-of-{n}").into_bytes())
                .collect();
            let tree = MerkleTree::from_chunks(&chunks).unwrap();
            let root = tree.root();

            for (i, chunk) in chunks.iter().enumerate() {
                let proof = tree.proof(i as u32).unwrap();
                assert!(
                    proof.verify(chunk, &root),
                    "valid proof failed for n={n}, idx={i}"
                );

                // Tampered payload must fail
                let mut bad_chunk = chunk.clone();
                bad_chunk[0] ^= 0xFF;
                assert!(
                    !proof.verify(&bad_chunk, &root),
                    "tampered chunk verified for n={n}, idx={i}"
                );

                // Wrong root must fail
                let mut bad_root = root;
                bad_root[0] ^= 0x01;
                assert!(!proof.verify(chunk, &bad_root));
            }
        }
        assert!(MerkleTree::from_chunks::<Vec<u8>>(&[]).is_err());
    }

    #[test]
    fn byte_plane_transpose_fuzz_all_ggml_types() {
        let mut rng = rand::thread_rng();
        let types = [
            GGML_TYPE_Q4_K,
            GGML_TYPE_Q5_K,
            GGML_TYPE_Q6_K,
            GGML_TYPE_Q8_0,
            GGML_TYPE_F16,
            GGML_TYPE_BF16,
            GGML_TYPE_F32,
        ];
        for gtype in types {
            let bsize = plane_block_size(gtype);
            for blocks in [0usize, 1, 2, 3, 7, 17, 64] {
                for extra in [0usize, 1, bsize / 2] {
                    let len = blocks * bsize + extra;
                    let mut orig = vec![0u8; len];
                    rng.fill_bytes(&mut orig);
                    // Ensure a 2x2 matrix is non-symmetric before checking non-identity permutation
                    if blocks >= 2 && bsize >= 2 && orig[1] == orig[bsize] {
                        orig[1] ^= 0x01;
                    }
                    let mut buf = orig.clone();
                    transpose_planes_forward(&mut buf, bsize);
                    if blocks >= 2 && bsize > 1 {
                        assert_ne!(buf, orig, "transpose should permute non-symmetric multi-block buffers");
                    }
                    transpose_planes_inverse(&mut buf, bsize);
                    assert_eq!(buf, orig, "inverse failed for gtype={gtype}, len={len}");
                }
            }
        }
    }

    #[test]
    fn gguf_pack_unpack_bit_exact_roundtrip() {
        let gguf = build_synthetic_gguf();
        let (archive, orig_sha) = pack_gguf_to_archive(&gguf, 1024, 3).unwrap();
        let (reconstructed, unpacked_sha) =
            unpack_archive_to_gguf(&archive, Some(&orig_sha)).unwrap();
        assert_eq!(orig_sha, unpacked_sha);
        assert_eq!(gguf, reconstructed);

        // Wrong expected SHA must error
        let mut bad_sha = orig_sha;
        bad_sha[31] ^= 0xFF;
        assert!(unpack_archive_to_gguf(&archive, Some(&bad_sha)).is_err());
    }

    #[test]
    fn receipt_sign_verify_and_tamper_detection() {
        let mut seed_bytes = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut seed_bytes);
        let sk = SigningKey::from_bytes(&seed_bytes);
        let pda = [0x42u8; 32];

        let receipt = InferenceReceipt::sign(
            &sk,
            &pda,
            310_555_000,
            b"audit this program",
            b"checking upgrade authority",
            b"program is immutable",
            1337,
            DEFAULT_TEMPERATURE,
            DEFAULT_MIN_P,
        );
        receipt
            .verify_with_content(
                b"audit this program",
                b"checking upgrade authority",
                b"program is immutable",
            )
            .unwrap();

        let mut tampered = receipt.clone();
        tampered.slot += 1;
        assert!(tampered.verify().is_err());

        assert!(receipt
            .verify_with_content(
                b"audit this program",
                b"checking upgrade authority",
                b"altered output"
            )
            .is_err());
    }

    #[test]
    fn reasoning_effort_rejects_medium() {
        assert_eq!(
            ReasoningEffort::parse_strict("off").unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            ReasoningEffort::parse_strict("low").unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            ReasoningEffort::parse_strict("high").unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            ReasoningEffort::parse_strict("xhigh").unwrap(),
            ReasoningEffort::Xhigh
        );
        assert!(ReasoningEffort::parse_strict("medium").is_err());
        assert!(ReasoningEffort::parse_strict("HIGH").is_err());
    }

    #[test]
    fn dead_drop_x25519_chacha20_roundtrip() {
        let mut alice_sec = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut alice_sec);
        let alice_pub = x25519_public_from_secret(&alice_sec);

        let msg = b"sovereign dead drop payload over solana L1 txv1 calldata";
        let env = encrypt_dead_drop(&alice_pub, msg).unwrap();
        let dec = decrypt_dead_drop(&alice_sec, &env).unwrap();
        assert_eq!(dec, msg);

        let mut wrong_sec = alice_sec;
        wrong_sec[10] ^= 0x01; // Flip a non-clamped scalar bit (bytes 0 bits 0..2 are clamped in X25519)
        assert!(decrypt_dead_drop(&wrong_sec, &env).is_err());

        let mut tampered_env = env.clone();
        let last = tampered_env.len() - 1;
        tampered_env[last] ^= 0xFF;
        assert!(decrypt_dead_drop(&alice_sec, &tampered_env).is_err());
    }

    #[test]
    fn gguf_streaming_file_unpack_bit_exact_roundtrip() {
        let gguf = build_synthetic_gguf();
        let (archive, orig_sha) = pack_gguf_to_archive(&gguf, 1024, 3).unwrap();
        let tmp_dir = std::env::temp_dir();
        let arch_path = tmp_dir.join(format!("dauntless_test_arch_{}.unb1", std::process::id()));
        let out_path = tmp_dir.join(format!("dauntless_test_out_{}.gguf", std::process::id()));
        std::fs::write(&arch_path, &archive).unwrap();

        let (out_len, out_sha) =
            unpack_archive_file_to_gguf_file(&arch_path, &out_path, Some(&orig_sha)).unwrap();
        let out_bytes = std::fs::read(&out_path).unwrap();
        let _ = std::fs::remove_file(&arch_path);
        let _ = std::fs::remove_file(&out_path);

        assert_eq!(out_len as usize, gguf.len());
        assert_eq!(out_sha, orig_sha);
        assert_eq!(out_bytes, gguf);
    }
}
