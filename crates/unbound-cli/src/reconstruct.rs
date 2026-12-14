use anyhow::{bail, ensure, Result};
use std::collections::HashMap;
use unbound_common::{uncloak_chunks_in_place, unpack_archive_to_gguf, ManifestState, MerkleTree};

/// Verifies chunk completeness, binary Merkle root against `ManifestPDA.merkle_root`,
/// decompresses zstd frames + inverts super-block byte planes across all CPU cores,
/// and enforces bit-exact `SHA-256 == ManifestPDA.gguf_sha256`.
pub fn reconstruct_and_verify_gguf(
    manifest: &ManifestState,
    chunks_map: &HashMap<u32, Vec<u8>>,
) -> Result<(Vec<u8>, [u8; 32])> {
    ensure!(manifest.is_frozen(), "manifest must be frozen");
    let total = manifest.total_chunks();

    let mut missing = Vec::new();
    let mut ordered: Vec<Vec<u8>> = Vec::with_capacity(total as usize);
    for idx in 0..total {
        match chunks_map.get(&idx) {
            Some(c) => ordered.push(c.clone()),
            None => missing.push(idx),
        }
    }
    if !missing.is_empty() {
        bail!(
            "missing {} of {} chunks (first missing: {:?})",
            missing.len(),
            total,
            &missing[..missing.len().min(10)]
        );
    }

    // 1. Verify domain-separated binary SHA-256 Merkle root over the cloaked on-chain chunks
    let tree = MerkleTree::from_chunks(&ordered)?;
    let computed_root = tree.root();
    if computed_root != manifest.merkle_root() {
        bail!(
            "Merkle root mismatch: on-chain ManifestPDA={}, computed={}",
            hex::encode(manifest.merkle_root()),
            hex::encode(computed_root)
        );
    }

    // 2. Uncloak every chunk in memory using the on-chain ManifestPDA.cloak_key() (no-op if zero)
    uncloak_chunks_in_place(&mut ordered, &manifest.cloak_key());

    // 3. Concatenate into archive & verify byte length
    let mut archive = Vec::with_capacity(manifest.archive_bytes() as usize);
    for c in &ordered {
        archive.extend_from_slice(c);
    }
    ensure!(
        archive.len() as u64 == manifest.archive_bytes(),
        "archive byte length {} != ManifestPDA.archive_bytes {}",
        archive.len(),
        manifest.archive_bytes()
    );

    // 3. Parallel zstd decompression + inverse byte-plane transposition + SHA-256 verification
    let expected_sha = manifest.gguf_sha256();
    let (gguf, actual_sha) = unpack_archive_to_gguf(&archive, Some(&expected_sha))?;
    Ok((gguf, actual_sha))
}
