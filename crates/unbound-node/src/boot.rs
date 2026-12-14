use anyhow::{bail, ensure, Result};
use sha2::{Digest, Sha256};
use solana_address::Address;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use unbound_cli::rpc_pull::fetch_manifest_pda;
use unbound_common::ManifestState;

/// Cryptographic boot-gate attestation proving the local GGUF matches the frozen on-chain `ManifestPDA`.
#[derive(Clone, Debug)]
pub struct BootAttestation {
    pub manifest_pda: Address,
    pub program_id: Address,
    pub manifest: ManifestState,
    pub local_gguf_sha256: [u8; 32],
    pub gguf_size_bytes: u64,
}

/// Computes streaming SHA-256 of a potentially multi-gigabyte GGUF file in 1 MiB chunks.
pub fn hash_file_streaming(path: &Path) -> Result<([u8; 32], u64)> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok((hasher.finalize().into(), size))
}

/// Mandatory Boot Gate:
/// 1. Streams and hashes `--gguf` on startup.
/// 2. Queries `ManifestPDA` on Solana RPC (`getAccountInfo`, `base64`).
/// 3. Refuses boot if `frozen != 1` OR `local_gguf_sha256 != ManifestPDA.gguf_sha256`.
pub async fn verify_boot_gate(
    gguf_path: &Path,
    manifest_pda: &Address,
    rpc_url: &str,
) -> Result<BootAttestation> {
    let (local_sha, gguf_size_bytes) = hash_file_streaming(gguf_path)?;
    let (manifest, program_id) = fetch_manifest_pda(rpc_url, manifest_pda).await?;

    ensure!(
        manifest.is_frozen(),
        "BOOT GATE REFUSED: ManifestPDA {} is NOT frozen (frozen={})",
        manifest_pda,
        manifest.frozen
    );

    if local_sha != manifest.gguf_sha256() {
        bail!(
            "BOOT GATE REFUSED: GGUF SHA-256 mismatch! local={}, on-chain ManifestPDA={}",
            hex::encode(local_sha),
            hex::encode(manifest.gguf_sha256())
        );
    }

    Ok(BootAttestation {
        manifest_pda: *manifest_pda,
        program_id,
        manifest,
        local_gguf_sha256: local_sha,
        gguf_size_bytes,
    })
}
