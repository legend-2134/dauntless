use serde::Serialize;
use std::env;
use std::fs;
use std::path::PathBuf;
use unbound_common::{uncloak_chunks_in_place, unpack_archive_to_gguf, MerkleTree};

#[derive(Serialize)]
struct VerifyOutput {
    chunk_count: usize,
    archive_bytes: usize,
    merkle_root: String,
    gguf_sha256: String,
    gguf_bytes: usize,
    cloaked: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 && args.len() != 4 {
        eprintln!("Usage: unbound-unpack-verify <chunks_dir> <out_gguf> [cloak_key_hex]");
        std::process::exit(2);
    }
    let chunks_dir = PathBuf::from(&args[1]);
    let out_gguf = PathBuf::from(&args[2]);
    let cloak_key: [u8; 32] = if args.len() == 4 {
        let raw = hex::decode(args[3].trim())?;
        raw.try_into()
            .map_err(|_| "cloak_key_hex must be 32 bytes (64 hex chars)")?
    } else {
        [0u8; 32]
    };

    let mut chunk_files: Vec<(u32, PathBuf)> = Vec::new();
    for entry in fs::read_dir(&chunks_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(stem) = name.strip_prefix("chunk_").and_then(|s| s.strip_suffix(".bin")) {
            let idx: u32 = stem.parse()?;
            chunk_files.push((idx, entry.path()));
        }
    }
    chunk_files.sort_by_key(|(idx, _)| *idx);
    if chunk_files.is_empty() {
        return Err("no chunk_*.bin files found".into());
    }
    for (expected, (actual, _)) in chunk_files.iter().enumerate() {
        if expected as u32 != *actual {
            return Err(format!("missing chunk index {expected} (found {actual})").into());
        }
    }

    let mut chunks = Vec::with_capacity(chunk_files.len());
    for (_, path) in &chunk_files {
        chunks.push(fs::read(path)?);
    }

    // Merkle root is computed over the cloaked on-chain chunks!
    let tree = MerkleTree::from_chunks(&chunks)?;
    let merkle_root = tree.root();

    // Uncloak chunks in memory before archive reassembly & plane inversion
    uncloak_chunks_in_place(&mut chunks, &cloak_key);

    let mut archive = Vec::new();
    for c in &chunks {
        archive.extend_from_slice(c);
    }

    let (gguf, gguf_sha256) = unpack_archive_to_gguf(&archive, None)?;
    fs::write(&out_gguf, &gguf)?;

    let out = VerifyOutput {
        chunk_count: chunks.len(),
        archive_bytes: archive.len(),
        merkle_root: hex::encode(merkle_root),
        gguf_sha256: hex::encode(gguf_sha256),
        gguf_bytes: gguf.len(),
        cloaked: cloak_key != [0u8; 32],
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
