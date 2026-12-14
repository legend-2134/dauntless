use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use unbound_common::{
    pack_gguf_to_archive, split_and_cloak_chunks, unpack_archive_to_gguf, MerkleTree,
    MAX_CHUNK_PAYLOAD,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: unbound_pack_archive <input.gguf> <output_chunks_dir> [zstd_level]");
        std::process::exit(2);
    }
    let gguf_path = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let zstd_level: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(22);
    fs::create_dir_all(&out_dir)?;

    let t0 = Instant::now();
    let gguf_bytes = fs::read(&gguf_path)?;
    eprintln!(
        "Read {} bytes from {} in {:.1}s",
        gguf_bytes.len(),
        gguf_path.display(),
        t0.elapsed().as_secs_f64()
    );

    let t1 = Instant::now();
    let (archive, gguf_sha256) = pack_gguf_to_archive(&gguf_bytes, 16 * 1024 * 1024, zstd_level)?;
    eprintln!(
        "Packed UNB1 (zstd -{}) in {:.1}s: {} -> {} bytes ({:.2}% saved)",
        zstd_level,
        t1.elapsed().as_secs_f64(),
        gguf_bytes.len(),
        archive.len(),
        (1.0 - archive.len() as f64 / gguf_bytes.len() as f64) * 100.0
    );

    // Bit-exact round-trip verification before writing
    let t2 = Instant::now();
    let (unpacked, verified_sha) = unpack_archive_to_gguf(&archive, Some(&gguf_sha256))?;
    assert_eq!(unpacked.len(), gguf_bytes.len());
    assert_eq!(verified_sha, gguf_sha256);
    drop(unpacked);
    drop(gguf_bytes);
    eprintln!(
        "Bit-exact UNB1 round-trip SHA-256 VERIFIED in {:.1}s: {}",
        t2.elapsed().as_secs_f64(),
        hex::encode(gguf_sha256)
    );

    // Generate 32-byte CSPRNG ChaCha20 cloak_key from /dev/urandom
    let mut cloak_key = [0u8; 32];
    {
        use std::io::Read;
        fs::File::open("/dev/urandom")?.read_exact(&mut cloak_key)?;
    }

    let chunks = split_and_cloak_chunks(&archive, MAX_CHUNK_PAYLOAD, &cloak_key);
    let total_chunks = chunks.len();
    let merkle_root = MerkleTree::from_chunks(&chunks)?.root();

    let arch_path = out_dir.join("archive.unb1");
    fs::write(&arch_path, &archive)?;

    let meta = format!(
        "{{\n  \"archive_bytes\": {},\n  \"chunk_size\": {},\n  \"cloak_key\": \"{}\",\n  \"flat_archive\": \"archive.unb1\",\n  \"gguf_bytes\": {},\n  \"gguf_sha256\": \"{}\",\n  \"merkle_root\": \"{}\",\n  \"total_chunks\": {}\n}}\n",
        archive.len(),
        MAX_CHUNK_PAYLOAD,
        hex::encode(cloak_key),
        fs::metadata(&gguf_path)?.len(),
        hex::encode(gguf_sha256),
        hex::encode(merkle_root),
        total_chunks,
    );
    fs::write(out_dir.join("manifest_meta.json"), &meta)?;
    println!("{meta}");
    Ok(())
}
