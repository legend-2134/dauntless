use anyhow::{anyhow, Result};
use clap::{Parser, Subcommand};
use solana_address::Address;
use solana_signer::Signer;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;
use unbound_blaster::{
    derive_ephemeral_wallets, fund_ephemeral_wallets, load_keypair_file, run_blast,
    send_finalize_manifest, sweep_ephemeral_wallets, wallet_for_chunk, BlasterConfig, QuicTpuSender,
    RpcTransport,
};
use unbound_common::{
    cloak_chunk_in_place, split_and_cloak_chunks, MerkleTree, DEFAULT_COMPUTE_UNIT_LIMIT,
    MAX_CHUNK_PAYLOAD,
};

#[derive(Parser)]
#[command(
    name = "unbound-blaster",
    about = "DAUNTLESS-L1 256-wallet parallel txv1 (SIMD-0385) weight inscriber"
)]
struct Cli {
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    rpc: String,

    #[arg(long)]
    tpu_addr: Option<SocketAddr>,

    /// Bypass HTTP sendTransaction completely and fan out txv1 directly to live Mainnet leaders over QUIC TPU.
    #[arg(long, default_value_t = false)]
    direct_quic: bool,

    #[arg(long, default_value_t = 8)]
    quic_sockets: usize,

    #[arg(long)]
    master_keypair: PathBuf,

    #[arg(long, default_value_t = 256)]
    wallets: usize,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Batch-fund all N deterministic ephemeral HD fee-payer wallets.
    Fund {
        #[arg(long)]
        lamports_each: u64,
    },
    /// Inscribe all 3,904B chunks from a packed directory using txv1 calldata.
    Blast {
        #[arg(long)]
        program_id: String,
        #[arg(long)]
        model_id: u16,
        #[arg(long)]
        chunks_dir: PathBuf,
        #[arg(long, default_value = "completed.bitmap")]
        bitmap: PathBuf,
        #[arg(long, default_value_t = 1000.0)]
        tps: f64,
        #[arg(long, default_value_t = DEFAULT_COMPUTE_UNIT_LIMIT)]
        cu_limit: u32,
        #[arg(long)]
        priority_microlamports: Option<u64>,
        #[arg(long)]
        leader_validator: Option<String>,
        #[arg(long)]
        gguf_sha256: Option<String>,
        #[arg(long)]
        cloak_key: Option<String>,
        #[arg(long)]
        finalize: bool,
        #[arg(long, default_value_t = 0)]
        shard_id: usize,
        #[arg(long, default_value_t = 1)]
        shard_count: usize,
        #[arg(long)]
        start_slot: Option<u64>,
        #[arg(long)]
        end_slot: Option<u64>,
    },
    /// Directly finalize ManifestPDA from verified metadata after multi-shard blast completes.
    Finalize {
        #[arg(long)]
        program_id: String,
        #[arg(long)]
        model_id: u16,
        #[arg(long)]
        total_chunks: u32,
        #[arg(long)]
        archive_bytes: u64,
        #[arg(long)]
        start_slot: u64,
        #[arg(long)]
        end_slot: u64,
        #[arg(long)]
        merkle_root: String,
        #[arg(long)]
        gguf_sha256: String,
        #[arg(long)]
        cloak_key: String,
    },
    /// Reclaim all leftover lamports from ephemeral wallets back to master treasury.
    Sweep {
        #[arg(long)]
        treasury: Option<String>,
    },
}

fn resolve_cloak_key(chunks_dir: &PathBuf, cloak_key: Option<&str>) -> Result<[u8; 32]> {
    if let Some(ck_hex) = cloak_key {
        let raw = hex::decode(ck_hex.trim())?;
        return raw
            .try_into()
            .map_err(|_| anyhow!("cloak_key must be 32 bytes"));
    }
    let meta_path = chunks_dir.join("manifest_meta.json");
    if meta_path.exists() {
        let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        if let Some(s) = v["cloak_key"].as_str() {
            return hex::decode(s)?
                .try_into()
                .map_err(|_| anyhow!("invalid cloak_key in manifest_meta.json"));
        }
    }
    Ok([0u8; 32])
}

fn load_chunks(
    dir: &PathBuf,
    cloak_key: &[u8; 32],
    shard_id: usize,
    shard_count: usize,
    wallets_len: usize,
) -> Result<Vec<Vec<u8>>> {
    let flat_archive = dir.join("archive.unb1");
    if flat_archive.exists() {
        let f = fs::File::open(&flat_archive)?;
        let mm = unsafe { memmap2::Mmap::map(&f)? };
        if shard_count <= 1 {
            return Ok(split_and_cloak_chunks(&mm, MAX_CHUNK_PAYLOAD, cloak_key));
        }
        let total = mm.len().div_ceil(MAX_CHUNK_PAYLOAD);
        let mut out = Vec::with_capacity(total);
        for idx in 0..total {
            if (wallet_for_chunk(idx as u32, wallets_len) % shard_count) == (shard_id % shard_count)
            {
                let start = idx * MAX_CHUNK_PAYLOAD;
                let end = (start + MAX_CHUNK_PAYLOAD).min(mm.len());
                let mut buf = mm[start..end].to_vec();
                if *cloak_key != [0u8; 32] {
                    cloak_chunk_in_place(cloak_key, idx as u32, &mut buf);
                }
                out.push(buf);
            } else {
                out.push(Vec::new());
            }
        }
        return Ok(out);
    }
    let mut files: Vec<(u32, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(stem) = name.strip_prefix("chunk_").and_then(|s| s.strip_suffix(".bin")) {
            let idx: u32 = stem.parse()?;
            files.push((idx, entry.path()));
        }
    }
    files.sort_by_key(|(idx, _)| *idx);
    let mut out = Vec::with_capacity(files.len());
    for (expected, (actual, path)) in files.into_iter().enumerate() {
        if expected as u32 != actual {
            return Err(anyhow!("missing chunk index {expected} (found {actual})"));
        }
        out.push(fs::read(path)?);
    }
    Ok(out)
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let cli = Cli::parse();
    let master = load_keypair_file(&cli.master_keypair)?;
    let ephemeral = derive_ephemeral_wallets(&master, cli.wallets);
    let quic_tpu = if cli.direct_quic {
        let primary_rpc = cli
            .rpc
            .split(',')
            .next()
            .unwrap_or(&cli.rpc)
            .trim()
            .to_string();
        Some(QuicTpuSender::start(primary_rpc, cli.quic_sockets).await?)
    } else {
        None
    };
    let transport = Arc::new(RpcTransport::with_quic_tpu(cli.rpc, cli.tpu_addr, quic_tpu));

    match cli.cmd {
        Command::Fund { lamports_each } => {
            let sigs =
                fund_ephemeral_wallets(transport.as_ref(), &master, &ephemeral, lamports_each)
                    .await?;
            println!(
                "{}",
                serde_json::json!({
                    "funded_wallets": ephemeral.len(),
                    "lamports_each": lamports_each,
                    "batch_txs": sigs.len(),
                })
            );
        }
        Command::Blast {
            program_id,
            model_id,
            chunks_dir,
            bitmap,
            tps,
            cu_limit,
            priority_microlamports,
            leader_validator,
            gguf_sha256,
            cloak_key,
            finalize,
            shard_id,
            shard_count,
            start_slot,
            end_slot,
        } => {
            let program = Address::from_str(&program_id)?;
            let cloak_arr = resolve_cloak_key(&chunks_dir, cloak_key.as_deref())?;
            let chunks = load_chunks(
                &chunks_dir,
                &cloak_arr,
                shard_id,
                shard_count,
                ephemeral.len(),
            )?;
            let archive_bytes: u64 = chunks.iter().map(|c| c.len() as u64).sum();
            let merkle_root = if finalize {
                MerkleTree::from_chunks(&chunks)?.root()
            } else {
                [0u8; 32]
            };

            let mut cfg = BlasterConfig::production(program, model_id, bitmap);
            cfg.tps = tps;
            cfg.cu_limit = cu_limit;
            cfg.priority_microlamports = priority_microlamports;
            cfg.shard_id = shard_id;
            cfg.shard_count = shard_count;
            if let Some(lv) = leader_validator {
                cfg.leader_validator = Some(Address::from_str(&lv)?);
            }

            let report = run_blast(transport.clone(), &ephemeral, &chunks, &cfg).await?;
            let mut summary = serde_json::json!({
                "total_chunks": report.total_chunks,
                "resumed_completed": report.resumed_completed,
                "newly_inscribed": report.newly_inscribed,
                "retries": report.retries,
                "start_slot": report.start_slot,
                "end_slot": report.end_slot,
                "archive_bytes": archive_bytes,
                "merkle_root": hex::encode(merkle_root),
            });

            if finalize {
                let sha_hex = gguf_sha256
                    .ok_or_else(|| anyhow!("--gguf-sha256 is required with --finalize"))?;
                let sha_raw = hex::decode(sha_hex)?;
                let sha_arr: [u8; 32] = sha_raw
                    .try_into()
                    .map_err(|_| anyhow!("gguf_sha256 must be 32 bytes"))?;
                let (pda, sig) = send_finalize_manifest(
                    transport.as_ref(),
                    &master,
                    &program,
                    model_id,
                    report.total_chunks,
                    archive_bytes,
                    start_slot.unwrap_or(report.start_slot),
                    end_slot.unwrap_or(report.end_slot),
                    merkle_root,
                    sha_arr,
                    cloak_arr,
                )
                .await?;
                summary["manifest_pda"] = serde_json::json!(pda.to_string());
                summary["cloak_key"] = serde_json::json!(hex::encode(cloak_arr));
                summary["finalize_signature"] = serde_json::json!(sig.to_string());
            }

            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Command::Finalize {
            program_id,
            model_id,
            total_chunks,
            archive_bytes,
            start_slot,
            end_slot,
            merkle_root,
            gguf_sha256,
            cloak_key,
        } => {
            let program = Address::from_str(&program_id)?;
            let mr_arr: [u8; 32] = hex::decode(merkle_root.trim())?
                .try_into()
                .map_err(|_| anyhow!("merkle_root must be 32 bytes"))?;
            let sha_arr: [u8; 32] = hex::decode(gguf_sha256.trim())?
                .try_into()
                .map_err(|_| anyhow!("gguf_sha256 must be 32 bytes"))?;
            let cloak_arr: [u8; 32] = hex::decode(cloak_key.trim())?
                .try_into()
                .map_err(|_| anyhow!("cloak_key must be 32 bytes"))?;
            let (pda, sig) = send_finalize_manifest(
                transport.as_ref(),
                &master,
                &program,
                model_id,
                total_chunks,
                archive_bytes,
                start_slot,
                end_slot,
                mr_arr,
                sha_arr,
                cloak_arr,
            )
            .await?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "manifest_pda": pda.to_string(),
                    "finalize_signature": sig.to_string(),
                    "model_id": model_id,
                    "total_chunks": total_chunks,
                    "archive_bytes": archive_bytes,
                    "start_slot": start_slot,
                    "end_slot": end_slot,
                    "merkle_root": hex::encode(mr_arr),
                    "gguf_sha256": hex::encode(sha_arr),
                    "cloak_key": hex::encode(cloak_arr),
                }))?
            );
        }
        Command::Sweep { treasury } => {
            let dest = match treasury {
                Some(t) => Address::from_str(&t)?,
                None => master.pubkey(),
            };
            let (reclaimed, count) =
                sweep_ephemeral_wallets(transport.as_ref(), &ephemeral, &dest).await?;
            println!(
                "{}",
                serde_json::json!({
                    "swept_wallets": count,
                    "reclaimed_lamports": reclaimed,
                    "treasury": dest.to_string(),
                })
            );
        }
    }
    Ok(())
}
