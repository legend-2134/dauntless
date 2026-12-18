use anyhow::{anyhow, bail, Result};
use base64::Engine;
use clap::{Parser, Subcommand};
use rand::RngCore;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::PathBuf;
use std::str::FromStr;
use tracing_subscriber::EnvFilter;
use unbound_blaster::{derive_manifest_pda, load_keypair_file, RpcTransport, TxTransport};
use unbound_cli::car::stream_chunks_from_car;
use unbound_cli::deaddrop::{decrypt_dead_drop_from_txv1_wire, encrypt_to_dead_drop_txv1};
use unbound_cli::reconstruct::{
    reconstruct_and_verify_gguf, verify_merkle_and_unpack_archive_file,
};
use unbound_cli::rpc_pull::{
    fetch_manifest_pda, fetch_manifest_pda_multi, fetch_single_tx_wire, pull_chunks_from_peer,
    pull_chunks_from_rpc_blocks_to_file,
};
use unbound_cli::verify_receipt::audit_receipt;
use unbound_common::onchain::{
    eval_reflex_bitnet, ReflexWeightsHeader, CANONICAL_MANIFEST_PROGRAM_ID,
    IX_ORACLE_REQUEST_INFERENCE, IX_REFLEX_INFER_SYNC, ORACLE_MIN_FEE_LAMPORTS,
    REFLEX_HEADER_SIZE, REFLEX_INFER_DEFAULT_CU_LIMIT, REFLEX_IN_DIM, REFLEX_PDA_SIZE,
    REFLEX_WEIGHTS_BLOB_SIZE, REQUEST_SEED_PREFIX,
};
use unbound_common::{
    sha256_bytes, x25519_public_from_secret, InferenceReceipt, ManifestState, TXV1_MAX_SIZE,
    TXV1_PREFIX_BYTE,
};

#[derive(Parser)]
#[command(
    name = "dauntless",
    about = "DAUNTLESS-L1 trustless Solana L1 weight puller, verifier & dead-drop CLI"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Pull, verify Merkle root + SHA-256, and reconstruct a sovereign GGUF from the Solana L1 Ark (`--model <u16>` or `--manifest <PDA>`).
    Pull {
        #[arg(long, required_unless_present = "model")]
        manifest: Option<String>,
        #[arg(long, value_name = "MODEL_ID", help = "Ark model_id (u16, e.g. 1 for Genesis Ark #0001); auto-derives ManifestPDA from --program-id")]
        model: Option<u16>,
        #[arg(long, env = "MAINNET_RPCS", value_delimiter = ',', hide_env_values = true, help = "Solana Mainnet archive RPC URL(s), comma-separated or repeated (or MAINNET_RPCS env)")]
        rpc: Vec<String>,
        #[arg(long)]
        car: Option<PathBuf>,
        #[arg(long)]
        peer: Option<String>,
        #[arg(long)]
        manifest_bytes: Option<PathBuf>,
        #[arg(long, env = "DAUNTLESS_MANIFEST_PROGRAM_ID")]
        program_id: Option<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 32)]
        concurrency: usize,
        #[arg(long, default_value_t = false, help = "Preserve temporary uncloaked UNB1 archive file alongside output")]
        keep_archive: bool,
    },
    /// Verify a local GGUF file's SHA-256 against the frozen on-chain ManifestPDA.
    Verify {
        #[arg(long)]
        manifest: String,
        #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
        rpc: String,
        #[arg(long)]
        manifest_bytes: Option<PathBuf>,
        #[arg(long)]
        gguf: PathBuf,
    },
    /// Verify an InferenceReceipt Ed25519 signature and optionally run a deterministic llama-cli challenge.
    VerifyReceipt {
        #[arg(long)]
        receipt: PathBuf,
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long)]
        thinking: Option<String>,
        #[arg(long)]
        output: Option<String>,
        #[arg(long)]
        llama_cli: Option<String>,
        #[arg(long)]
        challenge: bool,
    },
    /// X25519 + ChaCha20-Poly1305 encrypted Solana L1 txv1 dead-drop messaging.
    DeadDrop {
        #[command(subcommand)]
        sub: DeadDropCmd,
    },
    /// Run 1.58-bit Ternary Reflex BitNet inference locally (against on-chain PDA or weights file) or submit txv1 InferSync on-chain.
    ReflexInfer {
        #[arg(long)]
        reflex_pda: Option<String>,
        #[arg(long)]
        weights_file: Option<PathBuf>,
        #[arg(long)]
        program_id: Option<String>,
        #[arg(long)]
        features_json: PathBuf,
        #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
        rpc: String,
        #[arg(long)]
        submit: bool,
        #[arg(long, default_value_t = REFLEX_INFER_DEFAULT_CU_LIMIT)]
        cu_limit: u32,
        #[arg(long)]
        payer_keypair: Option<PathBuf>,
    },
    /// DAUNTLESS-PROPAMM neural market maker operations (init-pool, swap, status, pause,
    /// withdraw-all, recenter, rotate-brain). All mutating commands accept --dry-run.
    Propamm {
        #[command(subcommand)]
        sub: unbound_cli::propamm::PropammCmd,
    },
    /// In-VM model inference: build-index, verify-index, freeze-index, run, resume, close-session.
    /// Everything that sends transactions is a dry run unless told otherwise.
    Vminfer {
        #[command(subcommand)]
        sub: unbound_cli::vminfer::VminferCmd,
    },
    /// Submit an async 35B smart-contract oracle prompt request (`0x01 RequestInference`) via txv1.
    OracleAsk {
        #[arg(long)]
        program_id: String,
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        payer_keypair: PathBuf,
        #[arg(long, default_value_t = ORACLE_MIN_FEE_LAMPORTS)]
        fee_lamports: u64,
        #[arg(long, default_value_t = 150)]
        timeout_slots: u64,
        #[arg(long, default_value_t = 1337)]
        seed: u64,
        #[arg(long, default_value_t = 512)]
        max_tokens: u16,
        #[arg(long)]
        nonce: Option<u64>,
        #[arg(long)]
        callback_program: Option<String>,
        #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
        rpc: String,
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Subcommand)]
enum DeadDropCmd {
    /// Generate a fresh X25519 keypair (printed as hex).
    Keygen,
    /// Encrypt a message and inscribe (or print base64 txv1) to Solana L1 calldata.
    EncryptInscribe {
        #[arg(long)]
        recipient_x25519: String,
        #[arg(long)]
        message: String,
        #[arg(long)]
        payer_keypair: PathBuf,
        #[arg(long)]
        program_id: String,
        #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
        rpc: String,
        #[arg(long, default_value_t = 0)]
        seq: u32,
        #[arg(long)]
        dry_run: bool,
    },
    /// Fetch a txv1 transaction (via RPC signature or base64 wire) and decrypt the dead-drop message.
    PullDecrypt {
        #[arg(long)]
        secret_x25519: String,
        #[arg(long)]
        signature: Option<String>,
        #[arg(long)]
        wire_b64: Option<String>,
        #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
        rpc: String,
    },
}

fn decode_hex32(s: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(s.trim())?;
    raw.try_into()
        .map_err(|_| anyhow!("expected 32-byte (64 hex chars) key"))
}

fn resolve_pull_manifest_pda(
    manifest: Option<&str>,
    model: Option<u16>,
    program_id: Option<&str>,
) -> Result<Address> {
    if let Some(m) = manifest {
        return Ok(Address::from_str(m)?);
    }
    if let Some(model_id) = model {
        let prog = match program_id {
            Some(prog_str) => Address::from_str(prog_str)?,
            None => Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID),
        };
        let (pda, _bump) = derive_manifest_pda(&prog, model_id);
        return Ok(pda);
    }
    bail!("must provide either --manifest <PDA> or --model <u16>")
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Command::Propamm { sub } => unbound_cli::propamm::run(sub).await?,
        Command::Vminfer { sub } => unbound_cli::vminfer::run(sub).await?,
        Command::Pull {
            manifest,
            model,
            rpc,
            car,
            peer,
            manifest_bytes,
            program_id,
            out,
            concurrency,
            keep_archive,
        } => {
            let rpc_urls: Vec<String> = rpc
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();

            let manifest_pda = resolve_pull_manifest_pda(
                manifest.as_deref(),
                model,
                program_id.as_deref(),
            )?;
            let (state, owner_prog) = if let Some(path) = manifest_bytes {
                let raw = fs::read(path)?;
                let st = *ManifestState::from_bytes(&raw)?;
                let prog = match program_id {
                    Some(p) => Address::from_str(&p)?,
                    None => Address::default(),
                };
                (st, prog)
            } else {
                if rpc_urls.is_empty() {
                    bail!("--rpc or --manifest-bytes required to fetch ManifestPDA");
                }
                fetch_manifest_pda_multi(&rpc_urls, &manifest_pda).await?
            };

            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }

            let expected_prog = if owner_prog == Address::default() {
                None
            } else {
                Some(owner_prog)
            };

            if let Some(car_path) = car {
                let file = File::open(&car_path)?;
                let chunks = stream_chunks_from_car(
                    BufReader::new(file),
                    expected_prog.as_ref(),
                    state.model_id(),
                )?;
                let (gguf_bytes, sha) = reconstruct_and_verify_gguf(&state, &chunks)?;
                fs::write(&out, &gguf_bytes)?;
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "verified",
                        "source": "car_v1",
                        "manifest_pda": manifest_pda.to_string(),
                        "model_id": state.model_id(),
                        "out_path": out.display().to_string(),
                        "archive_bytes": state.archive_bytes(),
                        "gguf_bytes": gguf_bytes.len(),
                        "gguf_sha256": hex::encode(sha),
                        "merkle_root": hex::encode(state.merkle_root()),
                        "total_chunks": state.total_chunks(),
                    })
                );
            } else if let Some(peer_url) = peer {
                let chunks = pull_chunks_from_peer(&peer_url, &state, concurrency).await?;
                let (gguf_bytes, sha) = reconstruct_and_verify_gguf(&state, &chunks)?;
                fs::write(&out, &gguf_bytes)?;
                println!(
                    "{}",
                    serde_json::json!({
                        "status": "verified",
                        "source": "peer",
                        "manifest_pda": manifest_pda.to_string(),
                        "model_id": state.model_id(),
                        "out_path": out.display().to_string(),
                        "archive_bytes": state.archive_bytes(),
                        "gguf_bytes": gguf_bytes.len(),
                        "gguf_sha256": hex::encode(sha),
                        "merkle_root": hex::encode(state.merkle_root()),
                        "total_chunks": state.total_chunks(),
                    })
                );
            } else if !rpc_urls.is_empty() {
                let mut tmp_name = out
                    .file_name()
                    .map(|n| n.to_os_string())
                    .unwrap_or_else(|| std::ffi::OsString::from("model.gguf"));
                tmp_name.push(".archive.unb1.tmp");
                let tmp_archive = out.with_file_name(tmp_name);

                let pull_t0 = std::time::Instant::now();
                let (leaves, pull_stats) = pull_chunks_from_rpc_blocks_to_file(
                    &rpc_urls,
                    &owner_prog,
                    &state,
                    &tmp_archive,
                    concurrency,
                )
                .await?;
                tracing::info!(
                    chunks = pull_stats.chunks_found,
                    blocks = pull_stats.blocks_fetched,
                    elapsed_secs = format_args!("{:.1}", pull_stats.elapsed_secs),
                    "all chunks pulled and uncloaked; verifying Merkle root and unpacking UNB1 archive"
                );

                let unpack_t0 = std::time::Instant::now();
                let (gguf_bytes_len, sha) = verify_merkle_and_unpack_archive_file(
                    &state,
                    leaves,
                    &tmp_archive,
                    &out,
                )?;
                let unpack_secs = unpack_t0.elapsed().as_secs_f64();

                if !keep_archive {
                    let _ = fs::remove_file(&tmp_archive);
                }

                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "status": "verified",
                        "source": "solana_mainnet_rpc_getBlock_txv1",
                        "manifest_pda": manifest_pda.to_string(),
                        "owner_program": owner_prog.to_string(),
                        "model_id": state.model_id(),
                        "frozen": state.is_frozen(),
                        "out_path": out.display().to_string(),
                        "archive_bytes": state.archive_bytes(),
                        "gguf_bytes": gguf_bytes_len,
                        "gguf_sha256": hex::encode(sha),
                        "merkle_root": hex::encode(state.merkle_root()),
                        "cloak_key": hex::encode(state.cloak_key()),
                        "total_chunks": state.total_chunks(),
                        "slot_range": [state.start_slot(), state.end_slot()],
                        "pull_stats": pull_stats,
                        "unpack_and_verify_secs": unpack_secs,
                        "total_elapsed_secs": pull_t0.elapsed().as_secs_f64(),
                    }))?
                );
            } else {
                bail!("must provide one of --rpc, --car, or --peer");
            }
        }

        Command::Verify {
            manifest,
            rpc,
            manifest_bytes,
            gguf,
        } => {
            let manifest_pda = Address::from_str(&manifest)?;
            let state = if let Some(path) = manifest_bytes {
                *ManifestState::from_bytes(&fs::read(path)?)?
            } else {
                fetch_manifest_pda(&rpc, &manifest_pda).await?.0
            };
            let local_sha: [u8; 32] = {
                use sha2::Digest;
                use std::io::Read;
                let mut f = File::open(&gguf)?;
                let mut hasher = sha2::Sha256::new();
                let mut buf = vec![0u8; 16 * 1024 * 1024];
                loop {
                    let n = f.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    hasher.update(&buf[..n]);
                }
                hasher.finalize().into()
            };
            if local_sha != state.gguf_sha256() {
                bail!(
                    "GGUF SHA-256 MISMATCH! expected={}, actual={}",
                    hex::encode(state.gguf_sha256()),
                    hex::encode(local_sha)
                );
            }
            println!(
                "{}",
                serde_json::json!({
                    "verified": true,
                    "frozen": state.is_frozen(),
                    "manifest_pda": manifest_pda.to_string(),
                    "gguf_sha256": hex::encode(local_sha),
                })
            );
        }

        Command::VerifyReceipt {
            receipt,
            gguf,
            prompt,
            thinking,
            output,
            llama_cli,
            challenge,
        } => {
            let rcpt: InferenceReceipt = serde_json::from_str(&fs::read_to_string(&receipt)?)?;
            let res = audit_receipt(
                &rcpt,
                &gguf,
                prompt.as_deref(),
                thinking.as_deref(),
                output.as_deref(),
                llama_cli.as_deref(),
                challenge,
            )?;
            println!(
                "{}",
                serde_json::json!({
                    "signature_valid": res.signature_valid,
                    "gguf_sha256": res.gguf_sha256,
                    "deterministic_challenge_ran": res.deterministic_challenge_ran,
                    "challenge_output_sha256": res.challenge_output_sha256,
                    "challenge_matched": res.challenge_matched,
                })
            );
        }

        Command::DeadDrop { sub } => match sub {
            DeadDropCmd::Keygen => {
                let mut secret = [0u8; 32];
                rand::thread_rng().fill_bytes(&mut secret);
                let public = x25519_public_from_secret(&secret);
                println!(
                    "{}",
                    serde_json::json!({
                        "x25519_secret_hex": hex::encode(secret),
                        "x25519_public_hex": hex::encode(public),
                    })
                );
            }
            DeadDropCmd::EncryptInscribe {
                recipient_x25519,
                message,
                payer_keypair,
                program_id,
                rpc,
                seq,
                dry_run,
            } => {
                let recipient_pub = decode_hex32(&recipient_x25519)?;
                let payer = load_keypair_file(&payer_keypair)?;
                let program = Address::from_str(&program_id)?;
                let transport = RpcTransport::new(rpc, None);
                let bh = if dry_run {
                    solana_hash::Hash::default()
                } else {
                    transport.get_latest_blockhash().await?
                };
                let compiled = encrypt_to_dead_drop_txv1(
                    &payer,
                    &program,
                    &recipient_pub,
                    seq,
                    message.as_bytes(),
                    bh,
                )?;
                let wire_b64 = base64::engine::general_purpose::STANDARD.encode(&compiled.wire);
                let sig = if dry_run {
                    compiled.signature
                } else {
                    transport.send_txv1_wire(&compiled.wire).await?
                };
                println!(
                    "{}",
                    serde_json::json!({
                        "signature": sig.to_string(),
                        "wire_bytes": compiled.wire.len(),
                        "wire_b64": wire_b64,
                        "dry_run": dry_run,
                    })
                );
            }
            DeadDropCmd::PullDecrypt {
                secret_x25519,
                signature,
                wire_b64,
                rpc,
            } => {
                let secret = decode_hex32(&secret_x25519)?;
                let wire = if let Some(b64) = wire_b64 {
                    base64::engine::general_purpose::STANDARD.decode(b64.trim())?
                } else if let Some(sig) = signature {
                    fetch_single_tx_wire(&rpc, &sig).await?
                } else {
                    bail!("must provide --signature or --wire-b64");
                };
                let plaintext = decrypt_dead_drop_from_txv1_wire(&wire, &secret)?;
                println!("{}", String::from_utf8_lossy(&plaintext));
            }
        },

        Command::ReflexInfer {
            reflex_pda,
            weights_file,
            program_id,
            features_json,
            rpc,
            submit,
            cu_limit,
            payer_keypair,
        } => {
            let feat_vec: Vec<i8> = serde_json::from_str(&fs::read_to_string(&features_json)?)?;
            if feat_vec.len() != REFLEX_IN_DIM {
                bail!("expected {} i8 features, got {}", REFLEX_IN_DIM, feat_vec.len());
            }
            let mut features = [0i8; REFLEX_IN_DIM];
            features.copy_from_slice(&feat_vec);

            let weights_blob = if let Some(path) = weights_file {
                let raw = fs::read(path)?;
                if raw.len() == REFLEX_PDA_SIZE {
                    raw[REFLEX_HEADER_SIZE..REFLEX_PDA_SIZE].to_vec()
                } else if raw.len() == REFLEX_WEIGHTS_BLOB_SIZE {
                    raw
                } else {
                    bail!("unexpected weights file length {}", raw.len());
                }
            } else if let Some(ref pda_str) = reflex_pda {
                let client = reqwest::Client::new();
                let body = serde_json::json!({
                    "jsonrpc": "2.0", "id": 1, "method": "getAccountInfo",
                    "params": [pda_str, {"encoding": "base64", "commitment": "confirmed"}]
                });
                let val: serde_json::Value = client.post(&rpc).json(&body).send().await?.json().await?;
                let b64 = val["result"]["value"]["data"][0]
                    .as_str()
                    .ok_or_else(|| anyhow!("ReflexWeightsPDA {} not found", pda_str))?;
                let raw = base64::engine::general_purpose::STANDARD.decode(b64)?;
                let hdr = ReflexWeightsHeader::from_bytes(&raw)
                    .map_err(|e| anyhow!("invalid ReflexWeightsHeader: {e:?}"))?;
                if !hdr.is_frozen() {
                    bail!("ReflexWeightsPDA {} is NOT frozen", pda_str);
                }
                raw[REFLEX_HEADER_SIZE..REFLEX_PDA_SIZE].to_vec()
            } else {
                bail!("provide either --reflex-pda or --weights-file");
            };

            let logits = eval_reflex_bitnet(&weights_blob, &features)
                .map_err(|e| anyhow!("eval_reflex_bitnet failed: {e:?}"))?;
            let mut out_json = serde_json::json!({
                "logits": logits,
                "labels": {
                    "safe_score": logits[0],
                    "rug_risk": logits[1],
                    "honeypot_risk": logits[2],
                    "drainer_hook_risk": logits[3],
                    "lp_pull_risk": logits[4],
                    "wash_volume_risk": logits[5],
                    "alpha_signal": logits[6],
                    "confidence": logits[7],
                }
            });

            if submit {
                if cu_limit < REFLEX_INFER_DEFAULT_CU_LIMIT {
                    bail!(
                        "cu_limit {} is below the {} CU safety floor for 264K-param sBPFv3 Reflex InferSync (measured 227,883 direct / 229,493 CPI)",
                        cu_limit,
                        REFLEX_INFER_DEFAULT_CU_LIMIT
                    );
                }
                let prog = Address::from_str(
                    program_id
                        .as_deref()
                        .ok_or_else(|| anyhow!("--program-id required with --submit"))?,
                )?;
                let pda = Address::from_str(
                    reflex_pda
                        .as_deref()
                        .ok_or_else(|| anyhow!("--reflex-pda required with --submit"))?,
                )?;
                let payer = load_keypair_file(
                    payer_keypair
                        .as_ref()
                        .ok_or_else(|| anyhow!("--payer-keypair required with --submit"))?,
                )?;
                let mut ix_data = Vec::with_capacity(1 + REFLEX_IN_DIM);
                ix_data.push(IX_REFLEX_INFER_SYNC);
                for &f in &features {
                    ix_data.push(f as u8);
                }
                let ix = Instruction {
                    program_id: prog,
                    accounts: vec![AccountMeta::new_readonly(pda, false)],
                    data: ix_data,
                };
                let transport = RpcTransport::new(rpc, None);
                let bh = transport.get_latest_blockhash().await?;
                let cfg = TransactionConfig::empty()
                    .with_compute_unit_limit(cu_limit)
                    .with_loaded_accounts_data_size_limit(256_000);
                let msg = V1Message::try_compile_with_config(&payer.pubkey(), &[ix], bh, cfg)?;
                let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[&payer])?;
                let wire = wincode::serialize(&tx)?;
                if wire[0] != TXV1_PREFIX_BYTE || wire.len() > TXV1_MAX_SIZE {
                    bail!("invalid txv1 wire");
                }
                let sig = transport.send_txv1_wire(&wire).await?;
                out_json["tx_signature"] = serde_json::json!(sig.to_string());
                out_json["cu_limit"] = serde_json::json!(cu_limit);
            }

            println!("{}", serde_json::to_string_pretty(&out_json)?);
        }

        Command::OracleAsk {
            program_id,
            prompt,
            payer_keypair,
            fee_lamports,
            timeout_slots,
            seed,
            max_tokens,
            nonce,
            callback_program,
            rpc,
            dry_run,
        } => {
            let prog = Address::from_str(&program_id)?;
            let payer = load_keypair_file(&payer_keypair)?;
            let req_nonce = nonce.unwrap_or_else(rand::random::<u64>);
            let (req_pda, bump) = Address::find_program_address(
                &[
                    REQUEST_SEED_PREFIX,
                    payer.pubkey().as_ref(),
                    &req_nonce.to_le_bytes(),
                ],
                &prog,
            );
            let cb_prog = match callback_program {
                Some(s) => Address::from_str(&s)?,
                None => Address::new_from_array([0u8; 32]),
            };
            let prompt_bytes = prompt.as_bytes();
            let mut ix_data = Vec::with_capacity(78 + prompt_bytes.len());
            ix_data.push(IX_ORACLE_REQUEST_INFERENCE);
            ix_data.extend_from_slice(&req_nonce.to_le_bytes());
            ix_data.extend_from_slice(&fee_lamports.to_le_bytes());
            ix_data.extend_from_slice(&timeout_slots.to_le_bytes());
            ix_data.extend_from_slice(&seed.to_le_bytes());
            ix_data.extend_from_slice(&max_tokens.to_le_bytes());
            ix_data.push(bump);
            ix_data.extend_from_slice(cb_prog.as_ref());
            ix_data.extend_from_slice(b"UNB_CB01");
            ix_data.extend_from_slice(&(prompt_bytes.len() as u16).to_le_bytes());
            ix_data.extend_from_slice(prompt_bytes);

            let sys_prog = Address::new_from_array([0u8; 32]);
            let ix = Instruction {
                program_id: prog,
                accounts: vec![
                    AccountMeta::new(payer.pubkey(), true),
                    AccountMeta::new_readonly(payer.pubkey(), false),
                    AccountMeta::new(req_pda, false),
                    AccountMeta::new_readonly(sys_prog, false),
                ],
                data: ix_data,
            };

            let transport = RpcTransport::new(rpc, None);
            let bh = if dry_run {
                solana_hash::Hash::default()
            } else {
                transport.get_latest_blockhash().await?
            };
            let cfg = TransactionConfig::empty()
                .with_compute_unit_limit(50_000)
                .with_loaded_accounts_data_size_limit(65_536);
            let msg = V1Message::try_compile_with_config(&payer.pubkey(), &[ix], bh, cfg)?;
            let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[&payer])?;
            let wire = wincode::serialize(&tx)?;
            if wire[0] != TXV1_PREFIX_BYTE || wire.len() > TXV1_MAX_SIZE {
                bail!("txv1 wire exceeded 4096 bytes");
            }
            let sig = if dry_run {
                tx.signatures[0]
            } else {
                transport.send_txv1_wire(&wire).await?
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "request_pda": req_pda.to_string(),
                    "nonce": req_nonce,
                    "prompt_sha256": hex::encode(sha256_bytes(prompt_bytes)),
                    "wire_bytes": wire.len(),
                    "signature": sig.to_string(),
                    "dry_run": dry_run,
                }))?
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use solana_keypair::Keypair;
    use unbound_common::MANIFEST_SEED_PREFIX;

    #[test]
    fn pull_model_flag_derives_canonical_ark_manifest_pda() {
        let prog = Keypair::new().pubkey();
        let prog_s = prog.to_string();
        let derived = resolve_pull_manifest_pda(None, Some(1), Some(&prog_s)).unwrap();
        let (expected, _) =
            Address::find_program_address(&[MANIFEST_SEED_PREFIX, &1u16.to_le_bytes()], &prog);
        assert_eq!(derived, expected);

        // Distinct model_id slots (1..=65535) derive distinct ManifestPDAs
        let derived_2 = resolve_pull_manifest_pda(None, Some(2), Some(&prog_s)).unwrap();
        assert_ne!(derived, derived_2);

        // Explicit --manifest overrides --model
        let explicit = Keypair::new().pubkey();
        let got_explicit =
            resolve_pull_manifest_pda(Some(&explicit.to_string()), None, None).unwrap();
        assert_eq!(got_explicit, explicit);
    }
}
