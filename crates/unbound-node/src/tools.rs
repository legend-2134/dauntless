use anyhow::{anyhow, bail, Result};
use base64::Engine;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use solana_address::Address;
use solana_message::VersionedMessage;
use solana_transaction::versioned::VersionedTransaction;
use std::path::Path;
use std::process::Stdio;
use std::str::FromStr;
use std::time::Duration;
use tokio::process::Command;
use unbound_common::{
    decrypt_dead_drop, encode_inscribe_chunk_ix, encrypt_dead_drop, MerkleProof, MerkleTree,
};

const BPF_LOADER_UPGRADEABLE: &str = "BPFLoaderUpgradeab1e11111111111111111111111";
const SPL_TOKEN_PROGRAM: &str = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA";
const SPL_TOKEN_2022_PROGRAM: &str = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SandboxCapabilities {
    pub os: String,
    pub backend: String,
    pub network_isolated: bool,
    pub host_fs_isolated: bool,
    pub env_cleared: bool,
    pub memory_capped_mb: u64,
    pub timeout_secs: u64,
}

impl SandboxCapabilities {
    pub fn detect() -> Self {
        let has_bwrap = cfg!(target_os = "linux") && Path::new("/usr/bin/bwrap").exists();
        Self {
            os: std::env::consts::OS.to_string(),
            backend: if has_bwrap {
                "linux-bwrap-unshare-all-prlimit".to_string()
            } else {
                "disabled-no-bwrap".to_string()
            },
            network_isolated: has_bwrap,
            host_fs_isolated: has_bwrap,
            env_cleared: true,
            memory_capped_mb: 256,
            timeout_secs: 5,
        }
    }
}

/// Verified chunk store backing Tool #4 (`hydra_archive_seeder`) and `/v1/chunks/:idx`.
#[derive(Clone)]
pub struct HydraArchiveSeeder {
    chunks: Vec<Vec<u8>>,
    merkle_tree: MerkleTree,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeededChunkResponse {
    pub chunk_idx: u32,
    pub total_chunks: u32,
    pub merkle_root: String,
    pub payload_b64: String,
    pub proof: MerkleProof,
}

impl HydraArchiveSeeder {
    pub fn from_chunks(chunks: Vec<Vec<u8>>) -> Result<Self> {
        let merkle_tree = MerkleTree::from_chunks(&chunks)?;
        Ok(Self {
            chunks,
            merkle_tree,
        })
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        let mut files: Vec<(u32, std::path::PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().to_string();
            if let Some(stem) = name.strip_prefix("chunk_").and_then(|s| s.strip_suffix(".bin")) {
                let idx: u32 = stem.parse()?;
                files.push((idx, entry.path()));
            }
        }
        files.sort_by_key(|(idx, _)| *idx);
        let mut chunks = Vec::with_capacity(files.len());
        for (expected, (actual, p)) in files.into_iter().enumerate() {
            if expected as u32 != actual {
                bail!("seeder chunks_dir missing chunk {expected}");
            }
            chunks.push(std::fs::read(p)?);
        }
        Self::from_chunks(chunks)
    }

    pub fn total_chunks(&self) -> u32 {
        self.chunks.len() as u32
    }

    pub fn merkle_root(&self) -> [u8; 32] {
        self.merkle_tree.root()
    }

    pub fn get_chunk(&self, idx: u32) -> Result<SeededChunkResponse> {
        let payload = self
            .chunks
            .get(idx as usize)
            .ok_or_else(|| anyhow!("chunk index {idx} out of range"))?;
        let proof = self.merkle_tree.proof(idx)?;
        Ok(SeededChunkResponse {
            chunk_idx: idx,
            total_chunks: self.total_chunks(),
            merkle_root: hex::encode(self.merkle_root()),
            payload_b64: base64::engine::general_purpose::STANDARD.encode(payload),
            proof,
        })
    }
}

/// Returns OpenAI-compatible tool schemas for all 4 native Qwen4 cypherpunk tools.
pub fn qwen4_tool_definitions() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "solana_program_auditor",
                "description": "Audit a Solana program, Token/Token-2022 mint (mint & freeze authorities), or decode a raw base64 txv1/v0/legacy transaction.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "address": {"type": "string", "description": "Optional Solana base58 address to inspect on-chain"},
                        "raw_tx_b64": {"type": "string", "description": "Optional base64-encoded Solana txv1/v0/legacy transaction bytes to decode"}
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "airgapped_code_sandbox",
                "description": "Execute Python or Rust code inside a strict timeout, memory-capped, network-isolated temporary sandbox.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "language": {"type": "string", "enum": ["python", "rust"]},
                        "code": {"type": "string"}
                    },
                    "required": ["language", "code"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "solana_dead_drop",
                "description": "Encrypt a message into an unsigned X25519+ChaCha20-Poly1305 txv1 calldata payload, or decrypt a UDD1 dead-drop envelope.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["encrypt", "decrypt"]},
                        "recipient_x25519_hex": {"type": "string"},
                        "secret_x25519_hex": {"type": "string"},
                        "plaintext": {"type": "string"},
                        "envelope_b64": {"type": "string"}
                    },
                    "required": ["action"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "hydra_archive_seeder",
                "description": "Query verified compressed GGUF chunk metadata and Merkle inclusion proof served by this node's Hydra archive seeder.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "chunk_idx": {"type": "integer", "minimum": 0}
                    },
                    "required": ["chunk_idx"]
                }
            }
        }
    ])
}

/// Tool #1: `solana_program_auditor`
pub async fn run_solana_program_auditor(rpc_url: &str, args: &Value) -> Result<Value> {
    let mut report = serde_json::Map::new();

    if let Some(addr_str) = args.get("address").and_then(|v| v.as_str()) {
        let _parsed = Address::from_str(addr_str)?;
        let client = Client::builder()
            .timeout(Duration::from_secs(10))
            .connect_timeout(Duration::from_secs(4))
            .build()?;
        let acct = rpc_get_account(&client, rpc_url, addr_str).await?;
        if let Some(val) = acct {
            let owner = val["owner"].as_str().unwrap_or("").to_string();
            let executable = val["executable"].as_bool().unwrap_or(false);
            let lamports = val["lamports"].as_u64().unwrap_or(0);
            let data_b64 = val["data"][0].as_str().unwrap_or("");
            let data = base64::engine::general_purpose::STANDARD.decode(data_b64)?;

            let mut acc_report = json!({
                "address": addr_str,
                "owner": owner,
                "executable": executable,
                "lamports": lamports,
                "data_len": data.len(),
            });

            // Upgradeable BPF Loader inspection
            if owner == BPF_LOADER_UPGRADEABLE && data.len() >= 36 {
                let tag = u32::from_le_bytes(data[0..4].try_into().unwrap());
                if tag == 2 {
                    let pd_addr = bs58::encode(&data[4..36]).into_string();
                    acc_report["programdata_address"] = json!(pd_addr);
                    if let Ok(Some(pd_val)) = rpc_get_account(&client, rpc_url, &pd_addr).await {
                        if let Some(pd_b64) = pd_val["data"][0].as_str() {
                            if let Ok(pd_bytes) =
                                base64::engine::general_purpose::STANDARD.decode(pd_b64)
                            {
                                // ProgramData layout: [tag: u32=3][slot: u64][option_tag: u8][authority: 32B]
                                if pd_bytes.len() >= 13 && pd_bytes[0..4] == [3, 0, 0, 0] {
                                    let deployed_slot =
                                        u64::from_le_bytes(pd_bytes[4..12].try_into().unwrap());
                                    acc_report["last_deployed_slot"] = json!(deployed_slot);
                                    if pd_bytes[12] == 1 && pd_bytes.len() >= 45 {
                                        let auth = bs58::encode(&pd_bytes[13..45]).into_string();
                                        acc_report["upgrade_authority"] = json!(auth);
                                        acc_report["immutable"] = json!(false);
                                    } else {
                                        acc_report["upgrade_authority"] = Value::Null;
                                        acc_report["immutable"] = json!(true);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // SPL Token / Token-2022 Mint inspection (82-byte base Mint layout)
            if (owner == SPL_TOKEN_PROGRAM || owner == SPL_TOKEN_2022_PROGRAM) && data.len() >= 82 {
                let mint_auth = decode_coption_pubkey(&data[0..36]);
                let supply = u64::from_le_bytes(data[36..44].try_into().unwrap());
                let decimals = data[44];
                let is_initialized = data[45] == 1;
                let freeze_auth = decode_coption_pubkey(&data[46..82]);
                acc_report["token_standard"] = json!(if owner == SPL_TOKEN_2022_PROGRAM {
                    "SPL-Token-2022"
                } else {
                    "SPL-Token"
                });
                acc_report["mint_authority"] = match mint_auth {
                    Some(a) => json!(a),
                    None => Value::Null,
                };
                acc_report["freeze_authority"] = match freeze_auth {
                    Some(a) => json!(a),
                    None => Value::Null,
                };
                acc_report["supply"] = json!(supply);
                acc_report["decimals"] = json!(decimals);
                acc_report["is_initialized"] = json!(is_initialized);
            }

            report.insert("account".into(), acc_report);
        } else {
            report.insert("account".into(), json!({"address": addr_str, "found": false}));
        }
    }

    if let Some(tx_b64) = args.get("raw_tx_b64").and_then(|v| v.as_str()) {
        if tx_b64.len() > 8192 {
            bail!("raw_tx_b64 exceeds 8192-byte safety cap");
        }
        let wire = base64::engine::general_purpose::STANDARD.decode(tx_b64.trim())?;
        let tx: VersionedTransaction = wincode::deserialize(&wire)
            .map_err(|e| anyhow!("wincode transaction decode failed: {e}"))?;
        let tx_info = match &tx.message {
            VersionedMessage::V1(m) => {
                let ixs: Vec<Value> = m
                    .instructions
                    .iter()
                    .map(|ix| {
                        json!({
                            "program_id": m.account_keys.get(ix.program_id_index as usize).map(|a| a.to_string()),
                            "accounts": ix.accounts,
                            "data_len": ix.data.len(),
                            "data_prefix_hex": hex::encode(&ix.data[..ix.data.len().min(16)]),
                        })
                    })
                    .collect();
                json!({
                    "version": "v1",
                    "wire_bytes": wire.len(),
                    "signatures": tx.signatures.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                    "compute_unit_limit": m.config.compute_unit_limit,
                    "loaded_accounts_data_size_limit": m.config.loaded_accounts_data_size_limit,
                    "priority_fee": m.config.priority_fee,
                    "account_keys": m.account_keys.iter().map(|k| k.to_string()).collect::<Vec<_>>(),
                    "instructions": ixs,
                })
            }
            VersionedMessage::V0(m) => json!({
                "version": "v0",
                "wire_bytes": wire.len(),
                "account_keys": m.account_keys.iter().map(|k| k.to_string()).collect::<Vec<_>>(),
                "instruction_count": m.instructions.len(),
                "alt_count": m.address_table_lookups.len(),
            }),
            VersionedMessage::Legacy(m) => json!({
                "version": "legacy",
                "wire_bytes": wire.len(),
                "account_keys": m.account_keys.iter().map(|k| k.to_string()).collect::<Vec<_>>(),
                "instruction_count": m.instructions.len(),
            }),
        };
        report.insert("decoded_transaction".into(), tx_info);
    }

    Ok(Value::Object(report))
}

fn decode_coption_pubkey(slice: &[u8]) -> Option<String> {
    if slice.len() < 36 {
        return None;
    }
    let tag = u32::from_le_bytes(slice[0..4].try_into().unwrap());
    if tag == 1 {
        Some(bs58::encode(&slice[4..36]).into_string())
    } else {
        None
    }
}

async fn rpc_get_account(client: &Client, rpc_url: &str, addr: &str) -> Result<Option<Value>> {
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getAccountInfo",
        "params": [addr, {"encoding": "base64", "commitment": "confirmed"}]
    });
    let val: Value = client
        .post(rpc_url)
        .json(&body)
        .send()
        .await?
        .json()
        .await?;
    if val["result"]["value"].is_null() {
        Ok(None)
    } else {
        Ok(Some(val["result"]["value"].clone()))
    }
}

/// Tool #2: `airgapped_code_sandbox` (strict hardened default: `allow_unsafe_host_sandbox = false`).
pub async fn run_airgapped_code_sandbox(args: &Value) -> Result<Value> {
    run_airgapped_code_sandbox_with_policy(args, false).await
}

/// Hardened airgapped sandbox execution:
/// - Requires Linux `bwrap` with `--unshare-net --unshare-pid --unshare-ipc --unshare-uts --clearenv --new-session --die-with-parent`,
///   empty `/tmp` tmpfs, zero `/home`, `/etc`, `/root`, `/mnt` mounts, `prlimit` (256 MiB AS, 5s CPU, 4 MiB FSIZE, 16 NPROC),
///   and strict 5s wall-clock timeout.
/// - Refuses unsandboxed host execution AND refuses host `rustc` compilation (which could read host files via `include_str!`)
///   unless `allow_unsafe_host_sandbox` is explicitly enabled.
pub async fn run_airgapped_code_sandbox_with_policy(
    args: &Value,
    allow_unsafe_host_sandbox: bool,
) -> Result<Value> {
    let language = args["language"]
        .as_str()
        .ok_or_else(|| anyhow!("missing language"))?;
    let code = args["code"]
        .as_str()
        .ok_or_else(|| anyhow!("missing code"))?;
    if code.len() > 32 * 1024 {
        bail!("sandbox code exceeds 32 KiB safety limit");
    }

    let caps = SandboxCapabilities::detect();
    if !caps.host_fs_isolated && !allow_unsafe_host_sandbox {
        bail!("sandbox disabled: Linux bwrap isolation unavailable and --enable-unsafe-sandbox is OFF");
    }

    let work_dir = std::env::temp_dir().join(format!("dauntless-sbx-{}", rand::random::<u64>()));
    std::fs::create_dir_all(&work_dir)?;

    let res = match language {
        "python" => {
            let script_path = work_dir.join("main.py");
            std::fs::write(&script_path, code)?;
            run_sandboxed_cmd(
                &work_dir,
                &caps,
                allow_unsafe_host_sandbox,
                "/usr/bin/python3",
                &["-I", "/work/main.py"],
                &["-I", script_path.to_str().unwrap()],
            )
            .await
        }
        "rust" => {
            if !allow_unsafe_host_sandbox {
                let _ = std::fs::remove_dir_all(&work_dir);
                bail!("rust sandbox compilation disabled unless --enable-unsafe-sandbox is explicitly enabled (prevents compile-time include_str! host reads)");
            }
            let src_path = work_dir.join("main.rs");
            std::fs::write(&src_path, code)?;
            let bin_path = work_dir.join("main_bin");
            let compile = tokio::time::timeout(
                Duration::from_secs(caps.timeout_secs),
                Command::new("rustc")
                    .env_clear()
                    .env("PATH", "/usr/bin:/bin")
                    .args([
                        src_path.to_str().unwrap(),
                        "-O",
                        "-o",
                        bin_path.to_str().unwrap(),
                    ])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output(),
            )
            .await
            .map_err(|_| anyhow!("rustc compilation timed out"))??;
            if !compile.status.success() {
                let _ = std::fs::remove_dir_all(&work_dir);
                return Ok(json!({
                    "exit_code": compile.status.code().unwrap_or(-1),
                    "stdout": truncate_utf8(&compile.stdout, 16 * 1024),
                    "stderr": truncate_utf8(&compile.stderr, 16 * 1024),
                    "capabilities": caps,
                }));
            }
            run_sandboxed_cmd(
                &work_dir,
                &caps,
                allow_unsafe_host_sandbox,
                "/work/main_bin",
                &[],
                &[],
            )
            .await
        }
        other => bail!("unsupported sandbox language: {other}"),
    };

    let _ = std::fs::remove_dir_all(&work_dir);
    res
}

fn truncate_utf8(bytes: &[u8], max_bytes: usize) -> String {
    if bytes.len() <= max_bytes {
        String::from_utf8_lossy(bytes).into_owned()
    } else {
        let mut s = String::from_utf8_lossy(&bytes[..max_bytes]).into_owned();
        s.push_str("\n...[truncated]");
        s
    }
}

async fn run_sandboxed_cmd(
    work_dir: &Path,
    caps: &SandboxCapabilities,
    allow_unsafe_host_sandbox: bool,
    program_in_bwrap: &str,
    bwrap_prog_args: &[&str],
    fallback_args: &[&str],
) -> Result<Value> {
    let mut cmd = if caps.host_fs_isolated {
        let mut c = Command::new("/usr/bin/bwrap");
        c.env_clear();
        c.args([
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "LANG",
            "C",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--tmpfs",
            "/tmp",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--bind",
            work_dir.to_str().unwrap(),
            "/work",
            "--chdir",
            "/work",
        ]);
        if Path::new("/lib64").exists() {
            c.args(["--ro-bind", "/lib64", "/lib64"]);
        }
        if Path::new("/usr/bin/prlimit").exists() {
            c.args([
                "/usr/bin/prlimit",
                "--as=268435456",
                "--cpu=5",
                "--fsize=4194304",
                "--nproc=16",
                "--",
            ]);
        }
        c.arg(program_in_bwrap);
        c.args(bwrap_prog_args);
        c
    } else if allow_unsafe_host_sandbox {
        let prog = if program_in_bwrap == "/work/main_bin" {
            work_dir.join("main_bin").to_string_lossy().to_string()
        } else {
            program_in_bwrap.to_string()
        };
        let mut c = Command::new(prog);
        c.env_clear();
        c.env("PATH", "/usr/bin:/bin");
        c.current_dir(work_dir);
        c.args(fallback_args);
        c
    } else {
        bail!("sandbox execution refused: Linux bwrap unavailable");
    };

    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let output = tokio::time::timeout(Duration::from_secs(caps.timeout_secs), cmd.output())
        .await
        .map_err(|_| anyhow!("sandbox execution timed out after {}s", caps.timeout_secs))??;

    Ok(json!({
        "exit_code": output.status.code().unwrap_or(-1),
        "stdout": truncate_utf8(&output.stdout, 16 * 1024),
        "stderr": truncate_utf8(&output.stderr, 16 * 1024),
        "capabilities": caps,
    }))
}

/// Tool #3: `solana_dead_drop`
pub fn run_solana_dead_drop(args: &Value) -> Result<Value> {
    let action = args["action"]
        .as_str()
        .ok_or_else(|| anyhow!("missing action"))?;
    match action {
        "encrypt" => {
            let recipient_hex = args["recipient_x25519_hex"]
                .as_str()
                .ok_or_else(|| anyhow!("missing recipient_x25519_hex"))?;
            let plaintext = args["plaintext"]
                .as_str()
                .ok_or_else(|| anyhow!("missing plaintext"))?;
            let recipient: [u8; 32] = hex::decode(recipient_hex)?
                .try_into()
                .map_err(|_| anyhow!("recipient_x25519_hex must be 32 bytes"))?;
            let envelope = encrypt_dead_drop(&recipient, plaintext.as_bytes())?;
            let ix_data = encode_inscribe_chunk_ix(0xFFFF, 0, &envelope)?;
            Ok(json!({
                "action": "encrypt",
                "channel_id": 0xFFFF,
                "envelope_b64": base64::engine::general_purpose::STANDARD.encode(&envelope),
                "unsigned_txv1_ix_data_b64": base64::engine::general_purpose::STANDARD.encode(&ix_data),
                "ix_data_bytes": ix_data.len(),
            }))
        }
        "decrypt" => {
            let secret_hex = args["secret_x25519_hex"]
                .as_str()
                .ok_or_else(|| anyhow!("missing secret_x25519_hex"))?;
            let env_b64 = args["envelope_b64"]
                .as_str()
                .ok_or_else(|| anyhow!("missing envelope_b64"))?;
            let secret: [u8; 32] = hex::decode(secret_hex)?
                .try_into()
                .map_err(|_| anyhow!("secret_x25519_hex must be 32 bytes"))?;
            let envelope = base64::engine::general_purpose::STANDARD.decode(env_b64.trim())?;
            let plaintext = decrypt_dead_drop(&secret, &envelope)?;
            Ok(json!({
                "action": "decrypt",
                "plaintext": String::from_utf8_lossy(&plaintext),
            }))
        }
        other => bail!("unsupported dead-drop action: {other}"),
    }
}
