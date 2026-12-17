use anyhow::Result;
use clap::Parser;
use ed25519_dalek::SigningKey;
use rand::RngCore;
use reqwest::Client;
use solana_address::Address;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tracing::info;
use tracing_subscriber::EnvFilter;
use unbound_blaster::load_keypair_file;
use unbound_node::access::{AccessConfig, AccessGateway, DEFAULT_FREE_TRIAL_LIMIT};
use unbound_node::agent::AgentRuntime;
use unbound_node::boot::verify_boot_gate;
use unbound_node::oracle_worker::{OracleWorker, OracleWorkerConfig};
use unbound_node::scheduler::GpuScheduler;
use unbound_node::server::{build_router_with_cors, ImageRuntime, NodeState, DEFAULT_CORS_ORIGINS};
use unbound_node::tools::{HydraArchiveSeeder, SandboxCapabilities};
use unbound_node::x_receipts::{PublicReadRateLimiter, XReceiptStore};

#[derive(Parser)]
#[command(
    name = "dauntless-node",
    about = "DAUNTLESS-L1 boot-attested sovereign agent daemon, cypherpunk tools & Solana x402 gateway"
)]
struct Args {
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long)]
    manifest_pda: String,
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    rpc: String,
    #[arg(long, default_value = "http://127.0.0.1:8081")]
    llama_server: String,
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: SocketAddr,
    #[arg(long, default_value_t = 4)]
    max_gpu_slots: usize,
    #[arg(long, default_value_t = 128)]
    max_queue_depth: usize,
    #[arg(long)]
    chunks_dir: Option<PathBuf>,
    #[arg(long, default_value = "unbound_x402.sqlite")]
    ledger_db: PathBuf,
    #[arg(long, default_value = "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa")]
    spl_token_mint: String,
    #[arg(long, default_value_t = 1_000_000)]
    min_hold_amount: u64,
    #[arg(long, default_value_t = DEFAULT_FREE_TRIAL_LIMIT)]
    free_trial_prompts: u32,
    #[arg(long, help = "Path to isolated node Ed25519 attestation keypair (never use deployer/treasury keys)")]
    attestation_keypair: Option<PathBuf>,
    #[arg(long, value_delimiter = ',', help = "Comma-separated CORS allowed origins")]
    cors_origins: Option<Vec<String>>,
    #[arg(long, default_value_t = 60, help = "Upstream llama-server request timeout in seconds")]
    llama_timeout_secs: u64,
    #[arg(long, default_value_t = false, help = "Allow unsafe host sandbox fallbacks / rustc (default OFF)")]
    enable_unsafe_sandbox: bool,
    #[arg(long, default_value_t = 100_000)]
    x402_price_lamports: u64,
    #[arg(long, default_value = "1nc1nerator11111111111111111111111111111111")]
    x402_burn_vault: String,
    #[arg(long, default_value = "11111111111111111111111111111111")]
    x402_operator_vault: String,
    #[arg(long)]
    enable_oracle_worker: bool,
    #[arg(long)]
    oracle_program_id: Option<String>,
    #[arg(long)]
    oracle_enclave_pda: Option<String>,
    #[arg(long)]
    oracle_payer_keypair: Option<PathBuf>,
    #[arg(long, default_value_t = 1500)]
    oracle_poll_ms: u64,
    /// Opt-in DAUNTLESS-PROPAMM keeper: USD cross-rate microprice updates (>= 30 bps shift or
    /// heartbeat) and 2 s / 10 s / 60 s fill markouts into SQLite. OFF by default.
    #[arg(long, default_value_t = false)]
    enable_propamm_keeper: bool,
    /// Defaults to the deployed Mainnet program (same id as `dauntless_jupiter_sdk::PROGRAM_ID_STR`).
    #[arg(long, default_value = "9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy")]
    propamm_program_id: Option<String>,
    #[arg(long, value_delimiter = ',', help = "Comma-separated PROPAMM pool PDAs to keep")]
    propamm_pools: Vec<String>,
    #[arg(long, help = "Dedicated oracle-keeper keypair (never deployer/treasury keys)")]
    propamm_keeper_keypair: Option<PathBuf>,
    #[arg(long, default_value = "propamm_markouts.sqlite")]
    propamm_db: PathBuf,
    #[arg(long, default_value_t = 2000)]
    propamm_poll_ms: u64,
    #[arg(long, default_value_t = unbound_node::propamm_keeper::DEFAULT_SHIFT_BPS)]
    propamm_shift_bps: u64,
    /// Idle UpdateMicroprice heartbeat in slots (the 30 bps shift trigger stays instant). Capped
    /// per pool at 2/3 of its on-chain max_oracle_staleness_slots.
    #[arg(long, alias = "keeper-heartbeat-slots", default_value_t = unbound_node::propamm_keeper::DEFAULT_HEARTBEAT_SLOTS)]
    propamm_heartbeat_slots: u64,
    #[arg(long, default_value = "https://lite-api.jup.ag/price/v3?ids={ids}")]
    propamm_price_url: String,
    /// Fallback pair API when Jupiter has no price (DexScreener shape; `{mint}` = base mint).
    #[arg(long, default_value = "https://api.dexscreener.com/latest/dex/tokens/{mint}")]
    propamm_fallback_price_url: String,
    /// Env file holding `MAINNET_RPC=<url>` (e.g. ~/.dauntless-keys/mainnet-rpc.env). When set, every keeper
    /// read and write goes to that RPC instead of --rpc; the URL never appears on the command line or in logs.
    #[arg(long)]
    propamm_rpc_env_file: Option<PathBuf>,
    /// PropAMM v2: send `[UpdateMicroprice, Repeg]` when a 2-of-3 confirmed mid is past the pool's
    /// re-peg trigger and its cooldown has passed (off by default).
    #[arg(long)]
    propamm_repeg: bool,
    /// Raydium CPMM pool of the same pair, read on-chain as the third keeper price source.
    #[arg(long)]
    propamm_raydium_cpmm_pool: Option<String>,
    /// Max disagreement (bps) between two price sources for a confirmed mid.
    #[arg(long, default_value_t = unbound_node::propamm_keeper::DEFAULT_AGREE_BPS)]
    propamm_agree_bps: u64,
    #[arg(long, help = "Optional path to boot-attested ARK #0002 image GGUF (RealVisXL V5.0 Lightning)")]
    image_gguf: Option<PathBuf>,
    #[arg(long, help = "Frozen Solana Mainnet ManifestPDA for --image-gguf")]
    image_manifest_pda: Option<String>,
    #[arg(long, default_value = "http://127.0.0.1:8082", help = "Local stable-diffusion.cpp sd-server URL")]
    sd_server: String,
    #[arg(long, default_value = "ARK #0002 // RealVisXL V5.0 Lightning")]
    image_model_name: String,
    #[arg(
        long,
        help = "Optional path to x-agent.env containing DAUNTLESS_X_INTERNAL_TOKEN (defaults to ~/.dauntless-keys/x-agent.env if env var unset)"
    )]
    x_agent_env: Option<PathBuf>,
}

/// Loads `DAUNTLESS_X_INTERNAL_TOKEN` from process env or from `x-agent.env` without ever logging it.
fn load_x_internal_token(env_path_opt: Option<&std::path::Path>) -> Option<String> {
    if let Ok(val) = std::env::var("DAUNTLESS_X_INTERNAL_TOKEN") {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let path = env_path_opt.map(PathBuf::from).or_else(|| {
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".dauntless-keys/x-agent.env"))
    })?;
    let content = std::fs::read_to_string(path).ok()?;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
        if let Some((k, v)) = line.split_once('=') {
            if k.trim() == "DAUNTLESS_X_INTERNAL_TOKEN" {
                let mut val = v.trim();
                if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                    || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
                {
                    val = &val[1..val.len() - 1];
                }
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let args = Args::parse();
    let manifest_pda = Address::from_str(&args.manifest_pda)?;

    // MANDATORY BOOT GATE: refuses boot (panics) on unfrozen PDA or SHA-256 mismatch
    let boot = verify_boot_gate(&args.gguf, &manifest_pda, &args.rpc)
        .await
        .expect("DAUNTLESS-L1 BOOT GATE FAILED — refusing to serve unverified weights");

    // OPTIONAL BOOT-ATTESTED IMAGE ARK GATE (ARK #0002): verifies image GGUF SHA-256 against frozen ManifestPDA
    let image = match (&args.image_gguf, &args.image_manifest_pda) {
        (Some(img_gguf), Some(img_pda_str)) => {
            let img_pda = Address::from_str(img_pda_str)?;
            let img_boot = verify_boot_gate(img_gguf, &img_pda, &args.rpc)
                .await
                .expect("DAUNTLESS-L1 IMAGE ARK BOOT GATE FAILED — refusing to serve unverified image weights");
            info!(
                image_manifest_pda = %img_pda,
                image_model = %args.image_model_name,
                sd_server = %args.sd_server,
                "ARK #0002 image boot gate verified against frozen Solana Mainnet ManifestPDA"
            );
            Some(Arc::new(ImageRuntime {
                boot: img_boot,
                sd_server_url: args.sd_server.trim_end_matches('/').to_string(),
                model_name: args.image_model_name.clone(),
                semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            }))
        }
        _ => None,
    };

    let sk_bytes: [u8; 32] = if let Some(ref kp_path) = args.attestation_keypair {
        let kp = load_keypair_file(kp_path)?;
        *kp.secret_bytes()
    } else {
        let default_isolated = std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".dauntless-keys/node-attestation.json"));
        if let Some(p) = default_isolated.filter(|p| p.exists()) {
            let kp = load_keypair_file(&p)?;
            *kp.secret_bytes()
        } else {
            let mut b = [0u8; 32];
            rand::thread_rng().fill_bytes(&mut b);
            b
        }
    };
    let signing_key = SigningKey::from_bytes(&sk_bytes);
    let worker_signing_key = SigningKey::from_bytes(&sk_bytes);
    let node_pubkey_b58 = bs58::encode(signing_key.verifying_key().to_bytes()).into_string();
    let _unsafe_sbx = args.enable_unsafe_sandbox;

    let http_client = Client::builder()
        .timeout(Duration::from_secs(args.llama_timeout_secs))
        .connect_timeout(Duration::from_secs(5))
        .build()?;

    let seeder = match args.chunks_dir {
        Some(dir) => Some(Arc::new(HydraArchiveSeeder::from_dir(&dir)?)),
        None => None,
    };

    let access = AccessGateway::new(
        AccessConfig {
            rpc_url: args.rpc.clone(),
            spl_token_mint: args.spl_token_mint,
            min_hold_amount: args.min_hold_amount,
            x402_price_lamports: args.x402_price_lamports,
            x402_burn_vault: args.x402_burn_vault.clone(),
            x402_operator_vault: args.x402_operator_vault.clone(),
            free_tier_limit: args.free_trial_prompts,
        },
        &args.ledger_db,
    )?;

    let agent = Arc::new(AgentRuntime {
        llama_server_url: args.llama_server,
        rpc_url: args.rpc.clone(),
        manifest_pda,
        signing_key,
        seeder: seeder.clone(),
        client: http_client,
    });

    let scheduler = GpuScheduler::new(args.max_gpu_slots, args.max_queue_depth);

    if args.enable_propamm_keeper {
        use unbound_node::propamm_keeper::{PropammKeeper, PropammKeeperConfig};
        let program_id = Address::from_str(
            args.propamm_program_id
                .as_deref()
                .expect("--propamm-program-id required with --enable-propamm-keeper"),
        )?;
        let pools = args.propamm_pools.iter().map(|p| Address::from_str(p)).collect::<Result<Vec<_>, _>>()?;
        assert!(!pools.is_empty(), "--propamm-pools required with --enable-propamm-keeper");
        let keeper = load_keypair_file(
            args.propamm_keeper_keypair
                .as_ref()
                .expect("--propamm-keeper-keypair required with --enable-propamm-keeper"),
        )?;
        let k = PropammKeeper::new(
            PropammKeeperConfig {
                rpc_url: match &args.propamm_rpc_env_file {
                    Some(path) => unbound_node::propamm_keeper::rpc_from_env_file(path, "MAINNET_RPC")?,
                    None => args.rpc.clone(),
                },
                program_id,
                pools: pools.clone(),
                db_path: args.propamm_db.clone(),
                poll_interval: Duration::from_millis(args.propamm_poll_ms),
                shift_bps: args.propamm_shift_bps,
                heartbeat_slots: args.propamm_heartbeat_slots,
                price_url: args.propamm_price_url.clone(),
                fallback_price_url: args.propamm_fallback_price_url.clone(),
                repeg: args.propamm_repeg,
                raydium_cpmm_pool: args.propamm_raydium_cpmm_pool.as_deref().map(Address::from_str).transpose()?,
                agree_bps: args.propamm_agree_bps,
            },
            keeper,
        )?;
        tokio::spawn(k.run_forever());
        info!(program = %program_id, pools = pools.len(), repeg = args.propamm_repeg, raydium = args.propamm_raydium_cpmm_pool.is_some(), rpc = if args.propamm_rpc_env_file.is_some() { "env file (MAINNET_RPC)" } else { "--rpc" }, "started opt-in PROPAMM keeper");
    }

    if args.enable_oracle_worker {
        let oracle_prog = Address::from_str(
            args.oracle_program_id
                .as_deref()
                .expect("--oracle-program-id required with --enable-oracle-worker"),
        )?;
        let enclave_pda = Address::from_str(
            args.oracle_enclave_pda
                .as_deref()
                .expect("--oracle-enclave-pda required with --enable-oracle-worker"),
        )?;
        let payer_path = args
            .oracle_payer_keypair
            .as_ref()
            .expect("--oracle-payer-keypair required with --enable-oracle-worker");
        let payer = load_keypair_file(payer_path)?;
        let burn_vault = Address::from_str(&args.x402_burn_vault)?;
        let payout_authority = Address::from_str(&args.x402_operator_vault)?;
        let worker = Arc::new(OracleWorker::new(
            OracleWorkerConfig {
                rpc_url: args.rpc,
                oracle_program_id: oracle_prog,
                enclave_pda,
                manifest_pda,
                burn_vault,
                payout_authority,
                poll_interval: Duration::from_millis(args.oracle_poll_ms),
            },
            payer,
            worker_signing_key,
            Arc::clone(&agent),
            Arc::clone(&scheduler),
        ));
        tokio::spawn(worker.run_forever());
        info!(oracle_program = %oracle_prog, enclave_pda = %enclave_pda, "started background OracleWorker (Lane 0 priority)");
    }

    let x_internal_token = load_x_internal_token(args.x_agent_env.as_deref());
    let x_receipts = Arc::new(XReceiptStore::open(&args.ledger_db)?);
    let x_receipts_rate_limiter = Arc::new(PublicReadRateLimiter::new(60, Duration::from_secs(60)));
    let x_internal_enabled = x_internal_token.is_some();

    let state = Arc::new(NodeState {
        boot,
        image,
        node_pubkey_b58: node_pubkey_b58.clone(),
        access,
        agent: Arc::clone(&agent),
        scheduler,
        oracle_worker_enabled: args.enable_oracle_worker,
        seeder,
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token,
        x_receipts,
        x_receipts_rate_limiter,
    });

    info!(
        listen = %args.listen,
        manifest_pda = %manifest_pda,
        node_pubkey = %node_pubkey_b58,
        x_internal_lane_enabled = x_internal_enabled,
        "dauntless-node boot gate verified; serving attested agent daemon"
    );

    let cors_origins: Vec<String> = args.cors_origins.unwrap_or_else(|| {
        DEFAULT_CORS_ORIGINS.iter().map(|s| s.to_string()).collect()
    });
    let app = build_router_with_cors(state, &cors_origins);
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}
