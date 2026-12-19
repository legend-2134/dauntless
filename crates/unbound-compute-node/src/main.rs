//! CLI entrypoint for `dauntless-compute-node` (Genesis Node #1).

use anyhow::{anyhow, bail, Context, Result};
use clap::{Parser, Subcommand};
use solana_address::Address;
use solana_keypair::Keypair;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use tracing::{info, warn};
use unbound_compute_court_prog::state::MIN_NODE_BOND_LAMPORTS;
use unbound_compute_node::{
    cuda_ffi::CudaTileBackend,
    engine::ComputeEngine,
    server::{build_router, AppState, NodeConfig},
    solana_ops::{
        fetch_node_bond_status, keypair_to_signing_key, load_solana_keypair, read_env_var_from_file,
        register_genesis_node,
    },
};

#[derive(Parser, Debug)]
#[command(
    name = "dauntless-compute-node",
    about = "Dauntless Compute Genesis Node #1 — Verifiable Inference HTTP Server & ComputeCourt CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run the Genesis Node #1 Verifiable Inference & Bisection Defender HTTP server.
    Serve {
        /// HTTP listen address (e.g. 127.0.0.1:8090 or 127.0.0.1:0 for ephemeral port).
        #[arg(long, env = "DAUNTLESS_LISTEN", default_value = "127.0.0.1:8090")]
        listen: SocketAddr,

        /// Path to the node's Solana JSON keypair file (used to sign DAUNTLESS_CC_R01 receipts).
        #[arg(long, env = "DAUNTLESS_NODE_KEYPAIR")]
        node_keypair: Option<PathBuf>,

        /// Generate an ephemeral in-memory keypair (for local testing only; zero disk keys).
        #[arg(long, default_value_t = false)]
        ephemeral_keypair: bool,

        /// Deployed ComputeCourt Solana program ID (base58).
        #[arg(
            long,
            env = "DAUNTLESS_COMPUTE_COURT_PROGRAM_ID",
            default_value = "11111111111111111111111111111111"
        )]
        program_id: String,

        /// Optional Solana RPC URL for live NodeBondAccount queries on /health (never logged).
        #[arg(long, env = "DAUNTLESS_SOLANA_RPC_URL")]
        rpc_url: Option<String>,

        /// Optional env file containing SOLANA_RPC / DEVNET_RPC / MAINNET_RPC (never logged).
        #[arg(long, env = "DAUNTLESS_RPC_ENV_FILE")]
        rpc_env_file: Option<PathBuf>,

        /// Path to compiled RTX 3090 integer tile library (`libvminfer_int_tile.so`).
        #[arg(
            long,
            env = "DAUNTLESS_CUDA_LIB",
            default_value = "target/cuda/libvminfer_int_tile.so"
        )]
        cuda_lib: PathBuf,

        /// CUDA GPU device index (default 0).
        #[arg(long, env = "DAUNTLESS_CUDA_DEVICE", default_value_t = 0)]
        cuda_device: i32,

        /// Force bit-identical CPU reference backend instead of CUDA.
        #[arg(long, env = "DAUNTLESS_FORCE_CPU", default_value_t = false)]
        force_cpu: bool,

        /// Human-readable node label advertised on /health and /v1/node-info.
        #[arg(long, env = "DAUNTLESS_NODE_NAME", default_value = "Genesis Node #1")]
        node_name: String,

        /// Inference pricing in lamports per output token.
        #[arg(long, env = "DAUNTLESS_LAMPORTS_PER_TOKEN", default_value_t = 1_000)]
        lamports_per_token: u64,

        /// Maximum number of session execution traces cached for bisection dispute defense.
        #[arg(long, env = "DAUNTLESS_MAX_CACHED_SESSIONS", default_value_t = 1024)]
        max_cached_sessions: usize,
    },

    /// Build and submit `0x00 RegisterNode` to bond a GPU node in ComputeCourt (min 0.10 SOL).
    RegisterNode {
        /// Deployed ComputeCourt Solana program ID (base58).
        #[arg(long, env = "DAUNTLESS_COMPUTE_COURT_PROGRAM_ID")]
        program_id: String,

        /// Operator / fee-payer Solana JSON keypair path.
        #[arg(long, env = "DAUNTLESS_OPERATOR_KEYPAIR")]
        operator_keypair: PathBuf,

        /// Optional separate node identity keypair path (defaults to operator keypair).
        #[arg(long, env = "DAUNTLESS_NODE_KEYPAIR")]
        node_keypair: Option<PathBuf>,

        /// Bond amount in lamports (must be >= 100_000_000 = 0.10 SOL).
        #[arg(long, default_value_t = MIN_NODE_BOND_LAMPORTS)]
        bond_lamports: u64,

        /// Target cluster shortcut (`devnet` or `mainnet`).
        #[arg(long, default_value = "devnet")]
        cluster: String,

        /// Optional explicit Solana RPC URL (never logged).
        #[arg(long, env = "DAUNTLESS_SOLANA_RPC_URL")]
        rpc_url: Option<String>,

        /// Optional env file containing MAINNET_RPC / DEVNET_RPC / SOLANA_RPC (never logged).
        #[arg(long, env = "DAUNTLESS_RPC_ENV_FILE")]
        rpc_env_file: Option<PathBuf>,

        /// Dry run: compute PDA, verify balance/cluster, and print plan without sending.
        #[arg(long, default_value_t = false)]
        dry_run: bool,

        /// Explicit safety confirmation required before sending any transaction on Solana Mainnet.
        #[arg(long, default_value_t = false)]
        confirm_mainnet: bool,
    },

    /// Query on-chain `NodeBondAccount` PDA state for a node pubkey.
    NodeStatus {
        /// Deployed ComputeCourt Solana program ID (base58).
        #[arg(long, env = "DAUNTLESS_COMPUTE_COURT_PROGRAM_ID")]
        program_id: String,

        /// Node public key (base58).
        #[arg(long)]
        node_pubkey: String,

        /// Target cluster (`devnet` or `mainnet`).
        #[arg(long, default_value = "devnet")]
        cluster: String,

        /// Optional explicit Solana RPC URL (never logged).
        #[arg(long, env = "DAUNTLESS_SOLANA_RPC_URL")]
        rpc_url: Option<String>,

        /// Optional env file containing MAINNET_RPC / DEVNET_RPC / SOLANA_RPC (never logged).
        #[arg(long, env = "DAUNTLESS_RPC_ENV_FILE")]
        rpc_env_file: Option<PathBuf>,
    },
}

fn resolve_rpc_url(
    cluster: &str,
    explicit: Option<String>,
    env_file: Option<PathBuf>,
) -> Result<String> {
    if let Some(u) = explicit {
        if !u.trim().is_empty() {
            return Ok(u.trim().to_string());
        }
    }
    if let Some(path) = env_file {
        let keys: &[&str] = match cluster {
            "mainnet" => &["MAINNET_RPC", "SOLANA_RPC", "CROSS_DEX_RPC_URL"],
            "devnet" => &["DEVNET_RPC", "SOLANA_RPC"],
            _ => &["SOLANA_RPC", "DEVNET_RPC", "MAINNET_RPC", "CROSS_DEX_RPC_URL"],
        };
        if let Some(found) = read_env_var_from_file(&path, keys)? {
            return Ok(found);
        }
    }
    match cluster {
        "devnet" => Ok("https://api.devnet.solana.com".to_string()),
        "mainnet" => bail!("Mainnet requires --rpc-url or --rpc-env-file with MAINNET_RPC"),
        other => bail!("unsupported cluster '{other}' (expected devnet or mainnet)"),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Serve {
            listen,
            node_keypair,
            ephemeral_keypair,
            program_id,
            rpc_url,
            rpc_env_file,
            cuda_lib,
            cuda_device,
            force_cpu,
            node_name,
            lamports_per_token,
            max_cached_sessions,
        } => {
            let program_addr =
                Address::from_str(&program_id).context("invalid --program-id base58")?;

            let kp = match (node_keypair, ephemeral_keypair) {
                (Some(path), _) => load_solana_keypair(&path)?,
                (None, true) => {
                    warn!("using ephemeral in-memory node keypair (local testing only)");
                    Keypair::new()
                }
                (None, false) => {
                    bail!(
                        "either --node-keypair <PATH> or --ephemeral-keypair must be provided"
                    );
                }
            };

            let resolved_rpc = if let Some(u) = rpc_url.filter(|s| !s.trim().is_empty()) {
                Some(u)
            } else if let Some(f) = rpc_env_file {
                read_env_var_from_file(
                    &f,
                    &["SOLANA_RPC", "DEVNET_RPC", "MAINNET_RPC", "CROSS_DEX_RPC_URL"],
                )?
            } else {
                None
            };

            let cuda = CudaTileBackend::try_init(&cuda_lib, cuda_device, force_cpu);
            let node_sk = keypair_to_signing_key(&kp);
            let engine = ComputeEngine::new(node_sk, cuda, max_cached_sessions);

            let state = Arc::new(AppState::new(
                NodeConfig {
                    node_name: node_name.clone(),
                    program_id: program_addr,
                    lamports_per_token,
                    rpc_url: resolved_rpc,
                },
                engine,
            ));

            let gpu = state.engine.gpu_status();
            info!(
                node_name = %node_name,
                node_pubkey = %state.node_address,
                node_bond_pda = %state.node_bond_pda,
                program_id = %program_addr,
                backend = %gpu.backend,
                device = %gpu.device_name,
                cuda_lib_loaded = gpu.cuda_lib_loaded,
                "starting Dauntless Compute Genesis Node"
            );

            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(listen)
                .await
                .with_context(|| format!("failed to bind {listen}"))?;
            let local_addr = listener.local_addr()?;
            info!(listen = %local_addr, "HTTP server listening");

            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;
            info!("HTTP server stopped cleanly");
        }

        Commands::RegisterNode {
            program_id,
            operator_keypair,
            node_keypair,
            bond_lamports,
            cluster,
            rpc_url,
            rpc_env_file,
            dry_run,
            confirm_mainnet,
        } => {
            if cluster == "mainnet" && !dry_run && !confirm_mainnet {
                bail!(
                    "REFUSED: --cluster mainnet requires explicit --confirm-mainnet (or use --dry-run)"
                );
            }
            let program_addr =
                Address::from_str(&program_id).context("invalid --program-id base58")?;
            let operator_kp = load_solana_keypair(&operator_keypair)?;
            let node_kp = match node_keypair {
                Some(p) => Some(load_solana_keypair(&p)?),
                None => None,
            };
            let rpc = resolve_rpc_url(&cluster, rpc_url, rpc_env_file)?;

            let report = register_genesis_node(
                &rpc,
                program_addr,
                &operator_kp,
                node_kp.as_ref(),
                bond_lamports,
                dry_run,
                confirm_mainnet,
            )
            .await?;

            println!("{}", serde_json::to_string_pretty(&report)?);
        }

        Commands::NodeStatus {
            program_id,
            node_pubkey,
            cluster,
            rpc_url,
            rpc_env_file,
        } => {
            let program_addr =
                Address::from_str(&program_id).context("invalid --program-id base58")?;
            let node_addr =
                Address::from_str(&node_pubkey).context("invalid --node-pubkey base58")?;
            let rpc = resolve_rpc_url(&cluster, rpc_url, rpc_env_file)?;
            let http = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(15))
                .build()?;
            let summary = fetch_node_bond_status(&http, &rpc, &program_addr, node_addr.as_array())
                .await
                .map_err(|e| anyhow!("{e}"))?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
    }

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
