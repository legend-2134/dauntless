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
    credits::{CreditStore, DEFAULT_MIN_DEPOSIT_LAMPORTS},
    cuda_ffi::CudaTileBackend,
    engine::ComputeEngine,
    peers::PeerRegistry,
    server::{
        build_router, load_api_keys_file, parse_cors_origins, AppState, NodeConfig,
        DEFAULT_CORS_ORIGINS, DEFAULT_LLAMA_MODEL, DEFAULT_MAX_CHAT_TOKENS,
        DEFAULT_MAX_CONCURRENT_CHAT,
    },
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
#[allow(clippy::large_enum_variant)]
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

        /// Local OpenAI-compatible `llama-server` base URL (empty = disabled).
        #[arg(long, env = "COMPUTE_LLAMA_SERVER", default_value = "")]
        llama_server: String,

        /// Public OpenAI model name advertised for the `llama-server` upstream.
        #[arg(long, env = "COMPUTE_LLAMA_MODEL", default_value = DEFAULT_LLAMA_MODEL)]
        llama_model_name: String,

        /// Maximum concurrent `/v1/chat/completions` requests forwarded to `llama-server`.
        #[arg(long, env = "COMPUTE_MAX_CONCURRENT_CHAT", default_value_t = DEFAULT_MAX_CONCURRENT_CHAT)]
        max_concurrent_chat: usize,

        /// Hard maximum `max_tokens` allowed on `/v1/chat/completions`.
        #[arg(long, env = "COMPUTE_MAX_CHAT_TOKENS", default_value_t = DEFAULT_MAX_CHAT_TOKENS)]
        max_chat_tokens: usize,

        /// Optional file containing bearer API keys (one per line, `#` comments ignored; never logged).
        #[arg(long, env = "COMPUTE_API_KEYS_FILE")]
        api_keys_file: Option<PathBuf>,

        /// Require Bearer API key or signed `DAUNTLESS_CC_V01` ChunkVoucher on `/v1/infer` and `/v1/chat/completions`.
        #[arg(
            long,
            env = "COMPUTE_REQUIRE_PAYMENT",
            default_value_t = false,
            value_parser = clap::builder::BoolishValueParser::new()
        )]
        require_payment: bool,

        /// Comma-separated allowed CORS origins.
        #[arg(long, env = "COMPUTE_CORS_ORIGINS", default_value = DEFAULT_CORS_ORIGINS)]
        cors_origins: String,

        /// Path to atomic JSON ledger for self-serve SOL credits & replay protection.
        /// Defaults to `~/.config/solana/dauntless-compute/credits.json` unless `--ephemeral-keypair` is used.
        #[arg(long, env = "COMPUTE_CREDITS_FILE")]
        credits_file: Option<PathBuf>,

        /// Path to atomic JSON ledger for Chaumian blind-credit spent nullifiers & settlement accounting.
        /// Defaults to `~/.config/solana/dauntless-compute/blind_credits.json` unless `--ephemeral-keypair` is used.
        #[arg(long, env = "COMPUTE_BLIND_CREDITS_FILE")]
        blind_credits_file: Option<PathBuf>,

        /// Path to atomic JSON registry of verified bonded peer GPU endpoints.
        /// Defaults to `~/.config/solana/dauntless-compute/peers.json` unless `--ephemeral-keypair` is used.
        #[arg(long, env = "COMPUTE_PEERS_FILE")]
        peers_file: Option<PathBuf>,

        /// Optional public HTTPS endpoint URL advertised for this node in `/v1/network/nodes`.
        #[arg(long, env = "COMPUTE_PUBLIC_ENDPOINT_URL")]
        public_endpoint_url: Option<String>,

        /// Minimum native SOL deposit in lamports accepted on `POST /v1/credits/claim` (default 0.01 SOL).
        #[arg(
            long,
            env = "COMPUTE_MIN_DEPOSIT_LAMPORTS",
            default_value_t = DEFAULT_MIN_DEPOSIT_LAMPORTS
        )]
        min_deposit_lamports: u64,

        /// Optional static override for `$DAUNTLESS` price in lamports per 1.0 `$DAUNTLESS` token.
        /// When unset, live DexScreener price (cached 60s, clamped 1..=10_000_000 lamports) is used.
        #[arg(long, env = "COMPUTE_DAUNTLESS_LAMPORTS_PER_TOKEN_UNIT")]
        dauntless_lamports_per_token_unit: Option<u64>,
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
            llama_server,
            llama_model_name,
            max_concurrent_chat,
            max_chat_tokens,
            api_keys_file,
            require_payment,
            cors_origins,
            credits_file,
            blind_credits_file,
            peers_file,
            public_endpoint_url,
            min_deposit_lamports,
            dauntless_lamports_per_token_unit,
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

            let resolved_llama = {
                let trimmed = llama_server.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_string())
                }
            };

            let resolved_credits_file = match credits_file {
                Some(p) => Some(p),
                None if !ephemeral_keypair => std::env::var_os("HOME").map(|home| {
                    PathBuf::from(home).join(".config/solana/dauntless-compute/credits.json")
                }),
                None => None,
            };

            let resolved_blind_credits_file = match blind_credits_file {
                Some(p) => Some(p),
                None if !ephemeral_keypair => std::env::var_os("HOME").map(|home| {
                    PathBuf::from(home)
                        .join(".config/solana/dauntless-compute/blind_credits.json")
                }),
                None => None,
            };

            let resolved_peers_file = match peers_file {
                Some(p) => Some(p),
                None if !ephemeral_keypair => std::env::var_os("HOME").map(|home| {
                    PathBuf::from(home).join(".config/solana/dauntless-compute/peers.json")
                }),
                None => None,
            };

            let resolved_public_endpoint_url = public_endpoint_url
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty());

            let credits_store = match resolved_credits_file.clone() {
                Some(path) => Arc::new(CreditStore::open_or_create(path)?),
                None => Arc::new(CreditStore::in_memory()),
            };
            let (credit_accounts, claimed_txs) = credits_store.counts();

            let peers_registry = match resolved_peers_file.clone() {
                Some(path) => Arc::new(PeerRegistry::open_or_create(path)?),
                None => Arc::new(PeerRegistry::in_memory()),
            };
            let registered_peers = peers_registry.len();

            let api_keys = match api_keys_file {
                Some(ref path) => load_api_keys_file(path)?,
                None => Vec::new(),
            };
            let api_keys_loaded = api_keys.len();
            let parsed_cors = parse_cors_origins(&cors_origins);

            let cuda = CudaTileBackend::try_init(&cuda_lib, cuda_device, force_cpu);
            let node_sk = keypair_to_signing_key(&kp);
            let engine = ComputeEngine::new(node_sk, cuda, max_cached_sessions);

            let llama_upstream_configured = resolved_llama.is_some();
            let state = Arc::new(AppState::new_with_stores(
                NodeConfig {
                    node_name: node_name.clone(),
                    program_id: program_addr,
                    lamports_per_token,
                    rpc_url: resolved_rpc,
                    llama_server: resolved_llama,
                    llama_model_name: llama_model_name.clone(),
                    max_concurrent_chat: max_concurrent_chat.max(1),
                    max_chat_tokens: max_chat_tokens.max(1),
                    api_keys,
                    require_payment,
                    cors_origins: parsed_cors,
                    credits_file: resolved_credits_file.clone(),
                    blind_credits_file: resolved_blind_credits_file.clone(),
                    peers_file: resolved_peers_file.clone(),
                    public_endpoint_url: resolved_public_endpoint_url,
                    min_deposit_lamports,
                    dauntless_lamports_per_unit_override: dauntless_lamports_per_token_unit,
                },
                engine,
                credits_store,
                peers_registry,
            ));

            let gpu = state.engine.gpu_status();
            info!(
                node_name = %node_name,
                node_pubkey = %state.node_address,
                dauntless_payout_ata = %state.dauntless_payout_ata,
                node_bond_pda = %state.node_bond_pda,
                program_id = %program_addr,
                backend = %gpu.backend,
                device = %gpu.device_name,
                cuda_lib_loaded = gpu.cuda_lib_loaded,
                llama_upstream_configured,
                llama_model_name = %llama_model_name,
                max_concurrent_chat = state.config.max_concurrent_chat,
                max_chat_tokens = state.config.max_chat_tokens,
                payment_gate_enabled = require_payment,
                api_keys_loaded,
                credits_persisted = resolved_credits_file.is_some(),
                credit_accounts,
                claimed_txs,
                peers_persisted = resolved_peers_file.is_some(),
                registered_peers,
                min_deposit_lamports = state.config.min_deposit_lamports,
                "starting Dauntless Compute Genesis Node"
            );

            let app = build_router(state);
            let listener = tokio::net::TcpListener::bind(listen)
                .await
                .with_context(|| format!("failed to bind {listen}"))?;
            let local_addr = listener.local_addr()?;
            info!(listen = %local_addr, "HTTP server listening");

            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_require_payment_accepts_flag_and_env_boolish() {
        // Explicit CLI flag
        let cli = Cli::try_parse_from([
            "dauntless-compute-node",
            "serve",
            "--ephemeral-keypair",
            "--require-payment",
        ])
        .expect("flag should parse");
        match cli.command {
            Commands::Serve {
                require_payment, ..
            } => assert!(require_payment),
            _ => panic!("expected serve"),
        }

        // Env var COMPUTE_REQUIRE_PAYMENT=1
        std::env::set_var("COMPUTE_REQUIRE_PAYMENT", "1");
        let cli_env = Cli::try_parse_from([
            "dauntless-compute-node",
            "serve",
            "--ephemeral-keypair",
        ])
        .expect("COMPUTE_REQUIRE_PAYMENT=1 should parse");
        std::env::remove_var("COMPUTE_REQUIRE_PAYMENT");
        match cli_env.command {
            Commands::Serve {
                require_payment, ..
            } => assert!(require_payment),
            _ => panic!("expected serve"),
        }
    }
}
