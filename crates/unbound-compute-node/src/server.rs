//! Production Axum HTTP API for Genesis Node #1 (`dauntless-compute-node`):
//! - `GET /` (public landing & live status page)
//! - `GET /health`
//! - `GET /v1/node-info`
//! - `GET /v1/models`
//! - `GET /v1/credits/quote`
//! - `POST /v1/credits/claim`
//! - `GET /v1/credits/balance`
//! - `POST /v1/chat/completions` (OpenAI-compatible verifiable GPU API backed by local `llama-server` + RTX 3090 `ComputeCourt` receipts)
//! - `POST /v1/chat/completions/batch` (Continuous-batched parallel verifiable GPU completions)
//! - `POST /v1/demo/chat` (Free per-IP rate-limited browser playground with live receipt + sample tile proof)
//! - `GET /v1/network/nodes` (Cached 60s on-chain ComputeCourt bonded GPU network directory)
//! - `GET /v1/network/proofs` (Cached 30s live Solana Mainnet proof feed + pinned landmark proofs)
//! - `POST /v1/infer`
//! - `POST /v1/dispute/midpoint`
//! - `POST /v1/dispute/tile-proof`

use crate::credits::{
    compute_dauntless_burn_raw, compute_dauntless_tokens, compute_min_deposit_dauntless_raw,
    compute_tokens_per_1000_dauntless, dauntless_raw_to_ui, BurnsSummaryResponse, CreditClaimError,
    CreditStore, HolderClaimError, DEFAULT_MIN_DEPOSIT_LAMPORTS, HEADER_TOKENS_REMAINING,
    HOLDER_CHALLENGE_TTL_SECS, HOLDER_DAILY_FREE_TOKENS, HOLDER_MIN_DAUNTLESS_RAW,
    HOLDER_MIN_DAUNTLESS_UI,
};
use crate::cuda_ffi::GpuStatus;
use crate::engine::{ComputeEngine, ModelInfo};
use crate::landing::render_landing_html;
use crate::peers::{
    register_endpoint_signing_message, validate_peer_endpoint_url, validate_peer_metadata_field,
    PeerRegistry, DEFAULT_GENESIS_ENDPOINT_URL, DEFAULT_GENESIS_GPU_MODEL,
    DEFAULT_GENESIS_NODE_NAME, DEFAULT_GENESIS_NODE_PUBKEY, REGISTER_ENDPOINT_MAX_SKEW_SECS,
};
use crate::solana_ops::{
    build_unsigned_legacy_tx, dauntless_mint_address, derive_associated_token_address,
    fetch_account_exists, fetch_latest_blockhash, fetch_network_nodes, fetch_network_proofs,
    fetch_node_bond_status, ix_create_associated_token_account_idempotent,
    ix_spl_token_transfer_checked, ix_system_transfer, now_unix_secs, BondStatusSummary,
    DauntlessBalanceChecker, DauntlessBurnExecutor, DauntlessPriceOracle, NetworkNodesResponse,
    NetworkProofsResponse, RpcDauntlessBalanceChecker, RpcDauntlessBurnExecutor, SolUsdPriceOracle,
    DAUNTLESS_BURN_BPS, DAUNTLESS_DECIMALS, DAUNTLESS_DISCOUNT_BPS, DAUNTLESS_MINT,
    DAUNTLESS_RAW_PER_UNIT, SPL_TOKEN_PROGRAM_ID,
};
use anyhow::{Context, Result as AnyResult};
use axum::{
    body::Body,
    extract::{ConnectInfo, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Extension, Json, Router,
};
use base64::{engine::general_purpose, Engine as _};
use bytes::Bytes;
use ed25519_dalek::{Signature as DalekSignature, VerifyingKey};
use futures_core::Stream;
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use solana_address::Address;
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::fmt;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::str::FromStr;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use subtle::{Choice, ConstantTimeEq};
use tokio::sync::{RwLock, Semaphore};
use tokio::task::JoinSet;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::{info, warn};
use unbound_common::vminfer::engine::{tile_leaf, Sha};
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::{ChunkVoucherView, RECEIPT_DOMAIN},
    state::{
        BISECTION_TIMEOUT_SLOTS, BISECTION_TOTAL_ROUNDS, MAX_CHUNK_TOKENS, MAX_PROTOCOL_FEE_BPS,
        MIN_CHUNK_TOKENS, MIN_NODE_BOND_LAMPORTS, MIN_PROTOCOL_FEE_BPS, UNBOND_COOLDOWN_SLOTS,
        WATCHTOWER_LOTTERY_BPS,
    },
    tile::acc_to_bytes,
    watchtower::{find_node_pda, SignedChunkVoucher},
};

pub const HEADER_VOUCHER: &str = "x-dauntless-voucher";
pub const HEADER_BLIND_CREDIT: &str = "x-dauntless-blind-credit";
pub const HEADER_RECEIPT_SIG: &str = "x-dauntless-receipt-sig";
pub const HEADER_SESSION_ID: &str = "x-dauntless-session-id";
pub const HEADER_PROGRAM_ID: &str = "x-dauntless-program-id";
pub const HEADER_BINDING_RECEIPT: &str = "x-dauntless-binding-receipt";
pub const HEADER_OUTPUT_HASH: &str = "x-dauntless-output-hash";
pub const HEADER_WEIGHTS_ROOT: &str = "x-dauntless-weights-root";
pub const HEADER_NODE_PUBKEY: &str = "x-dauntless-node-pubkey";

pub const DEFAULT_CORS_ORIGINS: &str =
    "https://dauntless.rip,https://www.dauntless.rip,https://compute.dauntless.rip,http://localhost:3000";
pub const DEFAULT_LLAMA_MODEL: &str = "unbound-35b-q4_k_m";
pub const DEFAULT_MAX_CONCURRENT_CHAT: usize = 6;
pub const DEFAULT_CHAT_QUEUE_TIMEOUT_SECS: u64 = 10;
pub const MAX_BATCH_SIZE: usize = 8;
pub const BATCH_CHAT_ENDPOINT: &str = "/v1/chat/completions/batch";
pub const DEFAULT_MAX_CHAT_TOKENS: usize = 1024;
const DEFAULT_CHAT_REQUEST_MAX_TOKENS: usize = 256;
const CHAT_COMMITMENT_MODEL_ID: u32 = 1;

pub const DEMO_MAX_PROMPT_CHARS: usize = 500;
pub const DEMO_MAX_TOKENS: usize = 64;
pub const DEMO_TEMPERATURE: f64 = 0.7;
pub const DEMO_RATE_LIMIT_MAX_REQUESTS: usize = 3;
pub const DEMO_RATE_LIMIT_WINDOW_SECS: u64 = 3600;
pub const NETWORK_NODES_CACHE_TTL_SECS: u64 = 60;
pub const NETWORK_PROOFS_CACHE_TTL_SECS: u64 = 30;
const DEMO_RATE_LIMIT_MAX_TRACKED_IPS: usize = 8192;

pub struct NodeConfig {
    pub node_name: String,
    pub program_id: Address,
    pub lamports_per_token: u64,
    /// Optional Solana JSON-RPC URL for live bond status queries (NEVER logged or returned).
    pub rpc_url: Option<String>,
    /// Optional local `llama-server` base URL (e.g. `http://127.0.0.1:8081`).
    pub llama_server: Option<String>,
    /// Public OpenAI model identifier advertised when `llama_server` is configured.
    pub llama_model_name: String,
    /// Maximum concurrent `/v1/chat/completions` requests forwarded to `llama-server`.
    pub max_concurrent_chat: usize,
    /// Upper clamp for `max_tokens` on `/v1/chat/completions`.
    pub max_chat_tokens: usize,
    /// Valid bearer API keys loaded from `--api-keys-file` (NEVER logged or returned).
    pub api_keys: Vec<String>,
    /// When true, `/v1/infer` and `/v1/chat/completions` require a valid Bearer API key or signed `ChunkVoucher`.
    pub require_payment: bool,
    /// Allowed CORS origins.
    pub cors_origins: Vec<String>,
    /// Optional path to atomic JSON credit ledger (`COMPUTE_CREDITS_FILE`).
    pub credits_file: Option<PathBuf>,
    /// Optional path to atomic JSON blind-credit nullifier & settlement ledger (`COMPUTE_BLIND_CREDITS_FILE`).
    pub blind_credits_file: Option<PathBuf>,
    /// Optional path to atomic JSON peer endpoint registry (`COMPUTE_PEERS_FILE`).
    pub peers_file: Option<PathBuf>,
    /// Optional public HTTPS endpoint URL advertised for this node in `/v1/network/nodes`.
    pub public_endpoint_url: Option<String>,
    /// Minimum native SOL deposit (lamports) accepted on `POST /v1/credits/claim`.
    pub min_deposit_lamports: u64,
    /// Optional static override for lamports per 1.0 `$DAUNTLESS` (`COMPUTE_DAUNTLESS_LAMPORTS_PER_TOKEN_UNIT`).
    pub dauntless_lamports_per_unit_override: Option<u64>,
}

impl fmt::Debug for NodeConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NodeConfig")
            .field("node_name", &self.node_name)
            .field("program_id", &self.program_id)
            .field("lamports_per_token", &self.lamports_per_token)
            .field("rpc_url_configured", &self.rpc_url.is_some())
            .field("llama_server_configured", &self.llama_server.is_some())
            .field("llama_model_name", &self.llama_model_name)
            .field("max_concurrent_chat", &self.max_concurrent_chat)
            .field("max_chat_tokens", &self.max_chat_tokens)
            .field("api_keys_count", &self.api_keys.len())
            .field("require_payment", &self.require_payment)
            .field("cors_origins", &self.cors_origins)
            .field("credits_file_configured", &self.credits_file.is_some())
            .field("blind_credits_file_configured", &self.blind_credits_file.is_some())
            .field("peers_file_configured", &self.peers_file.is_some())
            .field("public_endpoint_url", &self.public_endpoint_url)
            .field("min_deposit_lamports", &self.min_deposit_lamports)
            .field(
                "dauntless_lamports_per_unit_override",
                &self.dauntless_lamports_per_unit_override,
            )
            .finish()
    }
}

/// Parses a comma-separated list of CORS origins, trimming whitespace and skipping empty entries.
pub fn parse_cors_origins(csv: &str) -> Vec<String> {
    csv.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

/// Loads bearer API keys from a file (one key per line; blank lines and `#` comments ignored).
/// Key values are never logged.
pub fn load_api_keys_file(path: &Path) -> AnyResult<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read api keys file {}", path.display()))?;
    let mut keys = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        keys.push(trimmed.to_string());
    }
    Ok(keys)
}

struct CachedEntry<T> {
    fetched_at: Instant,
    value: T,
}

/// Strict in-memory per-IP rolling-window rate limiter for `POST /v1/demo/chat`.
pub struct DemoRateLimiter {
    max_requests: usize,
    window: Duration,
    buckets: Mutex<HashMap<String, VecDeque<Instant>>>,
}

impl DemoRateLimiter {
    pub fn new(max_requests: usize, window: Duration) -> Self {
        Self {
            max_requests: max_requests.max(1),
            window,
            buckets: Mutex::new(HashMap::new()),
        }
    }

    /// Attempts to reserve a demo call slot for `client_ip`.
    /// On success returns `(remaining_demo_calls, reserved_timestamp)`.
    /// On limit exceeded returns `Err(retry_after_secs)`.
    pub fn try_acquire(&self, client_ip: &str) -> Result<(usize, Instant), u64> {
        let now = Instant::now();
        let mut guard = self.buckets.lock().expect("demo rate limiter mutex poisoned");

        // Bound memory under high-cardinality IP traffic by pruning expired buckets.
        if guard.len() >= DEMO_RATE_LIMIT_MAX_TRACKED_IPS {
            guard.retain(|_, q| {
                while let Some(&front) = q.front() {
                    if now.duration_since(front) >= self.window {
                        q.pop_front();
                    } else {
                        break;
                    }
                }
                !q.is_empty()
            });
        }

        let bucket = guard.entry(client_ip.to_string()).or_default();
        while let Some(&front) = bucket.front() {
            if now.duration_since(front) >= self.window {
                bucket.pop_front();
            } else {
                break;
            }
        }

        if bucket.len() >= self.max_requests {
            let oldest = *bucket.front().unwrap();
            let elapsed = now.duration_since(oldest);
            let retry_after_secs = self
                .window
                .saturating_sub(elapsed)
                .as_secs()
                .max(1);
            return Err(retry_after_secs);
        }

        bucket.push_back(now);
        let remaining = self.max_requests.saturating_sub(bucket.len());
        Ok((remaining, now))
    }

    /// Refunds a previously reserved timestamp if the demo request failed due to a
    /// transient server/upstream error before producing a completion.
    pub fn refund(&self, client_ip: &str, reserved_at: Instant) {
        let mut guard = self.buckets.lock().expect("demo rate limiter mutex poisoned");
        if let Some(bucket) = guard.get_mut(client_ip) {
            if let Some(pos) = bucket.iter().rposition(|&ts| ts == reserved_at) {
                bucket.remove(pos);
            }
            if bucket.is_empty() {
                guard.remove(client_ip);
            }
        }
    }
}

const HOLDER_CHALLENGE_MAX_ENTRIES: usize = 16_384;

#[derive(Clone, Debug)]
struct HolderChallengeEntry {
    wallet: String,
    message: String,
    expires_at_unix: u64,
}

pub struct AppState {
    pub config: NodeConfig,
    pub engine: ComputeEngine,
    pub http: Client,
    pub rpc_http: Client,
    pub llama_http: Client,
    pub llama_stream_http: Client,
    pub chat_semaphore: Arc<Semaphore>,
    pub demo_semaphore: Arc<Semaphore>,
    pub chat_queue_timeout: Duration,
    pub demo_rate_limiter: DemoRateLimiter,
    network_nodes_cache: RwLock<Option<CachedEntry<NetworkNodesResponse>>>,
    network_proofs_cache: RwLock<Option<CachedEntry<NetworkProofsResponse>>>,
    holder_challenges: Mutex<HashMap<String, HolderChallengeEntry>>,
    pub credits: Arc<CreditStore>,
    pub blind_credits: Arc<crate::blind_credits::BlindCreditPool>,
    pub peers: Arc<PeerRegistry>,
    pub node_address: Address,
    pub dauntless_payout_ata: Address,
    pub dauntless_price_oracle: Arc<DauntlessPriceOracle>,
    pub sol_usd_price_oracle: Arc<SolUsdPriceOracle>,
    pub dauntless_burn_executor: Arc<dyn DauntlessBurnExecutor>,
    pub dauntless_balance_checker: Arc<dyn DauntlessBalanceChecker>,
    pub node_bond_pda: Address,
    pub node_bond_bump: u8,
    pub started_unix: u64,
    pub requests_served: AtomicU64,
}

impl AppState {
    pub fn new(config: NodeConfig, engine: ComputeEngine) -> Self {
        let credits = match config.credits_file.clone() {
            Some(path) => CreditStore::open_or_create(path)
                .expect("failed to initialize credits ledger file"),
            None => CreditStore::in_memory(),
        };
        let peers = match config.peers_file.clone() {
            Some(path) => PeerRegistry::open_or_create(path)
                .expect("failed to initialize peers registry file"),
            None => PeerRegistry::in_memory(),
        };
        Self::new_with_stores(config, engine, Arc::new(credits), Arc::new(peers))
    }

    pub fn new_with_credits(
        config: NodeConfig,
        engine: ComputeEngine,
        credits: Arc<CreditStore>,
    ) -> Self {
        let peers = match config.peers_file.clone() {
            Some(path) => PeerRegistry::open_or_create(path)
                .expect("failed to initialize peers registry file"),
            None => PeerRegistry::in_memory(),
        };
        Self::new_with_stores(config, engine, credits, Arc::new(peers))
    }

    pub fn new_with_stores(
        mut config: NodeConfig,
        engine: ComputeEngine,
        credits: Arc<CreditStore>,
        peers: Arc<PeerRegistry>,
    ) -> Self {
        if config.min_deposit_lamports == 0 {
            config.min_deposit_lamports = DEFAULT_MIN_DEPOSIT_LAMPORTS;
        }
        let node_bytes = engine.node_pubkey_bytes();
        let node_address = Address::new_from_array(node_bytes);
        let (dauntless_payout_ata, _) =
            derive_associated_token_address(&node_address, &dauntless_mint_address());
        let dauntless_price_oracle = Arc::new(DauntlessPriceOracle::new(
            config.dauntless_lamports_per_unit_override,
            None,
        ));
        let sol_usd_price_oracle = Arc::new(SolUsdPriceOracle::new(None, None, None));
        let dauntless_burn_executor: Arc<dyn DauntlessBurnExecutor> =
            Arc::new(RpcDauntlessBurnExecutor::new(engine.node_solana_keypair()));
        let dauntless_balance_checker: Arc<dyn DauntlessBalanceChecker> =
            Arc::new(RpcDauntlessBalanceChecker);
        let (node_bond_pda, node_bond_bump) = find_node_pda(&config.program_id, &node_bytes);
        let http = Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .expect("reqwest client");
        let rpc_http = Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .expect("rpc reqwest client");
        let llama_http = Client::builder()
            .timeout(Duration::from_secs(90))
            .build()
            .expect("llama reqwest client");
        let llama_stream_http = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .read_timeout(Duration::from_secs(90))
            .build()
            .expect("llama stream reqwest client");
        let max_chat = config.max_concurrent_chat.max(1);
        let chat_semaphore = Arc::new(Semaphore::new(max_chat));
        // Reserve at least half of chat slots for paying users when max_concurrent_chat >= 2.
        let demo_max_concurrent = (max_chat / 2).clamp(1, 3);
        let demo_semaphore = Arc::new(Semaphore::new(demo_max_concurrent));
        let chat_queue_timeout = Duration::from_secs(DEFAULT_CHAT_QUEUE_TIMEOUT_SECS);
        let demo_rate_limiter = DemoRateLimiter::new(
            DEMO_RATE_LIMIT_MAX_REQUESTS,
            Duration::from_secs(DEMO_RATE_LIMIT_WINDOW_SECS),
        );
        let started_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let blind_credits = match config.blind_credits_file.clone() {
            Some(path) => crate::blind_credits::BlindCreditPool::open_or_create(path)
                .expect("failed to initialize blind credits ledger file"),
            None => crate::blind_credits::BlindCreditPool::dev_default(),
        };
        Self {
            config,
            engine,
            http,
            rpc_http,
            llama_http,
            llama_stream_http,
            chat_semaphore,
            demo_semaphore,
            chat_queue_timeout,
            demo_rate_limiter,
            network_nodes_cache: RwLock::new(None),
            network_proofs_cache: RwLock::new(None),
            holder_challenges: Mutex::new(HashMap::new()),
            credits,
            blind_credits: Arc::new(blind_credits),
            peers,
            node_address,
            dauntless_payout_ata,
            dauntless_price_oracle,
            sol_usd_price_oracle,
            dauntless_burn_executor,
            dauntless_balance_checker,
            node_bond_pda,
            node_bond_bump,
            started_unix,
            requests_served: AtomicU64::new(0),
        }
    }

    /// Overrides the queue wait timeout on `chat_semaphore` (used by integration tests).
    pub fn with_chat_queue_timeout(mut self, timeout: Duration) -> Self {
        self.chat_queue_timeout = timeout;
        self
    }

    /// Overrides the SPL Token `Burn` executor (used by unit & HTTP integration tests).
    pub fn with_burn_executor(mut self, executor: Arc<dyn DauntlessBurnExecutor>) -> Self {
        self.dauntless_burn_executor = executor;
        self
    }

    /// Overrides the `$DAUNTLESS` price oracle (used by unit & HTTP integration tests).
    pub fn with_dauntless_price_oracle(mut self, oracle: Arc<DauntlessPriceOracle>) -> Self {
        self.dauntless_price_oracle = oracle;
        self
    }

    /// Overrides the SOL/USD price oracle (used by unit & HTTP integration tests).
    pub fn with_sol_usd_price_oracle(mut self, oracle: Arc<SolUsdPriceOracle>) -> Self {
        self.sol_usd_price_oracle = oracle;
        self
    }

    /// Overrides the `$DAUNTLESS` holder balance checker (used by unit & HTTP integration tests).
    pub fn with_dauntless_balance_checker(
        mut self,
        checker: Arc<dyn DauntlessBalanceChecker>,
    ) -> Self {
        self.dauntless_balance_checker = checker;
        self
    }

    pub fn uptime_secs(&self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(self.started_unix);
        now.saturating_sub(self.started_unix)
    }

    pub fn requests_served(&self) -> u64 {
        self.requests_served.load(Ordering::Relaxed)
    }
}

fn build_cors_layer(origins: &[String]) -> CorsLayer {
    let allow_origin = if origins.iter().any(|o| o == "*") {
        AllowOrigin::any()
    } else {
        let parsed: Vec<HeaderValue> = origins
            .iter()
            .filter_map(|o| HeaderValue::from_str(o).ok())
            .collect();
        AllowOrigin::list(parsed)
    };

    CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            HeaderName::from_static(HEADER_VOUCHER),
            HeaderName::from_static(HEADER_BLIND_CREDIT),
        ])
        .expose_headers([
            HeaderName::from_static(HEADER_RECEIPT_SIG),
            HeaderName::from_static(HEADER_SESSION_ID),
            HeaderName::from_static(HEADER_PROGRAM_ID),
            HeaderName::from_static(HEADER_TOKENS_REMAINING),
            HeaderName::from_static(HEADER_BINDING_RECEIPT),
            HeaderName::from_static(HEADER_OUTPUT_HASH),
            HeaderName::from_static(HEADER_WEIGHTS_ROOT),
            HeaderName::from_static(HEADER_NODE_PUBKEY),
        ])
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = build_cors_layer(&state.config.cors_origins);

    Router::new()
        .route("/", get(landing_handler))
        .route("/health", get(health_handler))
        .route("/v1/node-info", get(node_info_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/credits/quote", get(credits_quote_handler))
        .route("/v1/credits/build-tx", post(credits_build_tx_handler))
        .route("/v1/credits/claim", post(credits_claim_handler))
        .route("/v1/credits/holder-challenge", post(credits_holder_challenge_handler))
        .route("/v1/credits/holder-claim", post(credits_holder_claim_handler))
        .route("/v1/credits/balance", get(credits_balance_handler))
        .route("/v1/credits/burns", get(credits_burns_handler))
        .route("/v1/credits/blind-pubkey", get(credits_blind_pubkey_handler))
        .route("/v1/credits/blind-mint", post(credits_blind_mint_handler))
        .route("/v1/credits/blind-settle", post(credits_blind_settle_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route(BATCH_CHAT_ENDPOINT, post(chat_completions_batch_handler))
        .route("/v1/demo/chat", post(demo_chat_handler))
        .route("/v1/network/nodes", get(network_nodes_handler))
        .route(
            "/v1/network/register-endpoint",
            post(network_register_endpoint_handler),
        )
        .route("/v1/network/proofs", get(network_proofs_handler))
        .route("/v1/infer", post(infer_handler))
        .route("/v1/dispute/midpoint", post(dispute_midpoint_handler))
        .route("/v1/dispute/tile-proof", post(dispute_tile_proof_handler))
        .route("/v1/dispute/commitment", post(dispute_commitment_handler))
        .layer(cors)
        .with_state(state)
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    body: Value,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            body: json!({ "error": msg.into() }),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            body: json!({ "error": msg.into() }),
        }
    }

    fn too_many_requests(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::TOO_MANY_REQUESTS,
            body: json!({ "error": msg.into() }),
        }
    }

    fn bad_gateway(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            body: json!({ "error": msg.into() }),
        }
    }

    fn gateway_timeout(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::GATEWAY_TIMEOUT,
            body: json!({ "error": msg.into() }),
        }
    }

    fn service_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            body: json!({ "error": msg.into() }),
        }
    }

    fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            body: json!({ "error": msg.into() }),
        }
    }

    fn conflict(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            body: json!({ "error": msg.into() }),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            body: json!({ "error": msg.into() }),
        }
    }

    fn payment_required(state: &AppState, max_tokens: usize, detail: impl Into<String>) -> Self {
        let required_lamports = (max_tokens as u64).saturating_mul(state.config.lamports_per_token);
        Self {
            status: StatusCode::PAYMENT_REQUIRED,
            body: json!({
                "error": {
                    "message": detail.into(),
                    "type": "payment_required",
                    "code": "payment_required"
                },
                "lamports_per_token": state.config.lamports_per_token,
                "required_lamports": required_lamports,
                "max_tokens": max_tokens,
                "node_pubkey": state.node_address.to_string(),
                "program_id": state.config.program_id.to_string(),
                "node_bond_pda": state.node_bond_pda.to_string(),
                "credits_quote": "/v1/credits/quote",
                "credits_claim": "/v1/credits/claim",
                "credits_balance": "/v1/credits/balance",
                "credits_burns": "/v1/credits/burns",
                "dauntless_payout_ata": state.dauntless_payout_ata.to_string(),
                "min_deposit_lamports": state.config.min_deposit_lamports,
                "accepted_headers": [
                    "Authorization: Bearer <key>",
                    "X-Dauntless-Voucher: <base64-json DAUNTLESS_CC_V01 ChunkVoucher>"
                ],
                "accepted_body_field": "chunk_voucher"
            }),
        }
    }
}

impl From<CreditClaimError> for ApiError {
    fn from(err: CreditClaimError) -> Self {
        match err {
            CreditClaimError::BadRequest(m) => ApiError::bad_request(m),
            CreditClaimError::NotFound(m) => ApiError::not_found(m),
            CreditClaimError::Conflict(m) => ApiError::conflict(m),
            CreditClaimError::ServiceUnavailable(m) => ApiError::service_unavailable(m),
            CreditClaimError::BadGateway(m) => ApiError::bad_gateway(m),
            CreditClaimError::Internal(m) => ApiError::internal(m),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

// ============================================================================
// Payment / Auth Gate
// ============================================================================

struct AuthOutcome {
    voucher_verified: bool,
    voucher_session_id: Option<[u8; 32]>,
    credit_key_hash: Option<String>,
}

struct VerifiedVoucher {
    session_id: [u8; 32],
    cumulative_lamports: u64,
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())?;
    let token = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))?
        .trim();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

fn check_bearer_auth(headers: &HeaderMap, api_keys: &[String]) -> bool {
    if api_keys.is_empty() {
        return false;
    }
    let Some(token) = extract_bearer_token(headers) else {
        return false;
    };
    let token_bytes = token.as_bytes();
    let mut matched = Choice::from(0u8);
    for key in api_keys {
        matched |= token_bytes.ct_eq(key.as_bytes());
    }
    bool::from(matched)
}

fn decode_voucher_header(headers: &HeaderMap) -> Result<Option<ChunkVoucherInput>, String> {
    let Some(val) = headers.get(HEADER_VOUCHER) else {
        return Ok(None);
    };
    let raw = val
        .to_str()
        .map_err(|_| "X-Dauntless-Voucher header is not valid ASCII/UTF-8".to_string())?
        .trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let decoded = general_purpose::STANDARD
        .decode(raw)
        .or_else(|_| general_purpose::STANDARD_NO_PAD.decode(raw))
        .or_else(|_| general_purpose::URL_SAFE.decode(raw))
        .or_else(|_| general_purpose::URL_SAFE_NO_PAD.decode(raw))
        .map_err(|_| "X-Dauntless-Voucher header is not valid base64".to_string())?;
    let parsed: ChunkVoucherInput = serde_json::from_slice(&decoded)
        .map_err(|e| format!("X-Dauntless-Voucher JSON decode failed: {e}"))?;
    Ok(Some(parsed))
}

fn decode_blind_credit_header(
    headers: &HeaderMap,
) -> Result<Option<crate::blind_credits::UnblindedCreditToken>, String> {
    let Some(val) = headers.get(HEADER_BLIND_CREDIT) else {
        return Ok(None);
    };
    let raw = val
        .to_str()
        .map_err(|_| "X-Dauntless-Blind-Credit header is not valid ASCII/UTF-8".to_string())?
        .trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let decoded = general_purpose::STANDARD
        .decode(raw)
        .or_else(|_| general_purpose::STANDARD_NO_PAD.decode(raw))
        .or_else(|_| general_purpose::URL_SAFE.decode(raw))
        .or_else(|_| general_purpose::URL_SAFE_NO_PAD.decode(raw))
        .map_err(|_| "X-Dauntless-Blind-Credit header is not valid base64".to_string())?;
    let parsed: crate::blind_credits::UnblindedCreditToken = serde_json::from_slice(&decoded)
        .map_err(|e| format!("X-Dauntless-Blind-Credit JSON decode failed: {e}"))?;
    Ok(Some(parsed))
}

fn authorize_request(
    state: &AppState,
    headers: &HeaderMap,
    body_voucher: Option<&ChunkVoucherInput>,
    req_session_id: Option<[u8; 32]>,
    req_user_pubkey: Option<[u8; 32]>,
    max_tokens: usize,
) -> Result<AuthOutcome, ApiError> {
    // Check unlinkable Chaumian blind-signed credit header FIRST (zero user/wallet linkability!)
    match decode_blind_credit_header(headers) {
        Ok(Some(token)) => {
            let op_id = state.node_address.to_string();
            match state.blind_credits.redeem_credit(&token, &op_id) {
                Ok((_nullifier, credited_tokens)) => {
                    if credited_tokens < max_tokens as u64 && state.config.require_payment {
                        return Err(ApiError::payment_required(
                            state,
                            max_tokens,
                            format!(
                                "blind credit denomination ({credited_tokens} tokens) below requested max_tokens ({max_tokens})"
                            ),
                        ));
                    }
                    return Ok(AuthOutcome {
                        voucher_verified: false,
                        voucher_session_id: None,
                        credit_key_hash: None,
                    });
                }
                Err(e) => {
                    return Err(ApiError::payment_required(state, max_tokens, e.to_string()));
                }
            }
        }
        Ok(None) => {}
        Err(msg) => {
            return Err(ApiError::payment_required(state, max_tokens, msg));
        }
    }

    let static_bearer_ok = check_bearer_auth(headers, &state.config.api_keys);

    // Check self-serve dynamic `dnt_...` credit keys if not a static key.
    let mut credit_key_hash: Option<String> = None;
    let mut credit_key_exhausted = false;
    if !static_bearer_ok {
        if let Some(token) = extract_bearer_token(headers) {
            if let Some((kh, acc)) = state.credits.lookup_key(token) {
                if acc.tokens_remaining > 0 {
                    credit_key_hash = Some(kh);
                } else {
                    credit_key_exhausted = true;
                }
            }
        }
    }
    let any_bearer_ok = static_bearer_ok || credit_key_hash.is_some();

    let header_voucher = match decode_voucher_header(headers) {
        Ok(v) => v,
        Err(msg) => {
            if state.config.require_payment && !any_bearer_ok {
                return Err(ApiError::payment_required(state, max_tokens, msg));
            }
            return Err(ApiError::bad_request(msg));
        }
    };

    let voucher_candidate = body_voucher.or(header_voucher.as_ref());
    let required_lamports = (max_tokens as u64).saturating_mul(state.config.lamports_per_token);

    if let Some(v_input) = voucher_candidate {
        match verify_incoming_voucher(
            v_input,
            req_session_id,
            &state.engine.node_pubkey_bytes(),
            req_user_pubkey,
        ) {
            Ok(verified) => {
                if static_bearer_ok {
                    return Ok(AuthOutcome {
                        voucher_verified: true,
                        voucher_session_id: Some(verified.session_id),
                        credit_key_hash: None,
                    });
                }
                if verified.cumulative_lamports >= required_lamports {
                    return Ok(AuthOutcome {
                        voucher_verified: true,
                        voucher_session_id: Some(verified.session_id),
                        credit_key_hash: None,
                    });
                }
                if credit_key_hash.is_some() {
                    return Ok(AuthOutcome {
                        voucher_verified: true,
                        voucher_session_id: Some(verified.session_id),
                        credit_key_hash,
                    });
                }
                if state.config.require_payment {
                    return Err(ApiError::payment_required(
                        state,
                        max_tokens,
                        format!(
                            "insufficient chunk_voucher cumulative_lamports: got {}, need >= {} ({} tokens * {} lamports/token)",
                            verified.cumulative_lamports,
                            required_lamports,
                            max_tokens,
                            state.config.lamports_per_token
                        ),
                    ));
                }
                return Ok(AuthOutcome {
                    voucher_verified: true,
                    voucher_session_id: Some(verified.session_id),
                    credit_key_hash: None,
                });
            }
            Err(err_msg) => {
                if state.config.require_payment && !any_bearer_ok {
                    return Err(ApiError::payment_required(state, max_tokens, err_msg));
                }
                return Err(ApiError::bad_request(err_msg));
            }
        }
    }

    if static_bearer_ok {
        return Ok(AuthOutcome {
            voucher_verified: false,
            voucher_session_id: None,
            credit_key_hash: None,
        });
    }

    if credit_key_hash.is_some() {
        return Ok(AuthOutcome {
            voucher_verified: false,
            voucher_session_id: None,
            credit_key_hash,
        });
    }

    if credit_key_exhausted {
        return Err(ApiError::payment_required(
            state,
            max_tokens,
            "API key credit balance exhausted (0 tokens remaining). Top up via GET /v1/credits/quote and POST /v1/credits/claim with your api_key.",
        ));
    }

    if state.config.require_payment {
        return Err(ApiError::payment_required(
            state,
            max_tokens,
            "payment or API key required: supply Authorization: Bearer <key> (mint one with SOL via GET /v1/credits/quote & POST /v1/credits/claim) or a signed DAUNTLESS_CC_V01 ChunkVoucher",
        ));
    }

    Ok(AuthOutcome {
        voucher_verified: false,
        voucher_session_id: None,
        credit_key_hash: None,
    })
}

fn attach_tokens_remaining_header(headers: &mut HeaderMap, tokens_remaining: Option<u64>) {
    if let Some(rem) = tokens_remaining {
        if let Ok(v) = HeaderValue::from_str(&rem.to_string()) {
            headers.insert(HeaderName::from_static(HEADER_TOKENS_REMAINING), v);
        }
    }
}

// ============================================================================
// GET / (Public Landing & Live Status Page)
// ============================================================================

async fn landing_handler(State(state): State<Arc<AppState>>) -> Html<String> {
    Html(render_landing_html(&state))
}

// ============================================================================
// Self-Serve SOL & $DAUNTLESS Credits (/v1/credits/quote, /claim, /balance, /burns)
// ============================================================================

#[derive(Serialize)]
struct DauntlessQuoteInfo {
    mint: &'static str,
    decimals: u8,
    token_program: &'static str,
    payout_owner: String,
    payout_ata: String,
    burn_bps: u16,
    discount_bps: u16,
    lamports_per_dauntless: u64,
    price_source: String,
    tokens_per_1000_dauntless: u64,
    min_deposit_dauntless_raw: u64,
    min_deposit_dauntless_ui: f64,
    instructions: Vec<String>,
}

#[derive(Serialize)]
struct CreditsQuoteResponse {
    payout_pubkey: String,
    node_pubkey: String,
    program_id: String,
    node_bond_pda: String,
    price_lamports_per_token: u64,
    min_deposit_lamports: u64,
    min_deposit_sol: f64,
    min_deposit_tokens: u64,
    tokens_per_sol: u64,
    sol_usd_price: f64,
    sol_usd_price_source: String,
    build_tx_endpoint: &'static str,
    claim_endpoint: &'static str,
    holder_challenge_endpoint: &'static str,
    holder_claim_endpoint: &'static str,
    holder_min_dauntless_ui: u64,
    holder_daily_free_tokens: u64,
    balance_endpoint: &'static str,
    burns_endpoint: &'static str,
    rpc_configured: bool,
    instructions: Vec<String>,
    dauntless: DauntlessQuoteInfo,
}

async fn credits_quote_handler(State(state): State<Arc<AppState>>) -> Json<CreditsQuoteResponse> {
    let price = state.config.lamports_per_token.max(1);
    let min_lamports = state.config.min_deposit_lamports;
    let min_sol = min_lamports as f64 / 1e9;
    let min_tokens = min_lamports / price;
    let tokens_per_sol = 1_000_000_000u64 / price;
    let payout = state.node_address.to_string();
    let payout_ata = state.dauntless_payout_ata.to_string();

    let (dauntless_price, sol_usd_quote) = tokio::join!(
        state
            .dauntless_price_oracle
            .quote_lamports_per_unit(&state.http),
        state.sol_usd_price_oracle.quote_sol_usd(&state.http),
    );
    let lpd = dauntless_price.lamports_per_dauntless;
    let min_dauntless_raw = compute_min_deposit_dauntless_raw(min_lamports, lpd);
    let min_dauntless_ui = dauntless_raw_to_ui(min_dauntless_raw);
    let tokens_per_1000 =
        compute_tokens_per_1000_dauntless(lpd, price, DAUNTLESS_DISCOUNT_BPS);

    let dauntless = DauntlessQuoteInfo {
        mint: DAUNTLESS_MINT,
        decimals: DAUNTLESS_DECIMALS,
        token_program: SPL_TOKEN_PROGRAM_ID,
        payout_owner: payout.clone(),
        payout_ata: payout_ata.clone(),
        burn_bps: DAUNTLESS_BURN_BPS,
        discount_bps: DAUNTLESS_DISCOUNT_BPS,
        lamports_per_dauntless: lpd,
        price_source: dauntless_price.source,
        tokens_per_1000_dauntless: tokens_per_1000,
        min_deposit_dauntless_raw: min_dauntless_raw,
        min_deposit_dauntless_ui: min_dauntless_ui,
        instructions: vec![
            format!(
                "1. Send at least {min_dauntless_ui:.2} $DAUNTLESS (mint {DAUNTLESS_MINT}) to the node's SPL Associated Token Account {payout_ata} (owner {payout})."
            ),
            format!(
                "2. Paying in $DAUNTLESS gives 20% off vs SOL (1.25x compute tokens: ~{tokens_per_1000} tokens per 1,000 $DAUNTLESS), and 30% of every $DAUNTLESS deposit is permanently burned on-chain via SPL Token Burn."
            ),
            "3. Wait for confirmation (~1s), then POST {\"tx_signature\": \"<solana_tx_sig>\"} to /v1/credits/claim to execute the 30% burn on-chain and receive your dnt_... API key + burn_tx_signature receipt.".to_string(),
        ],
    };

    Json(CreditsQuoteResponse {
        payout_pubkey: payout.clone(),
        node_pubkey: payout.clone(),
        program_id: state.config.program_id.to_string(),
        node_bond_pda: state.node_bond_pda.to_string(),
        price_lamports_per_token: price,
        min_deposit_lamports: min_lamports,
        min_deposit_sol: min_sol,
        min_deposit_tokens: min_tokens,
        tokens_per_sol,
        sol_usd_price: sol_usd_quote.price_usd,
        sol_usd_price_source: sol_usd_quote.source,
        build_tx_endpoint: "/v1/credits/build-tx",
        claim_endpoint: "/v1/credits/claim",
        holder_challenge_endpoint: "/v1/credits/holder-challenge",
        holder_claim_endpoint: "/v1/credits/holder-claim",
        holder_min_dauntless_ui: HOLDER_MIN_DAUNTLESS_UI,
        holder_daily_free_tokens: HOLDER_DAILY_FREE_TOKENS,
        balance_endpoint: "/v1/credits/balance",
        burns_endpoint: "/v1/credits/burns",
        rpc_configured: state.config.rpc_url.is_some(),
        instructions: vec![
            format!(
                "1. Send at least {min_sol:.4} SOL ({min_lamports} lamports = {min_tokens} tokens) of native SOL to {payout} on Solana — OR pay in $DAUNTLESS (20% off, 30% burned on-chain) to ATA {payout_ata}."
            ),
            "2. Wait for confirmation (~1s), then POST {\"tx_signature\": \"<solana_tx_sig>\"} to /v1/credits/claim (optionally include \"api_key\": \"dnt_...\" to top up an existing key).".to_string(),
            "3. Pass the returned api_key as Authorization: Bearer dnt_... to /v1/chat/completions or /v1/infer.".to_string(),
        ],
        dauntless,
    })
}

#[derive(Deserialize)]
struct CreditsBuildTxRequest {
    payer: String,
    asset: String,
    #[serde(default)]
    amount_usd: Option<f64>,
    #[serde(default)]
    amount_lamports: Option<u64>,
    #[serde(default)]
    amount_dauntless_ui: Option<f64>,
}

#[derive(Serialize)]
struct CreditsBuildTxResponse {
    tx_base64: String,
    message_base64: String,
    blockhash: String,
    asset: String,
    payer: String,
    recipient: String,
    amount_raw: String,
    amount_display: String,
    estimated_tokens: u64,
    estimated_burn_ui: f64,
    burn_bps: u16,
    discount_bps: u16,
    sol_usd_price: f64,
    lamports_per_dauntless: u64,
    payout_ata_created_in_tx: bool,
}

async fn credits_build_tx_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreditsBuildTxRequest>,
) -> Result<Json<CreditsBuildTxResponse>, ApiError> {
    let payer_str = req.payer.trim();
    let payer = Address::from_str(payer_str)
        .map_err(|_| ApiError::bad_request("invalid payer Solana base58 pubkey"))?;

    let asset = req.asset.trim().to_ascii_uppercase();
    if asset != "SOL" && asset != "DAUNTLESS" {
        return Err(ApiError::bad_request(
            "asset must be \"SOL\" or \"DAUNTLESS\"",
        ));
    }

    let rpc_url = state.config.rpc_url.as_deref().ok_or_else(|| {
        ApiError::service_unavailable(
            "Solana RPC is not configured on this node; transaction building unavailable",
        )
    })?;

    let price_lamports_per_token = state.config.lamports_per_token.max(1);
    let min_deposit_lamports = state.config.min_deposit_lamports;

    let (sol_usd_quote, dauntless_price, bh_res) = tokio::join!(
        state.sol_usd_price_oracle.quote_sol_usd(&state.http),
        state
            .dauntless_price_oracle
            .quote_lamports_per_unit(&state.http),
        fetch_latest_blockhash(&state.rpc_http, rpc_url),
    );
    let blockhash = bh_res
        .map_err(|e| ApiError::bad_gateway(format!("failed to fetch recent blockhash: {e}")))?;
    let sol_usd = sol_usd_quote.price_usd;
    let lpd = dauntless_price.lamports_per_dauntless.max(1);

    if asset == "SOL" {
        let lamports = if let Some(override_lamports) = req.amount_lamports {
            override_lamports
        } else if let Some(usd) = req.amount_usd {
            if !usd.is_finite() || usd <= 0.0 || usd > 1_000_000.0 {
                return Err(ApiError::bad_request(
                    "amount_usd must be a finite number between 0 and 1,000,000",
                ));
            }
            ((usd / sol_usd) * 1e9).round() as u64
        } else {
            return Err(ApiError::bad_request(
                "provide amount_usd or amount_lamports for SOL payment",
            ));
        };

        if lamports < min_deposit_lamports {
            return Err(ApiError::bad_request(format!(
                "SOL amount too small: {lamports} lamports ({:.6} SOL), minimum deposit is {min_deposit_lamports} lamports ({:.4} SOL)",
                lamports as f64 / 1e9,
                min_deposit_lamports as f64 / 1e9,
            )));
        }

        let estimated_tokens = lamports / price_lamports_per_token;
        if estimated_tokens == 0 {
            return Err(ApiError::bad_request(
                "SOL deposit is below 1 compute token at current pricing",
            ));
        }

        let ix = ix_system_transfer(payer, state.node_address, lamports);
        let built = build_unsigned_legacy_tx(&payer, &[ix], blockhash)
            .map_err(|e| ApiError::internal(format!("failed to build SOL transaction: {e}")))?;

        let sol_ui = lamports as f64 / 1e9;
        return Ok(Json(CreditsBuildTxResponse {
            tx_base64: built.tx_base64,
            message_base64: built.message_base64,
            blockhash: blockhash.to_string(),
            asset: "SOL".to_string(),
            payer: payer.to_string(),
            recipient: state.node_address.to_string(),
            amount_raw: lamports.to_string(),
            amount_display: format!("{sol_ui:.6} SOL"),
            estimated_tokens,
            estimated_burn_ui: 0.0,
            burn_bps: 0,
            discount_bps: 0,
            sol_usd_price: sol_usd,
            lamports_per_dauntless: lpd,
            payout_ata_created_in_tx: false,
        }));
    }

    // DAUNTLESS SPL Token path
    let amount_raw = if let Some(ui) = req.amount_dauntless_ui {
        if !ui.is_finite() || ui <= 0.0 || ui > 1e12 {
            return Err(ApiError::bad_request(
                "amount_dauntless_ui must be a finite positive number",
            ));
        }
        (ui * DAUNTLESS_RAW_PER_UNIT as f64).round() as u64
    } else if let Some(override_lamports) = req.amount_lamports {
        if override_lamports == 0 {
            return Err(ApiError::bad_request(
                "amount_lamports must be greater than zero",
            ));
        }
        ((u128::from(override_lamports) * u128::from(DAUNTLESS_RAW_PER_UNIT))
            .div_ceil(u128::from(lpd)))
        .min(u128::from(u64::MAX)) as u64
    } else if let Some(usd) = req.amount_usd {
        if !usd.is_finite() || usd <= 0.0 || usd > 1_000_000.0 {
            return Err(ApiError::bad_request(
                "amount_usd must be a finite number between 0 and 1,000,000",
            ));
        }
        let usd_lamports = ((usd / sol_usd) * 1e9).round() as u64;
        ((u128::from(usd_lamports) * u128::from(DAUNTLESS_RAW_PER_UNIT))
            .div_ceil(u128::from(lpd)))
        .min(u128::from(u64::MAX)) as u64
    } else {
        return Err(ApiError::bad_request(
            "provide amount_usd, amount_dauntless_ui, or amount_lamports for DAUNTLESS payment",
        ));
    };

    let min_dauntless_raw = compute_min_deposit_dauntless_raw(min_deposit_lamports, lpd);
    if amount_raw < min_dauntless_raw {
        return Err(ApiError::bad_request(format!(
            "$DAUNTLESS amount too small: {:.2} $DAUNTLESS ({amount_raw} raw), minimum deposit is {:.2} $DAUNTLESS ({min_dauntless_raw} raw)",
            dauntless_raw_to_ui(amount_raw),
            dauntless_raw_to_ui(min_dauntless_raw),
        )));
    }

    let burn_raw = compute_dauntless_burn_raw(amount_raw, DAUNTLESS_BURN_BPS);
    if burn_raw == 0 {
        return Err(ApiError::bad_request(
            "$DAUNTLESS amount too small for non-zero 30% on-chain burn",
        ));
    }

    let (estimated_tokens, _) = compute_dauntless_tokens(
        amount_raw,
        lpd,
        price_lamports_per_token,
        DAUNTLESS_DISCOUNT_BPS,
    );
    if estimated_tokens == 0 {
        return Err(ApiError::bad_request(
            "$DAUNTLESS amount is below 1 compute token at current pricing",
        ));
    }

    let mint = dauntless_mint_address();
    let (payer_ata, _) = derive_associated_token_address(&payer, &mint);
    let payout_ata = state.dauntless_payout_ata;

    let payout_ata_exists = fetch_account_exists(&state.rpc_http, rpc_url, &payout_ata)
        .await
        .map_err(|e| {
            ApiError::bad_gateway(format!(
                "failed to check node payout ATA existence on Solana RPC: {e}"
            ))
        })?;

    let mut ixs = Vec::with_capacity(2);
    if !payout_ata_exists {
        ixs.push(ix_create_associated_token_account_idempotent(
            payer,
            payout_ata,
            state.node_address,
            mint,
        ));
    }
    ixs.push(ix_spl_token_transfer_checked(
        payer_ata,
        mint,
        payout_ata,
        payer,
        amount_raw,
        DAUNTLESS_DECIMALS,
    ));

    let built = build_unsigned_legacy_tx(&payer, &ixs, blockhash)
        .map_err(|e| ApiError::internal(format!("failed to build DAUNTLESS transaction: {e}")))?;

    let amount_ui = dauntless_raw_to_ui(amount_raw);
    let burn_ui = (dauntless_raw_to_ui(burn_raw) * 100.0).round() / 100.0;

    Ok(Json(CreditsBuildTxResponse {
        tx_base64: built.tx_base64,
        message_base64: built.message_base64,
        blockhash: blockhash.to_string(),
        asset: "DAUNTLESS".to_string(),
        payer: payer.to_string(),
        recipient: payout_ata.to_string(),
        amount_raw: amount_raw.to_string(),
        amount_display: format!("{amount_ui:.2} $DAUNTLESS"),
        estimated_tokens,
        estimated_burn_ui: burn_ui,
        burn_bps: DAUNTLESS_BURN_BPS,
        discount_bps: DAUNTLESS_DISCOUNT_BPS,
        sol_usd_price: sol_usd,
        lamports_per_dauntless: lpd,
        payout_ata_created_in_tx: !payout_ata_exists,
    }))
}

#[derive(Deserialize)]
struct HolderChallengeRequest {
    wallet: String,
}

#[derive(Serialize)]
struct HolderChallengeResponse {
    nonce: String,
    message: String,
    expires_at_unix: u64,
    min_hold_dauntless: u64,
    daily_free_tokens: u64,
}

async fn credits_holder_challenge_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HolderChallengeRequest>,
) -> Result<Json<HolderChallengeResponse>, ApiError> {
    let wallet_addr = Address::from_str(req.wallet.trim())
        .map_err(|_| ApiError::bad_request("invalid wallet Solana base58 pubkey"))?;
    let canonical_wallet = wallet_addr.to_string();

    let mut nonce_bytes = [0u8; 16];
    rand::thread_rng().fill_bytes(&mut nonce_bytes);
    let nonce = hex::encode(nonce_bytes);

    let now = now_unix_secs();
    let expires_at_unix = now.saturating_add(HOLDER_CHALLENGE_TTL_SECS);
    let message = format!(
        "Dauntless Compute Free Holder Key\nWallet: {canonical_wallet}\nNonce: {nonce}\nExpires: {expires_at_unix}\nClaim: {HOLDER_DAILY_FREE_TOKENS} free compute tokens/24h (requires >= {HOLDER_MIN_DAUNTLESS_UI} $DAUNTLESS)"
    );

    {
        let mut map = state
            .holder_challenges
            .lock()
            .expect("holder_challenges mutex poisoned");
        map.retain(|_, v| v.expires_at_unix > now);
        if map.len() >= HOLDER_CHALLENGE_MAX_ENTRIES {
            // Evict oldest expiring entry to bound memory safely.
            if let Some(oldest_k) = map
                .iter()
                .min_by_key(|(_, v)| v.expires_at_unix)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_k);
            }
        }
        map.insert(
            nonce.clone(),
            HolderChallengeEntry {
                wallet: canonical_wallet,
                message: message.clone(),
                expires_at_unix,
            },
        );
    }

    Ok(Json(HolderChallengeResponse {
        nonce,
        message,
        expires_at_unix,
        min_hold_dauntless: HOLDER_MIN_DAUNTLESS_UI,
        daily_free_tokens: HOLDER_DAILY_FREE_TOKENS,
    }))
}

#[derive(Deserialize)]
struct HolderClaimRequest {
    wallet: String,
    nonce: String,
    #[serde(default)]
    signature_base64: Option<String>,
    #[serde(default)]
    signature_base58: Option<String>,
    #[serde(default)]
    signature: Option<String>,
    #[serde(default)]
    api_key: Option<String>,
}

fn verify_ed25519_holder_signature(
    verifying_key: &VerifyingKey,
    message: &[u8],
    sig_str: &str,
) -> bool {
    let trimmed = sig_str.trim();
    if trimmed.is_empty() {
        return false;
    }

    let mut candidates: Vec<[u8; 64]> = Vec::with_capacity(2);
    for bytes in [
        general_purpose::STANDARD.decode(trimmed),
        general_purpose::STANDARD_NO_PAD.decode(trimmed),
        general_purpose::URL_SAFE.decode(trimmed),
        general_purpose::URL_SAFE_NO_PAD.decode(trimmed),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(arr) = <[u8; 64]>::try_from(bytes.as_slice()) {
            if !candidates.contains(&arr) {
                candidates.push(arr);
            }
            break;
        }
    }
    if let Ok(bytes) = bs58::decode(trimmed).into_vec() {
        if let Ok(arr) = <[u8; 64]>::try_from(bytes.as_slice()) {
            if !candidates.contains(&arr) {
                candidates.push(arr);
            }
        }
    }

    for arr in candidates {
        let sig = DalekSignature::from_bytes(&arr);
        if verifying_key.verify_strict(message, &sig).is_ok() {
            return true;
        }
    }
    false
}

async fn credits_holder_claim_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<HolderClaimRequest>,
) -> Result<Json<crate::credits::HolderClaimOutcome>, ApiError> {
    let wallet_addr = Address::from_str(req.wallet.trim())
        .map_err(|_| ApiError::bad_request("invalid wallet Solana base58 pubkey"))?;
    let canonical_wallet = wallet_addr.to_string();
    let nonce_trimmed = req.nonce.trim();
    if nonce_trimmed.is_empty() {
        return Err(ApiError::bad_request("nonce must not be empty"));
    }

    let now = now_unix_secs();
    let challenge = {
        let mut map = state
            .holder_challenges
            .lock()
            .expect("holder_challenges mutex poisoned");
        map.retain(|_, v| v.expires_at_unix > now);
        map.remove(nonce_trimmed)
    };

    let Some(entry) = challenge else {
        return Err(ApiError::bad_request(
            "unknown, expired, or already-used challenge nonce; request a new challenge",
        ));
    };
    if entry.expires_at_unix <= now {
        return Err(ApiError::bad_request(
            "challenge nonce has expired; request a new challenge",
        ));
    }
    if entry.wallet != canonical_wallet {
        return Err(ApiError::bad_request(
            "wallet does not match challenge nonce",
        ));
    }

    let verifying_key = VerifyingKey::from_bytes(wallet_addr.as_array())
        .map_err(|_| ApiError::bad_request("wallet pubkey is not a valid Ed25519 verifying key"))?;

    let sig_raw = req
        .signature_base64
        .as_deref()
        .or(req.signature_base58.as_deref())
        .or(req.signature.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ApiError::unauthorized("missing signature_base64 (or base58 signature)")
        })?;

    if !verify_ed25519_holder_signature(&verifying_key, entry.message.as_bytes(), sig_raw) {
        return Err(ApiError::unauthorized(
            "invalid Ed25519 signature over holder challenge message",
        ));
    }

    let mint = dauntless_mint_address();
    let balance_raw = state
        .dauntless_balance_checker
        .fetch_token_balance_raw(
            &state.rpc_http,
            state.config.rpc_url.as_deref(),
            &wallet_addr,
            &mint,
        )
        .await
        .map_err(|e| {
            let msg = e.to_string();
            if state.config.rpc_url.is_none() && msg.contains("not configured") {
                ApiError::service_unavailable(
                    "Solana RPC is not configured on this node; holder verification unavailable",
                )
            } else {
                ApiError::bad_gateway(format!(
                    "failed to query $DAUNTLESS token balance on Solana RPC: {msg}"
                ))
            }
        })?;

    if balance_raw < HOLDER_MIN_DAUNTLESS_RAW {
        let held_ui = dauntless_raw_to_ui(balance_raw);
        return Err(ApiError {
            status: StatusCode::FORBIDDEN,
            body: json!({
                "error": format!(
                    "Insufficient $DAUNTLESS balance: wallet holds {held_ui:.2} $DAUNTLESS, requires at least {HOLDER_MIN_DAUNTLESS_UI} $DAUNTLESS"
                ),
                "wallet": canonical_wallet,
                "dauntless_balance_raw": balance_raw,
                "dauntless_balance_ui": held_ui,
                "required_dauntless_ui": HOLDER_MIN_DAUNTLESS_UI,
                "required_dauntless_raw": HOLDER_MIN_DAUNTLESS_RAW,
            }),
        });
    }

    let outcome = state
        .credits
        .claim_holder_tokens(&canonical_wallet, balance_raw, req.api_key.as_deref())
        .map_err(|err| match err {
            HolderClaimError::TooManyRequests {
                retry_after_secs,
                next_refresh_unix,
            } => ApiError {
                status: StatusCode::TOO_MANY_REQUESTS,
                body: json!({
                    "error": format!(
                        "Holder daily allowance already claimed within the last 24h; retry in {retry_after_secs}s"
                    ),
                    "retry_after_secs": retry_after_secs,
                    "next_refresh_unix": next_refresh_unix,
                }),
            },
            HolderClaimError::NotFound(m) => ApiError::not_found(m),
            HolderClaimError::Internal(m) => ApiError::internal(m),
        })?;

    info!(
        wallet = %outcome.wallet,
        dauntless_balance_raw = outcome.dauntless_balance_raw,
        tokens_added = outcome.tokens_added,
        tokens_remaining = outcome.tokens_remaining,
        next_refresh_unix = outcome.next_refresh_unix,
        "issued free daily $DAUNTLESS holder compute tokens"
    );

    Ok(Json(outcome))
}

#[derive(Deserialize)]
struct CreditsClaimRequest {
    tx_signature: String,
    #[serde(default)]
    api_key: Option<String>,
}

async fn credits_claim_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreditsClaimRequest>,
) -> Result<Json<crate::credits::CreditClaimOutcome>, ApiError> {
    let payout_pubkey = state.node_address.to_string();
    let dauntless_price = state
        .dauntless_price_oracle
        .quote_lamports_per_unit(&state.http)
        .await;

    let outcome = state
        .credits
        .claim_deposit(
            &state.rpc_http,
            state.config.rpc_url.as_deref(),
            &payout_pubkey,
            &state.dauntless_payout_ata,
            &req.tx_signature,
            req.api_key.as_deref(),
            state.config.lamports_per_token,
            state.config.min_deposit_lamports,
            dauntless_price.lamports_per_dauntless,
            state.dauntless_burn_executor.as_ref(),
        )
        .await?;

    info!(
        payment_asset = %outcome.payment_asset,
        tx_signature = %outcome.tx_signature,
        burn_tx_signature = outcome.burn_tx_signature.as_deref().unwrap_or(""),
        lamports_received = outcome.lamports_received,
        dauntless_received_raw = outcome.dauntless_received_raw.unwrap_or(0),
        dauntless_burned_raw = outcome.dauntless_burned_raw.unwrap_or(0),
        tokens_added = outcome.tokens_added,
        tokens_remaining = outcome.tokens_remaining,
        top_up = req.api_key.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false),
        "credited self-serve compute deposit"
    );

    Ok(Json(outcome))
}

async fn credits_burns_handler(State(state): State<Arc<AppState>>) -> Json<BurnsSummaryResponse> {
    Json(state.credits.burns_summary())
}

#[derive(Serialize)]
struct BlindPubkeyResponse {
    public_key: crate::blind_credits::BlindMintPublicKey,
    accounting: crate::blind_credits::BlindPoolAccounting,
    scope_note: &'static str,
}

async fn credits_blind_pubkey_handler(
    State(state): State<Arc<AppState>>,
) -> Json<BlindPubkeyResponse> {
    Json(BlindPubkeyResponse {
        public_key: state.blind_credits.public_key(),
        accounting: state.blind_credits.accounting(),
        scope_note: "Chaumian RSA blind-signed credits hide user identity across mint and node redemption (anti-profiling). Local/gateway pool active on branch; Solana blind vault settlement is on the Production Roadmap.",
    })
}

#[derive(Deserialize)]
struct BlindMintRequest {
    blinded_message_hex: String,
}

#[derive(Serialize)]
struct BlindMintResponse {
    blind_signature_hex: String,
    denomination_tokens: u64,
    accounting: crate::blind_credits::BlindPoolAccounting,
}

async fn credits_blind_mint_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<BlindMintRequest>,
) -> Result<Json<BlindMintResponse>, ApiError> {
    let denom = state.blind_credits.public_key().denomination_tokens;
    let static_ok = check_bearer_auth(&headers, &state.config.api_keys);
    let mut credit_kh: Option<String> = None;
    if !static_ok {
        if let Some(tok) = extract_bearer_token(&headers) {
            if let Some((kh, acc)) = state.credits.lookup_key(tok) {
                if acc.tokens_remaining >= denom {
                    credit_kh = Some(kh);
                } else {
                    return Err(ApiError::payment_required(
                        &state,
                        denom as usize,
                        format!(
                            "insufficient prepaid credit balance ({}) to mint {denom}-token blind credit",
                            acc.tokens_remaining
                        ),
                    ));
                }
            }
        }
    }
    if state.config.require_payment && !static_ok && credit_kh.is_none() {
        return Err(ApiError::payment_required(
            &state,
            denom as usize,
            "prepaid Bearer API key required to mint unlinkable blind credits",
        ));
    }

    let (blind_signature_hex, denomination_tokens) = state
        .blind_credits
        .mint_blind_credit(&req.blinded_message_hex)
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    if let Some(kh) = credit_kh {
        let _ = state.credits.deduct_tokens(&kh, denomination_tokens);
    }

    Ok(Json(BlindMintResponse {
        blind_signature_hex,
        denomination_tokens,
        accounting: state.blind_credits.accounting(),
    }))
}

#[derive(Deserialize)]
struct BlindSettleRequest {
    #[serde(default)]
    operator_id: Option<String>,
}

async fn credits_blind_settle_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<BlindSettleRequest>,
) -> Json<crate::blind_credits::OperatorSettlementReceipt> {
    let op = req
        .operator_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| state.node_address.to_string());
    Json(state.blind_credits.settle_operator_batch(&op))
}

async fn credits_balance_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<crate::credits::CreditBalanceView>, ApiError> {
    let token = extract_bearer_token(&headers).ok_or_else(|| {
        ApiError::unauthorized("missing Authorization: Bearer dnt_... header")
    })?;
    let view = state
        .credits
        .balance_for_key(token)
        .ok_or_else(|| ApiError::unauthorized("unknown or invalid credit API key"))?;
    Ok(Json(view))
}

fn attach_binding_receipt_headers(
    headers: &mut HeaderMap,
    binding: &crate::binding_receipt::BindingReceipt,
) {
    if let Ok(json_bytes) = serde_json::to_vec(binding) {
        let b64 = general_purpose::STANDARD.encode(json_bytes);
        if let Ok(v) = HeaderValue::from_str(&b64) {
            headers.insert(HeaderName::from_static(HEADER_BINDING_RECEIPT), v);
        }
    }
    if let Ok(v) = HeaderValue::from_str(&binding.output_hash) {
        headers.insert(HeaderName::from_static(HEADER_OUTPUT_HASH), v);
    }
    if let Ok(v) = HeaderValue::from_str(&binding.weights_root) {
        headers.insert(HeaderName::from_static(HEADER_WEIGHTS_ROOT), v);
    }
    if let Ok(v) = HeaderValue::from_str(&binding.node_pubkey) {
        headers.insert(HeaderName::from_static(HEADER_NODE_PUBKEY), v);
    }
}

fn attach_receipt_headers(
    headers: &mut HeaderMap,
    receipt_sig_hex: &str,
    session_id_hex: &str,
    program_id: &Address,
) {
    if let Ok(v) = HeaderValue::from_str(receipt_sig_hex) {
        headers.insert(HeaderName::from_static(HEADER_RECEIPT_SIG), v);
    }
    if let Ok(v) = HeaderValue::from_str(session_id_hex) {
        headers.insert(HeaderName::from_static(HEADER_SESSION_ID), v);
    }
    if let Ok(v) = HeaderValue::from_str(&program_id.to_string()) {
        headers.insert(HeaderName::from_static(HEADER_PROGRAM_ID), v);
    }
}

// ============================================================================
// GET /health
// ============================================================================

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    node_name: String,
    node_pubkey: String,
    program_id: String,
    node_bond_pda: String,
    gpu: GpuStatus,
    active_model: String,
    uptime_secs: u64,
    requests_served: u64,
    active_sessions: usize,
    bond_status: BondStatusSummary,
    llama_upstream_configured: bool,
    payment_gate_enabled: bool,
    max_concurrent_chat: usize,
    batch_endpoint: &'static str,
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let bond_status = match &state.config.rpc_url {
        Some(rpc) => match fetch_node_bond_status(
            &state.http,
            rpc,
            &state.config.program_id,
            state.node_address.as_array(),
        )
        .await
        {
            Ok(s) => s,
            Err(_) => BondStatusSummary {
                source: "onchain-unreachable".to_string(),
                ..BondStatusSummary::unconfigured()
            },
        },
        None => BondStatusSummary::unconfigured(),
    };

    Json(HealthResponse {
        status: "ok",
        node_name: state.config.node_name.clone(),
        node_pubkey: state.node_address.to_string(),
        program_id: state.config.program_id.to_string(),
        node_bond_pda: state.node_bond_pda.to_string(),
        gpu: state.engine.gpu_status().clone(),
        active_model: state.config.llama_model_name.clone(),
        uptime_secs: state.uptime_secs(),
        requests_served: state.requests_served(),
        active_sessions: state.engine.active_sessions(),
        bond_status,
        llama_upstream_configured: state.config.llama_server.is_some(),
        payment_gate_enabled: state.config.require_payment,
        max_concurrent_chat: state.config.max_concurrent_chat,
        batch_endpoint: BATCH_CHAT_ENDPOINT,
    })
}

// ============================================================================
// GET /v1/node-info
// ============================================================================

#[derive(Serialize)]
struct PricingInfo {
    lamports_per_token: u64,
    min_chunk_tokens: u32,
    max_chunk_tokens: u32,
    min_protocol_fee_bps: u16,
    max_protocol_fee_bps: u16,
    watchtower_lottery_bps: u16,
}

#[derive(Serialize)]
struct CourtParamsInfo {
    min_node_bond_lamports: u64,
    bisection_rounds: u8,
    bisection_timeout_slots: u64,
    unbond_cooldown_slots: u64,
}

#[derive(Serialize)]
struct NodeInfoResponse {
    node_name: String,
    node_pubkey: String,
    node_pubkey_hex: String,
    program_id: String,
    node_bond_pda: String,
    node_bond_bump: u8,
    supported_models: Vec<ModelInfo>,
    pricing: PricingInfo,
    court_params: CourtParamsInfo,
    backend: String,
    llama_upstream_configured: bool,
    payment_gate_enabled: bool,
}

async fn node_info_handler(State(state): State<Arc<AppState>>) -> Json<NodeInfoResponse> {
    Json(NodeInfoResponse {
        node_name: state.config.node_name.clone(),
        node_pubkey: state.node_address.to_string(),
        node_pubkey_hex: hex::encode(state.engine.node_pubkey_bytes()),
        program_id: state.config.program_id.to_string(),
        node_bond_pda: state.node_bond_pda.to_string(),
        node_bond_bump: state.node_bond_bump,
        supported_models: state.engine.supported_models(),
        pricing: PricingInfo {
            lamports_per_token: state.config.lamports_per_token,
            min_chunk_tokens: MIN_CHUNK_TOKENS,
            max_chunk_tokens: MAX_CHUNK_TOKENS,
            min_protocol_fee_bps: MIN_PROTOCOL_FEE_BPS,
            max_protocol_fee_bps: MAX_PROTOCOL_FEE_BPS,
            watchtower_lottery_bps: WATCHTOWER_LOTTERY_BPS,
        },
        court_params: CourtParamsInfo {
            min_node_bond_lamports: MIN_NODE_BOND_LAMPORTS,
            bisection_rounds: BISECTION_TOTAL_ROUNDS,
            bisection_timeout_slots: BISECTION_TIMEOUT_SLOTS,
            unbond_cooldown_slots: UNBOND_COOLDOWN_SLOTS,
        },
        backend: state.engine.backend_name().to_string(),
        llama_upstream_configured: state.config.llama_server.is_some(),
        payment_gate_enabled: state.config.require_payment,
    })
}

// ============================================================================
// GET /v1/models
// ============================================================================

#[derive(Serialize)]
struct OpenAiModelItem {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
    quantization: String,
    verifiable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    court_model_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_weight_root_hex: Option<String>,
}

#[derive(Serialize)]
struct OpenAiModelsResponse {
    object: &'static str,
    data: Vec<OpenAiModelItem>,
}

async fn models_handler(State(state): State<Arc<AppState>>) -> Json<OpenAiModelsResponse> {
    let mut data = Vec::new();
    if state.config.llama_server.is_some() {
        data.push(OpenAiModelItem {
            id: state.config.llama_model_name.clone(),
            object: "model",
            created: state.started_unix,
            owned_by: "dauntless-compute",
            quantization: "Q4_K_M".to_string(),
            verifiable: true,
            court_model_id: Some(CHAT_COMMITMENT_MODEL_ID),
            model_weight_root_hex: state
                .engine
                .get_model(CHAT_COMMITMENT_MODEL_ID)
                .map(|m| m.info.model_weight_root_hex.clone()),
        });
    }
    for m in state.engine.supported_models() {
        data.push(OpenAiModelItem {
            id: m.name,
            object: "model",
            created: state.started_unix,
            owned_by: "dauntless-compute",
            quantization: m.quantization,
            verifiable: true,
            court_model_id: Some(m.model_id),
            model_weight_root_hex: Some(m.model_weight_root_hex),
        });
    }

    Json(OpenAiModelsResponse {
        object: "list",
        data,
    })
}

// ============================================================================
// POST /v1/chat/completions & POST /v1/chat/completions/batch
// ============================================================================

#[derive(Deserialize, Serialize, Clone)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    kv_checkpoint_hash: Option<String>,
    #[serde(default)]
    prev_receipt_hash: Option<String>,
    #[serde(default)]
    user_pubkey: Option<String>,
    #[serde(default)]
    chunk_voucher: Option<ChunkVoucherInput>,
    /// Explicitly rejected: nodes must NEVER accept a server-side `verify` flag.
    #[serde(default)]
    verify: Option<Value>,
}

#[derive(Deserialize)]
struct ChatCompletionsBatchRequest {
    requests: Vec<ChatCompletionsRequest>,
    #[serde(default)]
    chunk_voucher: Option<ChunkVoucherInput>,
}

struct PreparedChatItem {
    upstream_model: String,
    messages: Vec<ChatMessage>,
    clamped_max_tokens: usize,
    temperature: Option<f64>,
    top_p: Option<f64>,
    seed: Option<u64>,
    chat_template_kwargs: Option<Value>,
    session_id: [u8; 32],
    kv_checkpoint_hash: [u8; 32],
    prev_receipt_hash: [u8; 32],
}

struct CompletedChatItem {
    completion_json: Value,
    binding_receipt: crate::binding_receipt::BindingReceipt,
    session_id: [u8; 32],
    session_id_hex: String,
    receipt_sig_hex: String,
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
}

fn random_session_id() -> [u8; 32] {
    let mut buf = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut buf);
    buf
}

fn clamp_chat_max_tokens(
    requested: Option<usize>,
    max_chat_tokens: usize,
) -> Result<usize, ApiError> {
    match requested {
        Some(0) => Err(ApiError::bad_request("max_tokens must be >= 1")),
        Some(n) => Ok(n.min(max_chat_tokens.max(1))),
        None => Ok(DEFAULT_CHAT_REQUEST_MAX_TOKENS.min(max_chat_tokens.max(1))),
    }
}

struct MpscBytesStream {
    rx: tokio::sync::mpsc::Receiver<Result<Bytes, Infallible>>,
}

impl MpscBytesStream {
    fn new(rx: tokio::sync::mpsc::Receiver<Result<Bytes, Infallible>>) -> Self {
        Self { rx }
    }
}

impl Stream for MpscBytesStream {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_binding_dauntless_receipt_json(
    state: &AppState,
    session_id: &[u8; 32],
    _prompt_hash: &[u8; 32],
    output_hash: &[u8; 32],
    commitment_seed: &[u8; 32],
    binding: &crate::binding_receipt::BindingReceipt,
    voucher_verified: bool,
) -> (String, String, Value) {
    let session_id_hex = hex::encode(session_id);
    let receipt_sig_hex = binding.signature.clone();

    let receipt = json!({
        "version": binding.version,
        "model_id": binding.model_id,
        "weights_root": binding.weights_root,
        "prompt_hash": binding.prompt_hash,
        "output_hash": binding.output_hash,
        "kv_checkpoint_hash": binding.kv_checkpoint_hash,
        "prev_receipt_hash": binding.prev_receipt_hash,
        "timestamp": binding.timestamp,
        "node_pubkey": binding.node_pubkey,
        "signature": binding.signature,
        "program_id": state.config.program_id.to_string(),
        "node_bond_pda": state.node_bond_pda.to_string(),
        "session_id": session_id_hex,
        "completion_sha256": hex::encode(output_hash),
        "commitment_seed": hex::encode(commitment_seed),
        "receipt_sig_hex": receipt_sig_hex,
        "model_weight_root": binding.weights_root,
        "backend": state.engine.backend_name(),
        "trace_materialized": false,
        "voucher_verified": voucher_verified,
    });
    (session_id_hex, receipt_sig_hex, receipt)
}

#[derive(Default)]
struct SseStreamAccumulator {
    captured_id: Option<String>,
    captured_created: Option<u64>,
    accumulated_content: String,
    accumulated_reasoning: String,
    content_chunks_seen: usize,
    reasoning_chunks_seen: usize,
    usage_prompt_tokens: Option<u64>,
    usage_completion_tokens: Option<u64>,
    usage_total_tokens: Option<u64>,
}

enum SseLineAction {
    Continue,
    Emit(Bytes),
    Done,
}

fn process_upstream_sse_line(
    line: &str,
    public_model: &str,
    acc: &mut SseStreamAccumulator,
) -> SseLineAction {
    let Some(rest) = line.strip_prefix("data:") else {
        return SseLineAction::Continue;
    };
    let payload = rest.trim();
    if payload.is_empty() {
        return SseLineAction::Continue;
    }
    if payload == "[DONE]" {
        return SseLineAction::Done;
    }

    match serde_json::from_str::<Value>(payload) {
        Ok(mut val) => {
            if let Some(obj) = val.as_object_mut() {
                obj.insert("model".to_string(), Value::String(public_model.to_string()));
                if acc.captured_id.is_none() {
                    if let Some(id) = obj.get("id").and_then(Value::as_str) {
                        if !id.is_empty() {
                            acc.captured_id = Some(id.to_string());
                        }
                    }
                }
                if acc.captured_created.is_none() {
                    if let Some(created) = obj.get("created").and_then(Value::as_u64) {
                        acc.captured_created = Some(created);
                    }
                }

                if let Some(delta) = obj
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                    .and_then(|first| first.get("delta"))
                {
                    if let Some(content) = delta.get("content").and_then(Value::as_str) {
                        if !content.is_empty() {
                            acc.accumulated_content.push_str(content);
                            acc.content_chunks_seen = acc.content_chunks_seen.saturating_add(1);
                        }
                    }
                    if let Some(reasoning) = delta.get("reasoning_content").and_then(Value::as_str) {
                        if !reasoning.is_empty() {
                            acc.accumulated_reasoning.push_str(reasoning);
                            acc.reasoning_chunks_seen =
                                acc.reasoning_chunks_seen.saturating_add(1);
                        }
                    }
                }

                if let Some(usage) = obj.get("usage").and_then(Value::as_object) {
                    if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                        acc.usage_prompt_tokens = Some(pt);
                    }
                    if let Some(ct) = usage
                        .get("completion_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                    {
                        acc.usage_completion_tokens = Some(ct);
                    }
                    if let Some(tt) = usage
                        .get("total_tokens")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                    {
                        acc.usage_total_tokens = Some(tt);
                    }
                }
            }

            let serialized = match serde_json::to_string(&val) {
                Ok(s) => s,
                Err(_) => payload.to_string(),
            };
            SseLineAction::Emit(Bytes::from(format!("data: {serialized}\n\n")))
        }
        Err(_) => SseLineAction::Emit(Bytes::from(format!("data: {payload}\n\n"))),
    }
}

async fn execute_streaming_chat_completion(
    state: Arc<AppState>,
    llama_server: String,
    item: PreparedChatItem,
    auth: AuthOutcome,
) -> Result<Response, ApiError> {
    let permit = tokio::time::timeout(
        state.chat_queue_timeout,
        state.chat_semaphore.clone().acquire_owned(),
    )
    .await
    .map_err(|_| {
        ApiError::too_many_requests("all chat inference slots remained busy; retry shortly")
    })?
    .map_err(|_| ApiError::service_unavailable("chat inference slot queue closed"))?;

    let canonical_messages_val = serde_json::to_value(&item.messages)
        .map_err(|e| ApiError::internal(format!("failed to build upstream messages: {e}")))?;
    let canonical_messages_json = serde_json::to_vec(&canonical_messages_val)
        .map_err(|e| ApiError::internal(format!("failed to serialize messages: {e}")))?;
    let prompt_hash = CourtSha::hashv(&[&canonical_messages_json]);

    let mut upstream_body = serde_json::Map::new();
    upstream_body.insert("model".to_string(), Value::String(item.upstream_model));
    upstream_body.insert("messages".to_string(), canonical_messages_val);
    upstream_body.insert("max_tokens".to_string(), json!(item.clamped_max_tokens));
    if let Some(t) = item.temperature {
        upstream_body.insert("temperature".to_string(), json!(t));
    }
    if let Some(p) = item.top_p {
        upstream_body.insert("top_p".to_string(), json!(p));
    }
    if let Some(kwargs) = item.chat_template_kwargs {
        upstream_body.insert("chat_template_kwargs".to_string(), kwargs);
    }
    upstream_body.insert("stream".to_string(), Value::Bool(true));
    upstream_body.insert(
        "stream_options".to_string(),
        json!({ "include_usage": true }),
    );

    let url = format!("{}/v1/chat/completions", llama_server.trim_end_matches('/'));
    let mut upstream_resp = state
        .llama_stream_http
        .post(&url)
        .json(&Value::Object(upstream_body))
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                ApiError::gateway_timeout("upstream inference server timed out")
            } else {
                ApiError::bad_gateway("upstream inference server unavailable")
            }
        })?;

    if !upstream_resp.status().is_success() {
        let code = upstream_resp.status().as_u16();
        return Err(ApiError::bad_gateway(format!(
            "upstream inference server returned HTTP {code}"
        )));
    }

    let session_id = item.session_id;
    let session_id_hex_hdr = hex::encode(session_id);
    let program_id_hdr = state.config.program_id.to_string();
    let clamped_max_tokens = item.clamped_max_tokens;
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(64);

    let state_task = state.clone();
    tokio::spawn(async move {
        let public_model = state_task.config.llama_model_name.clone();
        let mut acc = SseStreamAccumulator::default();
        let mut buf: Vec<u8> = Vec::with_capacity(4096);
        let mut seen_done = false;
        let mut client_disconnected = false;
        let mut upstream_error = false;

        loop {
            match upstream_resp.chunk().await {
                Ok(Some(chunk)) => {
                    buf.extend_from_slice(&chunk);
                    while let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
                        let raw_line: Vec<u8> = buf.drain(..=nl_pos).collect();
                        let line_str = String::from_utf8_lossy(&raw_line);
                        let line = line_str.trim_end_matches(['\r', '\n']);
                        match process_upstream_sse_line(line, &public_model, &mut acc) {
                            SseLineAction::Continue => {}
                            SseLineAction::Emit(bytes) => {
                                if tx.send(Ok(bytes)).await.is_err() {
                                    client_disconnected = true;
                                    break;
                                }
                            }
                            SseLineAction::Done => {
                                seen_done = true;
                                break;
                            }
                        }
                    }
                    if seen_done || client_disconnected {
                        break;
                    }
                }
                Ok(None) => {
                    if !buf.is_empty() && !seen_done && !client_disconnected {
                        let line_str = String::from_utf8_lossy(&buf);
                        let line = line_str.trim_end_matches(['\r', '\n']);
                        if let SseLineAction::Emit(bytes) =
                            process_upstream_sse_line(line, &public_model, &mut acc)
                        {
                            if tx.send(Ok(bytes)).await.is_err() {
                                client_disconnected = true;
                            }
                        }
                        buf.clear();
                    }
                    break;
                }
                Err(e) => {
                    warn!(error = %e, "upstream SSE stream read error");
                    upstream_error = true;
                    break;
                }
            }
        }

        // Release llama-server concurrency slot immediately once upstream finishes.
        drop(permit);

        if client_disconnected {
            return;
        }

        if upstream_error
            && acc.accumulated_content.is_empty()
            && acc.accumulated_reasoning.is_empty()
        {
            let err_chunk = json!({
                "error": {
                    "message": "upstream SSE stream terminated unexpectedly",
                    "type": "upstream_error"
                }
            });
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {err_chunk}\n\n"))))
                .await;
            let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
            return;
        }

        let assistant_text = if !acc.accumulated_content.trim().is_empty() {
            acc.accumulated_content.as_str()
        } else {
            acc.accumulated_reasoning.as_str()
        };

        let completion_sha256 = CourtSha::hashv(&[assistant_text.as_bytes()]);
        let commitment_seed = CourtSha::hashv(&[&prompt_hash, &completion_sha256]);

        let fallback_chunks = acc
            .content_chunks_seen
            .max(acc.reasoning_chunks_seen)
            .max(1)
            .min(clamped_max_tokens);
        let reported_completion_tokens = acc
            .usage_completion_tokens
            .map(|n| n as usize)
            .filter(|&n| n > 0)
            .unwrap_or(fallback_chunks);

        let prompt_tokens = acc.usage_prompt_tokens.unwrap_or(0);
        let completion_tokens = acc
            .usage_completion_tokens
            .filter(|&n| n > 0)
            .unwrap_or(reported_completion_tokens.max(1) as u64);
        let total_tokens = acc
            .usage_total_tokens
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                let sum = prompt_tokens.saturating_add(completion_tokens);
                if sum > 0 {
                    sum
                } else {
                    completion_tokens
                }
            })
            .max(1);

        // Zero happy-path trace overhead: record lightweight lazy seed and sign canonical
        // DAUNTLESS_RCPT_V2 BindingReceipt immediately (trace builds lazily only on dispute).
        let voucher_verified = auth.voucher_verified;
        let weights_root_res = state_task.engine.record_lazy_session(
            session_id,
            CHAT_COMMITMENT_MODEL_ID,
            commitment_seed,
            item.kv_checkpoint_hash,
            item.prev_receipt_hash,
            reported_completion_tokens,
            voucher_verified,
        );

        match weights_root_res {
            Ok(weights_root) => {
                let ts = now_unix_secs();
                let binding = state_task.engine.sign_binding_receipt(
                    &public_model,
                    weights_root,
                    prompt_hash,
                    completion_sha256,
                    item.kv_checkpoint_hash,
                    item.prev_receipt_hash,
                    ts,
                );
                let (session_id_hex, _receipt_sig_hex, dauntless_receipt) =
                    build_binding_dauntless_receipt_json(
                        &state_task,
                        &session_id,
                        &prompt_hash,
                        &completion_sha256,
                        &commitment_seed,
                        &binding,
                        voucher_verified,
                    );

                let tokens_remaining = if let Some(ref kh) = auth.credit_key_hash {
                    match state_task.credits.deduct_tokens(kh, total_tokens) {
                        Ok(rem) => Some(rem),
                        Err(e) => {
                            warn!(error = %e, "failed to persist credit deduction after SSE chat completion");
                            None
                        }
                    }
                } else {
                    None
                };

                state_task.requests_served.fetch_add(1, Ordering::Relaxed);

                let chunk_id = acc
                    .captured_id
                    .unwrap_or_else(|| format!("chatcmpl-{}", &session_id_hex[..16]));
                let created = acc.captured_created.unwrap_or_else(now_unix_secs);

                let mut final_obj = serde_json::Map::new();
                final_obj.insert("id".to_string(), Value::String(chunk_id));
                final_obj.insert(
                    "object".to_string(),
                    Value::String("chat.completion.chunk".to_string()),
                );
                final_obj.insert("created".to_string(), json!(created));
                final_obj.insert("model".to_string(), Value::String(public_model));
                final_obj.insert("choices".to_string(), json!([]));
                final_obj.insert(
                    "usage".to_string(),
                    json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens,
                    }),
                );
                final_obj.insert(
                    "binding_receipt".to_string(),
                    serde_json::to_value(&binding).unwrap_or(Value::Null),
                );
                final_obj.insert("dauntless_receipt".to_string(), dauntless_receipt);
                if let Some(rem) = tokens_remaining {
                    final_obj.insert("tokens_remaining".to_string(), json!(rem));
                }

                let final_json = Value::Object(final_obj);
                let _ = tx
                    .send(Ok(Bytes::from(format!("data: {final_json}\n\n"))))
                    .await;
            }
            Err(e) => {
                warn!(error = %e, "lazy session recording failed for SSE stream");
            }
        }

        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
    });

    let mut resp = Response::new(Body::from_stream(MpscBytesStream::new(rx)));
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    headers.insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    if let Ok(v) = HeaderValue::from_str(&session_id_hex_hdr) {
        headers.insert(HeaderName::from_static(HEADER_SESSION_ID), v);
    }
    if let Ok(v) = HeaderValue::from_str(&program_id_hdr) {
        headers.insert(HeaderName::from_static(HEADER_PROGRAM_ID), v);
    }
    Ok(resp)
}

async fn execute_chat_completion_item(
    state: Arc<AppState>,
    llama_server: String,
    item: PreparedChatItem,
    voucher_verified: bool,
) -> Result<CompletedChatItem, ApiError> {
    let permit = tokio::time::timeout(
        state.chat_queue_timeout,
        state.chat_semaphore.clone().acquire_owned(),
    )
    .await
    .map_err(|_| {
        ApiError::too_many_requests(
            "all chat inference slots remained busy; retry shortly",
        )
    })?
    .map_err(|_| ApiError::service_unavailable("chat inference slot queue closed"))?;

    let canonical_messages_val = serde_json::to_value(&item.messages)
        .map_err(|e| ApiError::internal(format!("failed to build upstream messages: {e}")))?;
    let canonical_messages_json = serde_json::to_vec(&canonical_messages_val)
        .map_err(|e| ApiError::internal(format!("failed to serialize messages: {e}")))?;
    let prompt_hash = CourtSha::hashv(&[&canonical_messages_json]);

    let mut upstream_body = serde_json::Map::new();
    upstream_body.insert("model".to_string(), Value::String(item.upstream_model));
    upstream_body.insert("messages".to_string(), canonical_messages_val);
    upstream_body.insert("max_tokens".to_string(), json!(item.clamped_max_tokens));
    // Enforce deterministic fixed-seed execution so independent bonded nodes match bit-for-bit.
    upstream_body.insert("seed".to_string(), json!(item.seed.unwrap_or(0)));
    upstream_body.insert(
        "temperature".to_string(),
        json!(item.temperature.unwrap_or(0.0)),
    );
    if let Some(p) = item.top_p {
        upstream_body.insert("top_p".to_string(), json!(p));
    }
    if let Some(kwargs) = item.chat_template_kwargs {
        upstream_body.insert("chat_template_kwargs".to_string(), kwargs);
    }
    upstream_body.insert("stream".to_string(), Value::Bool(false));

    let url = format!("{}/v1/chat/completions", llama_server.trim_end_matches('/'));
    let upstream_resp = state
        .llama_http
        .post(&url)
        .json(&Value::Object(upstream_body))
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                ApiError::gateway_timeout("upstream inference server timed out after 90s")
            } else {
                ApiError::bad_gateway("upstream inference server unavailable")
            }
        })?;

    if !upstream_resp.status().is_success() {
        let code = upstream_resp.status().as_u16();
        return Err(ApiError::bad_gateway(format!(
            "upstream inference server returned HTTP {code}"
        )));
    }

    let mut completion_json: Value = upstream_resp
        .json()
        .await
        .map_err(|_| ApiError::bad_gateway("invalid JSON response from upstream inference server"))?;

    // Release the llama-server slot immediately once upstream generation completes.
    drop(permit);

    let assistant_text = completion_json
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|first| first.get("message"))
        .and_then(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| m.get("reasoning_content").and_then(Value::as_str))
        })
        .unwrap_or("");

    let completion_sha256 = CourtSha::hashv(&[assistant_text.as_bytes()]);
    let commitment_seed = CourtSha::hashv(&[&prompt_hash, &completion_sha256]);

    let reported_completion_tokens = completion_json
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .filter(|&n| n > 0)
        .unwrap_or(item.clamped_max_tokens);

    // Zero happy-path trace & Solana overhead: record lightweight lazy seed and immediately
    // sign canonical DAUNTLESS_RCPT_V2 BindingReceipt backed by the node's Solana bond pubkey.
    let session_id = item.session_id;
    let weights_root = state
        .engine
        .record_lazy_session(
            session_id,
            CHAT_COMMITMENT_MODEL_ID,
            commitment_seed,
            item.kv_checkpoint_hash,
            item.prev_receipt_hash,
            reported_completion_tokens,
            voucher_verified,
        )
        .map_err(|e| ApiError::internal(format!("lazy session recording failed: {e}")))?;

    let binding_receipt = state.engine.sign_binding_receipt(
        &state.config.llama_model_name,
        weights_root,
        prompt_hash,
        completion_sha256,
        item.kv_checkpoint_hash,
        item.prev_receipt_hash,
        now_unix_secs(),
    );

    let (session_id_hex, receipt_sig_hex, dauntless_receipt) = build_binding_dauntless_receipt_json(
        &state,
        &session_id,
        &prompt_hash,
        &completion_sha256,
        &commitment_seed,
        &binding_receipt,
        voucher_verified,
    );

    if let Some(obj) = completion_json.as_object_mut() {
        obj.insert(
            "model".to_string(),
            Value::String(state.config.llama_model_name.clone()),
        );
        obj.insert(
            "binding_receipt".to_string(),
            serde_json::to_value(&binding_receipt).unwrap_or(Value::Null),
        );
        obj.insert("dauntless_receipt".to_string(), dauntless_receipt);
    } else {
        return Err(ApiError::bad_gateway(
            "upstream inference server returned non-object JSON",
        ));
    }

    let prompt_tokens: u64 = completion_json
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let completion_tokens: u64 = completion_json
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
        .unwrap_or(reported_completion_tokens.max(1) as u64);
    let total_tokens: u64 = completion_json
        .get("usage")
        .and_then(|u| {
            u.get("total_tokens")
                .and_then(Value::as_u64)
                .filter(|&n| n > 0)
                .or_else(|| {
                    let sum = prompt_tokens.saturating_add(completion_tokens);
                    (sum > 0).then_some(sum)
                })
        })
        .unwrap_or(completion_tokens)
        .max(1);

    Ok(CompletedChatItem {
        completion_json,
        binding_receipt,
        session_id,
        session_id_hex,
        receipt_sig_hex,
        prompt_tokens,
        completion_tokens,
        total_tokens,
    })
}

async fn chat_completions_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionsRequest>,
) -> Result<Response, ApiError> {
    // Core Architectural Principle #1: nodes must NEVER know whether a call is being verified.
    if req.verify.is_some() {
        return Err(ApiError::bad_request(
            "server-side verify flag is forbidden by Dauntless protocol; verification is strictly client-side",
        ));
    }

    let clamped_max_tokens = clamp_chat_max_tokens(req.max_tokens, state.config.max_chat_tokens)?;

    let req_session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_or_derive_32);

    let kv_checkpoint_hash = match req
        .kv_checkpoint_hash
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(h) => parse_hex_32_str(h).map_err(ApiError::bad_request)?,
        None => [0u8; 32],
    };

    let prev_receipt_hash = match req
        .prev_receipt_hash
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(h) => parse_hex_32_str(h).map_err(ApiError::bad_request)?,
        None => [0u8; 32],
    };

    let req_user_pubkey = match req
        .user_pubkey
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(u) => Some(parse_pubkey_32(u)?),
        None => None,
    };

    let auth = authorize_request(
        &state,
        &headers,
        req.chunk_voucher.as_ref(),
        req_session_id,
        req_user_pubkey,
        clamped_max_tokens,
    )?;

    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }

    let llama_server = state
        .config
        .llama_server
        .clone()
        .ok_or_else(|| {
            ApiError::service_unavailable(
                "chat completions upstream (--llama-server) is not configured",
            )
        })?;

    let upstream_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.llama_model_name)
        .to_string();

    let session_id = req_session_id
        .or(auth.voucher_session_id)
        .unwrap_or_else(random_session_id);

    let prepared = PreparedChatItem {
        upstream_model,
        messages: req.messages,
        clamped_max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        seed: req.seed,
        chat_template_kwargs: None,
        session_id,
        kv_checkpoint_hash,
        prev_receipt_hash,
    };

    if req.stream == Some(true) {
        return execute_streaming_chat_completion(state, llama_server, prepared, auth).await;
    }

    let completed = execute_chat_completion_item(
        state.clone(),
        llama_server,
        prepared,
        auth.voucher_verified,
    )
    .await?;

    let tokens_remaining = if let Some(ref kh) = auth.credit_key_hash {
        match state.credits.deduct_tokens(kh, completed.total_tokens) {
            Ok(rem) => Some(rem),
            Err(e) => {
                warn!(error = %e, "failed to persist credit deduction after chat completion");
                None
            }
        }
    } else {
        None
    };

    state.requests_served.fetch_add(1, Ordering::Relaxed);

    let mut resp = Json(completed.completion_json).into_response();
    attach_receipt_headers(
        resp.headers_mut(),
        &completed.receipt_sig_hex,
        &completed.session_id_hex,
        &state.config.program_id,
    );
    attach_binding_receipt_headers(resp.headers_mut(), &completed.binding_receipt);
    attach_tokens_remaining_header(resp.headers_mut(), tokens_remaining);
    Ok(resp)
}

async fn chat_completions_batch_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(batch_req): Json<ChatCompletionsBatchRequest>,
) -> Result<Response, ApiError> {
    let count = batch_req.requests.len();
    if count == 0 {
        return Err(ApiError::bad_request(
            "requests must contain at least 1 item",
        ));
    }
    if count > MAX_BATCH_SIZE {
        return Err(ApiError::bad_request(format!(
            "batch size {count} exceeds maximum of {MAX_BATCH_SIZE} requests"
        )));
    }

    let mut total_max_tokens: usize = 0;
    let mut validated: Vec<(PreparedChatItem, Option<[u8; 32]>)> = Vec::with_capacity(count);
    for (idx, item) in batch_req.requests.into_iter().enumerate() {
        if item.verify.is_some() {
            return Err(ApiError::bad_request(format!(
                "server-side verify flag is forbidden by Dauntless protocol (item {idx}); verification is strictly client-side"
            )));
        }
        if item.stream == Some(true) {
            return Err(ApiError::bad_request(format!(
                "streaming not yet supported on batch requests (item {idx}); set stream=false"
            )));
        }
        if item.messages.is_empty() {
            return Err(ApiError::bad_request(format!(
                "messages must not be empty (item {idx})"
            )));
        }
        let clamped_max_tokens =
            clamp_chat_max_tokens(item.max_tokens, state.config.max_chat_tokens)?;
        total_max_tokens = total_max_tokens.saturating_add(clamped_max_tokens);

        let req_session_id = item
            .session_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(parse_or_derive_32);

        let kv_checkpoint_hash = match item
            .kv_checkpoint_hash
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(h) => parse_hex_32_str(h).map_err(ApiError::bad_request)?,
            None => [0u8; 32],
        };

        let prev_receipt_hash = match item
            .prev_receipt_hash
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(h) => parse_hex_32_str(h).map_err(ApiError::bad_request)?,
            None => [0u8; 32],
        };

        if let Some(u) = item
            .user_pubkey
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let _ = parse_pubkey_32(u)?;
        }

        let upstream_model = item
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&state.config.llama_model_name)
            .to_string();

        validated.push((
            PreparedChatItem {
                upstream_model,
                messages: item.messages,
                clamped_max_tokens,
                temperature: item.temperature,
                top_p: item.top_p,
                seed: item.seed,
                chat_template_kwargs: None,
                session_id: req_session_id.unwrap_or_else(random_session_id),
                kv_checkpoint_hash,
                prev_receipt_hash,
            },
            req_session_id,
        ));
    }

    // Authenticate once for the entire batch.
    let auth = authorize_request(
        &state,
        &headers,
        batch_req.chunk_voucher.as_ref(),
        None,
        None,
        total_max_tokens,
    )?;

    let llama_server = state.config.llama_server.clone().ok_or_else(|| {
        ApiError::service_unavailable("chat completions upstream (--llama-server) is not configured")
    })?;

    let batch_started = Instant::now();
    let mut join_set: JoinSet<(usize, Result<CompletedChatItem, ApiError>)> = JoinSet::new();

    for (idx, (mut prepared, explicit_sid)) in validated.into_iter().enumerate() {
        if explicit_sid.is_none() && count == 1 {
            if let Some(vsid) = auth.voucher_session_id {
                prepared.session_id = vsid;
            }
        }
        let state_clone = state.clone();
        let llama_clone = llama_server.clone();
        let voucher_verified = auth.voucher_verified;
        join_set.spawn(async move {
            let res =
                execute_chat_completion_item(state_clone, llama_clone, prepared, voucher_verified)
                    .await;
            (idx, res)
        });
    }

    let mut ordered: Vec<Option<CompletedChatItem>> = (0..count).map(|_| None).collect();
    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok((idx, Ok(item))) => {
                ordered[idx] = Some(item);
            }
            Ok((_idx, Err(api_err))) => {
                join_set.abort_all();
                return Err(api_err);
            }
            Err(join_err) => {
                join_set.abort_all();
                return Err(ApiError::internal(format!(
                    "batch item task join failure: {join_err}"
                )));
            }
        }
    }

    let elapsed = batch_started.elapsed();
    let wall_ms = elapsed.as_millis() as u64;
    let wall_secs = elapsed.as_secs_f64();

    let mut data = Vec::with_capacity(count);
    let mut total_prompt_tokens: u64 = 0;
    let mut total_completion_tokens: u64 = 0;
    let mut total_tokens: u64 = 0;

    for slot in ordered {
        let item = slot.ok_or_else(|| ApiError::internal("missing batch item result"))?;
        total_prompt_tokens = total_prompt_tokens.saturating_add(item.prompt_tokens);
        total_completion_tokens = total_completion_tokens.saturating_add(item.completion_tokens);
        total_tokens = total_tokens.saturating_add(item.total_tokens);
        data.push(item.completion_json);
    }

    let aggregate_tok_per_sec = if wall_secs > 0.0 {
        ((total_completion_tokens as f64 / wall_secs) * 100.0).round() / 100.0
    } else {
        0.0
    };

    let tokens_remaining = if let Some(ref kh) = auth.credit_key_hash {
        match state.credits.deduct_tokens(kh, total_tokens) {
            Ok(rem) => Some(rem),
            Err(e) => {
                warn!(error = %e, "failed to persist credit deduction after batch completion");
                None
            }
        }
    } else {
        None
    };

    state
        .requests_served
        .fetch_add(count as u64, Ordering::Relaxed);

    let body = json!({
        "object": "list",
        "data": data,
        "usage": {
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
        },
        "batch_metrics": {
            "count": count,
            "wall_ms": wall_ms,
            "total_completion_tokens": total_completion_tokens,
            "aggregate_tok_per_sec": aggregate_tok_per_sec,
        }
    });

    let mut resp = Json(body).into_response();
    if let Ok(v) = HeaderValue::from_str(&state.config.program_id.to_string()) {
        resp.headers_mut()
            .insert(HeaderName::from_static(HEADER_PROGRAM_ID), v);
    }
    attach_tokens_remaining_header(resp.headers_mut(), tokens_remaining);
    Ok(resp)
}

// ============================================================================
// POST /v1/demo/chat (Free Rate-Limited Browser Playground)
// ============================================================================

#[derive(Deserialize)]
struct DemoChatRequest {
    prompt: String,
}

#[derive(Serialize)]
struct DemoSampleTileProof {
    global_tile_idx: u32,
    proof_depth: u8,
    resolve_ix_bytes: usize,
    leaf_hash_hex: String,
    model_weight_root_hex: String,
    expected_right_hash_hex: String,
}

fn extract_client_ip(
    headers: &HeaderMap,
    connect_info: Option<&ConnectInfo<SocketAddr>>,
) -> String {
    if let Some(cf_ip) = headers
        .get("cf-connecting-ip")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return cf_ip.to_string();
    }
    if let Some(xff) = headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
    {
        if let Some(first_hop) = xff
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
        {
            return first_hop.to_string();
        }
    }
    if let Some(ConnectInfo(addr)) = connect_info {
        return addr.ip().to_string();
    }
    "unknown".to_string()
}

async fn demo_chat_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(req): Json<DemoChatRequest>,
) -> Result<Response, ApiError> {
    let prompt = req.prompt.trim();
    if prompt.is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    if prompt.chars().count() > DEMO_MAX_PROMPT_CHARS {
        return Err(ApiError::bad_request(format!(
            "prompt exceeds maximum length of {DEMO_MAX_PROMPT_CHARS} characters"
        )));
    }

    let llama_server = state.config.llama_server.clone().ok_or_else(|| {
        ApiError::service_unavailable(
            "demo playground upstream (--llama-server) is not configured",
        )
    })?;

    let client_ip = extract_client_ip(&headers, connect_info.as_ref().map(|Extension(ci)| ci));
    let (remaining_demo_calls, reserved_at) = match state.demo_rate_limiter.try_acquire(&client_ip)
    {
        Ok(ok) => ok,
        Err(retry_after_secs) => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": format!(
                        "Free demo limit reached ({DEMO_RATE_LIMIT_MAX_REQUESTS} requests per rolling hour). Retry in {retry_after_secs}s or mint an instant SOL API key via /v1/credits/quote."
                    ),
                    "retry_after_secs": retry_after_secs,
                    "limit": DEMO_RATE_LIMIT_MAX_REQUESTS,
                    "window_secs": DEMO_RATE_LIMIT_WINDOW_SECS,
                    "remaining_demo_calls": 0,
                })),
            )
                .into_response();
            if let Ok(v) = HeaderValue::from_str(&retry_after_secs.to_string()) {
                resp.headers_mut().insert(header::RETRY_AFTER, v);
            }
            return Ok(resp);
        }
    };

    // Global concurrency guard: cap concurrent demo requests AND share `chat_semaphore`
    // so free playground traffic can never starve paying users.
    let demo_wait = state.chat_queue_timeout.min(Duration::from_secs(3));
    let demo_permit = match tokio::time::timeout(
        demo_wait,
        state.demo_semaphore.clone().acquire_owned(),
    )
    .await
    {
        Ok(Ok(permit)) => permit,
        Ok(Err(_)) => {
            state.demo_rate_limiter.refund(&client_ip, reserved_at);
            return Err(ApiError::service_unavailable("demo inference queue closed"));
        }
        Err(_) => {
            state.demo_rate_limiter.refund(&client_ip, reserved_at);
            return Err(ApiError::too_many_requests(
                "demo playground is busy serving traffic; retry shortly",
            ));
        }
    };

    let started = Instant::now();
    let session_id = random_session_id();
    let prepared = PreparedChatItem {
        upstream_model: state.config.llama_model_name.clone(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: Value::String(prompt.to_string()),
        }],
        clamped_max_tokens: DEMO_MAX_TOKENS,
        temperature: Some(DEMO_TEMPERATURE),
        top_p: None,
        seed: Some(0),
        chat_template_kwargs: Some(json!({ "enable_thinking": false })),
        session_id,
        kv_checkpoint_hash: [0u8; 32],
        prev_receipt_hash: [0u8; 32],
    };

    let completed = match execute_chat_completion_item(state.clone(), llama_server, prepared, false)
        .await
    {
        Ok(item) => {
            drop(demo_permit);
            item
        }
        Err(err) => {
            drop(demo_permit);
            state.demo_rate_limiter.refund(&client_ip, reserved_at);
            return Err(err);
        }
    };

    let tile_def = state
        .engine
        .defender_tile_proof(&completed.session_id, 0, 0, 0)
        .map_err(|e| ApiError::internal(format!("sample tile proof generation failed: {e}")))?;
    let leaf_hash = tile_leaf::<CourtSha>(0, tile_def.global_tile_idx, &tile_def.witness.q4k_block);
    let sample_tile_proof = DemoSampleTileProof {
        global_tile_idx: tile_def.global_tile_idx,
        proof_depth: tile_def.witness.proof_depth,
        resolve_ix_bytes: tile_def.resolve_ix_data.len(),
        leaf_hash_hex: hex::encode(leaf_hash),
        model_weight_root_hex: hex::encode(tile_def.model_weight_root),
        expected_right_hash_hex: hex::encode(tile_def.expected_right_hash),
    };

    let reply = completed
        .completion_json
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|first| first.get("message"))
        .and_then(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .or_else(|| m.get("reasoning_content").and_then(Value::as_str))
        })
        .unwrap_or("")
        .to_string();

    let dauntless_receipt = completed
        .completion_json
        .get("dauntless_receipt")
        .cloned()
        .unwrap_or(Value::Null);

    let wall_ms = started.elapsed().as_millis() as u64;
    state.requests_served.fetch_add(1, Ordering::Relaxed);

    let body = json!({
        "reply": reply,
        "model": state.config.llama_model_name,
        "wall_ms": wall_ms,
        "usage": {
            "prompt_tokens": completed.prompt_tokens,
            "completion_tokens": completed.completion_tokens,
            "total_tokens": completed.total_tokens,
        },
        "dauntless_receipt": dauntless_receipt,
        "sample_tile_proof": sample_tile_proof,
        "remaining_demo_calls": remaining_demo_calls,
    });

    let mut resp = Json(body).into_response();
    attach_receipt_headers(
        resp.headers_mut(),
        &completed.receipt_sig_hex,
        &completed.session_id_hex,
        &state.config.program_id,
    );
    Ok(resp)
}

// ============================================================================
// GET /v1/network/nodes & POST /v1/network/register-endpoint
// ============================================================================

fn enrich_network_nodes(state: &AppState, resp: &mut NetworkNodesResponse) {
    let peers = state.peers.snapshot();
    let self_pubkey = state.node_address.to_string();

    for entry in &mut resp.nodes {
        if let Some(peer) = peers.get(&entry.node_pubkey) {
            entry.endpoint_url = Some(peer.endpoint_url.clone());
            entry.node_name = peer.node_name.clone();
            entry.gpu_model = peer.gpu_model.clone();
        } else if entry.node_pubkey == self_pubkey {
            if let Some(ref pub_url) = state.config.public_endpoint_url {
                entry.endpoint_url = Some(pub_url.clone());
                entry.node_name = Some(state.config.node_name.clone());
                entry.gpu_model = Some(state.engine.gpu_status().device_name.clone());
            } else if entry.node_pubkey == DEFAULT_GENESIS_NODE_PUBKEY {
                entry.endpoint_url = Some(DEFAULT_GENESIS_ENDPOINT_URL.to_string());
                entry.node_name = Some(state.config.node_name.clone());
                entry.gpu_model = Some(state.engine.gpu_status().device_name.clone());
            }
        } else if entry.node_pubkey == DEFAULT_GENESIS_NODE_PUBKEY {
            entry.endpoint_url = Some(DEFAULT_GENESIS_ENDPOINT_URL.to_string());
            entry.node_name = Some(DEFAULT_GENESIS_NODE_NAME.to_string());
            entry.gpu_model = Some(DEFAULT_GENESIS_GPU_MODEL.to_string());
        }
    }
}

#[derive(Deserialize)]
struct RegisterEndpointRequest {
    node_pubkey: String,
    endpoint_url: String,
    #[serde(default)]
    node_name: Option<String>,
    #[serde(default)]
    gpu_model: Option<String>,
    timestamp_unix: u64,
    signature_base64: String,
}

#[derive(Serialize)]
struct RegisterEndpointResponse {
    registered: bool,
    node_pubkey: String,
    node_bond_pda: String,
    endpoint_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    node_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_model: Option<String>,
    bond_status: String,
    bond_lamports: u64,
    registered_at_unix: u64,
    updated_at_unix: u64,
}

fn verify_ed25519_base64_signature(
    verifying_key: &VerifyingKey,
    message: &[u8],
    sig_b64: &str,
) -> bool {
    let trimmed = sig_b64.trim();
    if trimmed.is_empty() {
        return false;
    }
    for decoded in [
        general_purpose::STANDARD.decode(trimmed),
        general_purpose::STANDARD_NO_PAD.decode(trimmed),
        general_purpose::URL_SAFE.decode(trimmed),
        general_purpose::URL_SAFE_NO_PAD.decode(trimmed),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(arr) = <[u8; 64]>::try_from(decoded.as_slice()) {
            let sig = DalekSignature::from_bytes(&arr);
            if verifying_key.verify_strict(message, &sig).is_ok() {
                return true;
            }
        }
    }
    false
}

async fn network_register_endpoint_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RegisterEndpointRequest>,
) -> Result<Json<RegisterEndpointResponse>, ApiError> {
    let node_addr = Address::from_str(req.node_pubkey.trim())
        .map_err(|_| ApiError::bad_request("invalid node_pubkey Solana base58 address"))?;
    let canonical_pubkey = node_addr.to_string();

    let verifying_key = VerifyingKey::from_bytes(node_addr.as_array())
        .map_err(|_| ApiError::bad_request("node_pubkey is not a valid Ed25519 public key"))?;

    let raw_endpoint_url = req.endpoint_url.trim();
    let canonical_url =
        validate_peer_endpoint_url(raw_endpoint_url).map_err(ApiError::bad_request)?;

    let node_name = validate_peer_metadata_field("node_name", req.node_name.as_deref())
        .map_err(ApiError::bad_request)?;
    let gpu_model = validate_peer_metadata_field("gpu_model", req.gpu_model.as_deref())
        .map_err(ApiError::bad_request)?;

    let now = now_unix_secs();
    if now.abs_diff(req.timestamp_unix) > REGISTER_ENDPOINT_MAX_SKEW_SECS {
        return Err(ApiError::bad_request(format!(
            "timestamp_unix is outside the allowed ±{REGISTER_ENDPOINT_MAX_SKEW_SECS}s window"
        )));
    }

    let signing_msg =
        register_endpoint_signing_message(&canonical_pubkey, raw_endpoint_url, req.timestamp_unix);
    if !verify_ed25519_base64_signature(
        &verifying_key,
        signing_msg.as_bytes(),
        &req.signature_base64,
    ) {
        return Err(ApiError::unauthorized(
            "invalid Ed25519 signature over DAUNTLESS_REGISTER_ENDPOINT message",
        ));
    }

    let rpc_url = state.config.rpc_url.as_deref().ok_or_else(|| {
        ApiError::service_unavailable(
            "Solana RPC is not configured on this node; on-chain bond verification unavailable",
        )
    })?;

    let bond = fetch_node_bond_status(
        &state.rpc_http,
        rpc_url,
        &state.config.program_id,
        node_addr.as_array(),
    )
    .await
    .map_err(|_| {
        ApiError::bad_gateway("Solana RPC unavailable while verifying on-chain NodeBondAccount")
    })?;

    if !bond.registered || bond.status != "active" || bond.bond_lamports < MIN_NODE_BOND_LAMPORTS {
        return Err(ApiError {
            status: StatusCode::FORBIDDEN,
            body: json!({
                "error": format!(
                    "node is not eligible to register an endpoint: requires Active on-chain ComputeCourt NodeBondAccount with >= {} lamports (0.10 SOL)",
                    MIN_NODE_BOND_LAMPORTS
                ),
                "node_pubkey": canonical_pubkey,
                "registered_onchain": bond.registered,
                "bond_status": bond.status,
                "bond_lamports": bond.bond_lamports,
                "min_node_bond_lamports": MIN_NODE_BOND_LAMPORTS,
            }),
        });
    }

    let (node_bond_pda, _) = find_node_pda(&state.config.program_id, node_addr.as_array());
    let record = state
        .peers
        .upsert(
            canonical_pubkey.clone(),
            canonical_url.clone(),
            node_name.clone(),
            gpu_model.clone(),
            now,
        )
        .map_err(|e| ApiError::internal(format!("failed to persist peer endpoint registry: {e}")))?;

    // Invalidate network nodes cache so a newly bonded node is fetched immediately on next GET.
    {
        let mut guard = state.network_nodes_cache.write().await;
        *guard = None;
    }

    info!(
        node_pubkey = %canonical_pubkey,
        endpoint_url = %canonical_url,
        bond_lamports = bond.bond_lamports,
        "registered verified bonded peer GPU endpoint"
    );

    Ok(Json(RegisterEndpointResponse {
        registered: true,
        node_pubkey: record.node_pubkey,
        node_bond_pda: node_bond_pda.to_string(),
        endpoint_url: record.endpoint_url,
        node_name: record.node_name,
        gpu_model: record.gpu_model,
        bond_status: bond.status,
        bond_lamports: bond.bond_lamports,
        registered_at_unix: record.registered_at_unix,
        updated_at_unix: record.updated_at_unix,
    }))
}

async fn network_nodes_handler(
    State(state): State<Arc<AppState>>,
) -> Result<Json<NetworkNodesResponse>, ApiError> {
    let ttl = Duration::from_secs(NETWORK_NODES_CACHE_TTL_SECS);
    let stale_fallback = {
        let guard = state.network_nodes_cache.read().await;
        if let Some(entry) = guard.as_ref() {
            if entry.fetched_at.elapsed() < ttl {
                let mut enriched = entry.value.clone();
                enrich_network_nodes(&state, &mut enriched);
                return Ok(Json(enriched));
            }
            Some(entry.value.clone())
        } else {
            None
        }
    };

    let Some(rpc_url) = state.config.rpc_url.as_deref() else {
        let mut empty = NetworkNodesResponse::empty(&state.config.program_id);
        let mut guard = state.network_nodes_cache.write().await;
        *guard = Some(CachedEntry {
            fetched_at: Instant::now(),
            value: empty.clone(),
        });
        drop(guard);
        enrich_network_nodes(&state, &mut empty);
        return Ok(Json(empty));
    };

    match fetch_network_nodes(&state.rpc_http, rpc_url, &state.config.program_id).await {
        Ok(mut fresh) => {
            let mut guard = state.network_nodes_cache.write().await;
            *guard = Some(CachedEntry {
                fetched_at: Instant::now(),
                value: fresh.clone(),
            });
            drop(guard);
            enrich_network_nodes(&state, &mut fresh);
            Ok(Json(fresh))
        }
        Err(_) => {
            warn!("failed to refresh /v1/network/nodes from Solana RPC");
            if let Some(mut stale) = stale_fallback {
                enrich_network_nodes(&state, &mut stale);
                Ok(Json(stale))
            } else {
                Err(ApiError::bad_gateway(
                    "Solana RPC unavailable while querying bonded GPU network",
                ))
            }
        }
    }
}

// ============================================================================
// GET /v1/network/proofs (Cached 30s Live Mainnet Proof Feed + Pinned Proofs)
// ============================================================================

async fn network_proofs_handler(
    State(state): State<Arc<AppState>>,
) -> Json<NetworkProofsResponse> {
    let ttl = Duration::from_secs(NETWORK_PROOFS_CACHE_TTL_SECS);
    {
        let guard = state.network_proofs_cache.read().await;
        if let Some(entry) = guard.as_ref() {
            if entry.fetched_at.elapsed() < ttl {
                return Json(entry.value.clone());
            }
        }
    }

    let fresh = fetch_network_proofs(&state.rpc_http, state.config.rpc_url.as_deref()).await;
    let mut guard = state.network_proofs_cache.write().await;
    *guard = Some(CachedEntry {
        fetched_at: Instant::now(),
        value: fresh.clone(),
    });
    Json(fresh)
}

// ============================================================================
// POST /v1/infer
// ============================================================================

#[derive(Deserialize)]
struct ChunkVoucherInput {
    /// Either provide raw 164-byte `DAUNTLESS_CC_V01` preimage hex...
    #[serde(default)]
    preimage_hex: Option<String>,
    /// ...or provide individual fields:
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    user_pubkey: Option<String>,
    #[serde(default)]
    chunk_index: Option<u32>,
    #[serde(default)]
    chunk_tokens: Option<u32>,
    #[serde(default)]
    cumulative_tokens: Option<u32>,
    #[serde(default)]
    cumulative_lamports: Option<u64>,
    #[serde(default)]
    chunk_receipt_hash_hex: Option<String>,
    /// Required 64-byte Ed25519 signature hex from `user_pubkey`.
    ed25519_sig_hex: String,
}

#[derive(Deserialize)]
struct InferRequest {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default = "default_model_id")]
    model_id: u32,
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    user_pubkey: Option<String>,
    #[serde(default)]
    chunk_voucher: Option<ChunkVoucherInput>,
    #[serde(default)]
    verify: Option<Value>,
}

fn default_model_id() -> u32 {
    1
}

fn default_max_tokens() -> usize {
    16
}

#[derive(Serialize)]
struct ReceiptJson {
    domain: String,
    session_id: String,
    model_id: u32,
    prompt_hash: String,
    output_tokens: Vec<u32>,
    layer_merkle_root: String,
    logits_sha256: String,
    node_pubkey: String,
    node_pubkey_hex: String,
    preimage_hex: String,
}

#[derive(Serialize)]
struct GeometryJson {
    layer_count: u16,
    phase_count: u16,
    tile_count: u16,
    round_shift: u8,
    total_tiles: u32,
}

#[derive(Serialize)]
struct InferResponse {
    session_id: String,
    model_id: u32,
    model_weight_root: String,
    output_tokens: Vec<u32>,
    receipt: ReceiptJson,
    receipt_sig_hex: String,
    receipt_sha256_hex: String,
    layer_merkle_root: String,
    logits_sha256: String,
    geometry: GeometryJson,
    voucher_verified: bool,
    backend: String,
    elapsed_us: u64,
}

async fn infer_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<InferRequest>,
) -> Result<Response, ApiError> {
    if req.verify.is_some() {
        return Err(ApiError::bad_request(
            "server-side verify flag is forbidden by Dauntless protocol; verification is strictly client-side",
        ));
    }
    if req.prompt.is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    if req.max_tokens == 0 {
        return Err(ApiError::bad_request("max_tokens must be >= 1"));
    }

    let req_session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(parse_or_derive_32);

    let user_pubkey = match &req.user_pubkey {
        Some(u) if !u.trim().is_empty() => Some(parse_pubkey_32(u.trim())?),
        _ => None,
    };

    let auth = authorize_request(
        &state,
        &headers,
        req.chunk_voucher.as_ref(),
        req_session_id,
        user_pubkey,
        req.max_tokens,
    )?;

    let session_id = req_session_id
        .or(auth.voucher_session_id)
        .unwrap_or_else(|| {
            let mut buf = [0u8; 32];
            rand::thread_rng().fill_bytes(&mut buf);
            buf
        });

    let out = state
        .engine
        .infer(
            session_id,
            req.model_id,
            &req.prompt,
            req.max_tokens,
            auth.voucher_verified,
        )
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let preimage = out.receipt.encode_preimage();
    let total_tiles =
        (out.layer_count as u32) * (out.phase_count as u32) * (out.tile_count as u32);
    let session_id_hex = hex::encode(out.session_id);
    let receipt_sig_hex = hex::encode(out.receipt.ed25519_sig);

    let body = InferResponse {
        session_id: session_id_hex.clone(),
        model_id: out.model_id,
        model_weight_root: hex::encode(out.model_weight_root),
        output_tokens: out.receipt.output_tokens.clone(),
        receipt: ReceiptJson {
            domain: String::from_utf8_lossy(&RECEIPT_DOMAIN).into_owned(),
            session_id: hex::encode(out.receipt.session_id),
            model_id: out.receipt.model_id,
            prompt_hash: hex::encode(out.receipt.prompt_hash),
            output_tokens: out.receipt.output_tokens.clone(),
            layer_merkle_root: hex::encode(out.receipt.layer_merkle_root),
            logits_sha256: hex::encode(out.receipt.logits_sha256),
            node_pubkey: state.node_address.to_string(),
            node_pubkey_hex: hex::encode(out.receipt.node_pubkey),
            preimage_hex: hex::encode(&preimage),
        },
        receipt_sig_hex: receipt_sig_hex.clone(),
        receipt_sha256_hex: hex::encode(out.receipt.sha256()),
        layer_merkle_root: hex::encode(out.receipt.layer_merkle_root),
        logits_sha256: hex::encode(out.receipt.logits_sha256),
        geometry: GeometryJson {
            layer_count: out.layer_count,
            phase_count: out.phase_count,
            tile_count: out.tile_count,
            round_shift: out.round_shift,
            total_tiles,
        },
        voucher_verified: out.voucher_verified,
        backend: out.backend,
        elapsed_us: out.elapsed_us,
    };

    let actual_tokens = out.receipt.output_tokens.len().max(1) as u64;
    let tokens_remaining = if let Some(ref kh) = auth.credit_key_hash {
        match state.credits.deduct_tokens(kh, actual_tokens) {
            Ok(rem) => Some(rem),
            Err(e) => {
                warn!(error = %e, "failed to persist credit deduction after infer");
                None
            }
        }
    } else {
        None
    };

    state.requests_served.fetch_add(1, Ordering::Relaxed);

    let mut resp = Json(body).into_response();
    attach_receipt_headers(
        resp.headers_mut(),
        &receipt_sig_hex,
        &session_id_hex,
        &state.config.program_id,
    );
    attach_tokens_remaining_header(resp.headers_mut(), tokens_remaining);
    Ok(resp)
}

fn verify_incoming_voucher(
    input: &ChunkVoucherInput,
    expected_session_id: Option<[u8; 32]>,
    node_pubkey: &[u8; 32],
    user_pubkey: Option<[u8; 32]>,
) -> Result<VerifiedVoucher, String> {
    let sig_bytes = hex::decode(&input.ed25519_sig_hex)
        .map_err(|_| "invalid chunk_voucher.ed25519_sig_hex".to_string())?;
    let ed25519_sig: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| "chunk_voucher.ed25519_sig_hex must be 64 bytes".to_string())?;

    let voucher = if let Some(pre_hex) = &input.preimage_hex {
        let pre = hex::decode(pre_hex)
            .map_err(|_| "invalid chunk_voucher.preimage_hex".to_string())?;
        ChunkVoucherView::parse(&pre)
            .map_err(|e| format!("invalid DAUNTLESS_CC_V01 voucher: {e:?}"))?
    } else {
        let sid = expected_session_id
            .or_else(|| {
                input
                    .session_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(parse_or_derive_32)
            })
            .ok_or_else(|| {
                "session_id is required when chunk_voucher omits preimage_hex".to_string()
            })?;
        let upk = match user_pubkey {
            Some(pk) => pk,
            None => match input
                .user_pubkey
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(s) => parse_pubkey_32_str(s)?,
                None => {
                    return Err(
                        "user_pubkey is required when chunk_voucher omits preimage_hex".to_string(),
                    );
                }
            },
        };
        let receipt_hash: [u8; 32] = match &input.chunk_receipt_hash_hex {
            Some(h) => parse_hex_32_str(h)?,
            None => [0u8; 32],
        };
        ChunkVoucherView {
            session_id: sid,
            user_pubkey: upk,
            node_pubkey: *node_pubkey,
            chunk_index: input
                .chunk_index
                .ok_or_else(|| "chunk_voucher.chunk_index required".to_string())?,
            chunk_tokens: input
                .chunk_tokens
                .ok_or_else(|| "chunk_voucher.chunk_tokens required".to_string())?,
            cumulative_tokens: input
                .cumulative_tokens
                .ok_or_else(|| "chunk_voucher.cumulative_tokens required".to_string())?,
            cumulative_lamports: input
                .cumulative_lamports
                .ok_or_else(|| "chunk_voucher.cumulative_lamports required".to_string())?,
            chunk_receipt_hash: receipt_hash,
        }
    };

    if let Some(sid) = expected_session_id {
        if voucher.session_id != sid {
            return Err("chunk_voucher session_id mismatch".to_string());
        }
    }
    if &voucher.node_pubkey != node_pubkey {
        return Err("chunk_voucher node_pubkey mismatch".to_string());
    }
    if let Some(upk) = user_pubkey {
        if voucher.user_pubkey != upk {
            return Err("chunk_voucher user_pubkey mismatch".to_string());
        }
    }
    if voucher.chunk_tokens < MIN_CHUNK_TOKENS || voucher.chunk_tokens > MAX_CHUNK_TOKENS {
        return Err(format!(
            "chunk_voucher chunk_tokens {} outside [{MIN_CHUNK_TOKENS}, {MAX_CHUNK_TOKENS}]",
            voucher.chunk_tokens
        ));
    }
    let cumulative_lamports = voucher.cumulative_lamports;
    let session_id = voucher.session_id;
    let signed = SignedChunkVoucher {
        voucher,
        ed25519_sig,
    };
    if !signed.verify_strict() {
        return Err("chunk_voucher Ed25519 signature verification failed".to_string());
    }
    Ok(VerifiedVoucher {
        session_id,
        cumulative_lamports,
    })
}

// ============================================================================
// POST /v1/dispute/midpoint
// ============================================================================

#[derive(Deserialize)]
struct MidpointRequest {
    session_id: String,
    #[serde(default = "default_flat_stage")]
    stage: u8,
    range_lo: u16,
    range_hi: u16,
    #[serde(default)]
    disputed_layer: u16,
    #[serde(default)]
    disputed_phase: u16,
}

fn default_flat_stage() -> u8 {
    u8::MAX
}

#[derive(Serialize)]
struct MidpointResponse {
    session_id: String,
    stage: u8,
    mid: u16,
    boundary_step: usize,
    mid_hash_hex: String,
    left_hash_hex: String,
    right_hash_hex: String,
    node_pubkey: String,
}

async fn dispute_midpoint_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MidpointRequest>,
) -> Result<Json<MidpointResponse>, ApiError> {
    let session_id = parse_or_derive_32(req.session_id.trim());
    let def = state
        .engine
        .defender_midpoint(
            &session_id,
            req.stage,
            req.range_lo,
            req.range_hi,
            req.disputed_layer,
            req.disputed_phase,
        )
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("not found") {
                ApiError::not_found(msg)
            } else {
                ApiError::bad_request(msg)
            }
        })?;

    Ok(Json(MidpointResponse {
        session_id: hex::encode(def.session_id),
        stage: def.stage,
        mid: def.mid,
        boundary_step: def.boundary_step,
        mid_hash_hex: hex::encode(def.mid_hash),
        left_hash_hex: hex::encode(def.left_hash),
        right_hash_hex: hex::encode(def.right_hash),
        node_pubkey: state.node_address.to_string(),
    }))
}

// ============================================================================
// POST /v1/dispute/tile-proof
// ============================================================================

#[derive(Deserialize)]
struct TileProofRequest {
    session_id: String,
    #[serde(default)]
    global_tile_idx: Option<u32>,
    #[serde(default)]
    disputed_layer: Option<u16>,
    #[serde(default)]
    disputed_phase: Option<u16>,
    #[serde(default)]
    disputed_tile: Option<u16>,
}

#[derive(Serialize)]
struct TileProofResponse {
    session_id: String,
    model_weight_root_hex: String,
    disputed_layer: u16,
    disputed_phase: u16,
    disputed_tile: u16,
    global_tile_idx: u32,
    proof_depth: u8,
    proof_nodes_hex: String,
    chain_in_hex: String,
    x_q20_hex: String,
    acc_in_hex: String,
    q4k_block_hex: String,
    left_hash_hex: String,
    expected_right_hash_hex: String,
    acc_out_hex: String,
    y_q24: i64,
    resolve_ix_data_hex: String,
    node_pubkey: String,
}

async fn dispute_tile_proof_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TileProofRequest>,
) -> Result<Json<TileProofResponse>, ApiError> {
    let session_id = parse_or_derive_32(req.session_id.trim());

    let (layer, phase, tile) = if let Some(idx) = req.global_tile_idx {
        // Default 4x4x4 court geometry (64 tiles)
        let l = (idx / 16) as u16;
        let p = ((idx % 16) / 4) as u16;
        let t = (idx % 4) as u16;
        (l, p, t)
    } else {
        (
            req.disputed_layer.unwrap_or(0),
            req.disputed_phase.unwrap_or(0),
            req.disputed_tile.unwrap_or(0),
        )
    };

    let def = state
        .engine
        .defender_tile_proof(&session_id, layer, phase, tile)
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("not found") {
                ApiError::not_found(msg)
            } else if msg.contains("internal invariant") {
                ApiError::internal(msg)
            } else {
                ApiError::bad_request(msg)
            }
        })?;

    Ok(Json(TileProofResponse {
        session_id: hex::encode(def.session_id),
        model_weight_root_hex: hex::encode(def.model_weight_root),
        disputed_layer: def.disputed_layer,
        disputed_phase: def.disputed_phase,
        disputed_tile: def.disputed_tile,
        global_tile_idx: def.global_tile_idx,
        proof_depth: def.witness.proof_depth,
        proof_nodes_hex: hex::encode(&def.witness.proof_nodes),
        chain_in_hex: hex::encode(def.witness.chain_in),
        x_q20_hex: hex::encode(def.witness.x_q20_bytes),
        acc_in_hex: hex::encode(def.witness.acc_in_bytes),
        q4k_block_hex: hex::encode(def.witness.q4k_block),
        left_hash_hex: hex::encode(def.left_hash),
        expected_right_hash_hex: hex::encode(def.expected_right_hash),
        acc_out_hex: hex::encode(acc_to_bytes(def.acc_out)),
        y_q24: def.y_q24,
        resolve_ix_data_hex: hex::encode(&def.resolve_ix_data),
        node_pubkey: state.node_address.to_string(),
    }))
}

// ============================================================================
// POST /v1/dispute/commitment (Lazy Bisection Commitment Generator Hook)
// ============================================================================

#[derive(Deserialize)]
struct DisputeCommitmentRequest {
    session_id: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    model_id: Option<u32>,
    step_index: u64,
}

#[derive(Serialize)]
struct DisputeCommitmentResponse {
    session_id: String,
    model_id: u32,
    weights_root_hex: String,
    total_steps: u64,
    max_rounds: u8,
    step_index: u64,
    step_hash_hex: String,
    final_root_hex: String,
    trace_materialized_now: bool,
    node_pubkey: String,
}

async fn dispute_commitment_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DisputeCommitmentRequest>,
) -> Result<Json<DisputeCommitmentResponse>, ApiError> {
    let session_id = parse_or_derive_32(req.session_id.trim());
    let commitment = state
        .engine
        .generate_bisection_commitment(
            &session_id,
            req.prompt.as_deref().map(str::as_bytes),
            req.model_id,
            req.step_index,
        )
        .map_err(|e| {
            let msg = e.to_string();
            if msg.contains("not found") {
                ApiError::not_found(msg)
            } else {
                ApiError::bad_request(msg)
            }
        })?;

    Ok(Json(DisputeCommitmentResponse {
        session_id: hex::encode(commitment.session_id),
        model_id: commitment.model_id,
        weights_root_hex: hex::encode(commitment.weights_root),
        total_steps: commitment.total_steps,
        max_rounds: commitment.max_rounds,
        step_index: commitment.step_index,
        step_hash_hex: hex::encode(commitment.step_hash),
        final_root_hex: hex::encode(commitment.final_root),
        trace_materialized_now: commitment.trace_materialized_now,
        node_pubkey: state.node_address.to_string(),
    }))
}

// ============================================================================
// Parsing Helpers
// ============================================================================

fn parse_hex_32_str(s: &str) -> Result<[u8; 32], String> {
    let raw = hex::decode(s).map_err(|_| "expected 64-char hex string".to_string())?;
    raw.try_into()
        .map_err(|_| "expected exactly 32 bytes hex".to_string())
}

fn parse_pubkey_32_str(s: &str) -> Result<[u8; 32], String> {
    if s.len() == 64 {
        if let Ok(arr) = parse_hex_32_str(s) {
            return Ok(arr);
        }
    }
    let addr = Address::from_str(s)
        .map_err(|_| "invalid pubkey (expected base58 or 64-char hex)".to_string())?;
    Ok(*addr.as_array())
}

fn parse_pubkey_32(s: &str) -> Result<[u8; 32], ApiError> {
    parse_pubkey_32_str(s).map_err(ApiError::bad_request)
}

fn parse_or_derive_32(s: &str) -> [u8; 32] {
    if s.len() == 64 {
        if let Ok(raw) = hex::decode(s) {
            if let Ok(arr) = <[u8; 32]>::try_from(raw) {
                return arr;
            }
        }
    }
    if let Ok(addr) = Address::from_str(s) {
        return *addr.as_array();
    }
    CourtSha::hashv(&[b"DAUNTLESS_SID_V1", s.as_bytes()])
}
