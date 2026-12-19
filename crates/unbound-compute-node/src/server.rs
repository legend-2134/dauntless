//! Production Axum HTTP API for Genesis Node #1 (`dauntless-compute-node`):
//! - `GET /health`
//! - `GET /v1/node-info`
//! - `POST /v1/infer`
//! - `POST /v1/dispute/midpoint`
//! - `POST /v1/dispute/tile-proof`

use crate::cuda_ffi::GpuStatus;
use crate::engine::{ComputeEngine, ModelInfo};
use crate::solana_ops::{fetch_node_bond_status, BondStatusSummary};
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use solana_address::Address;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use tower_http::cors::{Any, CorsLayer};
use unbound_common::vminfer::engine::Sha;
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

pub struct NodeConfig {
    pub node_name: String,
    pub program_id: Address,
    pub lamports_per_token: u64,
    /// Optional Solana JSON-RPC URL for live bond status queries (NEVER logged or returned).
    pub rpc_url: Option<String>,
}

pub struct AppState {
    pub config: NodeConfig,
    pub engine: ComputeEngine,
    pub http: Client,
    pub node_address: Address,
    pub node_bond_pda: Address,
    pub node_bond_bump: u8,
}

impl AppState {
    pub fn new(config: NodeConfig, engine: ComputeEngine) -> Self {
        let node_bytes = engine.node_pubkey_bytes();
        let node_address = Address::new_from_array(node_bytes);
        let (node_bond_pda, node_bond_bump) = find_node_pda(&config.program_id, &node_bytes);
        let http = Client::builder()
            .timeout(Duration::from_secs(3))
            .build()
            .expect("reqwest client");
        Self {
            config,
            engine,
            http,
            node_address,
            node_bond_pda,
            node_bond_bump,
        }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/node-info", get(node_info_handler))
        .route("/v1/infer", post(infer_handler))
        .route("/v1/dispute/midpoint", post(dispute_midpoint_handler))
        .route("/v1/dispute/tile-proof", post(dispute_tile_proof_handler))
        .layer(cors)
        .with_state(state)
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }

    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(serde_json::json!({
                "error": self.message,
            })),
        )
            .into_response()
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
    active_sessions: usize,
    bond_status: BondStatusSummary,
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
        active_sessions: state.engine.active_sessions(),
        bond_status,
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
    })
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
    Json(req): Json<InferRequest>,
) -> Result<Json<InferResponse>, ApiError> {
    if req.prompt.is_empty() {
        return Err(ApiError::bad_request("prompt must not be empty"));
    }
    if req.max_tokens == 0 {
        return Err(ApiError::bad_request("max_tokens must be >= 1"));
    }

    let session_id = match &req.session_id {
        Some(s) if !s.trim().is_empty() => parse_or_derive_32(s.trim()),
        _ => {
            let mut buf = [0u8; 32];
            rand::thread_rng().fill_bytes(&mut buf);
            buf
        }
    };

    let user_pubkey = match &req.user_pubkey {
        Some(u) if !u.trim().is_empty() => Some(parse_pubkey_32(u.trim())?),
        _ => None,
    };

    let voucher_verified = if let Some(v) = &req.chunk_voucher {
        verify_incoming_voucher(v, &session_id, &state.engine.node_pubkey_bytes(), user_pubkey)?;
        true
    } else {
        false
    };

    let out = state
        .engine
        .infer(
            session_id,
            req.model_id,
            &req.prompt,
            req.max_tokens,
            voucher_verified,
        )
        .map_err(|e| ApiError::bad_request(e.to_string()))?;

    let preimage = out.receipt.encode_preimage();
    let total_tiles =
        (out.layer_count as u32) * (out.phase_count as u32) * (out.tile_count as u32);

    Ok(Json(InferResponse {
        session_id: hex::encode(out.session_id),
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
        receipt_sig_hex: hex::encode(out.receipt.ed25519_sig),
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
    }))
}

fn verify_incoming_voucher(
    input: &ChunkVoucherInput,
    session_id: &[u8; 32],
    node_pubkey: &[u8; 32],
    user_pubkey: Option<[u8; 32]>,
) -> Result<(), ApiError> {
    let sig_bytes = hex::decode(&input.ed25519_sig_hex)
        .map_err(|_| ApiError::bad_request("invalid chunk_voucher.ed25519_sig_hex"))?;
    let ed25519_sig: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| ApiError::bad_request("chunk_voucher.ed25519_sig_hex must be 64 bytes"))?;

    let voucher = if let Some(pre_hex) = &input.preimage_hex {
        let pre = hex::decode(pre_hex)
            .map_err(|_| ApiError::bad_request("invalid chunk_voucher.preimage_hex"))?;
        ChunkVoucherView::parse(&pre)
            .map_err(|e| ApiError::bad_request(format!("invalid DAUNTLESS_CC_V01 voucher: {e:?}")))?
    } else {
        let upk = user_pubkey.ok_or_else(|| {
            ApiError::bad_request("user_pubkey is required when chunk_voucher omits preimage_hex")
        })?;
        let receipt_hash: [u8; 32] = match &input.chunk_receipt_hash_hex {
            Some(h) => parse_hex_32(h)?,
            None => [0u8; 32],
        };
        ChunkVoucherView {
            session_id: *session_id,
            user_pubkey: upk,
            node_pubkey: *node_pubkey,
            chunk_index: input
                .chunk_index
                .ok_or_else(|| ApiError::bad_request("chunk_voucher.chunk_index required"))?,
            chunk_tokens: input
                .chunk_tokens
                .ok_or_else(|| ApiError::bad_request("chunk_voucher.chunk_tokens required"))?,
            cumulative_tokens: input
                .cumulative_tokens
                .ok_or_else(|| ApiError::bad_request("chunk_voucher.cumulative_tokens required"))?,
            cumulative_lamports: input.cumulative_lamports.ok_or_else(|| {
                ApiError::bad_request("chunk_voucher.cumulative_lamports required")
            })?,
            chunk_receipt_hash: receipt_hash,
        }
    };

    if &voucher.session_id != session_id {
        return Err(ApiError::bad_request("chunk_voucher session_id mismatch"));
    }
    if &voucher.node_pubkey != node_pubkey {
        return Err(ApiError::bad_request("chunk_voucher node_pubkey mismatch"));
    }
    if let Some(upk) = user_pubkey {
        if voucher.user_pubkey != upk {
            return Err(ApiError::bad_request("chunk_voucher user_pubkey mismatch"));
        }
    }
    if voucher.chunk_tokens < MIN_CHUNK_TOKENS || voucher.chunk_tokens > MAX_CHUNK_TOKENS {
        return Err(ApiError::bad_request(format!(
            "chunk_voucher chunk_tokens {} outside [{MIN_CHUNK_TOKENS}, {MAX_CHUNK_TOKENS}]",
            voucher.chunk_tokens
        )));
    }
    let signed = SignedChunkVoucher {
        voucher,
        ed25519_sig,
    };
    if !signed.verify_strict() {
        return Err(ApiError::bad_request(
            "chunk_voucher Ed25519 signature verification failed",
        ));
    }
    Ok(())
}

// ============================================================================
// POST /v1/dispute/midpoint
// ============================================================================

#[derive(Deserialize)]
struct MidpointRequest {
    session_id: String,
    stage: u8,
    range_lo: u16,
    range_hi: u16,
    #[serde(default)]
    disputed_layer: u16,
    #[serde(default)]
    disputed_phase: u16,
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
// Parsing Helpers
// ============================================================================

fn parse_hex_32(s: &str) -> Result<[u8; 32], ApiError> {
    let raw = hex::decode(s).map_err(|_| ApiError::bad_request("expected 64-char hex string"))?;
    raw.try_into()
        .map_err(|_| ApiError::bad_request("expected exactly 32 bytes hex"))
}

fn parse_pubkey_32(s: &str) -> Result<[u8; 32], ApiError> {
    if s.len() == 64 {
        if let Ok(arr) = parse_hex_32(s) {
            return Ok(arr);
        }
    }
    let addr = Address::from_str(s)
        .map_err(|_| ApiError::bad_request("invalid pubkey (expected base58 or 64-char hex)"))?;
    Ok(*addr.as_array())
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
