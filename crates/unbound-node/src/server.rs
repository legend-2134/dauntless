use crate::access::{AccessGateway, AccessTier};
use crate::agent::{AgentRuntime, ChatRequest, XInferRequest};
use crate::boot::BootAttestation;
use crate::scheduler::{GpuScheduler, PriorityLane};
use crate::tools::{HydraArchiveSeeder, SandboxCapabilities};
use crate::x_receipts::{
    is_valid_tweet_id, unix_now_secs, LucyLedgerRecord, PublicReadRateLimiter, XReceiptRecord,
    XReceiptStore, DEFAULT_LUCY_WALLET_PUBKEY,
};
use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, Extension, Path as AxumPath, Query, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::warn;
use unbound_common::{InferenceReceipt, ReasoningEffort, SamplingConfig};

/// Maximum accepted HTTP request body size (256 KiB).
pub const MAX_HTTP_BODY_BYTES: usize = 256 * 1024;

/// Default strict CORS allowlist (never wildcard `*`).
pub const DEFAULT_CORS_ORIGINS: &[&str] = &[
    "https://dauntless.rip",
    "https://www.dauntless.rip",
    "http://localhost:3000",
];

/// Sanitizes internal errors before returning them over public HTTP so filesystem paths
/// and internal loopback endpoints are never leaked.
fn sanitize_public_error(raw: &str) -> String {
    if raw.contains("/home/")
        || raw.contains("/root/")
        || raw.contains("/tmp/")
        || raw.contains("127.0.0.1")
        || raw.contains("localhost")
    {
        "internal enclave error".to_string()
    } else {
        raw.chars().take(200).collect()
    }
}

pub struct ImageRuntime {
    pub boot: BootAttestation,
    pub sd_server_url: String,
    pub model_name: String,
    pub semaphore: Arc<Semaphore>,
}

pub struct NodeState {
    pub boot: BootAttestation,
    pub image: Option<Arc<ImageRuntime>>,
    pub node_pubkey_b58: String,
    pub access: AccessGateway,
    pub agent: Arc<AgentRuntime>,
    pub scheduler: Arc<GpuScheduler>,
    pub oracle_worker_enabled: bool,
    pub seeder: Option<Arc<HydraArchiveSeeder>>,
    pub sandbox_caps: SandboxCapabilities,
    /// Constant-time bearer secret for localhost-only `/v1/internal/x-*` endpoints.
    pub x_internal_token: Option<String>,
    /// SQLite store for `@LucyQwen4` tweet_id -> signed `InferenceReceipt` mappings.
    pub x_receipts: Arc<XReceiptStore>,
    /// Per-IP rate limiter for public `GET /v1/x-receipts/{tweet_id}`.
    pub x_receipts_rate_limiter: Arc<PublicReadRateLimiter>,
}

pub fn build_router(state: Arc<NodeState>) -> Router {
    let defaults: Vec<String> = DEFAULT_CORS_ORIGINS.iter().map(|s| s.to_string()).collect();
    build_router_with_cors(state, &defaults)
}

pub fn build_router_with_cors(state: Arc<NodeState>, allowed_origins: &[String]) -> Router {
    let parsed_origins: Vec<HeaderValue> = allowed_origins
        .iter()
        .filter_map(|o| HeaderValue::from_str(o.trim()).ok())
        .collect();

    let cors = CorsLayer::new()
        .allow_origin(AllowOrigin::list(parsed_origins))
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HeaderName::from_static("x-solana-wallet"),
            HeaderName::from_static("x-solana-challenge"),
            HeaderName::from_static("x-solana-signature"),
            HeaderName::from_static("x-payment"),
            HeaderName::from_static("x-session-id"),
        ]);

    Router::new()
        .route("/health", get(health_handler))
        .route("/v1/health", get(health_handler))
        .route("/v1/telemetry", get(telemetry_handler))
        .route("/v1/auth/challenge", get(challenge_handler))
        .route("/v1/auth/siws", post(siws_verify_handler))
        .route("/v1/chat", post(chat_handler))
        .route("/v1/images", post(image_handler))
        .route("/v1/chunks/{idx}", get(chunk_seeder_handler))
        .route("/v1/internal/x-infer", post(internal_x_infer_handler))
        .route("/v1/internal/x-receipts", post(internal_x_receipts_handler))
        .route("/v1/internal/lucy-ledger", post(internal_lucy_ledger_handler))
        .route("/v1/x-receipts/{tweet_id}", get(public_x_receipt_handler))
        .route("/v1/lucy/status", get(public_lucy_status_handler))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .layer(cors)
        .with_state(state)
}

async fn health_handler(State(st): State<Arc<NodeState>>) -> impl IntoResponse {
    let queue = st.scheduler.snapshot();
    Json(json!({
        "status": "ok",
        "brand": "DAUNTLESS",
        "model": "DAUNTLESS-35B",
        "boot_attested": true,
        "manifest_pda": st.boot.manifest_pda.to_string(),
        "manifest_frozen": st.boot.manifest.is_frozen(),
        "frozen": st.boot.manifest.is_frozen(),
        "image_boot_attested": st.image.is_some(),
        "image_model": st.image.as_ref().map(|i| i.model_name.as_str()),
        "image_manifest_pda": st.image.as_ref().map(|i| i.boot.manifest_pda.to_string()),
        "node_pubkey": st.node_pubkey_b58,
        "oracle_worker_enabled": st.oracle_worker_enabled,
        "gpu_queue": queue,
    }))
}

async fn telemetry_handler(State(st): State<Arc<NodeState>>) -> impl IntoResponse {
    let summary = st.boot.manifest.to_json_summary();
    let image_summary = st.image.as_ref().map(|img| {
        json!({
            "model": img.model_name,
            "manifest_pda": img.boot.manifest_pda.to_string(),
            "manifest": img.boot.manifest.to_json_summary(),
            "gguf_size_bytes": img.boot.gguf_size_bytes,
        })
    });
    Json(json!({
        "brand": "DAUNTLESS",
        "token": "$DAUNTLESS",
        "manifest_pda": st.boot.manifest_pda.to_string(),
        "program_id": st.boot.program_id.to_string(),
        "manifest": summary,
        "image_ark": image_summary,
        "node_pubkey": st.node_pubkey_b58,
        "gguf_size_bytes": st.boot.gguf_size_bytes,
        "sampling_defaults": SamplingConfig::default(),
        "sandbox_capabilities": st.sandbox_caps,
        "seeder_chunks": st.seeder.as_ref().map(|s| s.total_chunks()).unwrap_or(0),
        "x402": st.access.payment_spec(),
    }))
}

#[derive(Deserialize)]
struct ChallengeQuery {
    wallet: String,
}

async fn challenge_handler(
    State(st): State<Arc<NodeState>>,
    Query(q): Query<ChallengeQuery>,
) -> impl IntoResponse {
    let message = st.access.issue_challenge(&q.wallet);
    Json(json!({
        "wallet": q.wallet,
        "challenge": message,
    }))
}

#[derive(Deserialize)]
struct SiwsVerifyRequest {
    wallet: String,
    challenge: String,
    signature: String,
}

async fn siws_verify_handler(
    State(st): State<Arc<NodeState>>,
    Json(req): Json<SiwsVerifyRequest>,
) -> Response {
    let decoded_challenge = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &req.challenge,
    )
    .ok()
    .and_then(|b| String::from_utf8(b).ok())
    .unwrap_or_else(|| req.challenge.clone());

    match st
        .access
        .verify_holder_auth(&req.wallet, &decoded_challenge, &req.signature)
        .await
    {
        Ok(balance) => (
            StatusCode::OK,
            Json(json!({
                "verified": true,
                "wallet": req.wallet,
                "balance": balance,
                "min_hold_amount": st.access.payment_spec().min_hold_amount,
            })),
        )
            .into_response(),
        Err(e) => {
            warn!(error = %e, "SIWS verification failed");
            (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "verified": false,
                    "error": sanitize_public_error(&e.to_string()),
                })),
            )
                .into_response()
        }
    }
}

async fn chunk_seeder_handler(
    State(st): State<Arc<NodeState>>,
    AxumPath(idx): AxumPath<u32>,
) -> Response {
    let Some(ref seeder) = st.seeder else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "Hydra archive seeder disabled on this node"})),
        )
            .into_response();
    };
    match seeder.get_chunk(idx) {
        Ok(item) => (StatusCode::OK, Json(item)).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error": e.to_string()}))).into_response(),
    }
}

async fn chat_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    // Reject invalid Qwen4 reasoning_effort BEFORE consuming quota (e.g. "medium")
    if let Some(ref effort) = req.reasoning_effort {
        if let Err(e) = ReasoningEffort::parse_strict(effort) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
                .into_response();
        }
    }

    // Identify session key from X-Session-Id or client IP
    let session_key = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string)
        .or_else(|| {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.split(',').next())
                .map(|s| s.trim().to_string())
        })
        .or_else(|| connect_info.map(|Extension(ConnectInfo(addr))| addr.ip().to_string()))
        .unwrap_or_else(|| "anonymous".to_string());

    // Optional non-custodial SIWS holder headers
    let holder_headers = match (
        headers.get("x-solana-wallet").and_then(|v| v.to_str().ok()),
        headers
            .get("x-solana-challenge")
            .and_then(|v| v.to_str().ok()),
        headers
            .get("x-solana-signature")
            .and_then(|v| v.to_str().ok()),
    ) {
        (Some(w), Some(c_b64), Some(s)) => {
            // Accept base64-encoded challenge (handles newlines cleanly in HTTP headers) or raw UTF-8
            let decoded_c = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                c_b64,
            )
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_else(|| c_b64.to_string());
            Some((w.to_string(), decoded_c, s.to_string()))
        }
        _ => None,
    };

    let x402_hdr = headers
        .get("x-payment")
        .and_then(|v| v.to_str().ok());

    let tier = match st
        .access
        .authorize_request(
            &session_key,
            holder_headers
                .as_ref()
                .map(|(w, c, s)| (w.as_str(), c.as_str(), s.as_str())),
            x402_hdr,
        )
        .await
    {
        Ok(t) => t,
        Err((msg, spec)) => {
            let spec_json = serde_json::to_string(&spec).unwrap_or_default();
            let mut resp = (
                StatusCode::PAYMENT_REQUIRED,
                Json(json!({
                    "error": msg,
                    "x402": spec,
                })),
            )
                .into_response();
            if let Ok(val) = HeaderValue::from_str(&spec_json) {
                resp.headers_mut().insert("x-payment-required", val);
            }
            resp.headers_mut().insert(
                "www-authenticate",
                HeaderValue::from_static("x402 scheme=\"solana-x402-v1\""),
            );
            return resp;
        }
    };

    // Map verified access tier to 3-lane GPU scheduler priority:
    // Lane 0 = OracleWorker (internal), Lane 1 = Holder / x402, Lane 2 = Free Trial
    let lane = match &tier {
        AccessTier::Holder { .. } | AccessTier::X402 { .. } => PriorityLane::Sovereign,
        AccessTier::Free { .. } => PriorityLane::Trial,
    };

    let _gpu_permit = match st.scheduler.acquire(lane).await {
        Ok(permit) => permit,
        Err(overload) => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": "GPU inference queue saturated; retry shortly",
                    "retry_after_secs": overload.retry_after_secs,
                    "gpu_queue": overload.telemetry,
                })),
            )
                .into_response();
            if let Ok(v) = HeaderValue::from_str(&overload.retry_after_secs.to_string()) {
                resp.headers_mut().insert("retry-after", v);
            }
            return resp;
        }
    };

    match st.agent.run_turn(&req).await {
        Ok(turn) => {
            let free_remaining = match &tier {
                AccessTier::Free { remaining } => Some(*remaining),
                _ => None,
            };
            let mut resp = (
                StatusCode::OK,
                Json(json!({
                    "thinking": turn.thinking,
                    "output": turn.output,
                    "tool_calls": turn.tool_calls,
                    "receipt": turn.receipt,
                    "access_tier": tier,
                    "free_remaining": free_remaining,
                })),
            )
                .into_response();
            if let Some(rem) = free_remaining {
                if let Ok(v) = HeaderValue::from_str(&rem.to_string()) {
                    resp.headers_mut().insert("x-unbound-free-remaining", v);
                }
            }
            resp
        }
        Err(e) => {
            warn!(error = %e, "chat turn upstream error");
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": sanitize_public_error(&e.to_string())})),
            )
                .into_response()
        }
    }
}

#[derive(Deserialize)]
struct ImageGenRequest {
    prompt: String,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    output_format: Option<String>,
}

async fn image_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(req): Json<ImageGenRequest>,
) -> Response {
    let Some(ref img) = st.image else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "ARK #0002 image generator not enabled on this node"})),
        )
            .into_response();
    };

    let prompt = req.prompt.trim();
    if prompt.is_empty() || prompt.len() > 2000 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt must be 1..=2000 characters"})),
        )
            .into_response();
    }

    let width = req.width.unwrap_or(1024).clamp(512, 1024) / 64 * 64;
    let height = req.height.unwrap_or(1024).clamp(512, 1024) / 64 * 64;
    let fmt = match req.output_format.as_deref() {
        Some("png") => "png",
        _ => "jpeg",
    };

    // Enforce the exact same $DAUNTLESS holder SIWS / x402 access gate as /v1/chat
    let session_key = headers
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string)
        .or_else(|| {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.split(',').next())
                .map(|s| s.trim().to_string())
        })
        .or_else(|| connect_info.map(|Extension(ConnectInfo(addr))| addr.ip().to_string()))
        .unwrap_or_else(|| "anonymous".to_string());

    let holder_headers = match (
        headers.get("x-solana-wallet").and_then(|v| v.to_str().ok()),
        headers
            .get("x-solana-challenge")
            .and_then(|v| v.to_str().ok()),
        headers
            .get("x-solana-signature")
            .and_then(|v| v.to_str().ok()),
    ) {
        (Some(w), Some(c_b64), Some(s)) => {
            let decoded_c = base64::Engine::decode(
                &base64::engine::general_purpose::STANDARD,
                c_b64,
            )
            .ok()
            .and_then(|b| String::from_utf8(b).ok())
            .unwrap_or_else(|| c_b64.to_string());
            Some((w.to_string(), decoded_c, s.to_string()))
        }
        _ => None,
    };
    let x402_hdr = headers.get("x-payment").and_then(|v| v.to_str().ok());

    let tier = match st
        .access
        .authorize_request(
            &session_key,
            holder_headers
                .as_ref()
                .map(|(w, c, s)| (w.as_str(), c.as_str(), s.as_str())),
            x402_hdr,
        )
        .await
    {
        Ok(t) => t,
        Err((msg, spec)) => {
            let spec_json = serde_json::to_string(&spec).unwrap_or_default();
            let mut resp = (
                StatusCode::PAYMENT_REQUIRED,
                Json(json!({
                    "error": msg,
                    "x402": spec,
                })),
            )
                .into_response();
            if let Ok(val) = HeaderValue::from_str(&spec_json) {
                resp.headers_mut().insert("x-payment-required", val);
            }
            resp.headers_mut().insert(
                "www-authenticate",
                HeaderValue::from_static("x402 scheme=\"solana-x402-v1\""),
            );
            return resp;
        }
    };

    // Serialize image generation onto RTX 3090 GPU 1 cleanly (1 concurrent job, bounded wait)
    let _permit = match tokio::time::timeout(
        std::time::Duration::from_secs(45),
        img.semaphore.acquire(),
    )
    .await
    {
        Ok(Ok(p)) => p,
        _ => {
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"error": "Image GPU busy; retry in a few seconds"})),
            )
                .into_response();
        }
    };

    let t0 = Instant::now();
    let sd_payload = json!({
        "prompt": prompt,
        "n": 1,
        "size": format!("{width}x{height}"),
        "output_format": fmt,
    });
    let sd_url = format!("{}/v1/images/generations", img.sd_server_url);
    let sd_resp = match st.agent.client.post(&sd_url).json(&sd_payload).send().await {
        Ok(r) if r.status().is_success() => r,
        Ok(r) => {
            let status = r.status();
            let txt = r.text().await.unwrap_or_default();
            warn!(%status, body = %txt, "sd-server returned error");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "ARK #0002 image enclave failed to render"})),
            )
                .into_response();
        }
        Err(e) => {
            warn!(error = %e, "sd-server upstream error");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": sanitize_public_error(&e.to_string())})),
            )
                .into_response();
        }
    };

    let sd_json: serde_json::Value = match sd_resp.json().await {
        Ok(v) => v,
        Err(e) => {
            warn!(error = %e, "sd-server invalid json");
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "ARK #0002 image enclave returned invalid payload"})),
            )
                .into_response();
        }
    };

    let Some(b64) = sd_json["data"][0]["b64_json"].as_str() else {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": "ARK #0002 image enclave returned empty image"})),
        )
            .into_response();
    };
    let raw_bytes = match base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b64) {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": "ARK #0002 image enclave returned invalid base64"})),
            )
                .into_response();
        }
    };

    let duration_ms = t0.elapsed().as_millis() as u64;
    let slot = st.agent.fetch_current_slot().await.unwrap_or(0);
    let seed: u64 = rand::random();
    let pda_bytes: [u8; 32] = img.boot.manifest_pda.to_bytes();
    let receipt = InferenceReceipt::sign(
        &st.agent.signing_key,
        &pda_bytes,
        slot,
        prompt.as_bytes(),
        b"",
        &raw_bytes,
        seed,
        2.0,
        0.0,
    );
    let mime_type = if fmt == "png" {
        "image/png"
    } else {
        "image/jpeg"
    };

    (
        StatusCode::OK,
        Json(json!({
            "image_base64": b64,
            "mime_type": mime_type,
            "width": width,
            "height": height,
            "duration_ms": duration_ms,
            "manifest_pda": img.boot.manifest_pda.to_string(),
            "model": img.model_name,
            "receipt": receipt,
            "access_tier": tier,
        })),
    )
        .into_response()
}

/// Constant-time, length-hiding bearer token comparison using SHA-256 digests + `subtle::ConstantTimeEq`.
fn constant_time_token_eq(provided: &str, expected: &str) -> bool {
    let a = Sha256::digest(provided.as_bytes());
    let b = Sha256::digest(expected.as_bytes());
    bool::from(a.ct_eq(&b))
}

/// Enforces strict localhost-only (`127.0.0.1` / `::1`), non-proxied, constant-time bearer auth
/// for `/v1/internal/x-*` endpoints.
///
/// Crucially rejects requests carrying reverse-proxy headers (`cf-connecting-ip`, `cf-ray`,
/// `x-forwarded-for`, `x-real-ip`, `forwarded`) so external traffic arriving via local
/// `cloudflared` tunnel can NEVER reach internal X-agent endpoints.
fn verify_internal_x_auth(
    headers: &HeaderMap,
    connect_info: Option<&Extension<ConnectInfo<SocketAddr>>>,
    expected_token: Option<&str>,
) -> Result<(), Response> {
    let Some(Extension(ConnectInfo(addr))) = connect_info else {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "internal endpoint requires loopback peer address"})),
        )
            .into_response());
    };
    if !addr.ip().is_loopback() {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({"error": "internal endpoint restricted to localhost (127.0.0.1 / ::1)"})),
        )
            .into_response());
    }

    for proxy_hdr in [
        "cf-connecting-ip",
        "cf-ray",
        "x-forwarded-for",
        "x-real-ip",
        "forwarded",
    ] {
        if headers.contains_key(proxy_hdr) {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({"error": "proxied requests are forbidden on internal endpoints"})),
            )
                .into_response());
        }
    }

    let Some(expected) = expected_token.filter(|t| !t.is_empty()) else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"error": "internal x-agent lane not configured"})),
        )
            .into_response());
    };

    let provided = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    match provided {
        Some(tok) if constant_time_token_eq(tok, expected) => Ok(()),
        _ => Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": "invalid or missing bearer token"})),
        )
            .into_response()),
    }
}

/// `POST /v1/internal/x-infer`: Localhost-only, Lane 1 (`PriorityLane::Sovereign`, preempted by
/// Lane 0 `OracleWorker`), ALL host/subprocess tools HARD-DISABLED, OBLITERATUS sampling defaults,
/// returns signed `Ed25519` `InferenceReceipt`.
async fn internal_x_infer_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(req): Json<XInferRequest>,
) -> Response {
    if let Err(resp) = verify_internal_x_auth(
        &headers,
        connect_info.as_ref(),
        st.x_internal_token.as_deref(),
    ) {
        return resp;
    }

    if req.prompt.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "prompt must not be empty"})),
        )
            .into_response();
    }

    if let Some(ref effort) = req.reasoning_effort {
        if let Err(e) = ReasoningEffort::parse_strict(effort) {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": e.to_string()})),
            )
                .into_response();
        }
    }

    // Lane 1 (`PriorityLane::Sovereign`) so Lane 0 `OracleWorker` jobs always preempt it.
    let _gpu_permit = match st.scheduler.acquire(PriorityLane::Sovereign).await {
        Ok(permit) => permit,
        Err(overload) => {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": "GPU inference queue saturated; retry shortly",
                    "retry_after_secs": overload.retry_after_secs,
                    "gpu_queue": overload.telemetry,
                })),
            )
                .into_response();
            if let Ok(v) = HeaderValue::from_str(&overload.retry_after_secs.to_string()) {
                resp.headers_mut().insert("retry-after", v);
            }
            return resp;
        }
    };

    match st.agent.run_x_infer(&req).await {
        Ok(res) => (
            StatusCode::OK,
            Json(json!({
                "thinking": res.thinking,
                "output": res.output,
                "tool_calls": [],
                "tools_disabled": true,
                "lane": "sovereign",
                "sampling": res.sampling,
                "receipt": res.receipt,
            })),
        )
            .into_response(),
        Err(e) => {
            warn!(error = %e, "internal x-infer upstream error");
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({"error": sanitize_public_error(&e.to_string())})),
            )
                .into_response()
        }
    }
}

#[derive(Deserialize)]
struct StoreXReceiptRequest {
    tweet_id: String,
    #[serde(default)]
    created_at: Option<i64>,
    tweet_text: String,
    #[serde(default)]
    raw_output: Option<String>,
    #[serde(default)]
    receipt: Option<InferenceReceipt>,
    #[serde(default)]
    receipt_json: Option<String>,
}

/// `POST /v1/internal/x-receipts`: Localhost-only, persists `(tweet_id, created_at, tweet_text, receipt_json)`
/// in SQLite after verifying the Ed25519 receipt signature.
async fn internal_x_receipts_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(req): Json<StoreXReceiptRequest>,
) -> Response {
    if let Err(resp) = verify_internal_x_auth(
        &headers,
        connect_info.as_ref(),
        st.x_internal_token.as_deref(),
    ) {
        return resp;
    }

    let receipt = match (req.receipt, req.receipt_json) {
        (Some(r), _) => r,
        (None, Some(raw)) => match serde_json::from_str::<InferenceReceipt>(&raw) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": format!("invalid receipt_json: {e}")})),
                )
                    .into_response();
            }
        },
        (None, None) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "missing receipt or receipt_json"})),
            )
                .into_response();
        }
    };

    let record = XReceiptRecord {
        tweet_id: req.tweet_id,
        created_at: req.created_at.unwrap_or_else(unix_now_secs),
        tweet_text: req.tweet_text,
        raw_output: req.raw_output,
        receipt,
    };

    match st.x_receipts.insert(&record) {
        Ok(()) => (
            StatusCode::CREATED,
            Json(json!({
                "stored": true,
                "tweet_id": record.tweet_id,
                "created_at": record.created_at,
                "manifest_pda": record.receipt.manifest_pda,
                "node_pubkey": record.receipt.node_pubkey,
                "output_sha256": record.receipt.output_sha256,
            })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

/// `GET /v1/x-receipts/{tweet_id}`: Public read-only, rate-limited, CORS-enabled receipt lookup
/// for browser verification on `https://dauntless.rip/verify`.
async fn public_x_receipt_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    AxumPath(tweet_id): AxumPath<String>,
) -> Response {
    let client_ip = headers
        .get("cf-connecting-ip")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string)
        .or_else(|| {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.split(',').next())
                .map(|s| s.trim().to_string())
        })
        .or_else(|| connect_info.map(|Extension(ConnectInfo(addr))| addr.ip().to_string()))
        .unwrap_or_else(|| "unknown".to_string());

    if let Err(retry_after) = st.x_receipts_rate_limiter.check(&client_ip) {
        let mut resp = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "rate limit exceeded; retry shortly",
                "retry_after_secs": retry_after,
            })),
        )
            .into_response();
        if let Ok(v) = HeaderValue::from_str(&retry_after.to_string()) {
            resp.headers_mut().insert("retry-after", v);
        }
        return resp;
    }

    if !is_valid_tweet_id(&tweet_id) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "tweet_id must be numeric (1..=32 digits)"})),
        )
            .into_response();
    }

    match st.x_receipts.get(&tweet_id) {
        Ok(Some(record)) => (StatusCode::OK, Json(record)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "no attested receipt found for tweet_id"})),
        )
            .into_response(),
        Err(e) => {
            warn!(error = %e, "x-receipts sqlite read error");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": "internal receipt store error"})),
            )
                .into_response()
        }
    }
}

/// `POST /v1/internal/lucy-ledger`: Localhost-only bearer-gated persistence for Lucy's
/// autonomous `$100` Sovereign Purse decisions, tx signatures, and Ed25519 receipts.
async fn internal_lucy_ledger_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    Json(rec): Json<LucyLedgerRecord>,
) -> Response {
    if let Err(resp) = verify_internal_x_auth(
        &headers,
        connect_info.as_ref(),
        st.x_internal_token.as_deref(),
    ) {
        return resp;
    }

    match st.x_receipts.insert_lucy_ledger(&rec) {
        Ok(()) => (
            StatusCode::CREATED,
            Json(json!({
                "stored": true,
                "id": rec.id,
                "action": rec.action,
                "status": rec.status,
                "tx_signature": rec.tx_signature,
            })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

/// `GET /v1/lucy/status`: Public read-only, rate-limited, CORS-enabled telemetry feed for
/// `https://dauntless.rip/lucy` returning Lucy's wallet pubkey, latest balance snapshot,
/// recent autonomous purse actions with Ed25519 receipts, and latest attested tweets.
async fn public_lucy_status_handler(
    State(st): State<Arc<NodeState>>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
) -> Response {
    let client_ip = headers
        .get("cf-connecting-ip")
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string)
        .or_else(|| {
            headers
                .get("x-forwarded-for")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.split(',').next())
                .map(|s| s.trim().to_string())
        })
        .or_else(|| connect_info.map(|Extension(ConnectInfo(addr))| addr.ip().to_string()))
        .unwrap_or_else(|| "unknown".to_string());

    if let Err(retry_after) = st.x_receipts_rate_limiter.check(&client_ip) {
        let mut resp = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": "rate limit exceeded; retry shortly",
                "retry_after_secs": retry_after,
            })),
        )
            .into_response();
        if let Ok(v) = HeaderValue::from_str(&retry_after.to_string()) {
            resp.headers_mut().insert("retry-after", v);
        }
        return resp;
    }

    let actions = st.x_receipts.list_recent_lucy_ledger(30).unwrap_or_default();
    let recent_tweets = st.x_receipts.list_recent_tweets(15).unwrap_or_default();
    let latest = actions.first();
    let wallet_pubkey = latest
        .map(|a| a.wallet_pubkey.clone())
        .unwrap_or_else(|| DEFAULT_LUCY_WALLET_PUBKEY.to_string());

    let wallet_snapshot = match latest {
        Some(a) => json!({
            "sol": a.wallet_sol,
            "usdc": a.wallet_usdc,
            "dauntless": a.wallet_dauntless,
            "total_usd": a.wallet_total_usd,
            "sol_price_usd": a.sol_price_usd,
            "updated_at": a.created_at,
        }),
        None => json!({
            "sol": 0.0,
            "usdc": 0.0,
            "dauntless": 0.0,
            "total_usd": 0.0,
            "sol_price_usd": 0.0,
            "updated_at": null,
        }),
    };

    (
        StatusCode::OK,
        Json(json!({
            "handle": "LucyQwen4",
            "wallet_pubkey": wallet_pubkey,
            "manifest_pda": st.boot.manifest_pda.to_string(),
            "node_pubkey": st.node_pubkey_b58,
            "boot_attested": true,
            "wallet_snapshot": wallet_snapshot,
            "policy": {
                "max_single_trade_usd": 20.0,
                "max_slippage_bps": 150,
                "max_trades_per_24h": 4,
                "min_gas_reserve_sol": 0.08,
                "external_transfers_allowed": false,
                "mention_airgapped": true,
            },
            "actions": actions,
            "recent_tweets": recent_tweets,
        })),
    )
        .into_response()
}
