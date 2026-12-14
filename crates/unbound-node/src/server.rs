use crate::access::{AccessGateway, AccessTier};
use crate::agent::{AgentRuntime, ChatRequest};
use crate::boot::BootAttestation;
use crate::scheduler::{GpuScheduler, PriorityLane};
use crate::tools::{HydraArchiveSeeder, SandboxCapabilities};
use axum::{
    extract::{ConnectInfo, DefaultBodyLimit, Extension, Path as AxumPath, Query, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;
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
