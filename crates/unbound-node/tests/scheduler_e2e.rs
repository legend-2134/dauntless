use axum::{extract::State, routing::post, Json, Router};
use base64::Engine;
use ed25519_dalek::SigningKey;
use rand::RngCore;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_keypair::Keypair;
use solana_message::VersionedMessage;
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;
use unbound_common::onchain::{
    OracleFulfillMessage, ORACLE_FULFILL_MSG_LEN, REQUEST_DISCRIMINATOR, REQUEST_HEADER_SIZE,
};
use unbound_common::{sha256_bytes, ManifestState};
use unbound_node::access::{AccessConfig, AccessGateway, FREE_TIER_LIMIT};
use unbound_node::agent::AgentRuntime;
use unbound_node::boot::BootAttestation;
use unbound_node::oracle_worker::{OracleWorker, OracleWorkerConfig, ORACLE_MAX_TXV1_OUTPUT_BYTES};
use unbound_node::scheduler::{GpuScheduler, PriorityLane};
use unbound_node::server::{build_router, NodeState};
use unbound_node::tools::SandboxCapabilities;
use unbound_node::x_receipts::{PublicReadRateLimiter, XReceiptStore};

#[tokio::test]
async fn m9_3tier_priority_lane_preemption_order() {
    // 1 GPU slot, queue depth 8 -> saturate slot 0, enqueue Trial -> Sovereign -> Oracle
    // When slot 0 drops, wakeup order MUST be strictly: Oracle (Lane 0) -> Sovereign (Lane 1) -> Trial (Lane 2)!
    let sched = GpuScheduler::new(1, 8);
    let initial_permit = sched.acquire(PriorityLane::Trial).await.unwrap();

    let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

    // Spawn Trial (Lane 2) FIRST
    let s_trial = Arc::clone(&sched);
    let o_trial = Arc::clone(&order);
    let h_trial = tokio::spawn(async move {
        let _p = s_trial.acquire(PriorityLane::Trial).await.unwrap();
        o_trial.lock().unwrap().push("lane2_trial");
        tokio::time::sleep(Duration::from_millis(15)).await;
    });
    tokio::time::sleep(Duration::from_millis(10)).await;

    // Spawn Sovereign (Lane 1) SECOND
    let s_sov = Arc::clone(&sched);
    let o_sov = Arc::clone(&order);
    let h_sov = tokio::spawn(async move {
        let _p = s_sov.acquire(PriorityLane::Sovereign).await.unwrap();
        o_sov.lock().unwrap().push("lane1_sovereign");
        tokio::time::sleep(Duration::from_millis(15)).await;
    });
    tokio::time::sleep(Duration::from_millis(10)).await;

    // Spawn Oracle (Lane 0) THIRD (arrived LAST, must preempt BOTH!)
    let s_ora = Arc::clone(&sched);
    let o_ora = Arc::clone(&order);
    let h_ora = tokio::spawn(async move {
        let _p = s_ora.acquire(PriorityLane::Oracle).await.unwrap();
        o_ora.lock().unwrap().push("lane0_oracle");
        tokio::time::sleep(Duration::from_millis(15)).await;
    });
    tokio::time::sleep(Duration::from_millis(15)).await;

    let snap = sched.snapshot();
    assert_eq!(snap.active_gpu_slots, 1);
    assert_eq!(snap.lane0_oracle_queued, 1);
    assert_eq!(snap.lane1_sovereign_queued, 1);
    assert_eq!(snap.lane2_trial_queued, 1);
    assert_eq!(snap.queued_total, 3);

    // Release initial slot -> triggers strict priority cascade
    drop(initial_permit);
    h_ora.await.unwrap();
    h_sov.await.unwrap();
    h_trial.await.unwrap();

    let got = order.lock().unwrap().clone();
    assert_eq!(
        got,
        vec!["lane0_oracle", "lane1_sovereign", "lane2_trial"],
        "strict 3-tier preemption order Lane 0 > Lane 1 > Lane 2 violated"
    );
    assert_eq!(sched.snapshot().active_gpu_slots, 0);
    println!("[M9.1] Verified strict 3-tier GPU preemption order: {:?}", got);
}

#[tokio::test]
async fn m9_http_429_backpressure_and_v1_health_telemetry() {
    // 1 GPU slot, max_queue_depth = 1 ->
    // Req 1 holds GPU slot; Req 2 occupies queue slot 1; Req 3 MUST receive HTTP 429 + Retry-After!
    let release_gate = Arc::new(Notify::new());
    let gate_clone = Arc::clone(&release_gate);

    let llama_app = Router::new().route(
        "/v1/chat/completions",
        post(move || {
            let g = Arc::clone(&gate_clone);
            async move {
                g.notified().await;
                Json(json!({
                    "choices": [{"message": {"role": "assistant", "content": "done"}}]
                }))
            }
        }),
    );
    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_url = format!("http://{}", llama_listener.local_addr().unwrap());
    let llama_srv = tokio::spawn(async move { axum::serve(llama_listener, llama_app).await.unwrap() });

    let manifest_pda = Keypair::new().pubkey();
    let program_id = Keypair::new().pubkey();
    let gguf_sha = [0xAAu8; 32];
    let manifest = ManifestState::new_frozen(1, 254, 10, 1024, 100, 110, [0xBB; 32], gguf_sha);
    let mut sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut sk_bytes);
    let sk = SigningKey::from_bytes(&sk_bytes);
    let node_pk_b58 = bs58::encode(sk.verifying_key().to_bytes()).into_string();

    let scheduler = GpuScheduler::new(1, 1);
    let state = Arc::new(NodeState {
        boot: BootAttestation {
            manifest_pda,
            program_id,
            manifest,
            local_gguf_sha256: gguf_sha,
            gguf_size_bytes: 1024,
        },
        image: None,
        node_pubkey_b58: node_pk_b58.clone(),
        access: AccessGateway::new(
            AccessConfig {
                rpc_url: "http://127.0.0.1:9".into(),
                spl_token_mint: "Mint111111111111111111111111111111111111111".into(),
                min_hold_amount: 1000,
                x402_price_lamports: 100_000,
                x402_burn_vault: "1nc1nerator11111111111111111111111111111111".into(),
                x402_operator_vault: "11111111111111111111111111111111".into(),
                free_tier_limit: FREE_TIER_LIMIT,
            },
            Path::new(":memory:"),
        )
        .unwrap(),
        agent: Arc::new(AgentRuntime {
            llama_server_url: llama_url,
            rpc_url: "http://127.0.0.1:9".into(),
            manifest_pda,
            signing_key: sk,
            seeder: None,
            client: Client::new(),
        }),
        scheduler,
        oracle_worker_enabled: true,
        seeder: None,
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token: None,
        x_receipts: Arc::new(XReceiptStore::open(Path::new(":memory:")).unwrap()),
        x_receipts_rate_limiter: Arc::new(PublicReadRateLimiter::new(60, Duration::from_secs(60))),
    });

    let node_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_url = format!("http://{}", node_listener.local_addr().unwrap());
    let node_srv = tokio::spawn(async move {
        axum::serve(node_listener, build_router(state))
            .await
            .unwrap()
    });

    let http = Client::new();

    // Launch Req 1 (holds active GPU slot 1/1)
    let c1 = http.clone();
    let u1 = format!("{node_url}/v1/chat");
    let h1 = tokio::spawn(async move {
        c1.post(u1)
            .header("x-session-id", "s1")
            .json(&json!({"prompt": "first"}))
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Launch Req 2 (fills queue slot 1/1)
    let c2 = http.clone();
    let u2 = format!("{node_url}/v1/chat");
    let h2 = tokio::spawn(async move {
        c2.post(u2)
            .header("x-session-id", "s2")
            .json(&json!({"prompt": "second"}))
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Check GET /v1/health reports active_gpu_slots=1, queued_total=1, zero IP leakage
    let health_txt = http
        .get(format!("{node_url}/v1/health"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(!health_txt.contains("127.0.0.1"), "health must not leak host IPs");
    let health: Value = serde_json::from_str(&health_txt).unwrap();
    assert_eq!(health["manifest_frozen"], true);
    assert_eq!(health["oracle_worker_enabled"], true);
    assert_eq!(health["node_pubkey"], node_pk_b58);
    assert_eq!(health["gpu_queue"]["active_gpu_slots"], 1);
    assert_eq!(health["gpu_queue"]["queued_total"], 1);
    assert_eq!(health["gpu_queue"]["lane2_trial_queued"], 1);

    // Req 3 MUST be shed immediately with HTTP 429 + Retry-After header + queue telemetry!
    let r3 = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "s3")
        .json(&json!({"prompt": "overflow"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(r3.headers().contains_key("retry-after"));
    let r3_body: Value = r3.json().await.unwrap();
    assert_eq!(r3_body["gpu_queue"]["queued_total"], 1);
    assert_eq!(r3_body["gpu_queue"]["max_queue_depth"], 1);

    // Unblock Req 1 and Req 2
    release_gate.notify_one();
    tokio::time::sleep(Duration::from_millis(20)).await;
    release_gate.notify_one();
    assert_eq!(h1.await.unwrap(), StatusCode::OK);
    assert_eq!(h2.await.unwrap(), StatusCode::OK);
    println!("[M9.1] Verified HTTP 429 + Retry-After queue shedding and /v1/health telemetry!");

    node_srv.abort();
    llama_srv.abort();
}

#[tokio::test]
async fn m9_oracle_worker_thinking_budget_guard_and_think_separation() {
    let oracle_prog = Keypair::new().pubkey();
    let enclave_pda = Keypair::new().pubkey();
    let manifest_pda = Keypair::new().pubkey();
    let burn_vault = Keypair::new().pubkey();
    let payout_auth = Keypair::new().pubkey();
    let refund_to = Keypair::new().pubkey();
    let requester = Keypair::new().pubkey();
    let payer = Keypair::new();

    let mut sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut sk_bytes);
    let encl_sk = SigningKey::from_bytes(&sk_bytes);

    let make_req_account = |nonce: u64, max_tokens: u16, prompt: &[u8]| -> (Address, Vec<u8>) {
        let pda = Keypair::new().pubkey();
        let mut raw = vec![0u8; REQUEST_HEADER_SIZE + prompt.len()];
        raw[0..8].copy_from_slice(&REQUEST_DISCRIMINATOR);
        raw[8..40].copy_from_slice(requester.as_ref());
        raw[40..72].copy_from_slice(refund_to.as_ref());
        raw[112..144].copy_from_slice(&sha256_bytes(prompt));
        raw[144..152].copy_from_slice(&nonce.to_le_bytes());
        raw[152..160].copy_from_slice(&2_000_000u64.to_le_bytes());
        raw[160..168].copy_from_slice(&999_999u64.to_le_bytes());
        raw[168..176].copy_from_slice(&1337u64.to_le_bytes());
        raw[176..178].copy_from_slice(&max_tokens.to_le_bytes());
        raw[178..180].copy_from_slice(&(prompt.len() as u16).to_le_bytes());
        raw[180] = 254;
        raw[181] = 0;
        raw[184..216].copy_from_slice(enclave_pda.as_ref());
        raw[REQUEST_HEADER_SIZE..].copy_from_slice(prompt);
        (pda, raw)
    };

    // Request A: max_tokens = 256 (<= 512) -> MUST force enable_thinking: false (no reasoning_effort key)
    let (pda_short, raw_short) = make_req_account(1, 256, b"short budget audit");
    // Request B: max_tokens = 1024 (> 512) -> MUST enable thinking and strip <think> from output_sha256
    let (pda_long, raw_long) = make_req_account(2, 1024, b"deep budget audit");

    struct MockRpc {
        accounts: Vec<(Address, Vec<u8>)>,
        wires: Mutex<Vec<Vec<u8>>>,
    }
    let rpc_st = Arc::new(MockRpc {
        accounts: vec![(pda_short, raw_short), (pda_long, raw_long)],
        wires: Mutex::new(Vec::new()),
    });
    let rpc_app = Router::new()
        .route(
            "/",
            post(
                |State(st): State<Arc<MockRpc>>, Json(req): Json<Value>| async move {
                    let id = req["id"].clone();
                    let res = match req["method"].as_str().unwrap_or("") {
                        "getSlot" => json!(300_000u64),
                        "getLatestBlockhash" => json!({"value": {"blockhash": Hash::default().to_string()}}),
                        "getProgramAccounts" => {
                            let list: Vec<Value> = st
                                .accounts
                                .iter()
                                .map(|(pk, raw)| {
                                    json!({
                                        "pubkey": pk.to_string(),
                                        "account": {"data": [base64::engine::general_purpose::STANDARD.encode(raw), "base64"]}
                                    })
                                })
                                .collect();
                            json!(list)
                        }
                        "sendTransaction" => {
                            let wire = base64::engine::general_purpose::STANDARD
                                .decode(req["params"][0].as_str().unwrap())
                                .unwrap();
                            st.wires.lock().unwrap().push(wire);
                            json!("5ThinkingGuardSig1111111111111111111111111111111111111111111111111111111111111111111")
                        }
                        other => panic!("unexpected RPC {other}"),
                    };
                    Json(json!({"jsonrpc": "2.0", "id": id, "result": res}))
                },
            ),
        )
        .with_state(rpc_st.clone());
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("http://{}/", rpc_listener.local_addr().unwrap());
    let rpc_srv = tokio::spawn(async move { axum::serve(rpc_listener, rpc_app).await.unwrap() });

    // Mock llama-server asserting exact thinking-budget guard behavior per max_tokens
    let llama_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(req): Json<Value>| async move {
            let mt = req["max_tokens"].as_u64().unwrap();
            let kwargs = &req["chat_template_kwargs"];
            if mt <= 512 {
                assert_eq!(kwargs, &json!({"enable_thinking": false}));
                Json(json!({
                    "choices": [{"message": {"role": "assistant", "content": "SHORT_OK"}}]
                }))
            } else {
                assert_eq!(
                    kwargs,
                    &json!({"enable_thinking": true, "reasoning_effort": "high"})
                );
                let big_clean_out = "A".repeat(3_500);
                Json(json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": format!("<think>SECRET_REASONING_TRACE</think>{big_clean_out}")
                        }
                    }]
                }))
            }
        }),
    );
    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_url = format!("http://{}", llama_listener.local_addr().unwrap());
    let llama_srv = tokio::spawn(async move { axum::serve(llama_listener, llama_app).await.unwrap() });

    let agent = Arc::new(AgentRuntime {
        llama_server_url: llama_url,
        rpc_url: rpc_url.clone(),
        manifest_pda,
        signing_key: SigningKey::from_bytes(&sk_bytes),
        seeder: None,
        client: Client::new(),
    });
    let worker = OracleWorker::new(
        OracleWorkerConfig {
            rpc_url,
            oracle_program_id: oracle_prog,
            enclave_pda,
            manifest_pda,
            burn_vault,
            payout_authority: payout_auth,
            poll_interval: Duration::from_secs(1),
        },
        payer,
        encl_sk,
        agent,
        GpuScheduler::new(4, 128),
    );

    let settled = worker.poll_once().await.unwrap();
    assert_eq!(settled.len(), 2);

    // Check Request B: thinking hashed separately, output stripped of <think> and capped to 3,000 bytes!
    assert_eq!(settled[1].output_bytes, ORACLE_MAX_TXV1_OUTPUT_BYTES);
    let wires = rpc_st.wires.lock().unwrap();
    let tx_long: VersionedTransaction = wincode::deserialize(&wires[1]).unwrap();
    let VersionedMessage::V1(v1) = tx_long.message else {
        panic!("expected v1");
    };
    let msg_b = OracleFulfillMessage::decode(&v1.instructions[0].data[112..112 + ORACLE_FULFILL_MSG_LEN]).unwrap();
    assert_eq!(msg_b.thinking_sha256, sha256_bytes(b"SECRET_REASONING_TRACE"));
    let expected_capped_out = "A".repeat(ORACLE_MAX_TXV1_OUTPUT_BYTES);
    assert_eq!(msg_b.output_sha256, sha256_bytes(expected_capped_out.as_bytes()));
    assert_eq!(&v1.instructions[1].data[36..], expected_capped_out.as_bytes());
    println!("[M9.1] Verified OracleWorker thinking-budget guard (<=512 Off, >512 High + clean </think> separation + 3000B txv1 cap)!");

    llama_srv.abort();
    rpc_srv.abort();
}
