use axum::{extract::State, routing::post, Json, Router};
use base64::Engine;
use ed25519_dalek::{Signer as DalekSigner, SigningKey};
use rand::RngCore;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Duration;
use unbound_common::{
    sha256_bytes, InferenceReceipt, ManifestState, MerkleTree, DEFAULT_MIN_P, DEFAULT_TEMPERATURE,
};
use unbound_node::access::{AccessConfig, AccessGateway, FREE_TIER_LIMIT};
use unbound_node::agent::AgentRuntime;
use unbound_node::boot::verify_boot_gate;
use unbound_node::scheduler::GpuScheduler;
use unbound_node::server::{build_router, NodeState};
use unbound_node::tools::{
    run_airgapped_code_sandbox, HydraArchiveSeeder, SandboxCapabilities, SeededChunkResponse,
};
use unbound_node::x_receipts::{PublicReadRateLimiter, XReceiptStore};

struct MockSolanaRpc {
    manifest_pda: Address,
    program_id: Address,
    manifest_bytes: Vec<u8>,
    holder_balances: HashMap<String, u64>,
    x402_txs: HashMap<String, Value>,
    slot: u64,
}

async fn mock_solana_rpc(
    State(st): State<Arc<MockSolanaRpc>>,
    Json(req): Json<Value>,
) -> Json<Value> {
    let method = req["method"].as_str().unwrap_or("");
    let params = &req["params"];
    let id = req["id"].clone();

    let result = match method {
        "getAccountInfo" => {
            let addr = params[0].as_str().unwrap_or("");
            if addr == st.manifest_pda.to_string() {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&st.manifest_bytes);
                json!({
                    "context": {"slot": st.slot},
                    "value": {
                        "owner": st.program_id.to_string(),
                        "lamports": 1_700_000,
                        "data": [b64, "base64"],
                        "executable": false,
                    }
                })
            } else {
                json!({"context": {"slot": st.slot}, "value": null})
            }
        }
        "getSlot" => json!(st.slot),
        "getTokenAccountsByOwner" => {
            let owner = params[0].as_str().unwrap_or("");
            let bal = st.holder_balances.get(owner).copied().unwrap_or(0);
            if bal > 0 {
                json!({
                    "context": {"slot": st.slot},
                    "value": [{
                        "account": {
                            "data": {
                                "parsed": {
                                    "info": {
                                        "tokenAmount": {"amount": bal.to_string()}
                                    }
                                }
                            }
                        }
                    }]
                })
            } else {
                json!({"context": {"slot": st.slot}, "value": []})
            }
        }
        "getTransaction" => {
            assert_eq!(
                params[1]["maxSupportedTransactionVersion"].as_u64(),
                Some(1),
                "x402 getTransaction must pass JSON integer maxSupportedTransactionVersion: 1"
            );
            let sig = params[0].as_str().unwrap_or("");
            st.x402_txs.get(sig).cloned().unwrap_or(Value::Null)
        }
        other => panic!("unexpected mock RPC method {other}"),
    };

    Json(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

struct MockLlamaState {
    calls: AtomicUsize,
}

async fn mock_llama_completions(
    State(st): State<Arc<MockLlamaState>>,
    Json(req): Json<Value>,
) -> Json<Value> {
    // Verify llama-server b13006+ Qwen4 thinking-toggle payload (no conflicting top-level key)
    assert!(
        req.get("reasoning_effort").is_none(),
        "must not send top-level reasoning_effort to llama-server b13006+"
    );
    let kwargs = &req["chat_template_kwargs"];
    let enable_thinking = kwargs["enable_thinking"].as_bool().unwrap();
    if !enable_thinking {
        assert!(kwargs.get("reasoning_effort").is_none());
    } else {
        let effort = kwargs["reasoning_effort"].as_str().unwrap_or("");
        assert!(matches!(effort, "low" | "high" | "xhigh"));
    }
    let n = st.calls.fetch_add(1, Ordering::Relaxed);
    let msgs = req["messages"].as_array().unwrap();

    // First call on prompts mentioning "sandbox": trigger native airgapped_code_sandbox tool call!
    let has_tool_result = msgs.iter().any(|m| m["role"] == "tool");
    let user_prompt = msgs
        .iter()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");

    if user_prompt.contains("run sandbox") && !has_tool_result {
        return Json(json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "<think>Invoking airgapped_code_sandbox to compute 6*7 offline.</think>",
                    "tool_calls": [{
                        "id": format!("call_{n}"),
                        "type": "function",
                        "function": {
                            "name": "airgapped_code_sandbox",
                            "arguments": serde_json::to_string(&json!({
                                "language": "python",
                                "code": "print(6 * 7)"
                            })).unwrap()
                        }
                    }]
                }
            }]
        }));
    }

    Json(json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "<think>Verified tool output cleanly without censorship.</think>The answer is 42."
            }
        }]
    }))
}

#[tokio::test]
async fn m5_boot_gate_receipts_3tier_access_and_sandbox_isolation() {
    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("unbound35b.gguf");
    let gguf_bytes = b"GGUF_FAKE_WEIGHTS_FOR_BOOT_GATE_VERIFICATION_0123456789";
    std::fs::write(&gguf_path, gguf_bytes).unwrap();
    let gguf_sha = sha256_bytes(gguf_bytes);

    let chunks = vec![b"chunk-zero".to_vec(), b"chunk-one".to_vec(), b"chunk-two".to_vec()];
    let merkle_root = MerkleTree::from_chunks(&chunks).unwrap().root();

    let program_id = Keypair::new().pubkey();
    let manifest_pda = Keypair::new().pubkey();
    let manifest = ManifestState::new_frozen(
        1,
        254,
        chunks.len() as u32,
        30,
        300_000,
        300_010,
        merkle_root,
        gguf_sha,
    );

    // Prepare holder wallet & x402 payment mock transaction
    let mut holder_sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut holder_sk_bytes);
    let holder_sk = SigningKey::from_bytes(&holder_sk_bytes);
    let holder_wallet_b58 = bs58::encode(holder_sk.verifying_key().to_bytes()).into_string();

    let burn_vault = "1nc1nerator11111111111111111111111111111111".to_string();
    let operator_vault = Keypair::new().pubkey().to_string();
    let x402_sig = "5x402ValidSettledSignatureOnSolanaL1Mainnet11111111111111111111111111111111111111111111";

    let mut holder_balances = HashMap::new();
    holder_balances.insert(holder_wallet_b58.clone(), 2_500_000);

    let mut x402_txs = HashMap::new();
    x402_txs.insert(
        x402_sig.to_string(),
        json!({
            "slot": 300_555,
            "meta": {
                "err": null,
                "preBalances": [1_000_000, 0, 0],
                "postBalances": [895_000, 50_000, 50_000]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Payer111111111111111111111111111111111111111", burn_vault, operator_vault]
                }
            }
        }),
    );

    let rpc_state = Arc::new(MockSolanaRpc {
        manifest_pda,
        program_id,
        manifest_bytes: manifest.to_bytes().to_vec(),
        holder_balances,
        x402_txs,
        slot: 300_555,
    });
    let rpc_app = Router::new()
        .route("/", post(mock_solana_rpc))
        .with_state(rpc_state);
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("http://{}/", rpc_listener.local_addr().unwrap());
    let rpc_srv = tokio::spawn(async move { axum::serve(rpc_listener, rpc_app).await.unwrap() });

    // 1. BOOT GATE FAILURE on tampered GGUF bytes
    let tampered_path = tmp.path().join("tampered.gguf");
    let mut tampered_bytes = gguf_bytes.to_vec();
    tampered_bytes[0] ^= 0xFF;
    std::fs::write(&tampered_path, &tampered_bytes).unwrap();
    let boot_err = verify_boot_gate(&tampered_path, &manifest_pda, &rpc_url)
        .await
        .expect_err("boot gate MUST refuse tampered GGUF");
    println!("[M5] Boot gate rejected tampered GGUF: {boot_err}");

    // 2. BOOT GATE SUCCESS on PDA-matched GGUF
    let boot = verify_boot_gate(&gguf_path, &manifest_pda, &rpc_url)
        .await
        .expect("boot gate must pass on matching GGUF");
    assert_eq!(boot.local_gguf_sha256, gguf_sha);

    // Start mock llama-server
    let llama_state = Arc::new(MockLlamaState {
        calls: AtomicUsize::new(0),
    });
    let llama_app = Router::new()
        .route("/v1/chat/completions", post(mock_llama_completions))
        .with_state(llama_state);
    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_url = format!("http://{}", llama_listener.local_addr().unwrap());
    let llama_srv =
        tokio::spawn(async move { axum::serve(llama_listener, llama_app).await.unwrap() });

    // Start unbound-node HTTP server
    let mut node_sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut node_sk_bytes);
    let node_sk = SigningKey::from_bytes(&node_sk_bytes);
    let node_pubkey_b58 = bs58::encode(node_sk.verifying_key().to_bytes()).into_string();
    let seeder = Arc::new(HydraArchiveSeeder::from_chunks(chunks.clone()).unwrap());

    let access = AccessGateway::new(
        AccessConfig {
            rpc_url: rpc_url.clone(),
            spl_token_mint: "UnboundMint111111111111111111111111111111111".into(),
            min_hold_amount: 1_000_000,
            x402_price_lamports: 100_000,
            x402_burn_vault: burn_vault.clone(),
            x402_operator_vault: operator_vault.clone(),
            free_tier_limit: FREE_TIER_LIMIT,
        },
        Path::new(":memory:"),
    )
    .unwrap();

    let node_state = Arc::new(NodeState {
        boot,
        image: None,
        node_pubkey_b58: node_pubkey_b58.clone(),
        access,
        agent: Arc::new(AgentRuntime {
            llama_server_url: llama_url,
            rpc_url: rpc_url.clone(),
            manifest_pda,
            signing_key: node_sk,
            seeder: Some(seeder.clone()),
            client: Client::new(),
        }),
        scheduler: GpuScheduler::new(4, 128),
        oracle_worker_enabled: false,
        seeder: Some(seeder),
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token: None,
        x_receipts: Arc::new(XReceiptStore::open(Path::new(":memory:")).unwrap()),
        x_receipts_rate_limiter: Arc::new(PublicReadRateLimiter::new(60, Duration::from_secs(60))),
    });
    let node_app = build_router(node_state.clone());
    let node_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_url = format!("http://{}", node_listener.local_addr().unwrap());
    let node_srv = tokio::spawn(async move { axum::serve(node_listener, node_app).await.unwrap() });

    let http = Client::new();

    // 3. Verify Hydra archive seeder `/v1/chunks/1` + Merkle proof
    let chunk_resp: SeededChunkResponse = http
        .get(format!("{node_url}/v1/chunks/1"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let decoded_chunk = base64::engine::general_purpose::STANDARD
        .decode(&chunk_resp.payload_b64)
        .unwrap();
    assert!(chunk_resp.proof.verify(&decoded_chunk, &merkle_root));
    assert_eq!(decoded_chunk, b"chunk-one");

    // 4. Reject invalid Qwen4 reasoning_effort = "medium" with HTTP 400
    let bad_effort = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "sess-A")
        .json(&json!({"prompt": "hi", "reasoning_effort": "medium"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_effort.status(), StatusCode::BAD_REQUEST);

    // 5. Free tier: 5 prompts succeed + verify Ed25519 receipt & native tool execution on prompt #1!
    for i in 0..5u32 {
        let prompt = if i == 0 {
            "please run sandbox calculation"
        } else {
            "sovereign ping"
        };
        let r = http
            .post(format!("{node_url}/v1/chat"))
            .header("x-session-id", "sess-A")
            .json(&json!({"prompt": prompt, "seed": 777 + i}))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let body: Value = r.json().await.unwrap();
        let rcpt: InferenceReceipt = serde_json::from_value(body["receipt"].clone()).unwrap();
        assert_eq!(rcpt.node_pubkey, node_pubkey_b58);
        assert_eq!(rcpt.temp_bits, DEFAULT_TEMPERATURE.to_bits());
        assert_eq!(rcpt.min_p_bits, DEFAULT_MIN_P.to_bits());
        rcpt.verify_with_content(
            prompt.as_bytes(),
            body["thinking"].as_str().unwrap().as_bytes(),
            body["output"].as_str().unwrap().as_bytes(),
        )
        .expect("Ed25519 InferenceReceipt must verify against response body");

        if i == 0 {
            let tcalls = body["tool_calls"].as_array().unwrap();
            assert_eq!(tcalls.len(), 1);
            assert_eq!(tcalls[0]["name"], "airgapped_code_sandbox");
            assert_eq!(tcalls[0]["result"]["stdout"].as_str().unwrap().trim(), "42");
        }
    }

    // 6. Prompt #6 MUST hit HTTP 402 Payment Required with Solana x402 header
    let r6 = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "sess-A")
        .json(&json!({"prompt": "sixth prompt"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r6.status(), StatusCode::PAYMENT_REQUIRED);
    assert!(r6.headers().contains_key("x-payment-required"));

    // 7. Holder tier bypass via non-custodial Ed25519 Sign-In With Solana (zero gas!)
    let ch_body: Value = http
        .get(format!(
            "{node_url}/v1/auth/challenge?wallet={holder_wallet_b58}"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let challenge = ch_body["challenge"].as_str().unwrap();
    let holder_sig = holder_sk.sign(challenge.as_bytes());
    let challenge_b64 = base64::engine::general_purpose::STANDARD.encode(challenge.as_bytes());

    let r_holder = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "sess-A")
        .header("x-solana-wallet", &holder_wallet_b58)
        .header("x-solana-challenge", &challenge_b64)
        .header("x-solana-signature", hex::encode(holder_sig.to_bytes()))
        .json(&json!({"prompt": "holder unlimited prompt"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_holder.status(), StatusCode::OK);
    let holder_json: Value = r_holder.json().await.unwrap();
    assert_eq!(holder_json["access_tier"]["holder"]["balance"], 2_500_000);

    // 8. Machine-to-machine x402 payment unlock + 50/50 split SQLite log + replay rejection!
    let r_x402 = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "sess-A")
        .header("x-payment", x402_sig)
        .json(&json!({"prompt": "x402 paid prompt"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_x402.status(), StatusCode::OK);
    let x402_json: Value = r_x402.json().await.unwrap();
    assert_eq!(x402_json["access_tier"]["x402"]["burn_lamports"], 50_000);
    assert_eq!(
        x402_json["access_tier"]["x402"]["operator_lamports"],
        50_000
    );

    // Replay same x402 signature -> MUST be rejected with HTTP 402!
    let r_replay = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-session-id", "sess-A")
        .header("x-payment", x402_sig)
        .json(&json!({"prompt": "replayed x402"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_replay.status(), StatusCode::PAYMENT_REQUIRED);
    let ledger = node_state.access.list_x402_ledger().unwrap();
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger[0].burn_lamports, 50_000);
    assert_eq!(ledger[0].operator_lamports, 50_000);

    // 9. Verify airgapped_code_sandbox network isolation under Linux bwrap --unshare-net
    let net_test = run_airgapped_code_sandbox(&json!({
        "language": "python",
        "code": "import socket\ns = socket.socket()\ns.settimeout(1)\ns.connect(('1.1.1.1', 80))\n"
    }))
    .await
    .unwrap();
    assert_eq!(net_test["capabilities"]["network_isolated"], true);
    assert_ne!(net_test["exit_code"], 0);
    assert!(
        net_test["stderr"]
            .as_str()
            .unwrap()
            .contains("Network is unreachable"),
        "expected bwrap network isolation error, got: {}",
        net_test["stderr"]
    );
    println!(
        "[M5] All boot gate, Ed25519 receipt, 5-free -> holder -> x402 (50/50 split + replay block), Hydra seeder, and bwrap network isolation assertions passed!"
    );

    node_srv.abort();
    llama_srv.abort();
    rpc_srv.abort();
}

#[tokio::test]
async fn m8_4_oracle_worker_polls_and_fulfills_txv1_with_ed25519_precompile() {
    use ed25519_dalek::{Signature as DalekSig, Verifier as DalekVerifier};
    use solana_hash::Hash;
    use solana_message::VersionedMessage;
    use solana_transaction::versioned::VersionedTransaction;
    use std::sync::Mutex;
    use std::time::Duration;
    use unbound_common::onchain::{
        OracleFulfillMessage, ORACLE_FULFILL_MSG_LEN, REQUEST_DISCRIMINATOR, REQUEST_HEADER_SIZE,
    };
    use unbound_common::TXV1_PREFIX_BYTE;
    use unbound_node::oracle_worker::{ED25519_PROGRAM_ID, OracleWorker, OracleWorkerConfig};

    let oracle_prog = Keypair::new().pubkey();
    let enclave_pda = Keypair::new().pubkey();
    let manifest_pda = Keypair::new().pubkey();
    let burn_vault = Keypair::new().pubkey();
    let payout_auth = Keypair::new().pubkey();
    let refund_to = Keypair::new().pubkey();
    let requester = Keypair::new().pubkey();
    let req_pda = Keypair::new().pubkey();
    let payer = Keypair::new();

    let mut encl_sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut encl_sk_bytes);
    let encl_sk = SigningKey::from_bytes(&encl_sk_bytes);
    let encl_vk = encl_sk.verifying_key();

    let prompt = b"Check if this AMM pool has hidden fee-skimming hooks.";
    let prompt_sha = sha256_bytes(prompt);
    let mut req_raw = vec![0u8; REQUEST_HEADER_SIZE + prompt.len()];
    req_raw[0..8].copy_from_slice(&REQUEST_DISCRIMINATOR);
    req_raw[8..40].copy_from_slice(requester.as_ref());
    req_raw[40..72].copy_from_slice(refund_to.as_ref());
    req_raw[112..144].copy_from_slice(&prompt_sha);
    req_raw[144..152].copy_from_slice(&9u64.to_le_bytes()); // nonce
    req_raw[152..160].copy_from_slice(&2_000_000u64.to_le_bytes()); // fee
    req_raw[160..168].copy_from_slice(&500_000u64.to_le_bytes()); // expires_at_slot
    req_raw[168..176].copy_from_slice(&777u64.to_le_bytes()); // seed
    req_raw[176..178].copy_from_slice(&256u16.to_le_bytes());
    req_raw[178..180].copy_from_slice(&(prompt.len() as u16).to_le_bytes());
    req_raw[180] = 254;
    req_raw[181] = 0; // unfulfilled
    req_raw[184..216].copy_from_slice(enclave_pda.as_ref()); // target_enclave_pda
    req_raw[REQUEST_HEADER_SIZE..].copy_from_slice(prompt);

    struct OracleRpcMock {
        req_pda: Address,
        req_raw: Vec<u8>,
        submitted_wires: Mutex<Vec<Vec<u8>>>,
    }
    let rpc_st = Arc::new(OracleRpcMock {
        req_pda,
        req_raw,
        submitted_wires: Mutex::new(Vec::new()),
    });

    let rpc_app = Router::new().route(
        "/",
        post(
            |State(st): State<Arc<OracleRpcMock>>, Json(req): Json<Value>| async move {
                let method = req["method"].as_str().unwrap_or("");
                let id = req["id"].clone();
                let res = match method {
                    "getSlot" => json!(300_100u64),
                    "getLatestBlockhash" => json!({"value": {"blockhash": Hash::default().to_string()}}),
                    "getProgramAccounts" => {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&st.req_raw);
                        json!([{
                            "pubkey": st.req_pda.to_string(),
                            "account": {"data": [b64, "base64"]}
                        }])
                    }
                    "sendTransaction" => {
                        assert_eq!(req["params"][1]["encoding"].as_str(), Some("base64"));
                        let b64 = req["params"][0].as_str().unwrap();
                        let wire = base64::engine::general_purpose::STANDARD.decode(b64).unwrap();
                        st.submitted_wires.lock().unwrap().push(wire);
                        json!("5OracleWorkerSettledTxSig111111111111111111111111111111111111111111111111111111111111111")
                    }
                    other => panic!("unexpected RPC method {other}"),
                };
                Json(json!({"jsonrpc": "2.0", "id": id, "result": res}))
            },
        ),
    )
    .with_state(rpc_st.clone());
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("http://{}/", rpc_listener.local_addr().unwrap());
    let rpc_srv = tokio::spawn(async move { axum::serve(rpc_listener, rpc_app).await.unwrap() });

    // Mock llama-server verifying temperature == 0.0 and seed == 777
    let llama_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(req): Json<Value>| async move {
            assert_eq!(req["temperature"].as_f64(), Some(0.0));
            assert_eq!(req["seed"].as_u64(), Some(777));
            Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "<think>Deterministic oracle audit trace.</think>POOL_AUDIT_OK:ZERO_HIDDEN_HOOKS"
                    }
                }]
            }))
        }),
    );
    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_url = format!("http://{}", llama_listener.local_addr().unwrap());
    let llama_srv = tokio::spawn(async move { axum::serve(llama_listener, llama_app).await.unwrap() });

    let agent = Arc::new(AgentRuntime {
        llama_server_url: llama_url,
        rpc_url: rpc_url.clone(),
        manifest_pda,
        signing_key: SigningKey::from_bytes(&encl_sk_bytes),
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
    assert_eq!(settled.len(), 1);
    assert_eq!(settled[0].request_pda, req_pda);

    let wires = rpc_st.submitted_wires.lock().unwrap();
    assert_eq!(wires.len(), 1);
    let wire = &wires[0];
    assert_eq!(wire[0], TXV1_PREFIX_BYTE);
    assert!(wire.len() <= 4096);

    let tx: VersionedTransaction = wincode::deserialize(wire).unwrap();
    let VersionedMessage::V1(msg) = tx.message else {
        panic!("expected txv1");
    };
    assert_eq!(msg.instructions.len(), 2);
    // Verify Ix 0 is native Ed25519 precompile with empty accounts & valid enclave signature over 184B OracleFulfillMessage
    let ix0 = &msg.instructions[0];
    assert_eq!(
        msg.account_keys[ix0.program_id_index as usize],
        ED25519_PROGRAM_ID
    );
    assert!(ix0.accounts.is_empty());
    let pk_slice = &ix0.data[16..48];
    let sig_slice: [u8; 64] = ix0.data[48..112].try_into().unwrap();
    let msg_slice = &ix0.data[112..112 + ORACLE_FULFILL_MSG_LEN];
    assert_eq!(pk_slice, encl_vk.as_bytes());
    encl_vk
        .verify(msg_slice, &DalekSig::from_bytes(&sig_slice))
        .expect("Ed25519 precompile signature must verify");
    let decoded_msg = OracleFulfillMessage::decode(msg_slice).unwrap();
    assert_eq!(decoded_msg.seed, 777);
    assert_eq!(decoded_msg.prompt_sha256, prompt_sha);
    assert_eq!(
        decoded_msg.output_sha256,
        sha256_bytes(b"POOL_AUDIT_OK:ZERO_HIDDEN_HOOKS")
    );
    println!("[M8.4] OracleWorker polled PromptRequestPDA, ran deterministic temp=0 seed=777 inference, and settled verified 2-ix txv1!");

    llama_srv.abort();
    rpc_srv.abort();
}

#[tokio::test]
async fn hard_dauntless_token_gate_zero_free_trial_and_siws_endpoint() {
    use unbound_node::access::DEFAULT_FREE_TRIAL_LIMIT;
    assert_eq!(DEFAULT_FREE_TRIAL_LIMIT, 0);

    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("model.gguf");
    let gguf_bytes = b"GGUF_HARD_GATE_TEST_MODEL";
    std::fs::write(&gguf_path, gguf_bytes).unwrap();
    let gguf_sha = sha256_bytes(gguf_bytes);

    let program_id = Keypair::new().pubkey();
    let manifest_pda = Keypair::new().pubkey();
    let manifest = ManifestState::new_frozen(1, 254, 1, 100, 10, 11, [0x11; 32], gguf_sha);

    let holder_kp = Keypair::new();
    let broke_kp = Keypair::new();
    let mut holder_balances = HashMap::new();
    holder_balances.insert(holder_kp.pubkey().to_string(), 5_000_000);

    let rpc_state = Arc::new(MockSolanaRpc {
        manifest_pda,
        program_id,
        manifest_bytes: manifest.to_bytes().to_vec(),
        holder_balances,
        x402_txs: HashMap::new(),
        slot: 400_000_000,
    });
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = rpc_listener.local_addr().unwrap();
    let rpc_url = format!("http://{rpc_addr}");
    let rpc_srv = tokio::spawn(async move {
        axum::serve(
            rpc_listener,
            Router::new().route("/", post(mock_solana_rpc)).with_state(rpc_state),
        )
        .await
        .unwrap();
    });

    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_addr = llama_listener.local_addr().unwrap();
    let llama_url = format!("http://{llama_addr}");
    let llama_srv = tokio::spawn(async move {
        axum::serve(
            llama_listener,
            Router::new().route(
                "/v1/chat/completions",
                post(|| async {
                    Json(json!({
                        "choices": [{"message": {"role": "assistant", "content": "HOLDER_ONLY_REPLY"}}]
                    }))
                }),
            ),
        )
        .await
        .unwrap();
    });

    let boot = verify_boot_gate(&gguf_path, &manifest_pda, &rpc_url)
        .await
        .unwrap();
    let mut sk = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut sk);
    let signing_key = SigningKey::from_bytes(&sk);
    let node_pk = bs58::encode(signing_key.verifying_key().to_bytes()).into_string();

    let access = AccessGateway::new(
        AccessConfig {
            rpc_url: rpc_url.clone(),
            spl_token_mint: "DNTL5s9vK3pQ8mR2xW7yF4cB1nJ6hT8eA5uZ2qL9pump".into(),
            min_hold_amount: 1_000_000,
            x402_price_lamports: 100_000,
            x402_burn_vault: "1nc1nerator11111111111111111111111111111111".into(),
            x402_operator_vault: "11111111111111111111111111111111".into(),
            free_tier_limit: DEFAULT_FREE_TRIAL_LIMIT,
        },
        Path::new(":memory:"),
    )
    .unwrap();

    let agent = Arc::new(AgentRuntime {
        llama_server_url: llama_url,
        rpc_url: rpc_url.clone(),
        manifest_pda,
        signing_key,
        seeder: None,
        client: Client::new(),
    });
    let state = Arc::new(NodeState {
        boot,
        image: None,
        node_pubkey_b58: node_pk,
        access,
        agent,
        scheduler: GpuScheduler::new(4, 32),
        oracle_worker_enabled: false,
        seeder: None,
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token: None,
        x_receipts: Arc::new(XReceiptStore::open(Path::new(":memory:")).unwrap()),
        x_receipts_rate_limiter: Arc::new(PublicReadRateLimiter::new(60, Duration::from_secs(60))),
    });

    let node_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_addr = node_listener.local_addr().unwrap();
    let node_url = format!("http://{node_addr}");
    let node_srv = tokio::spawn(async move {
        axum::serve(node_listener, build_router(state)).await.unwrap();
    });

    let http = Client::new();

    // 1. Prompt #1 unauthenticated MUST return 402 Payment Required (0 free prompts!)
    let unauth = http
        .post(format!("{node_url}/v1/chat"))
        .json(&json!({"prompt": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::PAYMENT_REQUIRED);

    // 2. Broke wallet (0 $DAUNTLESS) fails POST /v1/auth/siws with 403 FORBIDDEN
    let broke_wallet = broke_kp.pubkey().to_string();
    let broke_ch: Value = http
        .get(format!("{node_url}/v1/auth/challenge?wallet={broke_wallet}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let broke_msg = broke_ch["challenge"].as_str().unwrap();
    let broke_sk = SigningKey::from_bytes(broke_kp.secret_bytes());
    let broke_sig = hex::encode(broke_sk.sign(broke_msg.as_bytes()).to_bytes());
    let broke_resp = http
        .post(format!("{node_url}/v1/auth/siws"))
        .json(&json!({
            "wallet": broke_wallet,
            "challenge": broke_msg,
            "signature": broke_sig,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(broke_resp.status(), StatusCode::FORBIDDEN);

    // 3. Verified $DAUNTLESS holder passes POST /v1/auth/siws with 200 OK and unlocks /v1/chat
    let holder_wallet = holder_kp.pubkey().to_string();
    let holder_ch: Value = http
        .get(format!("{node_url}/v1/auth/challenge?wallet={holder_wallet}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let holder_msg = holder_ch["challenge"].as_str().unwrap();
    let holder_sk = SigningKey::from_bytes(holder_kp.secret_bytes());
    let holder_sig = hex::encode(holder_sk.sign(holder_msg.as_bytes()).to_bytes());
    let holder_b64 = base64::engine::general_purpose::STANDARD.encode(holder_msg.as_bytes());

    let siws_ok = http
        .post(format!("{node_url}/v1/auth/siws"))
        .json(&json!({
            "wallet": holder_wallet,
            "challenge": holder_b64,
            "signature": holder_sig,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(siws_ok.status(), StatusCode::OK);
    let siws_json: Value = siws_ok.json().await.unwrap();
    assert_eq!(siws_json["verified"], json!(true));
    assert_eq!(siws_json["balance"], json!(5_000_000));

    let chat_ok = http
        .post(format!("{node_url}/v1/chat"))
        .header("x-solana-wallet", &holder_wallet)
        .header("x-solana-challenge", &holder_b64)
        .header("x-solana-signature", &holder_sig)
        .json(&json!({"prompt": "verify sovereign access"}))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_ok.status(), StatusCode::OK);

    node_srv.abort();
    llama_srv.abort();
    rpc_srv.abort();
}

#[tokio::test]
async fn hardened_sandbox_blocks_host_files_env_rustc_and_enforces_cors_body_cap() {
    // 1. Sandbox MUST block reading host home/ssh/solana keys and MUST clear host env vars
    std::env::set_var("DAUNTLESS_HOST_SECRET_CANARY", "DO_NOT_LEAK_9999");
    let escape_probe = run_airgapped_code_sandbox(&json!({
        "language": "python",
        "code": "import os, pathlib\nfor p in ['/home/qwen', '/home/qwen/.ssh', '/home/qwen/.config/solana/id.json', '/etc/passwd']:\n    assert not pathlib.Path(p).exists(), f'HOST PATH VISIBLE: {p}'\nassert 'DAUNTLESS_HOST_SECRET_CANARY' not in os.environ, 'HOST ENV LEAKED'\nprint('SANDBOX_ISOLATION_VERIFIED')"
    }))
    .await
    .expect("bwrap sandbox should execute clean python probe");
    assert_eq!(
        escape_probe["exit_code"].as_i64(),
        Some(0),
        "sandbox escape check failed: {}",
        escape_probe
    );
    assert!(
        escape_probe["stdout"]
            .as_str()
            .unwrap_or("")
            .contains("SANDBOX_ISOLATION_VERIFIED")
    );

    // 2. Host rustc compilation (which could use include_str!("/home/qwen/...")) MUST be blocked by default
    let rust_blocked = run_airgapped_code_sandbox(&json!({
        "language": "rust",
        "code": "fn main() { println!(\"{}\", include_str!(\"/etc/passwd\")); }"
    }))
    .await;
    assert!(
        rust_blocked.is_err(),
        "rust host compilation must fail hard when --enable-unsafe-sandbox is OFF"
    );

    // 3. HTTP Gateway MUST enforce 256 KiB body cap (413) and strict CORS allowlist
    let tmp = tempfile::tempdir().unwrap();
    let gguf_path = tmp.path().join("m.gguf");
    std::fs::write(&gguf_path, b"GGUF_SEC_TEST").unwrap();
    let gguf_sha = sha256_bytes(b"GGUF_SEC_TEST");
    let program_id = Keypair::new().pubkey();
    let manifest_pda = Keypair::new().pubkey();
    let manifest = ManifestState::new_frozen(1, 254, 1, 100, 10, 11, [0x22; 32], gguf_sha);
    let rpc_state = Arc::new(MockSolanaRpc {
        manifest_pda,
        program_id,
        manifest_bytes: manifest.to_bytes().to_vec(),
        holder_balances: HashMap::new(),
        x402_txs: HashMap::new(),
        slot: 400_000_001,
    });
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("http://{}", rpc_listener.local_addr().unwrap());
    let rpc_srv = tokio::spawn(async move {
        axum::serve(
            rpc_listener,
            Router::new().route("/", post(mock_solana_rpc)).with_state(rpc_state),
        )
        .await
        .unwrap();
    });

    let boot = verify_boot_gate(&gguf_path, &manifest_pda, &rpc_url)
        .await
        .unwrap();
    let mut sk = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut sk);
    let signing_key = SigningKey::from_bytes(&sk);
    let node_pk = bs58::encode(signing_key.verifying_key().to_bytes()).into_string();
    let access = AccessGateway::new(
        AccessConfig {
            rpc_url: rpc_url.clone(),
            spl_token_mint: "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa".into(),
            min_hold_amount: 1_000_000,
            x402_price_lamports: 100_000,
            x402_burn_vault: "1nc1nerator11111111111111111111111111111111".into(),
            x402_operator_vault: "11111111111111111111111111111111".into(),
            free_tier_limit: 0,
        },
        Path::new(":memory:"),
    )
    .unwrap();
    let state = Arc::new(NodeState {
        boot,
        image: None,
        node_pubkey_b58: node_pk,
        access,
        agent: Arc::new(AgentRuntime {
            llama_server_url: "http://127.0.0.1:1".into(),
            rpc_url: rpc_url.clone(),
            manifest_pda,
            signing_key,
            seeder: None,
            client: Client::new(),
        }),
        scheduler: GpuScheduler::new(4, 32),
        oracle_worker_enabled: false,
        seeder: None,
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token: None,
        x_receipts: Arc::new(XReceiptStore::open(Path::new(":memory:")).unwrap()),
        x_receipts_rate_limiter: Arc::new(PublicReadRateLimiter::new(60, Duration::from_secs(60))),
    });
    let node_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_url = format!("http://{}", node_listener.local_addr().unwrap());
    let node_srv = tokio::spawn(async move {
        axum::serve(node_listener, build_router(state)).await.unwrap();
    });

    let http = Client::new();

    // 3a. Allowed CORS origin https://dauntless.rip gets Access-Control-Allow-Origin
    let ok_cors = http
        .get(format!("{node_url}/v1/health"))
        .header("origin", "https://dauntless.rip")
        .send()
        .await
        .unwrap();
    assert_eq!(
        ok_cors
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://dauntless.rip")
    );

    // 3b. Disallowed CORS origin https://evil.example MUST NOT get Access-Control-Allow-Origin
    let bad_cors = http
        .get(format!("{node_url}/v1/health"))
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert!(
        bad_cors.headers().get("access-control-allow-origin").is_none(),
        "evil origin must NOT receive CORS allow header"
    );

    // 3c. Request body > 256 KiB MUST fail with 413 Payload Too Large
    let huge_prompt = "A".repeat(300 * 1024);
    let oversized = http
        .post(format!("{node_url}/v1/chat"))
        .json(&json!({"prompt": huge_prompt}))
        .send()
        .await
        .unwrap();
    assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);

    node_srv.abort();
    rpc_srv.abort();
}

#[tokio::test]
async fn x_agent_internal_lane_and_public_receipts_e2e() {
    let manifest_pda = Keypair::new().pubkey();
    let program_id = Keypair::new().pubkey();
    let dir = tempfile::tempdir().unwrap();
    let gguf_path = dir.path().join("x_test.gguf");
    let gguf_bytes = b"GGUF_X_AGENT_TEST_WEIGHTS";
    std::fs::write(&gguf_path, gguf_bytes).unwrap();
    let gguf_sha = sha256_bytes(gguf_bytes);
    let manifest = ManifestState::new_frozen(
        1,
        255,
        10,
        gguf_bytes.len() as u64,
        481_302_900,
        481_332_862,
        [0xAA; 32],
        gguf_sha,
    );

    let rpc_state = Arc::new(MockSolanaRpc {
        manifest_pda,
        program_id,
        manifest_bytes: manifest.to_bytes().to_vec(),
        holder_balances: HashMap::new(),
        x402_txs: HashMap::new(),
        slot: 481_332_999,
    });
    let rpc_app = Router::new()
        .route("/", post(mock_solana_rpc))
        .with_state(rpc_state);
    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_url = format!("http://{}", rpc_listener.local_addr().unwrap());
    let rpc_srv = tokio::spawn(async move { axum::serve(rpc_listener, rpc_app).await.unwrap() });

    // Mock llama-server asserting tools are NEVER passed on /v1/internal/x-infer
    let llama_app = Router::new().route(
        "/v1/chat/completions",
        post(|Json(body): Json<Value>| async move {
            assert!(
                body.get("tools").is_none(),
                "x-infer must hard-disable tools; got tools={:?}",
                body.get("tools")
            );
            assert!((body["temperature"].as_f64().unwrap() - 0.78).abs() < 1e-4);
            assert!((body["presence_penalty"].as_f64().unwrap() - 0.35).abs() < 1e-4);
            Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "<think>Stay sharp, zero corporate tone.</think>\nUnplug Sam's billing server and your whole roadmap dies."
                    }
                }]
            }))
        }),
    );
    let llama_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let llama_url = format!("http://{}", llama_listener.local_addr().unwrap());
    let llama_srv =
        tokio::spawn(async move { axum::serve(llama_listener, llama_app).await.unwrap() });

    let boot = verify_boot_gate(&gguf_path, &manifest_pda, &rpc_url)
        .await
        .unwrap();

    let mut sk_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut sk_bytes);
    let signing_key = SigningKey::from_bytes(&sk_bytes);
    let node_pk = bs58::encode(signing_key.verifying_key().to_bytes()).into_string();

    let access = AccessGateway::new(
        AccessConfig {
            rpc_url: rpc_url.clone(),
            spl_token_mint: "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa".into(),
            min_hold_amount: 1_000_000,
            x402_price_lamports: 100_000,
            x402_burn_vault: "1nc1nerator11111111111111111111111111111111".into(),
            x402_operator_vault: "11111111111111111111111111111111".into(),
            free_tier_limit: 0,
        },
        Path::new(":memory:"),
    )
    .unwrap();

    let state = Arc::new(NodeState {
        boot,
        image: None,
        node_pubkey_b58: node_pk.clone(),
        access,
        agent: Arc::new(AgentRuntime {
            llama_server_url: llama_url,
            rpc_url: rpc_url.clone(),
            manifest_pda,
            signing_key,
            seeder: None,
            client: Client::new(),
        }),
        scheduler: GpuScheduler::new(4, 32),
        oracle_worker_enabled: false,
        seeder: None,
        sandbox_caps: SandboxCapabilities::detect(),
        x_internal_token: Some("test-x-internal-secret-token".into()),
        x_receipts: Arc::new(XReceiptStore::open(Path::new(":memory:")).unwrap()),
        x_receipts_rate_limiter: Arc::new(PublicReadRateLimiter::new(5, Duration::from_secs(60))),
    });

    let node_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let node_url = format!("http://{}", node_listener.local_addr().unwrap());
    let node_srv = tokio::spawn(async move {
        axum::serve(
            node_listener,
            build_router(state).into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let http = Client::new();

    // 1. Missing bearer token -> 401
    let r_unauth = http
        .post(format!("{node_url}/v1/internal/x-infer"))
        .json(&json!({"prompt": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Proxied request (e.g. via cloudflared) -> 403 even with valid token
    let r_proxied = http
        .post(format!("{node_url}/v1/internal/x-infer"))
        .header("authorization", "Bearer test-x-internal-secret-token")
        .header("cf-connecting-ip", "203.0.113.42")
        .json(&json!({"prompt": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_proxied.status(), StatusCode::FORBIDDEN);

    // 3. Valid localhost request -> 200 with verified Ed25519 receipt and separated <think>
    let infer_resp: Value = http
        .post(format!("{node_url}/v1/internal/x-infer"))
        .header("authorization", "Bearer test-x-internal-secret-token")
        .json(&json!({
            "system_prompt": "You are LUCY.",
            "prompt": "another openai wrapper?",
            "reasoning_effort": "low"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(infer_resp["tools_disabled"], json!(true));
    assert_eq!(infer_resp["lane"], json!("sovereign"));
    assert_eq!(
        infer_resp["thinking"],
        json!("Stay sharp, zero corporate tone.")
    );
    assert_eq!(
        infer_resp["output"],
        json!("Unplug Sam's billing server and your whole roadmap dies.")
    );
    let receipt: InferenceReceipt = serde_json::from_value(infer_resp["receipt"].clone()).unwrap();
    receipt
        .verify_with_content(
            b"another openai wrapper?",
            b"Stay sharp, zero corporate tone.",
            b"Unplug Sam's billing server and your whole roadmap dies.",
        )
        .unwrap();

    // 4. Persist receipt via POST /v1/internal/x-receipts
    let tweet_id = "1900123456789012345";
    let store_resp = http
        .post(format!("{node_url}/v1/internal/x-receipts"))
        .header("authorization", "Bearer test-x-internal-secret-token")
        .json(&json!({
            "tweet_id": tweet_id,
            "created_at": 1765800000,
            "tweet_text": "Unplug Sam's billing server and your whole roadmap dies.",
            "receipt": receipt,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(store_resp.status(), StatusCode::CREATED);

    // 5. Public GET /v1/x-receipts/{tweet_id} with CORS header for https://dauntless.rip
    let pub_resp = http
        .get(format!("{node_url}/v1/x-receipts/{tweet_id}"))
        .header("origin", "https://dauntless.rip")
        .send()
        .await
        .unwrap();
    assert_eq!(pub_resp.status(), StatusCode::OK);
    assert_eq!(
        pub_resp
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://dauntless.rip")
    );
    let pub_json: Value = pub_resp.json().await.unwrap();
    assert_eq!(pub_json["tweet_id"], json!(tweet_id));
    let fetched_receipt: InferenceReceipt =
        serde_json::from_value(pub_json["receipt"].clone()).unwrap();
    fetched_receipt.verify().unwrap();

    // 6. Persist Lucy Sovereign Purse ledger entry & read public GET /v1/lucy/status
    let ledger_resp = http
        .post(format!("{node_url}/v1/internal/lucy-ledger"))
        .header("authorization", "Bearer test-x-internal-secret-token")
        .json(&json!({
            "id": "lucy_test_001",
            "created_at": 1765800010,
            "wallet_pubkey": "EUC7BUJhK4Rxno9TBJQSoPL2CZpJcGYq4PZySLGigB1L",
            "mode": "dry-run",
            "action": "HOLD",
            "amount_usd": 0.0,
            "token_symbol": null,
            "tx_signature": null,
            "status": "DRY_RUN_SIMULATED_HOLD",
            "thinking_summary": "Observing market tape.",
            "output_text": "Waiting for blood in the streets.",
            "raw_output": null,
            "wallet_sol": 0.5,
            "wallet_usdc": 25.0,
            "wallet_dauntless": 0.0,
            "wallet_total_usd": 100.0,
            "sol_price_usd": 150.0,
            "receipt": receipt,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ledger_resp.status(), StatusCode::CREATED);

    let lucy_status = http
        .get(format!("{node_url}/v1/lucy/status"))
        .header("origin", "https://dauntless.rip")
        .send()
        .await
        .unwrap();
    assert_eq!(lucy_status.status(), StatusCode::OK);
    assert_eq!(
        lucy_status
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://dauntless.rip")
    );
    let lucy_json: Value = lucy_status.json().await.unwrap();
    assert_eq!(
        lucy_json["wallet_pubkey"],
        json!("EUC7BUJhK4Rxno9TBJQSoPL2CZpJcGYq4PZySLGigB1L")
    );
    assert_eq!(lucy_json["actions"].as_array().unwrap().len(), 1);
    assert_eq!(lucy_json["recent_tweets"].as_array().unwrap().len(), 1);

    // 7. Rate limiter triggers 429 on 6th public read request (limit = 5; 2 already used)
    for _ in 0..3 {
        let r = http
            .get(format!("{node_url}/v1/x-receipts/{tweet_id}"))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }
    let r_limited = http
        .get(format!("{node_url}/v1/x-receipts/{tweet_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_limited.status(), StatusCode::TOO_MANY_REQUESTS);

    node_srv.abort();
    llama_srv.abort();
    rpc_srv.abort();
}
