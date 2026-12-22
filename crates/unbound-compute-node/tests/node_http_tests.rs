//! End-to-end tests for Genesis Node #1 HTTP API, Ed25519 `DAUNTLESS_CC_R01` CommitmentReceipt
//! verification, `DAUNTLESS_CC_V01` ChunkVoucher validation, 6-round bisection midpoint +
//! single-tile Q4_K Merkle proof defense, and bit-exact CPU/CUDA parity.

use axum::{
    routing::{get as axum_get, post as axum_post},
    Json as AxumJson, Router as AxumRouter,
};
use base64::{engine::general_purpose, Engine as _};
use ed25519_dalek::{Signature, VerifyingKey};
use reqwest::Client;
use serde_json::{json, Value};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::path::PathBuf;
use std::sync::Arc;
use unbound_common::vminfer::engine::{climb, tile_leaf, Sha};
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::{ChunkVoucherView, CommitmentReceiptView},
    state::{STAGE_LAYER, STAGE_PHASE, STAGE_TILE},
    tile::{acc_from_bytes, eval_single_tile_expected_hash},
    watchtower::{CommitmentReceipt, ExecutionTrace, SignedChunkVoucher},
};
use unbound_compute_node::{
    credits::DEFAULT_MIN_DEPOSIT_LAMPORTS,
    cuda_ffi::CudaTileBackend,
    engine::ComputeEngine,
    server::{
        build_router, parse_cors_origins, AppState, NodeConfig, DEFAULT_CORS_ORIGINS,
        DEFAULT_LLAMA_MODEL, DEFAULT_MAX_CHAT_TOKENS, DEFAULT_MAX_CONCURRENT_CHAT,
    },
    solana_ops::{
        dauntless_mint_address, derive_associated_token_address, keypair_to_signing_key,
        spl_ata_program_address, spl_token_program_address, system_program_address, BoxFuture,
        DauntlessBurnExecutor, DauntlessPriceOracle, SolUsdPriceOracle, DAUNTLESS_BURN_BPS,
        DAUNTLESS_DECIMALS, DAUNTLESS_DISCOUNT_BPS, DAUNTLESS_MINT, SPL_TOKEN_PROGRAM_ID,
    },
};

struct TestServerOpts {
    force_cpu: bool,
    llama_server: Option<String>,
    rpc_url: Option<String>,
    lamports_per_token: u64,
    min_deposit_lamports: u64,
    dauntless_lamports_per_unit_override: Option<u64>,
    dauntless_dexscreener_url: Option<String>,
    sol_usd_override: Option<f64>,
    burn_executor: Option<Arc<dyn DauntlessBurnExecutor>>,
    credits_file: Option<PathBuf>,
    peers_file: Option<PathBuf>,
    public_endpoint_url: Option<String>,
    max_concurrent_chat: usize,
    chat_queue_timeout: Option<std::time::Duration>,
    max_chat_tokens: usize,
    api_keys: Vec<String>,
    require_payment: bool,
    node_kp: Option<Keypair>,
}

impl Default for TestServerOpts {
    fn default() -> Self {
        Self {
            force_cpu: true,
            llama_server: None,
            rpc_url: None,
            lamports_per_token: 1_000,
            min_deposit_lamports: DEFAULT_MIN_DEPOSIT_LAMPORTS,
            dauntless_lamports_per_unit_override: Some(600),
            dauntless_dexscreener_url: None,
            sol_usd_override: Some(60.0),
            burn_executor: None,
            credits_file: None,
            peers_file: None,
            public_endpoint_url: None,
            max_concurrent_chat: DEFAULT_MAX_CONCURRENT_CHAT,
            chat_queue_timeout: None,
            max_chat_tokens: DEFAULT_MAX_CHAT_TOKENS,
            api_keys: Vec::new(),
            require_payment: false,
            node_kp: None,
        }
    }
}

async fn spawn_test_server_with_opts(
    opts: TestServerOpts,
) -> (String, Keypair, Address, Arc<AppState>) {
    let node_kp = opts.node_kp.unwrap_or_else(Keypair::new);
    let node_sk = keypair_to_signing_key(&node_kp);
    let program_id = Address::new_unique();
    let cuda_lib = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/cuda/libvminfer_int_tile.so");
    let cuda = CudaTileBackend::try_init(&cuda_lib, 0, opts.force_cpu);
    let engine = ComputeEngine::new(node_sk, cuda, 16);

    let mut state_raw = AppState::new(
        NodeConfig {
            node_name: "Genesis Node #1 (Test)".to_string(),
            program_id,
            lamports_per_token: opts.lamports_per_token,
            rpc_url: opts.rpc_url,
            llama_server: opts.llama_server,
            llama_model_name: DEFAULT_LLAMA_MODEL.to_string(),
            max_concurrent_chat: opts.max_concurrent_chat,
            max_chat_tokens: opts.max_chat_tokens,
            api_keys: opts.api_keys,
            require_payment: opts.require_payment,
            cors_origins: parse_cors_origins(DEFAULT_CORS_ORIGINS),
            credits_file: opts.credits_file,
            blind_credits_file: None,
            peers_file: opts.peers_file,
            public_endpoint_url: opts.public_endpoint_url,
            min_deposit_lamports: opts.min_deposit_lamports,
            dauntless_lamports_per_unit_override: opts.dauntless_lamports_per_unit_override,
        },
        engine,
    );
    if let Some(timeout) = opts.chat_queue_timeout {
        state_raw = state_raw.with_chat_queue_timeout(timeout);
    }
    if let Some(dex_url) = opts.dauntless_dexscreener_url {
        state_raw = state_raw.with_dauntless_price_oracle(Arc::new(DauntlessPriceOracle::new(
            opts.dauntless_lamports_per_unit_override,
            Some(dex_url),
        )));
    }
    if let Some(sol_usd) = opts.sol_usd_override {
        state_raw = state_raw.with_sol_usd_price_oracle(Arc::new(SolUsdPriceOracle::new(
            Some(sol_usd),
            None,
            None,
        )));
    }
    if let Some(executor) = opts.burn_executor {
        state_raw = state_raw.with_burn_executor(executor);
    }
    let state = Arc::new(state_raw);

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), node_kp, program_id, state)
}

async fn spawn_test_server(force_cpu: bool) -> (String, Keypair, Address, Arc<AppState>) {
    spawn_test_server_with_opts(TestServerOpts {
        force_cpu,
        ..TestServerOpts::default()
    })
    .await
}

async fn spawn_mock_llama_upstream(delay_ms: u64) -> String {
    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        axum_post(move |AxumJson(body): AxumJson<Value>| async move {
            if delay_ms > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            }
            let max_tokens = body
                .get("max_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(16);
            AxumJson(json!({
                "id": "chatcmpl-mock-001",
                "object": "chat.completion",
                "created": 1734600123u64,
                "model": "/mnt/internal/hidden/unbound-35b-q4_k_m.gguf",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Hello from Dauntless verifiable GPU!"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": max_tokens.min(7),
                    "total_tokens": 12 + max_tokens.min(7)
                }
            }))
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn http_health_node_info_infer_and_dispute_defense_end_to_end() {
    let (base, node_kp, program_id, state) = spawn_test_server(true).await;
    let http = Client::new();

    // 1. GET /health
    let health: Value = http
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["node_pubkey"], node_kp.pubkey().to_string());
    assert_eq!(health["program_id"], program_id.to_string());
    assert_eq!(health["gpu"]["backend"], "cpu-ref");
    assert_eq!(health["active_sessions"], 0);

    // 2. GET /v1/node-info
    let info: Value = http
        .get(format!("{base}/v1/node-info"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info["node_pubkey"], node_kp.pubkey().to_string());
    assert_eq!(info["pricing"]["lamports_per_token"], 1_000);
    assert_eq!(info["court_params"]["bisection_rounds"], 6);
    assert!(info["supported_models"].as_array().unwrap().len() >= 2);

    // 3. POST /v1/infer with valid signed DAUNTLESS_CC_V01 ChunkVoucher
    let user_kp = Keypair::new();
    let user_sk = keypair_to_signing_key(&user_kp);
    let session_bytes = [0x42u8; 32];
    let session_hex = hex::encode(session_bytes);

    let voucher = ChunkVoucherView {
        session_id: session_bytes,
        user_pubkey: *user_kp.pubkey().as_array(),
        node_pubkey: *node_kp.pubkey().as_array(),
        chunk_index: 1,
        chunk_tokens: 16,
        cumulative_tokens: 16,
        cumulative_lamports: 16_000,
        chunk_receipt_hash: [0u8; 32],
    };
    let signed_voucher = SignedChunkVoucher::sign(&user_sk, voucher);

    let infer_resp: Value = http
        .post(format!("{base}/v1/infer"))
        .json(&json!({
            "session_id": session_hex,
            "model_id": 1,
            "prompt": "Prove deterministic integer Q4_K_M inference on ComputeCourt",
            "max_tokens": 16,
            "user_pubkey": user_kp.pubkey().to_string(),
            "chunk_voucher": {
                "preimage_hex": hex::encode(signed_voucher.voucher.encode()),
                "ed25519_sig_hex": hex::encode(signed_voucher.ed25519_sig),
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(infer_resp["session_id"], session_hex);
    assert_eq!(infer_resp["voucher_verified"], true);
    assert_eq!(infer_resp["backend"], "cpu-ref");
    assert_eq!(infer_resp["output_tokens"].as_array().unwrap().len(), 16);

    // Strictly verify DAUNTLESS_CC_R01 preimage + Ed25519 signature
    let preimage_bytes = hex::decode(infer_resp["receipt"]["preimage_hex"].as_str().unwrap()).unwrap();
    let sig_bytes: [u8; 64] = hex::decode(infer_resp["receipt_sig_hex"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let parsed_view = CommitmentReceiptView::parse(&preimage_bytes).expect("valid DAUNTLESS_CC_R01");
    assert_eq!(parsed_view.session_id, session_bytes);
    assert_eq!(parsed_view.model_id, 1);
    assert_eq!(parsed_view.node_pubkey, *node_kp.pubkey().as_array());
    assert_eq!(parsed_view.output_tokens_len, 16);

    let vk = VerifyingKey::from_bytes(&parsed_view.node_pubkey).unwrap();
    let sig = Signature::from_bytes(&sig_bytes);
    vk.verify_strict(&preimage_bytes, &sig)
        .expect("Ed25519 signature must verify strictly");

    // Verify full CommitmentReceipt parity against unbound-compute-court-prog ExecutionTrace::run
    let model = state.engine.get_model(1).unwrap();
    let ref_trace = ExecutionTrace::run(
        session_bytes,
        1,
        parsed_view.prompt_hash,
        4,
        4,
        4,
        24,
        &model.weights,
        None,
    );
    assert_eq!(
        hex::encode(ref_trace.layer_merkle_root()),
        infer_resp["layer_merkle_root"].as_str().unwrap()
    );
    assert_eq!(
        hex::encode(ref_trace.logits_sha256),
        infer_resp["logits_sha256"].as_str().unwrap()
    );
    let receipt_obj = CommitmentReceipt {
        session_id: parsed_view.session_id,
        model_id: parsed_view.model_id,
        prompt_hash: parsed_view.prompt_hash,
        output_tokens: infer_resp["output_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect(),
        layer_merkle_root: parsed_view.layer_merkle_root,
        logits_sha256: parsed_view.logits_sha256,
        node_pubkey: parsed_view.node_pubkey,
        ed25519_sig: sig_bytes,
    };
    assert!(receipt_obj.verify_strict());

    // 4. Reject tampered voucher signature with HTTP 400
    let mut bad_sig = signed_voucher.ed25519_sig;
    bad_sig[0] ^= 0xFF;
    let bad_resp = http
        .post(format!("{base}/v1/infer"))
        .json(&json!({
            "session_id": session_hex,
            "model_id": 1,
            "prompt": "bad voucher test",
            "max_tokens": 16,
            "user_pubkey": user_kp.pubkey().to_string(),
            "chunk_voucher": {
                "preimage_hex": hex::encode(signed_voucher.voucher.encode()),
                "ed25519_sig_hex": hex::encode(bad_sig),
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), 400);

    // 5. Walk all 6 bisection midpoint queries via POST /v1/dispute/midpoint (target tile 45 = L2, P3, T1)
    let checks = [
        (STAGE_LAYER, 0u16, 4u16, 0u16, 0u16, 2u16, 32usize),
        (STAGE_LAYER, 2, 4, 0, 0, 3, 48),
        (STAGE_PHASE, 0, 4, 2, 0, 2, 40),
        (STAGE_PHASE, 2, 4, 2, 0, 3, 44),
        (STAGE_TILE, 0, 4, 2, 3, 2, 46),
        (STAGE_TILE, 0, 2, 2, 3, 1, 45),
    ];
    for (stage, lo, hi, dl, dp, expected_mid, expected_step) in checks {
        let mid_resp: Value = http
            .post(format!("{base}/v1/dispute/midpoint"))
            .json(&json!({
                "session_id": session_hex,
                "stage": stage,
                "range_lo": lo,
                "range_hi": hi,
                "disputed_layer": dl,
                "disputed_phase": dp,
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mid_resp["mid"].as_u64().unwrap() as u16, expected_mid);
        assert_eq!(mid_resp["boundary_step"].as_u64().unwrap() as usize, expected_step);
        assert_eq!(
            mid_resp["mid_hash_hex"].as_str().unwrap(),
            hex::encode(ref_trace.boundary_hashes[expected_step])
        );
    }

    // 6. Query POST /v1/dispute/tile-proof for tile 45 (L2, P3, T1) and verify Merkle proof + tile math
    let proof_resp: Value = http
        .post(format!("{base}/v1/dispute/tile-proof"))
        .json(&json!({
            "session_id": session_hex,
            "disputed_layer": 2,
            "disputed_phase": 3,
            "disputed_tile": 1,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert_eq!(proof_resp["global_tile_idx"], 45);
    assert_eq!(proof_resp["proof_depth"], 6);

    let q4k_block = hex::decode(proof_resp["q4k_block_hex"].as_str().unwrap()).unwrap();
    let proof_nodes = hex::decode(proof_resp["proof_nodes_hex"].as_str().unwrap()).unwrap();
    let leaf = tile_leaf::<CourtSha>(0, 45, &q4k_block);
    let climbed_root = climb::<CourtSha>(leaf, 45, &proof_nodes);
    assert_eq!(hex::encode(climbed_root), proof_resp["model_weight_root_hex"].as_str().unwrap());

    let chain_in: [u8; 32] = hex::decode(proof_resp["chain_in_hex"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let x_q20 = hex::decode(proof_resp["x_q20_hex"].as_str().unwrap()).unwrap();
    let acc_in_bytes = hex::decode(proof_resp["acc_in_hex"].as_str().unwrap()).unwrap();
    let (expected_right, _, y_q24) = eval_single_tile_expected_hash::<CourtSha>(
        &session_bytes,
        1,
        45,
        4,
        24,
        &chain_in,
        &x_q20,
        acc_from_bytes(&acc_in_bytes),
        &q4k_block,
    )
    .unwrap();
    assert_eq!(
        hex::encode(expected_right),
        proof_resp["expected_right_hash_hex"].as_str().unwrap()
    );
    assert_eq!(y_q24, proof_resp["y_q24"].as_i64().unwrap());

    // 7. Unknown session returns 404
    let miss = http
        .post(format!("{base}/v1/dispute/tile-proof"))
        .json(&json!({
            "session_id": hex::encode([0x99u8; 32]),
            "global_tile_idx": 0,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(miss.status(), 404);
}

#[tokio::test]
async fn http_genesis_node_defends_live_litesvm_compute_court_dispute() {
    use litesvm::LiteSVM;
    use solana_instruction::Instruction;
    use solana_message::{
        v1::{Message as V1Message, TransactionConfig},
        VersionedMessage,
    };
    use solana_transaction::versioned::VersionedTransaction;
    use unbound_common::onchain::{CANONICAL_BURN_VAULT, CANONICAL_TREASURY};
    use unbound_compute_court_prog::{
        state::{
            DisputeAccount, NodeBondAccount, DISPUTE_STATUS_ACTIVE,
            DISPUTE_STATUS_CHALLENGER_SLASHED, DISPUTE_STATUS_READY_TO_RESOLVE,
            MIN_NODE_BOND_LAMPORTS, NODE_STATUS_ACTIVE,
        },
        watchtower::{
            find_dispute_pda, find_node_pda, ix_bisect_challenger, ix_bisect_defender,
            ix_open_dispute, ix_register_node, ix_resolve_single_tile, TileWitness,
        },
    };

    let (base, node_kp, _, _state) = spawn_test_server(true).await;
    let http = Client::new();

    // Load compiled sBPFv3 ComputeCourt ELF into LiteSVM
    let elf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/deploy/unbound_compute_court_prog.so");
    let elf = std::fs::read(&elf_path).expect("target/deploy/unbound_compute_court_prog.so");

    let mut svm = LiteSVM::new()
        .with_sigverify(true)
        .with_precompiles()
        .with_transaction_history(0);
    let pid = Address::new_unique();
    svm.add_program(pid, &elf).unwrap();
    svm.airdrop(&Address::new_from_array(CANONICAL_TREASURY), 1_000_000_000)
        .unwrap();
    svm.airdrop(&Address::new_from_array(CANONICAL_BURN_VAULT), 1_000_000_000)
        .unwrap();

    let operator = Keypair::new();
    let challenger = Keypair::new();
    svm.airdrop(&operator.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&node_kp.pubkey(), 5_000_000_000).unwrap();
    svm.airdrop(&challenger.pubkey(), 10_000_000_000).unwrap();

    let send_tx = |svm: &mut LiteSVM, payer: &Keypair, signers: &[&Keypair], ixs: &[Instruction], cu: u32| {
        let cfg = TransactionConfig::empty()
            .with_compute_unit_limit(cu)
            .with_loaded_accounts_data_size_limit(256_000);
        let msg = V1Message::try_compile_with_config(
            &payer.pubkey(),
            ixs,
            svm.latest_blockhash(),
            cfg,
        )
        .unwrap();
        let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers).unwrap();
        svm.send_transaction(tx).unwrap()
    };

    // 1. On-chain 0x00 RegisterNode (1 SOL bond)
    let reg_ix = ix_register_node(pid, operator.pubkey(), node_kp.pubkey(), MIN_NODE_BOND_LAMPORTS);
    send_tx(&mut svm, &operator, &[&operator, &node_kp], &[reg_ix], 150_000);

    let (node_pda, _) = find_node_pda(&pid, node_kp.pubkey().as_array());
    let node_acc = NodeBondAccount::from_bytes(&svm.get_account(&node_pda).unwrap().data).unwrap();
    assert_eq!(node_acc.status, NODE_STATUS_ACTIVE);
    assert_eq!(node_acc.bond_lamports, MIN_NODE_BOND_LAMPORTS);

    // 2. Execute verifiable inference over HTTP on Genesis Node #1
    let session_bytes = [0xABu8; 32];
    let session_hex = hex::encode(session_bytes);
    let infer_resp: Value = http
        .post(format!("{base}/v1/infer"))
        .json(&json!({
            "session_id": session_hex,
            "model_id": 1,
            "prompt": "End-to-end HTTP + LiteSVM ComputeCourt defense proof",
            "max_tokens": 16,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let model_weight_root: [u8; 32] = hex::decode(infer_resp["model_weight_root"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let preimage = hex::decode(infer_resp["receipt"]["preimage_hex"].as_str().unwrap()).unwrap();
    let view = CommitmentReceiptView::parse(&preimage).unwrap();
    let sig_bytes: [u8; 64] = hex::decode(infer_resp["receipt_sig_hex"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let receipt = CommitmentReceipt {
        session_id: view.session_id,
        model_id: view.model_id,
        prompt_hash: view.prompt_hash,
        output_tokens: infer_resp["output_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect(),
        layer_merkle_root: view.layer_merkle_root,
        logits_sha256: view.logits_sha256,
        node_pubkey: view.node_pubkey,
        ed25519_sig: sig_bytes,
    };

    // 3. Challenger opens a false dispute on-chain (`0x04 OpenDispute`, 1 SOL counter-bond)
    let slash_stake = MIN_NODE_BOND_LAMPORTS;
    let open_ixs = ix_open_dispute(
        pid,
        challenger.pubkey(),
        &receipt,
        slash_stake,
        4,
        4,
        4,
        24,
        model_weight_root,
    );
    send_tx(&mut svm, &challenger, &[&challenger], &open_ixs, 250_000);

    // 4. Run all 6 bisection rounds on-chain using HTTP `POST /v1/dispute/midpoint`
    let (disp_pda, _) = find_dispute_pda(&pid, &session_bytes);
    let mut round = 0u8;
    loop {
        let disp = DisputeAccount::from_bytes(&svm.get_account(&disp_pda).unwrap().data).unwrap();
        if disp.status != DISPUTE_STATUS_ACTIVE {
            assert_eq!(disp.status, DISPUTE_STATUS_READY_TO_RESOLVE);
            break;
        }
        let mid_resp: Value = http
            .post(format!("{base}/v1/dispute/midpoint"))
            .json(&json!({
                "session_id": session_hex,
                "stage": 255u8,
                "range_lo": disp.range_lo as u16,
                "range_hi": disp.range_hi as u16,
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let mid_hash: [u8; 32] = hex::decode(mid_resp["mid_hash_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap();

        let def_ix = ix_bisect_defender(pid, node_kp.pubkey(), &session_bytes, mid_hash);
        send_tx(&mut svm, &node_kp, &[&node_kp], &[def_ix], 100_000);

        let choose_right = round.is_multiple_of(2);
        let ch_ix = ix_bisect_challenger(pid, challenger.pubkey(), &session_bytes, choose_right);
        send_tx(&mut svm, &challenger, &[&challenger], &[ch_ix], 100_000);
        round += 1;
    }
    assert_eq!(round, 6);

    // 5. Fetch single-tile proof via HTTP `POST /v1/dispute/tile-proof` and settle on-chain (`0x07 ResolveSingleTile`)
    let disp = DisputeAccount::from_bytes(&svm.get_account(&disp_pda).unwrap().data).unwrap();
    let proof_resp: Value = http
        .post(format!("{base}/v1/dispute/tile-proof"))
        .json(&json!({
            "session_id": session_hex,
            "global_tile_idx": disp.disputed_step as u32,
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let witness = TileWitness {
        proof_depth: proof_resp["proof_depth"].as_u64().unwrap() as u8,
        proof_nodes: hex::decode(proof_resp["proof_nodes_hex"].as_str().unwrap()).unwrap(),
        chain_in: hex::decode(proof_resp["chain_in_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap(),
        x_q20_bytes: hex::decode(proof_resp["x_q20_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap(),
        acc_in_bytes: hex::decode(proof_resp["acc_in_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap(),
        q4k_block: hex::decode(proof_resp["q4k_block_hex"].as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap(),
    };

    let resolve_ix = ix_resolve_single_tile(
        pid,
        node_kp.pubkey(),
        &session_bytes,
        node_kp.pubkey().as_array(),
        challenger.pubkey(),
        &witness,
    );
    send_tx(&mut svm, &node_kp, &[&node_kp], &[resolve_ix], 300_000);

    // 6. Verify false challenger was slashed and 100% of counter-bond credited to Genesis Node #1!
    let final_disp = DisputeAccount::from_bytes(&svm.get_account(&disp_pda).unwrap().data).unwrap();
    assert_eq!(final_disp.status, DISPUTE_STATUS_CHALLENGER_SLASHED);

    let final_node = NodeBondAccount::from_bytes(&svm.get_account(&node_pda).unwrap().data).unwrap();
    assert_eq!(final_node.bond_lamports, MIN_NODE_BOND_LAMPORTS + slash_stake);
    assert_eq!(final_node.locked_bond_lamports, 0);
    assert_eq!(final_node.active_disputes, 0);
}


#[tokio::test]
async fn openai_models_list_and_health_flags() {
    // Without llama_server configured
    let (base_no_llama, _, _, _) = spawn_test_server(true).await;
    let http = Client::new();

    let health_no: Value = http
        .get(format!("{base_no_llama}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health_no["llama_upstream_configured"], false);
    assert_eq!(health_no["payment_gate_enabled"], false);

    let models_no: Value = http
        .get(format!("{base_no_llama}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_no["object"], "list");
    let ids_no: Vec<&str> = models_no["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert!(!ids_no.contains(&"unbound-35b-q4_k_m"));
    assert!(ids_no.contains(&"dauntless-q4km-64t-v1"));
    assert!(ids_no.contains(&"dauntless-q4km-64t-court-test"));

    // With llama_server + payment gate enabled
    let mock_llama = spawn_mock_llama_upstream(0).await;
    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: true,
        api_keys: vec!["test-bearer-key-01".to_string()],
        ..TestServerOpts::default()
    })
    .await;

    let health: Value = http
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["llama_upstream_configured"], true);
    assert_eq!(health["payment_gate_enabled"], true);
    assert_eq!(health["max_concurrent_chat"], DEFAULT_MAX_CONCURRENT_CHAT);
    assert_eq!(health["batch_endpoint"], "/v1/chat/completions/batch");

    let info: Value = http
        .get(format!("{base}/v1/node-info"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(info["llama_upstream_configured"], true);
    assert_eq!(info["payment_gate_enabled"], true);

    let models: Value = http
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models["object"], "list");
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids[0], "unbound-35b-q4_k_m");
    assert!(ids.contains(&"dauntless-q4km-64t-v1"));
    assert!(ids.contains(&"dauntless-q4km-64t-court-test"));
}

#[tokio::test]
async fn payment_gate_rejects_unauth_with_402_and_accepts_bearer_and_voucher() {
    let mock_llama = spawn_mock_llama_upstream(0).await;
    let bearer_secret = "dauntless-test-key-super-secret";
    let (base, node_kp, program_id, state) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: true,
        api_keys: vec![bearer_secret.to_string()],
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Unauthenticated POST /v1/chat/completions -> 402 Payment Required
    let unauth_chat = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 32
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_chat.status(), 402);
    let body_402: Value = unauth_chat.json().await.unwrap();
    assert_eq!(body_402["lamports_per_token"], 1_000);
    assert_eq!(body_402["required_lamports"], 32_000);
    assert_eq!(body_402["node_pubkey"], node_kp.pubkey().to_string());
    assert_eq!(body_402["program_id"], program_id.to_string());
    assert_eq!(body_402["node_bond_pda"], state.node_bond_pda.to_string());

    // 2. Unauthenticated POST /v1/infer -> 402 Payment Required
    let unauth_infer = http
        .post(format!("{base}/v1/infer"))
        .json(&json!({
            "model_id": 1,
            "prompt": "Unauth test",
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_infer.status(), 402);

    // 3. Wrong Bearer key -> 402 Payment Required
    let wrong_bearer = http
        .post(format!("{base}/v1/infer"))
        .header("Authorization", "Bearer wrong-key")
        .json(&json!({
            "model_id": 1,
            "prompt": "Wrong key test",
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_bearer.status(), 402);

    // 4. Valid Bearer key passes /v1/infer and /v1/chat/completions
    let ok_bearer_infer = http
        .post(format!("{base}/v1/infer"))
        .header("Authorization", format!("Bearer {bearer_secret}"))
        .json(&json!({
            "model_id": 1,
            "prompt": "Bearer key test",
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_bearer_infer.status(), 200);

    let ok_bearer_chat = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {bearer_secret}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Bearer chat test"}],
            "max_tokens": 32
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_bearer_chat.status(), 200);

    // 5. Valid signed DAUNTLESS_CC_V01 ChunkVoucher with insufficient lamports -> 402
    let user_kp = Keypair::new();
    let user_sk = keypair_to_signing_key(&user_kp);
    let session_underpaid = [0x11u8; 32];
    let underpaid_voucher = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id: session_underpaid,
            user_pubkey: *user_kp.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 16,
            cumulative_tokens: 16,
            cumulative_lamports: 10_000, // needs >= 32_000 for max_tokens=32
            chunk_receipt_hash: [0u8; 32],
        },
    );
    let underpaid_hdr = general_purpose::STANDARD.encode(
        serde_json::to_vec(&json!({
            "preimage_hex": hex::encode(underpaid_voucher.voucher.encode()),
            "ed25519_sig_hex": hex::encode(underpaid_voucher.ed25519_sig),
        }))
        .unwrap(),
    );
    let underpaid_resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("X-Dauntless-Voucher", underpaid_hdr)
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Underpaid test"}],
            "max_tokens": 32
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(underpaid_resp.status(), 402);

    // 6. Valid signed DAUNTLESS_CC_V01 ChunkVoucher via X-Dauntless-Voucher header passes /v1/chat/completions
    let session_hdr = [0x22u8; 32];
    let paid_voucher = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id: session_hdr,
            user_pubkey: *user_kp.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 32,
            cumulative_tokens: 32,
            cumulative_lamports: 32_000,
            chunk_receipt_hash: [0u8; 32],
        },
    );
    let paid_hdr = general_purpose::STANDARD.encode(
        serde_json::to_vec(&json!({
            "preimage_hex": hex::encode(paid_voucher.voucher.encode()),
            "ed25519_sig_hex": hex::encode(paid_voucher.ed25519_sig),
        }))
        .unwrap(),
    );
    let ok_voucher_chat = http
        .post(format!("{base}/v1/chat/completions"))
        .header("X-Dauntless-Voucher", paid_hdr)
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Voucher header chat test"}],
            "max_tokens": 32
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_voucher_chat.status(), 200);
    let vchat_json: Value = ok_voucher_chat.json().await.unwrap();
    assert_eq!(vchat_json["dauntless_receipt"]["voucher_verified"], true);
    assert_eq!(
        vchat_json["dauntless_receipt"]["session_id"],
        hex::encode(session_hdr)
    );

    // 7. Valid signed DAUNTLESS_CC_V01 ChunkVoucher in JSON body passes /v1/infer
    let session_body = [0x33u8; 32];
    let body_voucher = SignedChunkVoucher::sign(
        &user_sk,
        ChunkVoucherView {
            session_id: session_body,
            user_pubkey: *user_kp.pubkey().as_array(),
            node_pubkey: *node_kp.pubkey().as_array(),
            chunk_index: 1,
            chunk_tokens: 16,
            cumulative_tokens: 16,
            cumulative_lamports: 16_000,
            chunk_receipt_hash: [0u8; 32],
        },
    );
    let ok_voucher_infer = http
        .post(format!("{base}/v1/infer"))
        .json(&json!({
            "session_id": hex::encode(session_body),
            "model_id": 1,
            "prompt": "Paid infer via body voucher",
            "max_tokens": 16,
            "user_pubkey": user_kp.pubkey().to_string(),
            "chunk_voucher": {
                "preimage_hex": hex::encode(body_voucher.voucher.encode()),
                "ed25519_sig_hex": hex::encode(body_voucher.ed25519_sig),
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_voucher_infer.status(), 200);
}

#[tokio::test]
async fn chat_completions_receipt_signature_headers_stream_error_and_tile_proof() {
    let mock_llama = spawn_mock_llama_upstream(0).await;
    let (base, node_kp, program_id, state) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: false,
        max_chat_tokens: 64,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Non-streaming chat completion returns OpenAI JSON + dauntless_receipt + headers
    let messages = json!([{"role": "user", "content": "Say hello in 5 words."}]);
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Origin", "https://dauntless.rip")
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": messages,
            "max_tokens": 500,
            "temperature": 0.2,
            "stream": false
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    // Check CORS & Dauntless response headers
    assert_eq!(
        resp.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("https://dauntless.rip")
    );
    let hdr_sig = resp
        .headers()
        .get("x-dauntless-receipt-sig")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let hdr_sid = resp
        .headers()
        .get("x-dauntless-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let hdr_pid = resp
        .headers()
        .get("x-dauntless-program-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    // Internal GGUF path from mock upstream must be replaced by configured public model name
    assert_eq!(body["model"], "unbound-35b-q4_k_m");
    let assistant_text = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert_eq!(assistant_text, "Hello from Dauntless verifiable GPU!");

    let rcpt = &body["dauntless_receipt"];
    assert_eq!(rcpt["program_id"], program_id.to_string());
    assert_eq!(rcpt["node_pubkey"], node_kp.pubkey().to_string());
    assert_eq!(rcpt["node_bond_pda"], state.node_bond_pda.to_string());
    assert_eq!(rcpt["backend"], "cpu-ref");
    assert_eq!(rcpt["trace_materialized"], false);
    assert_eq!(state.engine.lazy_traces_generated(), 0, "happy path must have zero trace overhead");
    assert_eq!(rcpt["receipt_sig_hex"].as_str().unwrap(), hdr_sig);
    assert_eq!(rcpt["session_id"].as_str().unwrap(), hdr_sid);
    assert_eq!(rcpt["program_id"].as_str().unwrap(), hdr_pid);

    // Verify canonical hashes: prompt_hash, completion_sha256, commitment_seed
    let expected_prompt_hash = CourtSha::hashv(&[&serde_json::to_vec(&messages).unwrap()]);
    let expected_completion_sha256 = CourtSha::hashv(&[assistant_text.as_bytes()]);
    let expected_seed = CourtSha::hashv(&[&expected_prompt_hash, &expected_completion_sha256]);
    assert_eq!(
        rcpt["prompt_hash"].as_str().unwrap(),
        hex::encode(expected_prompt_hash)
    );
    assert_eq!(
        rcpt["completion_sha256"].as_str().unwrap(),
        hex::encode(expected_completion_sha256)
    );
    assert_eq!(
        rcpt["commitment_seed"].as_str().unwrap(),
        hex::encode(expected_seed)
    );

    // Verify canonical DAUNTLESS_RCPT_V2 BindingReceipt Ed25519 signature strictly
    let binding: unbound_compute_node::binding_receipt::BindingReceipt =
        serde_json::from_value(body["binding_receipt"].clone()).expect("valid binding_receipt JSON");
    assert_eq!(binding.version, "2");
    assert_eq!(binding.model_id, "unbound-35b-q4_k_m");
    assert_eq!(binding.prompt_hash, hex::encode(expected_prompt_hash));
    assert_eq!(binding.output_hash, hex::encode(expected_completion_sha256));
    assert_eq!(binding.node_pubkey, node_kp.pubkey().to_string());
    assert_eq!(binding.signature, hdr_sig);
    binding
        .verify_strict()
        .expect("binding receipt Ed25519 signature must verify strictly");

    let session_bytes: [u8; 32] = hex::decode(&hdr_sid).unwrap().try_into().unwrap();

    // 3. Verify POST /v1/dispute/tile-proof lazily materializes trace for this chat session_id
    let proof_resp = http
        .post(format!("{base}/v1/dispute/tile-proof"))
        .json(&json!({
            "session_id": hdr_sid,
            "global_tile_idx": 17,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(proof_resp.status(), 200);
    assert_eq!(state.engine.lazy_traces_generated(), 1, "dispute query triggers lazy trace generation");
    let proof: Value = proof_resp.json().await.unwrap();
    assert_eq!(proof["session_id"], hdr_sid);
    assert_eq!(proof["global_tile_idx"], 17);
    assert_eq!(proof["proof_depth"], 6);

    let q4k_block = hex::decode(proof["q4k_block_hex"].as_str().unwrap()).unwrap();
    let proof_nodes = hex::decode(proof["proof_nodes_hex"].as_str().unwrap()).unwrap();
    let leaf = tile_leaf::<CourtSha>(0, 17, &q4k_block);
    let climbed = climb::<CourtSha>(leaf, 17, &proof_nodes);
    assert_eq!(
        hex::encode(climbed),
        proof["model_weight_root_hex"].as_str().unwrap()
    );
    let chain_in: [u8; 32] = hex::decode(proof["chain_in_hex"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let x_q20 = hex::decode(proof["x_q20_hex"].as_str().unwrap()).unwrap();
    let acc_in = hex::decode(proof["acc_in_hex"].as_str().unwrap()).unwrap();
    let (expected_right, _, y_q24) = eval_single_tile_expected_hash::<CourtSha>(
        &session_bytes,
        1,
        17,
        4,
        24,
        &chain_in,
        &x_q20,
        acc_from_bytes(&acc_in),
        &q4k_block,
    )
    .unwrap();
    assert_eq!(
        hex::encode(expected_right),
        proof["expected_right_hash_hex"].as_str().unwrap()
    );
    assert_eq!(y_q24, proof["y_q24"].as_i64().unwrap());
}

#[tokio::test]
async fn chat_completions_queues_bursts_and_returns_429_on_queue_timeout() {
    // Part 1: Burst queues cleanly and succeeds with 200 when slot frees within queue timeout.
    let fast_mock = spawn_mock_llama_upstream(120).await;
    let (base_q, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(fast_mock),
        max_concurrent_chat: 1,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    let req_body = json!({
        "model": "unbound-35b-q4_k_m",
        "messages": [{"role": "user", "content": "Slot queue test"}],
        "max_tokens": 8
    });

    let c1 = http.clone();
    let b1 = base_q.clone();
    let p1 = req_body.clone();
    let f1 = tokio::spawn(async move {
        c1.post(format!("{b1}/v1/chat/completions"))
            .json(&p1)
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    let s2 = http
        .post(format!("{base_q}/v1/chat/completions"))
        .json(&req_body)
        .send()
        .await
        .unwrap()
        .status();
    let s1 = f1.await.unwrap();
    assert_eq!(s1, 200);
    assert_eq!(s2, 200);

    // Part 2: When slots remain saturated past chat_queue_timeout, returns HTTP 429 cleanly.
    let slow_mock = spawn_mock_llama_upstream(350).await;
    let (base_t, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(slow_mock),
        max_concurrent_chat: 1,
        chat_queue_timeout: Some(std::time::Duration::from_millis(100)),
        ..TestServerOpts::default()
    })
    .await;

    let c3 = http.clone();
    let b3 = base_t.clone();
    let p3 = req_body.clone();
    let f3 = tokio::spawn(async move {
        c3.post(format!("{b3}/v1/chat/completions"))
            .json(&p3)
            .send()
            .await
            .unwrap()
            .status()
    });
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    let s4 = http
        .post(format!("{base_t}/v1/chat/completions"))
        .json(&req_body)
        .send()
        .await
        .unwrap()
        .status();
    let s3 = f3.await.unwrap();

    assert_eq!(s3, 200);
    assert_eq!(s4, 429);
}

#[tokio::test]
async fn landing_page_serves_self_contained_html_with_live_node_details() {
    let (base, node_kp, program_id, state) = spawn_test_server_with_opts(TestServerOpts {
        lamports_per_token: 10,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    let resp = http.get(format!("{base}/")).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        content_type.starts_with("text/html"),
        "expected text/html content-type, got {content_type}"
    );

    let html = resp.text().await.unwrap();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains(&node_kp.pubkey().to_string()));
    assert!(html.contains(&program_id.to_string()));
    assert!(html.contains(&state.node_bond_pda.to_string()));
    assert!(html.contains("https://solscan.io/account/"));
    assert!(html.contains("https://github.com/legend-2134/dauntless"));
    assert!(html.contains("unbound-35b-q4_k_m"));
    assert!(html.contains("DAUNTLESS_CC_R01"));
    assert!(html.contains("/v1/dispute/tile-proof"));
    assert!(html.contains("/v1/credits/quote"));
    assert!(html.contains("/v1/credits/claim"));
    assert!(html.contains("/v1/credits/balance"));
    assert!(html.contains("/v1/chat/completions/batch"));
    assert!(html.contains("50%"));
    assert!(html.contains("RegisterNode"));
    // Zero external CDN script/stylesheet tags
    assert!(!html.contains("<script src="));
    assert!(!html.contains("<link rel=\"stylesheet\""));
}

async fn spawn_mock_solana_rpc(
    tx_map: Arc<std::collections::HashMap<String, Value>>,
) -> String {
    let app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(body): AxumJson<Value>| {
            let map = Arc::clone(&tx_map);
            async move {
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "getTransaction" {
                    let sig = body
                        .pointer("/params/0")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let result = map.get(sig).cloned().unwrap_or(Value::Null);
                    return AxumJson(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": result
                    }));
                }
                AxumJson(json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": null
                }))
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

fn mock_sig(seed: u8) -> String {
    bs58::encode([seed; 64]).into_string()
}

#[tokio::test]
async fn credits_quote_claim_replay_rejection_deduction_and_exhaustion_402() {
    use std::collections::HashMap;

    let node_kp = Keypair::new();
    let payout_pubkey = node_kp.pubkey().to_string();
    let sender = "Sender1111111111111111111111111111111111111";

    let sig_good = mock_sig(0x11);
    let sig_topup = mock_sig(0x22);
    let sig_small = mock_sig(0x33);
    let sig_failed = mock_sig(0x44);
    let sig_wrong_recipient = mock_sig(0x55);
    let sig_missing = mock_sig(0x66);

    let mut txs = HashMap::new();
    // 250 lamports @ 10 lamports/token = 25 tokens (exactly enough for 19 chat tokens + 6 infer tokens)
    txs.insert(
        sig_good.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [1_000_000u64, 500_000u64],
                "postBalances": [994_750u64, 500_250u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, &payout_pubkey]
                }
            }
        }),
    );
    // Top-up tx via v0 loadedAddresses: 500 lamports -> +50 tokens
    txs.insert(
        sig_topup.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [1_000_000u64, 500_250u64],
                "postBalances": [994_500u64, 500_750u64],
                "loadedAddresses": {
                    "writable": [&payout_pubkey],
                    "readonly": []
                }
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender]
                }
            }
        }),
    );
    // Below minimum deposit (100 < 200 lamports)
    txs.insert(
        sig_small.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [1_000_000u64, 500_000u64],
                "postBalances": [994_900u64, 500_100u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, &payout_pubkey]
                }
            }
        }),
    );
    // Failed on-chain tx
    txs.insert(
        sig_failed.clone(),
        json!({
            "meta": {
                "err": {"InstructionError": [0, "Custom"]},
                "preBalances": [1_000_000u64, 500_000u64],
                "postBalances": [994_000u64, 501_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, &payout_pubkey]
                }
            }
        }),
    );
    // Wrong recipient
    txs.insert(
        sig_wrong_recipient.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [1_000_000u64, 500_000u64],
                "postBalances": [994_000u64, 501_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, "Other22222222222222222222222222222222222222"]
                }
            }
        }),
    );

    let mock_rpc = spawn_mock_solana_rpc(Arc::new(txs)).await;
    let mock_llama = spawn_mock_llama_upstream(0).await;

    let tmp_dir = std::env::temp_dir().join(format!(
        "dauntless_credits_http_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let credits_path = tmp_dir.join("credits.json");

    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        node_kp: Some(node_kp),
        llama_server: Some(mock_llama),
        rpc_url: Some(mock_rpc),
        lamports_per_token: 10,
        min_deposit_lamports: 200,
        credits_file: Some(credits_path.clone()),
        api_keys: vec!["static-legacy-key".to_string()],
        require_payment: true,
        ..TestServerOpts::default()
    })
    .await;

    let http = Client::new();

    // 1. GET /v1/credits/quote
    let quote: Value = http
        .get(format!("{base}/v1/credits/quote"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(quote["payout_pubkey"], payout_pubkey);
    assert_eq!(quote["price_lamports_per_token"], 10);
    assert_eq!(quote["min_deposit_lamports"], 200);
    assert_eq!(quote["min_deposit_tokens"], 20);
    assert_eq!(quote["rpc_configured"], true);

    // 2. Rejections: insufficient deposit, failed tx, wrong recipient, missing tx, malformed sig
    let r_small = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_small }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_small.status(), 400);

    let r_failed = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_failed }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_failed.status(), 400);

    let r_wrong = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_wrong_recipient }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_wrong.status(), 400);

    let r_missing = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_missing }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_missing.status(), 404);

    let r_bad_sig = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": "not-a-valid-sig" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_sig.status(), 400);

    // 3. Reject unknown existing api_key BEFORE burning sig_good
    let r_unknown_key = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({
            "tx_signature": sig_good,
            "api_key": "dnt_00000000000000000000000000000000"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_unknown_key.status(), 404);

    // 4. Successful claim mints dnt_<32-hex> key with 25 tokens
    let claim_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_good }))
        .send()
        .await
        .unwrap();
    assert_eq!(claim_resp.status(), 200);
    let claim: Value = claim_resp.json().await.unwrap();
    let api_key = claim["api_key"].as_str().unwrap().to_string();
    assert!(api_key.starts_with("dnt_"));
    assert_eq!(api_key.len(), 36);
    assert_eq!(claim["tokens_added"], 25);
    assert_eq!(claim["tokens_remaining"], 25);
    assert_eq!(claim["lamports_received"], 250);
    assert_eq!(claim["tx_signature"], sig_good);

    // 5. Replay attack on same tx_signature MUST fail with 409 Conflict
    let replay_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_good }))
        .send()
        .await
        .unwrap();
    assert_eq!(replay_resp.status(), 409);

    // 6. GET /v1/credits/balance with minted key and unauthorized checks
    let unauth_bal = http
        .get(format!("{base}/v1/credits/balance"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_bal.status(), 401);

    let bal1: Value = http
        .get(format!("{base}/v1/credits/balance"))
        .header("Authorization", format!("Bearer {api_key}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bal1["tokens_remaining"], 25);
    assert_eq!(bal1["total_tokens_used"], 0);
    assert_eq!(bal1["total_requests"], 0);

    // 7. POST /v1/chat/completions deducts usage.total_tokens (12 prompt + 7 completion = 19) -> 6 remaining
    let chat_resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Paid credit test"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), 200);
    assert_eq!(
        chat_resp
            .headers()
            .get("x-dauntless-tokens-remaining")
            .and_then(|v| v.to_str().ok()),
        Some("6")
    );

    // 8. POST /v1/infer with max_tokens=6 consumes remaining 6 tokens -> 0 remaining
    let infer_resp = http
        .post(format!("{base}/v1/infer"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&json!({
            "model_id": 1,
            "prompt": "Consume remaining credits",
            "max_tokens": 6
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(infer_resp.status(), 200);
    assert_eq!(
        infer_resp
            .headers()
            .get("x-dauntless-tokens-remaining")
            .and_then(|v| v.to_str().ok()),
        Some("0")
    );

    // 9. Exhausted key returns 402 Payment Required with top-up instructions
    let exhausted = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Should fail 402"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(exhausted.status(), 402);
    let exh_body: Value = exhausted.json().await.unwrap();
    assert_eq!(exh_body["credits_quote"], "/v1/credits/quote");
    assert_eq!(exh_body["credits_claim"], "/v1/credits/claim");
    assert!(exh_body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("exhausted"));

    // 10. Top up existing key with sig_topup (+50 tokens) -> key works again!
    let topup: Value = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({
            "tx_signature": sig_topup,
            "api_key": api_key
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(topup["api_key"], api_key);
    assert_eq!(topup["tokens_added"], 50);
    assert_eq!(topup["tokens_remaining"], 50);

    let chat_after_topup = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Back in business"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_after_topup.status(), 200);
    assert_eq!(
        chat_after_topup
            .headers()
            .get("x-dauntless-tokens-remaining")
            .and_then(|v| v.to_str().ok()),
        Some("31")
    );

    // 11. Balance reflects exact cumulative accounting
    let bal_final: Value = http
        .get(format!("{base}/v1/credits/balance"))
        .header("Authorization", format!("Bearer {api_key}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bal_final["tokens_remaining"], 31);
    assert_eq!(bal_final["total_tokens_used"], 44);
    assert_eq!(bal_final["total_requests"], 3);
    assert_eq!(bal_final["total_tokens_credited"], 75);
    assert_eq!(bal_final["total_lamports_paid"], 750);

    // 12. Existing static Bearer key still works unchanged
    let static_ok = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", "Bearer static-legacy-key")
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Static key still works"}],
            "max_tokens": 8
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(static_ok.status(), 200);
    assert!(static_ok
        .headers()
        .get("x-dauntless-tokens-remaining")
        .is_none());

    // 13. /health exposes live requests_served & uptime_secs
    let health: Value = http
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health["requests_served"], 4);
    assert!(health["uptime_secs"].is_u64());

    // Verify persisted ledger file exists and never stores plaintext key
    let raw_disk = std::fs::read_to_string(&credits_path).unwrap();
    assert!(!raw_disk.contains(&api_key));
    assert!(raw_disk.contains(&sig_good));
    assert!(raw_disk.contains(&sig_topup));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

async fn spawn_concurrent_tracking_mock_llama(
    delay_ms: u64,
) -> (
    String,
    Arc<std::sync::atomic::AtomicUsize>,
    Arc<std::sync::atomic::AtomicUsize>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let active_clone = Arc::clone(&active);
    let peak_clone = Arc::clone(&peak);

    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        axum_post(move |AxumJson(body): AxumJson<Value>| {
            let active = Arc::clone(&active_clone);
            let peak = Arc::clone(&peak_clone);
            async move {
                let now_active = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now_active, Ordering::SeqCst);

                if delay_ms > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }

                active.fetch_sub(1, Ordering::SeqCst);

                let user_prompt = body
                    .pointer("/messages/0/content")
                    .and_then(Value::as_str)
                    .unwrap_or("empty")
                    .to_string();
                let max_tokens = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(16);
                let prompt_tokens = 10u64 + (user_prompt.len() as u64 % 5);
                let completion_tokens = max_tokens.min(12);
                let total_tokens = prompt_tokens + completion_tokens;

                AxumJson(json!({
                    "id": format!("chatcmpl-batch-{}", user_prompt.len()),
                    "object": "chat.completion",
                    "created": 1734600500u64,
                    "model": "/mnt/internal/hidden/unbound-35b-q4_k_m.gguf",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": format!("Reply to: {user_prompt}")
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": total_tokens
                    }
                }))
            }
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), active, peak)
}

#[tokio::test]
async fn chat_completions_batch_fans_out_concurrently_verifies_receipts_and_deducts_credits() {
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::Ordering;

    let node_kp = Keypair::new();
    let payout_pubkey = node_kp.pubkey().to_string();
    let sender = "SenderBatch111111111111111111111111111111111";
    let sig_batch = mock_sig(0x77);

    // 2_000 lamports @ 10 lamports/token = 200 tokens
    let mut txs = HashMap::new();
    txs.insert(
        sig_batch.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [1_000_000u64, 500_000u64],
                "postBalances": [993_000u64, 502_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, &payout_pubkey]
                }
            }
        }),
    );

    let mock_rpc = spawn_mock_solana_rpc(Arc::new(txs)).await;
    let (mock_llama, _active, peak_concurrency) = spawn_concurrent_tracking_mock_llama(120).await;

    let (base, node_kp_out, program_id, _state) = spawn_test_server_with_opts(TestServerOpts {
        node_kp: Some(node_kp),
        llama_server: Some(mock_llama),
        rpc_url: Some(mock_rpc),
        lamports_per_token: 10,
        min_deposit_lamports: 200,
        max_concurrent_chat: 6,
        require_payment: true,
        ..TestServerOpts::default()
    })
    .await;

    let http = Client::new();

    // Mint a dynamic dnt_... credit key with 200 tokens
    let claim: Value = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_batch }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let api_key = claim["api_key"].as_str().unwrap().to_string();
    assert_eq!(claim["tokens_remaining"], 200);

    // Send 4 distinct prompts in one batch
    let prompts = [
        "Prompt-A",
        "Prompt-BB",
        "Prompt-CCC",
        "Prompt-DDDD",
    ];
    let max_toks = [6u64, 8, 10, 12];
    let batch_payload = json!({
        "requests": [
            {
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": prompts[0]}],
                "max_tokens": max_toks[0]
            },
            {
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": prompts[1]}],
                "max_tokens": max_toks[1]
            },
            {
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": prompts[2]}],
                "max_tokens": max_toks[2]
            },
            {
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": prompts[3]}],
                "max_tokens": max_toks[3]
            }
        ]
    });

    let resp = http
        .post(format!("{base}/v1/chat/completions/batch"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&batch_payload)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);

    let tokens_remaining_hdr: u64 = resp
        .headers()
        .get("x-dauntless-tokens-remaining")
        .and_then(|v| v.to_str().ok())
        .expect("X-Dauntless-Tokens-Remaining header must be present")
        .parse()
        .unwrap();

    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");

    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 4);

    // Verify true parallel fan-out against mock upstream (all 4 concurrent!)
    assert!(
        peak_concurrency.load(Ordering::SeqCst) >= 4,
        "expected peak upstream concurrency >= 4, got {}",
        peak_concurrency.load(Ordering::SeqCst)
    );

    let mut expected_prompt_tokens = 0u64;
    let mut expected_completion_tokens = 0u64;
    let mut seen_sessions = HashSet::new();

    for (i, item) in data.iter().enumerate() {
        assert_eq!(item["model"], "unbound-35b-q4_k_m");
        let reply = item["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(
            reply,
            format!("Reply to: {}", prompts[i]),
            "batch item {i} must preserve exact input order"
        );

        let p_tok = 10u64 + (prompts[i].len() as u64 % 5);
        let c_tok = max_toks[i].min(12);
        expected_prompt_tokens += p_tok;
        expected_completion_tokens += c_tok;

        // Strictly verify Ed25519 DAUNTLESS_RCPT_V2 binding receipt for each item
        let rcpt = &item["dauntless_receipt"];
        assert_eq!(rcpt["program_id"], program_id.to_string());
        assert_eq!(rcpt["node_pubkey"], node_kp_out.pubkey().to_string());
        assert_eq!(rcpt["trace_materialized"], false);

        let sid = rcpt["session_id"].as_str().unwrap().to_string();
        assert!(seen_sessions.insert(sid.clone()), "session IDs must be unique");

        let binding: unbound_compute_node::binding_receipt::BindingReceipt =
            serde_json::from_value(item["binding_receipt"].clone()).expect("valid binding_receipt");
        assert_eq!(binding.node_pubkey, node_kp_out.pubkey().to_string());
        binding
            .verify_strict()
            .expect("batch binding receipt Ed25519 signature must verify strictly");

        // Verify lazy trace materialization serves /v1/dispute/tile-proof on demand
        let proof_resp = http
            .post(format!("{base}/v1/dispute/tile-proof"))
            .json(&json!({ "session_id": sid, "global_tile_idx": (i as u32) * 7 }))
            .send()
            .await
            .unwrap();
        assert_eq!(proof_resp.status(), 200);
    }

    let expected_total_tokens = expected_prompt_tokens + expected_completion_tokens;
    assert_eq!(body["usage"]["prompt_tokens"], expected_prompt_tokens);
    assert_eq!(body["usage"]["completion_tokens"], expected_completion_tokens);
    assert_eq!(body["usage"]["total_tokens"], expected_total_tokens);

    assert_eq!(body["batch_metrics"]["count"], 4);
    assert!(body["batch_metrics"]["wall_ms"].is_u64());
    assert_eq!(
        body["batch_metrics"]["total_completion_tokens"],
        expected_completion_tokens
    );
    assert!(
        body["batch_metrics"]["aggregate_tok_per_sec"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // Verify atomic combined token deduction matches header & /v1/credits/balance
    let expected_remaining = 200 - expected_total_tokens;
    assert_eq!(tokens_remaining_hdr, expected_remaining);

    let bal: Value = http
        .get(format!("{base}/v1/credits/balance"))
        .header("Authorization", format!("Bearer {api_key}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bal["tokens_remaining"], expected_remaining);
    assert_eq!(bal["total_tokens_used"], expected_total_tokens);
    assert_eq!(bal["total_requests"], 1);
}

#[tokio::test]
async fn chat_completions_batch_validation_and_payment_gate() {
    let mock_llama = spawn_mock_llama_upstream(0).await;
    let bearer_key = "batch-test-static-key";
    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        api_keys: vec![bearer_key.to_string()],
        require_payment: true,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Empty batch -> 400
    let r_empty = http
        .post(format!("{base}/v1/chat/completions/batch"))
        .header("Authorization", format!("Bearer {bearer_key}"))
        .json(&json!({ "requests": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_empty.status(), 400);

    // 2. > 8 items -> 400
    let nine_items: Vec<Value> = (0..9)
        .map(|i| {
            json!({
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": format!("item {i}")}],
                "max_tokens": 8
            })
        })
        .collect();
    let r_too_many = http
        .post(format!("{base}/v1/chat/completions/batch"))
        .header("Authorization", format!("Bearer {bearer_key}"))
        .json(&json!({ "requests": nine_items }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_too_many.status(), 400);

    // 3. stream: true on any item -> 400
    let r_stream = http
        .post(format!("{base}/v1/chat/completions/batch"))
        .header("Authorization", format!("Bearer {bearer_key}"))
        .json(&json!({
            "requests": [
                {"messages": [{"role": "user", "content": "ok"}], "max_tokens": 8},
                {"messages": [{"role": "user", "content": "stream"}], "max_tokens": 8, "stream": true}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_stream.status(), 400);

    // 4. Unauthenticated valid batch -> 402 Payment Required
    let r_unauth = http
        .post(format!("{base}/v1/chat/completions/batch"))
        .json(&json!({
            "requests": [
                {"messages": [{"role": "user", "content": "unauth 1"}], "max_tokens": 16},
                {"messages": [{"role": "user", "content": "unauth 2"}], "max_tokens": 16}
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_unauth.status(), 402);
    let body_402: Value = r_unauth.json().await.unwrap();
    assert_eq!(body_402["max_tokens"], 32);
    assert_eq!(body_402["required_lamports"], 32_000);
}

#[tokio::test]
async fn demo_chat_success_validation_and_per_ip_rate_limit() {
    let mock_llama = spawn_mock_llama_upstream(0).await;
    // Enable require_payment=true to verify /v1/demo/chat requires NO API key!
    let (base, node_kp, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: true,
        api_keys: vec!["paid-only-key".to_string()],
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Empty / whitespace prompt -> 400
    let r_empty = http
        .post(format!("{base}/v1/demo/chat"))
        .header("CF-Connecting-IP", "198.51.100.10")
        .json(&json!({ "prompt": "   " }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_empty.status(), 400);

    // 2. >500 chars prompt -> 400
    let long_prompt = "a".repeat(501);
    let r_long = http
        .post(format!("{base}/v1/demo/chat"))
        .header("CF-Connecting-IP", "198.51.100.10")
        .json(&json!({ "prompt": long_prompt }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_long.status(), 400);

    // 3. Three valid demo calls succeed with remaining_demo_calls 2 -> 1 -> 0
    for expected_rem in [2u64, 1u64, 0u64] {
        let resp = http
            .post(format!("{base}/v1/demo/chat"))
            .header("CF-Connecting-IP", "198.51.100.10")
            .json(&json!({ "prompt": format!("Test verifiable GPU call {expected_rem}") }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert!(resp.headers().get("x-dauntless-receipt-sig").is_some());
        assert!(resp.headers().get("x-dauntless-session-id").is_some());

        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["reply"], "Hello from Dauntless verifiable GPU!");
        assert_eq!(body["model"], DEFAULT_LLAMA_MODEL);
        assert!(body["wall_ms"].is_u64());
        assert_eq!(body["remaining_demo_calls"], expected_rem);
        assert!(body["usage"]["total_tokens"].as_u64().unwrap() > 0);

        // Verify Ed25519 DAUNTLESS_RCPT_V2 binding receipt signature strictly
        let receipt = &body["dauntless_receipt"];
        let binding: unbound_compute_node::binding_receipt::BindingReceipt =
            serde_json::from_value(receipt.clone()).expect("valid DAUNTLESS_RCPT_V2 binding receipt");
        assert_eq!(binding.node_pubkey, node_kp.pubkey().to_string());
        binding
            .verify_strict()
            .expect("Ed25519 binding receipt signature valid");

        // Verify sample_tile_proof matches cached /v1/dispute/tile-proof for tile 0
        let sample = &body["sample_tile_proof"];
        assert_eq!(sample["global_tile_idx"], 0);
        assert_eq!(sample["proof_depth"], 6);
        assert!(sample["resolve_ix_bytes"].as_u64().unwrap() > 1000);
        let sample_leaf = sample["leaf_hash_hex"].as_str().unwrap();
        assert_eq!(sample_leaf.len(), 64);

        let full_proof: Value = http
            .post(format!("{base}/v1/dispute/tile-proof"))
            .json(&json!({
                "session_id": receipt["session_id"].as_str().unwrap(),
                "global_tile_idx": 0
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let q4k_block = hex::decode(full_proof["q4k_block_hex"].as_str().unwrap()).unwrap();
        let expected_leaf = hex::encode(tile_leaf::<CourtSha>(0, 0, &q4k_block));
        assert_eq!(sample_leaf, expected_leaf);
        assert_eq!(
            sample["resolve_ix_bytes"].as_u64().unwrap() as usize,
            hex::decode(full_proof["resolve_ix_data_hex"].as_str().unwrap())
                .unwrap()
                .len()
        );
    }

    // 4. 4th call from the same IP -> HTTP 429 with retry_after_secs + Retry-After header
    let r_429 = http
        .post(format!("{base}/v1/demo/chat"))
        .header("CF-Connecting-IP", "198.51.100.10")
        .json(&json!({ "prompt": "Fourth call should be rate limited" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_429.status(), 429);
    assert!(r_429.headers().get("retry-after").is_some());
    let body_429: Value = r_429.json().await.unwrap();
    let retry_after = body_429["retry_after_secs"].as_u64().unwrap();
    assert!((1..=3600).contains(&retry_after));
    assert_eq!(body_429["remaining_demo_calls"], 0);

    // 5. Distinct client IP via X-Forwarded-For first hop gets its own fresh quota
    let r_other = http
        .post(format!("{base}/v1/demo/chat"))
        .header("X-Forwarded-For", "203.0.113.42, 10.0.0.1")
        .json(&json!({ "prompt": "Hello from another IP" }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_other.status(), 200);
    let body_other: Value = r_other.json().await.unwrap();
    assert_eq!(body_other["remaining_demo_calls"], 2);
}

#[tokio::test]
async fn network_nodes_decodes_node_bond_accounts_and_caches_60s() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use unbound_compute_court_prog::state::{
        NodeBondAccount, NODE_BOND_SIZE, NODE_STATUS_ACTIVE, NODE_STATUS_SLASHED,
        NODE_STATUS_UNBONDING,
    };

    let node1_pk = Keypair::new().pubkey();
    let node2_pk = Keypair::new().pubkey();
    let node3_pk = Keypair::new().pubkey();
    let pda1 = Address::new_unique().to_string();
    let pda2 = Address::new_unique().to_string();
    let pda3 = Address::new_unique().to_string();
    let bogus_pda = Address::new_unique().to_string();

    let encode_acc = |acc: NodeBondAccount| -> String {
        let mut buf = [0u8; NODE_BOND_SIZE];
        acc.write_to(&mut buf).unwrap();
        general_purpose::STANDARD.encode(buf)
    };

    let acc1_b64 = encode_acc(NodeBondAccount {
        node_pubkey: *node1_pk.as_array(),
        operator: *node1_pk.as_array(),
        bond_lamports: 100_000_000,
        locked_bond_lamports: 0,
        unbond_requested_slot: 0,
        unbond_ready_slot: 0,
        active_disputes: 0,
        slashed_count: 0,
        status: NODE_STATUS_ACTIVE,
        bump: 255,
    });
    let acc2_b64 = encode_acc(NodeBondAccount {
        node_pubkey: *node2_pk.as_array(),
        operator: *node2_pk.as_array(),
        bond_lamports: 250_000_000,
        locked_bond_lamports: 50_000_000,
        unbond_requested_slot: 1000,
        unbond_ready_slot: 2500,
        active_disputes: 1,
        slashed_count: 0,
        status: NODE_STATUS_UNBONDING,
        bump: 254,
    });
    let acc3_b64 = encode_acc(NodeBondAccount {
        node_pubkey: *node3_pk.as_array(),
        operator: *node3_pk.as_array(),
        bond_lamports: 50_000_000,
        locked_bond_lamports: 0,
        unbond_requested_slot: 0,
        unbond_ready_slot: 0,
        active_disputes: 0,
        slashed_count: 2,
        status: NODE_STATUS_SLASHED,
        bump: 253,
    });
    // Non-NodeBondAccount bytes (wrong discriminator) must be ignored gracefully
    let bogus_b64 = general_purpose::STANDARD.encode([0xAAu8; NODE_BOND_SIZE]);

    let rpc_hits = Arc::new(AtomicUsize::new(0));
    let rpc_hits_srv = rpc_hits.clone();
    let payload_entries = json!([
        { "pubkey": pda2, "account": { "data": [acc2_b64, "base64"] } },
        { "pubkey": bogus_pda, "account": { "data": [bogus_b64, "base64"] } },
        { "pubkey": pda1, "account": { "data": [acc1_b64, "base64"] } },
        { "pubkey": pda3, "account": { "data": [acc3_b64, "base64"] } },
    ]);

    let rpc_app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(req): AxumJson<Value>| {
            let hits = rpc_hits_srv.clone();
            let entries = payload_entries.clone();
            async move {
                assert_eq!(req["method"], "getProgramAccounts");
                hits.fetch_add(1, Ordering::SeqCst);
                AxumJson(json!({ "jsonrpc": "2.0", "id": 1, "result": entries }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, rpc_app).await.unwrap();
    });

    let (base, _, program_id, _) = spawn_test_server_with_opts(TestServerOpts {
        rpc_url: Some(format!("http://{rpc_addr}")),
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // First call hits mock RPC and decodes all 3 valid NodeBondAccounts
    let first: Value = http
        .get(format!("{base}/v1/network/nodes"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(first["program_id"], program_id.to_string());
    assert_eq!(first["total_nodes"], 3);
    assert_eq!(first["active_nodes"], 1);
    assert_eq!(first["total_bonded_lamports"], 400_000_000);
    assert_eq!(first["total_slashed_count"], 2);
    assert!(first["cached_at_unix"].as_u64().unwrap() > 0);

    let nodes = first["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 3);
    // Active node sorted first
    assert_eq!(nodes[0]["pda"], pda1);
    assert_eq!(nodes[0]["node_pubkey"], node1_pk.to_string());
    assert_eq!(nodes[0]["status"], "active");
    assert_eq!(nodes[0]["bond_lamports"], 100_000_000);
    assert_eq!(nodes[0]["locked_bond_lamports"], 0);
    assert_eq!(nodes[0]["active_disputes"], 0);
    assert_eq!(nodes[0]["slashed_count"], 0);

    // Second call must hit the 60-second cache (mock RPC counter remains 1)
    let second: Value = http
        .get(format!("{base}/v1/network/nodes"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(second["cached_at_unix"], first["cached_at_unix"]);
    assert_eq!(rpc_hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn network_proofs_fetches_live_feeds_pinned_proofs_and_caches_30s() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use unbound_compute_node::solana_ops::{
        MAINNET_COMPUTE_COURT_PROGRAM, MAINNET_NEURAL_VAULT, MAINNET_PROPAMM_POOL,
        PINNED_ARK0001_FINALIZE_TX, PINNED_INFERSYNC_TX,
    };

    let rpc_hits = Arc::new(AtomicUsize::new(0));
    let rpc_hits_srv = rpc_hits.clone();

    let rpc_app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(req): AxumJson<Value>| {
            let hits = rpc_hits_srv.clone();
            async move {
                assert_eq!(req["method"], "getSignaturesForAddress");
                hits.fetch_add(1, Ordering::SeqCst);
                let addr = req["params"][0].as_str().unwrap_or("");
                let result = match addr {
                    MAINNET_PROPAMM_POOL => json!([
                        { "signature": "PropAmmSig111", "slot": 350000100u64, "blockTime": 1766177100i64, "confirmationStatus": "finalized", "err": null },
                        { "signature": "PropAmmSig222", "slot": 350000050u64, "blockTime": 1766177050i64, "confirmationStatus": "finalized", "err": null }
                    ]),
                    MAINNET_COMPUTE_COURT_PROGRAM => json!([
                        { "signature": "CourtSig111", "slot": 350000200u64, "blockTime": 1766177200i64, "confirmationStatus": "confirmed", "err": null }
                    ]),
                    MAINNET_NEURAL_VAULT => json!([
                        { "signature": "VaultSig111", "slot": 350000150u64, "blockTime": 1766177150i64, "confirmationStatus": "finalized", "err": null }
                    ]),
                    _ => json!([]),
                };
                AxumJson(json!({ "jsonrpc": "2.0", "id": 1, "result": result }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, rpc_app).await.unwrap();
    });

    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        rpc_url: Some(format!("http://{rpc_addr}")),
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    let first: Value = http
        .get(format!("{base}/v1/network/proofs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    // Pinned landmark proofs always included
    let pinned = first["pinned_proofs"].as_array().unwrap();
    assert_eq!(pinned.len(), 2);
    assert_eq!(pinned[0]["signature"], PINNED_INFERSYNC_TX);
    assert_eq!(pinned[1]["signature"], PINNED_ARK0001_FINALIZE_TX);

    // 3 feeds populated
    let feeds = first["feeds"].as_array().unwrap();
    assert_eq!(feeds.len(), 3);
    assert_eq!(feeds[0]["address"], MAINNET_PROPAMM_POOL);
    assert_eq!(feeds[0]["transactions"].as_array().unwrap().len(), 2);
    assert_eq!(feeds[1]["address"], MAINNET_COMPUTE_COURT_PROGRAM);
    assert_eq!(feeds[2]["address"], MAINNET_NEURAL_VAULT);

    // Merged recent_transactions sorted by slot descending
    let recent = first["recent_transactions"].as_array().unwrap();
    assert_eq!(recent.len(), 4);
    assert_eq!(recent[0]["signature"], "CourtSig111");
    assert_eq!(recent[1]["signature"], "VaultSig111");
    assert_eq!(recent[2]["signature"], "PropAmmSig111");
    assert_eq!(recent[3]["signature"], "PropAmmSig222");

    // Second call uses 30-second cache (RPC hit count remains 3)
    let second: Value = http
        .get(format!("{base}/v1/network/proofs"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(second["cached_at_unix"], first["cached_at_unix"]);
    assert_eq!(rpc_hits.load(Ordering::SeqCst), 3);

    // Also verify landing page HTML advertises playground, directory, proof feed, and join script
    let html = http
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("Test Live on RTX 3090 (Free Demo)"));
    assert!(html.contains("/v1/demo/chat"));
    assert!(html.contains("Live Bonded GPU Network (On-Chain)"));
    assert!(html.contains("/v1/network/nodes"));
    assert!(html.contains("Live Solana Mainnet Proof Feed"));
    assert!(html.contains("/v1/network/proofs"));
    assert!(html.contains(PINNED_INFERSYNC_TX));
    assert!(html.contains(PINNED_ARK0001_FINALIZE_TX));
    assert!(html.contains("join-dauntless-compute.sh"));
    assert!(html.contains("$DAUNTLESS Burned"));
    assert!(html.contains("Pay in $DAUNTLESS"));
    assert!(html.contains("/v1/credits/burns"));
}

struct MockBurnCall {
    source_ata: Address,
    mint: Address,
    amount_raw: u64,
}

struct MockDauntlessBurner {
    fail_remaining: std::sync::atomic::AtomicUsize,
    burn_sig: String,
    calls: std::sync::Mutex<Vec<MockBurnCall>>,
}

impl MockDauntlessBurner {
    fn new(fail_count: usize, burn_sig: String) -> Self {
        Self {
            fail_remaining: std::sync::atomic::AtomicUsize::new(fail_count),
            burn_sig,
            calls: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl DauntlessBurnExecutor for MockDauntlessBurner {
    fn burn_dauntless<'a>(
        &'a self,
        _http: &'a Client,
        _rpc_url: &'a str,
        source_ata: Address,
        mint: Address,
        amount_raw: u64,
    ) -> BoxFuture<'a, anyhow::Result<String>> {
        Box::pin(async move {
            self.calls.lock().unwrap().push(MockBurnCall {
                source_ata,
                mint,
                amount_raw,
            });
            let prev = self
                .fail_remaining
                .try_update(
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                    |cur| cur.checked_sub(1),
                );
            if prev.is_ok() {
                anyhow::bail!("simulated RPC burn broadcast timeout");
            }
            Ok(self.burn_sig.clone())
        })
    }
}

#[tokio::test]
async fn dauntless_spl_claim_30pct_burn_20pct_discount_rollback_replay_and_public_burns() {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Spawn mock DexScreener server returning 600 lamports / $DAUNTLESS on highest-liquidity Solana pair
    let dex_hits = Arc::new(AtomicUsize::new(0));
    let dex_hits_srv = Arc::clone(&dex_hits);
    let dex_app = AxumRouter::new().route(
        "/tokens",
        axum_get(move || {
            let hits = Arc::clone(&dex_hits_srv);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                AxumJson(json!({
                    "pairs": [
                        {
                            "chainId": "solana",
                            "baseToken": { "address": DAUNTLESS_MINT },
                            "priceNative": "0.0000009000",
                            "liquidity": { "usd": 120.0 }
                        },
                        {
                            "chainId": "solana",
                            "baseToken": { "address": DAUNTLESS_MINT },
                            "priceNative": "0.0000006000",
                            "liquidity": { "usd": 18500.0 }
                        }
                    ]
                }))
            }
        }),
    );
    let dex_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dex_addr = dex_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(dex_listener, dex_app).await.unwrap();
    });
    let dex_url = format!("http://{dex_addr}/tokens");

    // 2. Build node keypair + canonical ATA + mock Solana RPC txs
    let node_kp = Keypair::new();
    let payout_owner = node_kp.pubkey();
    let payout_owner_str = payout_owner.to_string();
    let mint_addr = dauntless_mint_address();
    let (payout_ata, _) = derive_associated_token_address(&payout_owner, &mint_addr);
    let payout_ata_str = payout_ata.to_string();
    let sender = "Sender1111111111111111111111111111111111111";
    let sender_ata = "SenderATA1111111111111111111111111111111111";

    let sig_dauntless = mock_sig(0xA1);
    let sig_dauntless_self_burn = mock_sig(0xA2);
    let sig_dauntless_too_small = mock_sig(0xA3);
    let sig_burn_proof = mock_sig(0xB1);

    let mut txs = HashMap::new();
    // 1,000.000000 $DAUNTLESS = 1_000_000_000 raw
    // At 600 lamports / $DAUNTLESS -> 600_000 lamports SOL-equiv
    // At 10 lamports / token with 20% discount (1.25x) -> 75,000 tokens
    // 30% burned on-chain -> 300_000_000 raw (300.0 $DAUNTLESS)
    txs.insert(
        sig_dauntless.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [10_000_000u64, 2_039_280u64, 2_039_280u64],
                "postBalances": [9_995_000u64, 2_039_280u64, 2_039_280u64],
                "preTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": sender,
                        "uiTokenAmount": { "amount": "5000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": &payout_owner_str,
                        "uiTokenAmount": { "amount": "0", "decimals": 6 }
                    }
                ],
                "postTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": sender,
                        "uiTokenAmount": { "amount": "4000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": &payout_owner_str,
                        "uiTokenAmount": { "amount": "1000000000", "decimals": 6 }
                    }
                ]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, sender_ata, &payout_ata_str]
                }
            }
        }),
    );

    // Bonus path: user transfers 700.0 $DAUNTLESS to payout_ata AND burns 300.0 $DAUNTLESS in the same tx!
    txs.insert(
        sig_dauntless_self_burn.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [10_000_000u64, 2_039_280u64, 2_039_280u64],
                "postBalances": [9_995_000u64, 2_039_280u64, 2_039_280u64],
                "preTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": sender,
                        "uiTokenAmount": { "amount": "4000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": &payout_owner_str,
                        "uiTokenAmount": { "amount": "700000000", "decimals": 6 }
                    }
                ],
                "postTokenBalances": [
                    {
                        "accountIndex": 1,
                        "mint": DAUNTLESS_MINT,
                        "owner": sender,
                        "uiTokenAmount": { "amount": "3000000000", "decimals": 6 }
                    },
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": &payout_owner_str,
                        "uiTokenAmount": { "amount": "1400000000", "decimals": 6 }
                    }
                ]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, sender_ata, &payout_ata_str]
                }
            }
        }),
    );

    // Below minimum deposit: 100 $DAUNTLESS (60,000 lamports < min_deposit_lamports 300,000)
    txs.insert(
        sig_dauntless_too_small.clone(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [10_000_000u64, 2_039_280u64, 2_039_280u64],
                "postBalances": [9_995_000u64, 2_039_280u64, 2_039_280u64],
                "preTokenBalances": [],
                "postTokenBalances": [
                    {
                        "accountIndex": 2,
                        "mint": DAUNTLESS_MINT,
                        "owner": &payout_owner_str,
                        "uiTokenAmount": { "amount": "100000000", "decimals": 6 }
                    }
                ]
            },
            "transaction": {
                "message": {
                    "accountKeys": [sender, sender_ata, &payout_ata_str]
                }
            }
        }),
    );

    let mock_rpc = spawn_mock_solana_rpc(Arc::new(txs)).await;
    let mock_llama = spawn_mock_llama_upstream(0).await;
    // Configure mock burner to fail on the 1st attempt and succeed on the 2nd attempt!
    let mock_burner = Arc::new(MockDauntlessBurner::new(1, sig_burn_proof.clone()));

    let tmp_dir = std::env::temp_dir().join(format!(
        "dauntless_spl_credits_http_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let credits_path = tmp_dir.join("credits.json");

    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        node_kp: Some(node_kp),
        llama_server: Some(mock_llama),
        rpc_url: Some(mock_rpc),
        lamports_per_token: 10,
        min_deposit_lamports: 300_000, // 500 $DAUNTLESS minimum @ 600 lamports/$DAUNTLESS
        dauntless_lamports_per_unit_override: None,
        dauntless_dexscreener_url: Some(dex_url),
        burn_executor: Some(mock_burner.clone()),
        credits_file: Some(credits_path.clone()),
        require_payment: true,
        ..TestServerOpts::default()
    })
    .await;

    let http = Client::new();

    // 3. GET /v1/credits/quote checks both backward-compatible SOL fields AND `dauntless` object
    let quote: Value = http
        .get(format!("{base}/v1/credits/quote"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(quote["payout_pubkey"], payout_owner_str);
    assert_eq!(quote["burns_endpoint"], "/v1/credits/burns");
    let dq = &quote["dauntless"];
    assert_eq!(dq["mint"], DAUNTLESS_MINT);
    assert_eq!(dq["decimals"], DAUNTLESS_DECIMALS);
    assert_eq!(dq["token_program"], SPL_TOKEN_PROGRAM_ID);
    assert_eq!(dq["payout_owner"], payout_owner_str);
    assert_eq!(dq["payout_ata"], payout_ata_str);
    assert_eq!(dq["burn_bps"], DAUNTLESS_BURN_BPS);
    assert_eq!(dq["discount_bps"], DAUNTLESS_DISCOUNT_BPS);
    assert_eq!(dq["lamports_per_dauntless"], 600);
    assert_eq!(dq["price_source"], "dexscreener");
    assert_eq!(dq["tokens_per_1000_dauntless"], 75_000);
    assert_eq!(dq["min_deposit_dauntless_raw"], 500_000_000);
    assert_eq!(dq["min_deposit_dauntless_ui"], 500.0);
    assert!(!dq["instructions"].as_array().unwrap().is_empty());

    // Second quote hits 60s cache (DexScreener only queried once)
    let _quote2: Value = http
        .get(format!("{base}/v1/credits/quote"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dex_hits.load(Ordering::SeqCst), 1);

    // 4. Below-minimum $DAUNTLESS deposit rejected with 400 (burn executor not invoked)
    let small_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_dauntless_too_small }))
        .send()
        .await
        .unwrap();
    assert_eq!(small_resp.status(), 400);
    assert_eq!(mock_burner.calls.lock().unwrap().len(), 0);

    // 5. Failed on-chain burn returns HTTP 502 and does NOT mark tx claimed or mint credits
    let fail_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_dauntless }))
        .send()
        .await
        .unwrap();
    assert_eq!(fail_resp.status(), 502);

    let burns_after_fail: Value = http
        .get(format!("{base}/v1/credits/burns"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(burns_after_fail["total_dauntless_burned_raw"], 0);
    assert_eq!(burns_after_fail["total_dauntless_purchases"], 0);

    // 6. Retry same tx_signature now succeeds! Exact 30% burned + 20% discount tokens minted!
    let ok_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_dauntless }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_resp.status(), 200);
    let claim: Value = ok_resp.json().await.unwrap();
    let api_key = claim["api_key"].as_str().unwrap().to_string();
    assert!(api_key.starts_with("dnt_"));
    assert_eq!(claim["payment_asset"], "DAUNTLESS");
    assert_eq!(claim["dauntless_received_raw"], 1_000_000_000);
    assert_eq!(claim["dauntless_received_ui"], 1000.0);
    assert_eq!(claim["dauntless_burned_raw"], 300_000_000);
    assert_eq!(claim["dauntless_burned_ui"], 300.0);
    assert_eq!(claim["burn_bps"], 3000);
    assert_eq!(claim["discount_bps"], 2000);
    assert_eq!(claim["burn_tx_signature"], sig_burn_proof);
    assert_eq!(claim["tokens_added"], 75_000);
    assert_eq!(claim["tokens_remaining"], 75_000);
    assert_eq!(claim["tx_signature"], sig_dauntless);

    // Verify exact burn executor arguments (2 calls total: 1 failed + 1 succeeded)
    {
        let calls = mock_burner.calls.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].source_ata, payout_ata);
        assert_eq!(calls[1].mint, mint_addr);
        assert_eq!(calls[1].amount_raw, 300_000_000);
    }

    // 7. Replay rejection on same $DAUNTLESS tx returns 409 Conflict (and does NOT call burner again)
    let replay = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": sig_dauntless }))
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status(), 409);
    assert_eq!(mock_burner.calls.lock().unwrap().len(), 2);

    // 8. Minted key works immediately on /v1/chat/completions
    let chat = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {api_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Paid with $DAUNTLESS!"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat.status(), 200);

    // 9. Bonus self-burn tx: user already burned 30% on-chain -> no extra burner call, credits full 75,000 tokens!
    let self_burn_resp = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({
            "tx_signature": sig_dauntless_self_burn,
            "api_key": api_key
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(self_burn_resp.status(), 200);
    let self_burn_claim: Value = self_burn_resp.json().await.unwrap();
    assert_eq!(self_burn_claim["payment_asset"], "DAUNTLESS");
    assert_eq!(self_burn_claim["dauntless_received_raw"], 1_000_000_000);
    assert_eq!(self_burn_claim["dauntless_burned_raw"], 300_000_000);
    assert_eq!(self_burn_claim["burn_tx_signature"], sig_dauntless_self_burn);
    assert_eq!(self_burn_claim["tokens_added"], 75_000);
    assert_eq!(mock_burner.calls.lock().unwrap().len(), 2);

    // 10. GET /v1/credits/burns is public, accurate, and contains ZERO api_key or api_key_hash!
    let burns_text = http
        .get(format!("{base}/v1/credits/burns"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let api_key_hash = unbound_compute_node::credits::hash_api_key(&api_key);
    assert!(!burns_text.contains(&api_key));
    assert!(!burns_text.contains(&api_key_hash));
    assert!(!burns_text.contains("api_key"));

    let burns: Value = serde_json::from_str(&burns_text).unwrap();
    assert_eq!(burns["mint"], DAUNTLESS_MINT);
    assert_eq!(burns["burn_bps"], 3000);
    assert_eq!(burns["discount_bps"], 2000);
    assert_eq!(burns["total_dauntless_burned_raw"], 600_000_000);
    assert_eq!(burns["total_dauntless_burned_ui"], 600.0);
    assert_eq!(burns["total_dauntless_purchases"], 2);
    let recent = burns["recent_burns"].as_array().unwrap();
    assert_eq!(recent.len(), 2);
    assert_eq!(recent[0]["burn_tx_signature"], sig_dauntless_self_burn);
    assert_eq!(recent[1]["burn_tx_signature"], sig_burn_proof);
    assert_eq!(recent[1]["deposit_tx_signature"], sig_dauntless);

    // 11. Atomic credits.json persistence check (no plaintext api_key on disk, burns survive reload)
    let disk_raw = std::fs::read_to_string(&credits_path).unwrap();
    assert!(!disk_raw.contains(&api_key));
    let reopened = unbound_compute_node::credits::CreditStore::open_or_create(credits_path).unwrap();
    let reopened_burns = reopened.burns_summary();
    assert_eq!(reopened_burns.total_dauntless_burned_raw, 600_000_000);
    assert_eq!(reopened_burns.total_dauntless_purchases, 2);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn credits_build_tx_builds_canonical_sol_and_dauntless_unsigned_transactions() {
    use solana_hash::Hash;
    use solana_message::VersionedMessage;
    use solana_signature::Signature;
    use solana_transaction::versioned::VersionedTransaction;
    use std::sync::atomic::{AtomicBool, Ordering};

    let node_kp = Keypair::new();
    let payout_owner = node_kp.pubkey();
    let mint = dauntless_mint_address();
    let (payout_ata, _) = derive_associated_token_address(&payout_owner, &mint);
    let payout_ata_str = payout_ata.to_string();
    let blockhash = Hash::new_from_array([0x5Au8; 32]);
    let blockhash_str = blockhash.to_string();

    let ata_exists = Arc::new(AtomicBool::new(false));
    let ata_exists_srv = Arc::clone(&ata_exists);
    let bh_srv = blockhash_str.clone();
    let ata_srv = payout_ata_str.clone();

    let rpc_app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(body): AxumJson<Value>| {
            let ata_exists_flag = Arc::clone(&ata_exists_srv);
            let bh = bh_srv.clone();
            let ata_expected = ata_srv.clone();
            async move {
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                match method {
                    "getLatestBlockhash" => AxumJson(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "context": { "slot": 360000000u64 },
                            "value": { "blockhash": bh, "lastValidBlockHeight": 320000000u64 }
                        }
                    })),
                    "getAccountInfo" => {
                        let req_addr = body.pointer("/params/0").and_then(Value::as_str).unwrap_or("");
                        let val = if req_addr == ata_expected && ata_exists_flag.load(Ordering::SeqCst) {
                            json!({
                                "data": ["", "base64"],
                                "executable": false,
                                "lamports": 2039280u64,
                                "owner": SPL_TOKEN_PROGRAM_ID,
                                "rentEpoch": 0u64
                            })
                        } else {
                            Value::Null
                        };
                        AxumJson(json!({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": { "context": { "slot": 360000000u64 }, "value": val }
                        }))
                    }
                    _ => AxumJson(json!({ "jsonrpc": "2.0", "id": 1, "result": null })),
                }
            }
        }),
    );

    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = rpc_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(rpc_listener, rpc_app).await.unwrap();
    });

    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        node_kp: Some(node_kp),
        rpc_url: Some(format!("http://{rpc_addr}")),
        lamports_per_token: 10,
        min_deposit_lamports: 10_000_000, // 0.01 SOL
        dauntless_lamports_per_unit_override: Some(600),
        sol_usd_override: Some(60.0),
        ..TestServerOpts::default()
    })
    .await;

    let http = Client::new();
    let payer_kp = Keypair::new();
    let payer = payer_kp.pubkey();
    let (payer_ata, _) = derive_associated_token_address(&payer, &mint);

    // 1. Invalid payer & below-minimum deposit rejected with 400
    let bad_payer = http
        .post(format!("{base}/v1/credits/build-tx"))
        .json(&json!({ "payer": "not-a-pubkey", "asset": "SOL", "amount_usd": 5.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_payer.status(), 400);

    let too_small = http
        .post(format!("{base}/v1/credits/build-tx"))
        .json(&json!({ "payer": payer.to_string(), "asset": "SOL", "amount_lamports": 1_000_000 }))
        .send()
        .await
        .unwrap();
    assert_eq!(too_small.status(), 400);

    // 2. SOL transfer ($5.0 @ $60/SOL = 83_333_333 lamports)
    let sol_resp = http
        .post(format!("{base}/v1/credits/build-tx"))
        .json(&json!({ "payer": payer.to_string(), "asset": "SOL", "amount_usd": 5.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(sol_resp.status(), 200);
    let sol_body: Value = sol_resp.json().await.unwrap();
    assert_eq!(sol_body["asset"], "SOL");
    assert_eq!(sol_body["payer"], payer.to_string());
    assert_eq!(sol_body["recipient"], payout_owner.to_string());
    assert_eq!(sol_body["blockhash"], blockhash_str);
    assert_eq!(sol_body["amount_raw"], "83333333");
    assert_eq!(sol_body["estimated_tokens"], 8_333_333);
    assert_eq!(sol_body["estimated_burn_ui"], 0.0);
    assert_eq!(sol_body["payout_ata_created_in_tx"], false);

    let sol_tx_bytes = general_purpose::STANDARD
        .decode(sol_body["tx_base64"].as_str().unwrap())
        .unwrap();
    let sol_msg_bytes = general_purpose::STANDARD
        .decode(sol_body["message_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(sol_tx_bytes[0], 1u8);
    assert_eq!(&sol_tx_bytes[1..65], &[0u8; 64]);
    assert_eq!(&sol_tx_bytes[65..], sol_msg_bytes.as_slice());

    let sol_tx: VersionedTransaction = wincode::deserialize(&sol_tx_bytes).unwrap();
    assert_eq!(sol_tx.signatures, vec![Signature::default()]);
    let VersionedMessage::Legacy(sol_msg) = sol_tx.message else {
        panic!("expected legacy message");
    };
    assert_eq!(sol_msg.recent_blockhash, blockhash);
    assert_eq!(sol_msg.instructions.len(), 1);
    let sol_ci = &sol_msg.instructions[0];
    assert_eq!(
        sol_msg.account_keys[usize::from(sol_ci.program_id_index)],
        system_program_address()
    );
    assert_eq!(&sol_ci.data[0..4], &[0x02, 0x00, 0x00, 0x00]);
    assert_eq!(&sol_ci.data[4..12], &83_333_333u64.to_le_bytes());
    assert_eq!(sol_msg.account_keys[usize::from(sol_ci.accounts[0])], payer);
    assert_eq!(
        sol_msg.account_keys[usize::from(sol_ci.accounts[1])],
        payout_owner
    );

    // 3. DAUNTLESS when payout_ata does NOT exist -> prepends CreateIdempotent + TransferChecked
    let dnt_resp = http
        .post(format!("{base}/v1/credits/build-tx"))
        .json(&json!({ "payer": payer.to_string(), "asset": "DAUNTLESS", "amount_usd": 5.0 }))
        .send()
        .await
        .unwrap();
    assert_eq!(dnt_resp.status(), 200);
    let dnt_body: Value = dnt_resp.json().await.unwrap();
    assert_eq!(dnt_body["asset"], "DAUNTLESS");
    assert_eq!(dnt_body["payer"], payer.to_string());
    assert_eq!(dnt_body["recipient"], payout_ata_str);
    assert_eq!(dnt_body["burn_bps"], 3000);
    assert_eq!(dnt_body["discount_bps"], 2000);
    assert_eq!(dnt_body["estimated_tokens"], 10_416_666);
    assert_eq!(dnt_body["estimated_burn_ui"], 41666.67);
    assert_eq!(dnt_body["payout_ata_created_in_tx"], true);
    let expected_raw: u64 = dnt_body["amount_raw"].as_str().unwrap().parse().unwrap();
    assert_eq!(expected_raw, 138_888_888_334);

    let dnt_tx_bytes = general_purpose::STANDARD
        .decode(dnt_body["tx_base64"].as_str().unwrap())
        .unwrap();
    let dnt_msg_bytes = general_purpose::STANDARD
        .decode(dnt_body["message_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(dnt_tx_bytes[0], 1u8);
    assert_eq!(&dnt_tx_bytes[1..65], &[0u8; 64]);
    assert_eq!(&dnt_tx_bytes[65..], dnt_msg_bytes.as_slice());

    let dnt_tx: VersionedTransaction = wincode::deserialize(&dnt_tx_bytes).unwrap();
    let VersionedMessage::Legacy(dnt_msg) = dnt_tx.message else {
        panic!("expected legacy message");
    };
    assert_eq!(dnt_msg.instructions.len(), 2);

    // ix 0: CreateAssociatedTokenAccountIdempotent
    let ci0 = &dnt_msg.instructions[0];
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci0.program_id_index)],
        spl_ata_program_address()
    );
    assert_eq!(ci0.data, vec![1u8]);
    assert_eq!(ci0.accounts.len(), 6);
    assert_eq!(dnt_msg.account_keys[usize::from(ci0.accounts[0])], payer);
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci0.accounts[1])],
        payout_ata
    );
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci0.accounts[2])],
        payout_owner
    );
    assert_eq!(dnt_msg.account_keys[usize::from(ci0.accounts[3])], mint);
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci0.accounts[4])],
        system_program_address()
    );
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci0.accounts[5])],
        spl_token_program_address()
    );

    // ix 1: SPL Token TransferChecked (opcode 12, LE u64, 6 decimals)
    let ci1 = &dnt_msg.instructions[1];
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci1.program_id_index)],
        spl_token_program_address()
    );
    assert_eq!(ci1.data.len(), 10);
    assert_eq!(ci1.data[0], 12u8);
    assert_eq!(&ci1.data[1..9], &expected_raw.to_le_bytes());
    assert_eq!(ci1.data[9], 6u8);
    assert_eq!(ci1.accounts.len(), 4);
    assert_eq!(dnt_msg.account_keys[usize::from(ci1.accounts[0])], payer_ata);
    assert_eq!(dnt_msg.account_keys[usize::from(ci1.accounts[1])], mint);
    assert_eq!(
        dnt_msg.account_keys[usize::from(ci1.accounts[2])],
        payout_ata
    );
    assert_eq!(dnt_msg.account_keys[usize::from(ci1.accounts[3])], payer);

    // 4. DAUNTLESS when payout_ata ALREADY exists -> omits ATA create (1 ix only) + amount_dauntless_ui override
    ata_exists.store(true, Ordering::SeqCst);
    let dnt_exists_resp = http
        .post(format!("{base}/v1/credits/build-tx"))
        .json(&json!({
            "payer": payer.to_string(),
            "asset": "DAUNTLESS",
            "amount_dauntless_ui": 50_000.0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dnt_exists_resp.status(), 200);
    let dnt_exists_body: Value = dnt_exists_resp.json().await.unwrap();
    assert_eq!(dnt_exists_body["payout_ata_created_in_tx"], false);
    assert_eq!(dnt_exists_body["amount_raw"], "50000000000");

    let tx2_bytes = general_purpose::STANDARD
        .decode(dnt_exists_body["tx_base64"].as_str().unwrap())
        .unwrap();
    let tx2: VersionedTransaction = wincode::deserialize(&tx2_bytes).unwrap();
    let VersionedMessage::Legacy(msg2) = tx2.message else {
        panic!("expected legacy message");
    };
    assert_eq!(msg2.instructions.len(), 1);
    assert_eq!(
        msg2.account_keys[usize::from(msg2.instructions[0].program_id_index)],
        spl_token_program_address()
    );
    assert_eq!(msg2.instructions[0].data[0], 12u8);
    assert_eq!(&msg2.instructions[0].data[1..9], &50_000_000_000u64.to_le_bytes());
    assert_eq!(msg2.instructions[0].data[9], 6u8);
}

#[tokio::test]
async fn credits_holder_challenge_and_claim_ed25519_balance_cooldown_and_chat_auth() {
    use ed25519_dalek::Signer as _;
    use std::collections::HashMap;

    let rich_kp = Keypair::new();
    let poor_kp = Keypair::new();
    let exact_b58_kp = Keypair::new();

    let rich_wallet = rich_kp.pubkey().to_string();
    let poor_wallet = poor_kp.pubkey().to_string();
    let exact_b58_wallet = exact_b58_kp.pubkey().to_string();

    // Mock Solana RPC answering getTokenAccountsByOwner
    let mut balances: HashMap<String, Vec<u64>> = HashMap::new();
    // Split across two token accounts totaling 1,500,000 $DAUNTLESS
    balances.insert(rich_wallet.clone(), vec![600_000_000_000, 900_000_000_000]);
    // 999,999 $DAUNTLESS (just below 1M threshold)
    balances.insert(poor_wallet.clone(), vec![999_999_000_000]);
    // Exact 1,000,000 $DAUNTLESS threshold
    balances.insert(exact_b58_wallet.clone(), vec![1_000_000_000_000]);
    let balances = Arc::new(balances);

    let rpc_app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(body): AxumJson<Value>| {
            let bal_map = Arc::clone(&balances);
            async move {
                let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                if method == "getTokenAccountsByOwner" {
                    let owner = body.pointer("/params/0").and_then(Value::as_str).unwrap_or("");
                    let mint = body
                        .pointer("/params/1/mint")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    assert_eq!(mint, DAUNTLESS_MINT);
                    let entries: Vec<Value> = bal_map
                        .get(owner)
                        .cloned()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|amt| {
                            json!({
                                "pubkey": Address::new_unique().to_string(),
                                "account": {
                                    "data": {
                                        "parsed": {
                                            "info": {
                                                "mint": DAUNTLESS_MINT,
                                                "owner": owner,
                                                "tokenAmount": {
                                                    "amount": amt.to_string(),
                                                    "decimals": 6
                                                }
                                            }
                                        }
                                    }
                                }
                            })
                        })
                        .collect();
                    return AxumJson(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": { "context": { "slot": 360000001u64 }, "value": entries }
                    }));
                }
                AxumJson(json!({ "jsonrpc": "2.0", "id": 1, "result": null }))
            }
        }),
    );

    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = rpc_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(rpc_listener, rpc_app).await.unwrap();
    });

    let mock_llama = spawn_mock_llama_upstream(0).await;
    let tmp_dir = std::env::temp_dir().join(format!(
        "dauntless_holder_http_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let credits_path = tmp_dir.join("credits.json");

    let (base, _, _, _) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        rpc_url: Some(format!("http://{rpc_addr}")),
        credits_file: Some(credits_path.clone()),
        require_payment: true,
        ..TestServerOpts::default()
    })
    .await;

    let http = Client::new();

    // Helper to fetch a fresh challenge
    let get_challenge = |wallet: &str| {
        let http = http.clone();
        let url = format!("{base}/v1/credits/holder-challenge");
        let w = wallet.to_string();
        async move {
            let resp = http
                .post(url)
                .json(&json!({ "wallet": w }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), 200);
            resp.json::<Value>().await.unwrap()
        }
    };

    // 1. Invalid signature -> 401
    let ch1 = get_challenge(&rich_wallet).await;
    assert_eq!(ch1["nonce"].as_str().unwrap().len(), 32);
    assert_eq!(ch1["min_hold_dauntless"], 1_000_000);
    assert_eq!(ch1["daily_free_tokens"], 100_000);
    let bad_sig_b64 = general_purpose::STANDARD.encode([0x11u8; 64]);
    let resp_bad_sig = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": rich_wallet,
            "nonce": ch1["nonce"],
            "signature_base64": bad_sig_b64
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_bad_sig.status(), 401);

    // 2. Nonce replay (ch1 nonce already consumed!) -> 400
    let rich_sk = keypair_to_signing_key(&rich_kp);
    let valid_sig_on_ch1 = rich_sk.sign(ch1["message"].as_str().unwrap().as_bytes());
    let resp_replay = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": rich_wallet,
            "nonce": ch1["nonce"],
            "signature_base64": general_purpose::STANDARD.encode(valid_sig_on_ch1.to_bytes())
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_replay.status(), 400);

    // 3. Mismatched wallet for nonce -> 400
    let ch_mismatch = get_challenge(&rich_wallet).await;
    let resp_mismatch = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": poor_wallet,
            "nonce": ch_mismatch["nonce"],
            "signature_base64": bad_sig_b64
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_mismatch.status(), 400);

    // 4. Below 1,000,000 $DAUNTLESS -> 403 with exact balance held & required
    let ch_poor = get_challenge(&poor_wallet).await;
    let poor_sk = keypair_to_signing_key(&poor_kp);
    let poor_sig = poor_sk.sign(ch_poor["message"].as_str().unwrap().as_bytes());
    let resp_poor = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": poor_wallet,
            "nonce": ch_poor["nonce"],
            "signature_base64": general_purpose::STANDARD.encode(poor_sig.to_bytes())
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_poor.status(), 403);
    let poor_body: Value = resp_poor.json().await.unwrap();
    assert_eq!(poor_body["dauntless_balance_ui"], 999_999.0);
    assert_eq!(poor_body["required_dauntless_ui"], 1_000_000);

    // 5. Valid >= 1M $DAUNTLESS holder claim (base64 sig) -> 200 + 100,000 free tokens!
    let ch_rich = get_challenge(&rich_wallet).await;
    let rich_sig = rich_sk.sign(ch_rich["message"].as_str().unwrap().as_bytes());
    let resp_ok = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": rich_wallet,
            "nonce": ch_rich["nonce"],
            "signature_base64": general_purpose::STANDARD.encode(rich_sig.to_bytes())
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_ok.status(), 200);
    let ok_body: Value = resp_ok.json().await.unwrap();
    let holder_key = ok_body["api_key"].as_str().unwrap().to_string();
    assert!(holder_key.starts_with("dnt_"));
    assert_eq!(ok_body["wallet"], rich_wallet);
    assert_eq!(ok_body["dauntless_balance_ui"], 1_500_000.0);
    assert_eq!(ok_body["tokens_added"], 100_000);
    assert_eq!(ok_body["tokens_remaining"], 100_000);
    assert!(ok_body["next_refresh_unix"].as_u64().unwrap() > 0);

    // 6. Repeat claim within 24h cooldown -> 429 with retry_after_secs
    let ch_rich_2 = get_challenge(&rich_wallet).await;
    let rich_sig_2 = rich_sk.sign(ch_rich_2["message"].as_str().unwrap().as_bytes());
    let resp_429 = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": rich_wallet,
            "nonce": ch_rich_2["nonce"],
            "signature_base64": general_purpose::STANDARD.encode(rich_sig_2.to_bytes())
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_429.status(), 429);
    let body_429: Value = resp_429.json().await.unwrap();
    assert!(body_429["retry_after_secs"].as_u64().unwrap() > 80_000);

    // 7. Base58 signature accepted cleanly for exact 1M $DAUNTLESS boundary wallet
    let ch_b58 = get_challenge(&exact_b58_wallet).await;
    let b58_sk = keypair_to_signing_key(&exact_b58_kp);
    let b58_sig = b58_sk.sign(ch_b58["message"].as_str().unwrap().as_bytes());
    let resp_b58 = http
        .post(format!("{base}/v1/credits/holder-claim"))
        .json(&json!({
            "wallet": exact_b58_wallet,
            "nonce": ch_b58["nonce"],
            "signature_base64": bs58::encode(b58_sig.to_bytes()).into_string()
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp_b58.status(), 200);
    let b58_body: Value = resp_b58.json().await.unwrap();
    assert_eq!(b58_body["tokens_added"], 100_000);

    // 8. Issued holder dnt_... key works immediately on POST /v1/chat/completions!
    let chat_resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {holder_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Free holder inference!"}],
            "max_tokens": 16
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), 200);
    let rem_hdr = chat_resp
        .headers()
        .get("x-dauntless-tokens-remaining")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap();
    assert!(rem_hdr < 100_000);

    // 9. credits.json stores holder_claims[wallet] with ONLY last_claim_unix + key_hash (NO plaintext key!)
    let disk_raw = std::fs::read_to_string(&credits_path).unwrap();
    assert!(!disk_raw.contains(&holder_key));
    let disk_json: Value = serde_json::from_str(&disk_raw).unwrap();
    let rec = &disk_json["holder_claims"][&rich_wallet];
    assert_eq!(
        rec["key_hash"].as_str().unwrap(),
        unbound_compute_node::credits::hash_api_key(&holder_key)
    );
    assert!(rec["last_claim_unix"].as_u64().unwrap() > 0);

    // 10. Landing page HTML includes 1-click wallet pay, $2/$5/$10/$25 presets, Holder Key tab, and collapsed drawer
    let html = http
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("wallet-standard:register-wallet"));
    assert!(html.contains("1-Click Buy Credits"));
    assert!(html.contains("Free $DAUNTLESS Holder Key"));
    assert!(html.contains("data-usd=\"2\""));
    assert!(html.contains("data-usd=\"5\""));
    assert!(html.contains("data-usd=\"10\""));
    assert!(html.contains("data-usd=\"25\""));
    assert!(html.contains("/v1/credits/build-tx"));
    assert!(html.contains("/v1/credits/holder-challenge"));
    assert!(html.contains("/v1/credits/holder-claim"));
    assert!(html.contains("<details class=\"manual-drawer\""));
    assert!(!html.contains("<script src="));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

async fn spawn_mock_sse_llama_upstream() -> String {
    use axum::body::Body;
    use axum::http::{header as axum_header, HeaderValue as AxumHeaderValue};
    use axum::response::Response as AxumResponse;
    use bytes::Bytes;
    use std::convert::Infallible;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    struct VecBytesStream(std::collections::VecDeque<Bytes>);
    impl futures_core::Stream for VecBytesStream {
        type Item = Result<Bytes, Infallible>;
        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.0.pop_front().map(Ok))
        }
    }

    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        axum_post(|AxumJson(body): AxumJson<Value>| async move {
            assert_eq!(body["stream"], Value::Bool(true));
            assert_eq!(
                body["stream_options"]["include_usage"],
                Value::Bool(true),
                "proxy must request include_usage from llama-server"
            );

            let prompt_text = body["messages"][0]["content"].as_str().unwrap_or("");
            let chunks: Vec<Bytes> = if prompt_text.contains("reasoning_only") {
                vec![
                    Bytes::from(
                        "data: {\"id\":\"chatcmpl-sse-reason\",\"object\":\"chat.completion.chunk\",\"created\":1750000100,\"model\":\"/internal/hidden.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"Step 1: \"},\"finish_reason\":null}]}\n\n",
                    ),
                    Bytes::from(
                        "data: {\"id\":\"chatcmpl-sse-reason\",\"object\":\"chat.completion.chunk\",\"created\":1750000100,\"model\":\"/internal/hidden.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"verified!\"},\"finish_reason\":\"stop\"}]}\n\n",
                    ),
                    Bytes::from(
                        "data: {\"id\":\"chatcmpl-sse-reason\",\"object\":\"chat.completion.chunk\",\"created\":1750000100,\"model\":\"/internal/hidden.gguf\",\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":4,\"total_tokens\":13}}\n\n",
                    ),
                    Bytes::from("data: [DONE]\n\n"),
                ]
            } else {
                // Intentionally split one SSE JSON line across two TCP chunks to test incremental framing
                let chunk1 = "data: {\"id\":\"chatcmpl-sse-001\",\"object\":\"chat.completion.chunk\",\"created\":1750000001,\"model\":\"/mnt/internal/hidden.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n";
                let split_line = "data: {\"id\":\"chatcmpl-sse-001\",\"object\":\"chat.completion.chunk\",\"created\":1750000001,\"model\":\"/mnt/internal/hidden.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"verifiable \"},\"finish_reason\":null}]}\n\n";
                let (part_a, part_b) = split_line.split_at(split_line.len() / 2);
                let chunk3 = "data: {\"id\":\"chatcmpl-sse-001\",\"object\":\"chat.completion.chunk\",\"created\":1750000001,\"model\":\"/mnt/internal/hidden.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"SSE!\"},\"finish_reason\":\"stop\"}]}\n\n";
                let chunk4 = "data: {\"id\":\"chatcmpl-sse-001\",\"object\":\"chat.completion.chunk\",\"created\":1750000001,\"model\":\"/mnt/internal/hidden.gguf\",\"choices\":[],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":6,\"total_tokens\":17}}\n\n";
                vec![
                    Bytes::from(chunk1),
                    Bytes::from(part_a.to_string()),
                    Bytes::from(part_b.to_string()),
                    Bytes::from(chunk3),
                    Bytes::from(chunk4),
                    Bytes::from("data: [DONE]\n\n"),
                ]
            };

            let mut resp = AxumResponse::new(Body::from_stream(VecBytesStream(chunks.into())));
            resp.headers_mut().insert(
                axum_header::CONTENT_TYPE,
                AxumHeaderValue::from_static("text/event-stream"),
            );
            resp
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn chat_completions_sse_streaming_receipt_tile_proof_and_credit_deduction() {
    let mock_sse = spawn_mock_sse_llama_upstream().await;
    let node_kp = Keypair::new();
    let payout_pubkey = node_kp.pubkey().to_string();

    // Prepare mock Solana RPC for minting a real `dnt_...` credit key with 10_000 tokens
    let tx_sig = "5xSSECreditTestSig1111111111111111111111111111111111111111111111111111111111111111111111";
    let mut tx_map = std::collections::HashMap::new();
    tx_map.insert(
        tx_sig.to_string(),
        json!({
            "meta": {
                "err": null,
                "preBalances": [100_000_000u64, 0u64],
                "postBalances": [89_995_000u64, 10_000_000u64]
            },
            "transaction": {
                "message": {
                    "accountKeys": ["Sender1111111111111111111111111111111111111", payout_pubkey]
                }
            }
        }),
    );
    let mock_rpc = spawn_mock_solana_rpc(Arc::new(tx_map)).await;

    let (base, node_kp, program_id, state) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_sse),
        rpc_url: Some(mock_rpc),
        lamports_per_token: 1_000,
        min_deposit_lamports: 10_000_000,
        require_payment: true,
        max_concurrent_chat: 4,
        node_kp: Some(node_kp),
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Unauthenticated stream: true must still hit HTTP 402 Payment Required
    let unauth = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 402);

    // 2. Claim a `dnt_...` credit key (10_000_000 / 1_000 = 10_000 tokens)
    let claim: Value = http
        .post(format!("{base}/v1/credits/claim"))
        .json(&json!({ "tx_signature": tx_sig }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let dnt_key = claim["api_key"].as_str().unwrap().to_string();
    assert!(dnt_key.starts_with("dnt_"));
    assert_eq!(claim["tokens_remaining"], 10_000);

    // 3. Call POST /v1/chat/completions with stream: true and verify full SSE stream + receipt
    let messages = json!([{"role": "user", "content": "Stream verifiable tokens"}]);
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {dnt_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": messages,
            "max_tokens": 64,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok()),
        Some("text/event-stream; charset=utf-8")
    );
    assert_eq!(
        resp.headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    assert_eq!(
        resp.headers()
            .get("x-accel-buffering")
            .and_then(|v| v.to_str().ok()),
        Some("no")
    );

    let sse_text = resp.text().await.unwrap();
    let data_lines: Vec<&str> = sse_text
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .filter(|s| !s.is_empty())
        .collect();
    assert!(
        data_lines.len() >= 5,
        "expected >= 5 SSE data events, got {}: {sse_text}",
        data_lines.len()
    );
    assert_eq!(*data_lines.last().unwrap(), "[DONE]");

    // Concatenate streamed content deltas and confirm model rewrite on every JSON chunk
    let mut streamed_text = String::new();
    let mut parsed_chunks: Vec<Value> = Vec::new();
    for raw in &data_lines[..data_lines.len() - 1] {
        let v: Value = serde_json::from_str(raw).expect("valid SSE JSON chunk");
        assert_eq!(v["model"], "unbound-35b-q4_k_m");
        if let Some(delta_txt) = v
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
        {
            streamed_text.push_str(delta_txt);
        }
        parsed_chunks.push(v);
    }
    assert_eq!(streamed_text, "Hello verifiable SSE!");

    // Final JSON chunk right before [DONE] must carry dauntless_receipt, usage, tokens_remaining
    let final_chunk = parsed_chunks.last().unwrap();
    assert_eq!(final_chunk["id"], "chatcmpl-sse-001");
    assert_eq!(final_chunk["object"], "chat.completion.chunk");
    assert_eq!(final_chunk["model"], "unbound-35b-q4_k_m");
    assert_eq!(final_chunk["choices"].as_array().unwrap().len(), 0);
    assert_eq!(final_chunk["usage"]["prompt_tokens"], 11);
    assert_eq!(final_chunk["usage"]["completion_tokens"], 6);
    assert_eq!(final_chunk["usage"]["total_tokens"], 17);
    assert_eq!(final_chunk["tokens_remaining"], 10_000 - 17);

    let rcpt = &final_chunk["dauntless_receipt"];
    assert_eq!(rcpt["program_id"], program_id.to_string());
    assert_eq!(rcpt["node_pubkey"], node_kp.pubkey().to_string());
    assert_eq!(rcpt["trace_materialized"], false);

    // Strictly verify Ed25519 DAUNTLESS_RCPT_V2 binding signature and prompt/completion hashes
    let expected_prompt_hash = CourtSha::hashv(&[&serde_json::to_vec(&messages).unwrap()]);
    let expected_completion_sha256 = CourtSha::hashv(&[streamed_text.as_bytes()]);
    let expected_seed = CourtSha::hashv(&[&expected_prompt_hash, &expected_completion_sha256]);
    assert_eq!(
        rcpt["prompt_hash"].as_str().unwrap(),
        hex::encode(expected_prompt_hash)
    );
    assert_eq!(
        rcpt["completion_sha256"].as_str().unwrap(),
        hex::encode(expected_completion_sha256)
    );
    assert_eq!(
        rcpt["commitment_seed"].as_str().unwrap(),
        hex::encode(expected_seed)
    );

    let binding: unbound_compute_node::binding_receipt::BindingReceipt =
        serde_json::from_value(final_chunk["binding_receipt"].clone()).expect("valid SSE binding_receipt");
    assert_eq!(binding.node_pubkey, node_kp.pubkey().to_string());
    assert_eq!(binding.output_hash, hex::encode(expected_completion_sha256));
    binding
        .verify_strict()
        .expect("SSE binding_receipt Ed25519 signature must verify strictly");

    // 4. Verify chat_semaphore permit was released immediately
    assert_eq!(state.chat_semaphore.available_permits(), 4);

    // 5. Verify /v1/dispute/tile-proof succeeds for the streamed session_id
    let sid = rcpt["session_id"].as_str().unwrap();
    let tile_resp = http
        .post(format!("{base}/v1/dispute/tile-proof"))
        .json(&json!({ "session_id": sid, "global_tile_idx": 17 }))
        .send()
        .await
        .unwrap();
    assert_eq!(tile_resp.status(), 200);
    let tile_json: Value = tile_resp.json().await.unwrap();
    assert_eq!(tile_json["session_id"], sid);
    assert_eq!(tile_json["global_tile_idx"], 17);
    assert_eq!(tile_json["proof_depth"], 6);

    // 6. Verify exact dnt_... token deduction via GET /v1/credits/balance
    let bal: Value = http
        .get(format!("{base}/v1/credits/balance"))
        .header("Authorization", format!("Bearer {dnt_key}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bal["tokens_remaining"], 10_000 - 17);
    assert_eq!(bal["total_tokens_used"], 17);
    assert_eq!(bal["total_requests"], 1);

    // 7. Verify delta.reasoning_content fallback when delta.content is empty
    let r_messages = json!([{"role": "user", "content": "reasoning_only test"}]);
    let r_resp = http
        .post(format!("{base}/v1/chat/completions"))
        .header("Authorization", format!("Bearer {dnt_key}"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": r_messages,
            "max_tokens": 32,
            "stream": true
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_resp.status(), 200);
    let r_text = r_resp.text().await.unwrap();
    let r_lines: Vec<&str> = r_text
        .lines()
        .filter_map(|l| l.strip_prefix("data:").map(str::trim))
        .filter(|s| !s.is_empty())
        .collect();
    assert_eq!(*r_lines.last().unwrap(), "[DONE]");
    let r_final: Value = serde_json::from_str(r_lines[r_lines.len() - 2]).unwrap();
    let expected_reason_sha = CourtSha::hashv(&[b"Step 1: verified!"]);
    assert_eq!(
        r_final["dauntless_receipt"]["completion_sha256"]
            .as_str()
            .unwrap(),
        hex::encode(expected_reason_sha)
    );
    assert_eq!(r_final["tokens_remaining"], 10_000 - 17 - 13);
}

#[tokio::test]
async fn network_register_endpoint_verifies_sig_bond_ssrf_and_merges_into_nodes() {
    use ed25519_dalek::Signer as _;
    use std::str::FromStr;
    use unbound_compute_court_prog::{
        state::{
            NodeBondAccount, NODE_BOND_SIZE, NODE_STATUS_ACTIVE, NODE_STATUS_SLASHED,
        },
        watchtower::find_node_pda,
    };
    use unbound_compute_node::peers::{
        register_endpoint_signing_message, DEFAULT_GENESIS_ENDPOINT_URL,
        DEFAULT_GENESIS_NODE_PUBKEY,
    };
    use unbound_compute_node::solana_ops::now_unix_secs;

    let tmp_dir = std::env::temp_dir().join(format!(
        "dauntless_peers_http_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let peers_path = tmp_dir.join("peers.json");

    let program_id = Address::new_unique();
    let genesis_pk = Address::from_str(DEFAULT_GENESIS_NODE_PUBKEY).unwrap();
    let node2_kp = Keypair::new();
    let node3_slashed_kp = Keypair::new();
    let node4_lowbond_kp = Keypair::new();
    let node5_unbonded_kp = Keypair::new();

    let encode_bond = |node_pk: &Address, status: u8, bond_lamports: u64| -> String {
        let mut raw = vec![0u8; NODE_BOND_SIZE];
        let acc = NodeBondAccount {
            node_pubkey: *node_pk.as_array(),
            operator: *node_pk.as_array(),
            bond_lamports,
            locked_bond_lamports: 0,
            unbond_requested_slot: 0,
            unbond_ready_slot: 0,
            active_disputes: 0,
            slashed_count: 0,
            status,
            bump: 255,
        };
        acc.write_to(&mut raw).unwrap();
        general_purpose::STANDARD.encode(raw)
    };

    let (genesis_pda, _) = find_node_pda(&program_id, genesis_pk.as_array());
    let (node2_pda, _) = find_node_pda(&program_id, node2_kp.pubkey().as_array());
    let (node3_pda, _) = find_node_pda(&program_id, node3_slashed_kp.pubkey().as_array());
    let (node4_pda, _) = find_node_pda(&program_id, node4_lowbond_kp.pubkey().as_array());

    let mut accounts_by_pda: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    accounts_by_pda.insert(
        genesis_pda.to_string(),
        encode_bond(&genesis_pk, NODE_STATUS_ACTIVE, 100_000_000),
    );
    accounts_by_pda.insert(
        node2_pda.to_string(),
        encode_bond(&node2_kp.pubkey(), NODE_STATUS_ACTIVE, 250_000_000),
    );
    accounts_by_pda.insert(
        node3_pda.to_string(),
        encode_bond(&node3_slashed_kp.pubkey(), NODE_STATUS_SLASHED, 100_000_000),
    );
    accounts_by_pda.insert(
        node4_pda.to_string(),
        encode_bond(&node4_lowbond_kp.pubkey(), NODE_STATUS_ACTIVE, 50_000_000),
    );

    let accounts_arc = Arc::new(accounts_by_pda);
    let rpc_app = AxumRouter::new().route(
        "/",
        axum_post(move |AxumJson(req): AxumJson<Value>| {
            let map = accounts_arc.clone();
            async move {
                let method = req["method"].as_str().unwrap_or("");
                if method == "getAccountInfo" {
                    let pda = req["params"][0].as_str().unwrap_or("");
                    let value = match map.get(pda) {
                        Some(b64) => json!({ "data": [b64, "base64"] }),
                        None => Value::Null,
                    };
                    return AxumJson(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": { "value": value }
                    }));
                }
                if method == "getProgramAccounts" {
                    let items: Vec<Value> = map
                        .iter()
                        .map(|(pda, b64)| {
                            json!({
                                "pubkey": pda,
                                "account": { "data": [b64, "base64"] }
                            })
                        })
                        .collect();
                    return AxumJson(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": items
                    }));
                }
                AxumJson(json!({ "jsonrpc": "2.0", "id": 1, "result": null }))
            }
        }),
    );

    let rpc_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let rpc_addr = rpc_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(rpc_listener, rpc_app).await.unwrap();
    });

    // Spawn server with our exact `program_id`
    let node_kp = Keypair::new();
    let node_sk = keypair_to_signing_key(&node_kp);
    let cuda_lib = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/cuda/libvminfer_int_tile.so");
    let cuda = CudaTileBackend::try_init(&cuda_lib, 0, true);
    let engine = ComputeEngine::new(node_sk, cuda, 16);
    let state = Arc::new(AppState::new(
        NodeConfig {
            node_name: "Genesis Node #1 (Test)".to_string(),
            program_id,
            lamports_per_token: 1_000,
            rpc_url: Some(format!("http://{rpc_addr}")),
            llama_server: None,
            llama_model_name: DEFAULT_LLAMA_MODEL.to_string(),
            max_concurrent_chat: DEFAULT_MAX_CONCURRENT_CHAT,
            max_chat_tokens: DEFAULT_MAX_CHAT_TOKENS,
            api_keys: Vec::new(),
            require_payment: false,
            cors_origins: parse_cors_origins(DEFAULT_CORS_ORIGINS),
            credits_file: None,
            blind_credits_file: None,
            peers_file: Some(peers_path.clone()),
            public_endpoint_url: None,
            min_deposit_lamports: DEFAULT_MIN_DEPOSIT_LAMPORTS,
            dauntless_lamports_per_unit_override: Some(600),
        },
        engine,
    ));
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let base = format!("http://{addr}");
    let http = Client::new();

    let sign_reg = |kp: &Keypair, url: &str, ts: u64| -> String {
        let sk = keypair_to_signing_key(kp);
        let msg = register_endpoint_signing_message(&kp.pubkey().to_string(), url, ts);
        let sig = sk.sign(msg.as_bytes());
        general_purpose::STANDARD.encode(sig.to_bytes())
    };
    let now = now_unix_secs();

    // 1. SSRF / non-HTTPS URLs -> 400 Bad Request
    for bad_url in [
        "http://127.0.0.1:8080",
        "https://127.0.0.1",
        "https://localhost",
        "https://169.254.169.254",
        "https://10.0.0.5",
        "https://[::1]",
        "http://gpu2.example.org",
    ] {
        let r = http
            .post(format!("{base}/v1/network/register-endpoint"))
            .json(&json!({
                "node_pubkey": node2_kp.pubkey().to_string(),
                "endpoint_url": bad_url,
                "node_name": "Bad Node",
                "gpu_model": "RTX 4090",
                "timestamp_unix": now,
                "signature_base64": sign_reg(&node2_kp, bad_url, now),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 400, "expected 400 for SSRF/non-HTTPS URL {bad_url}");
    }

    // 2. Stale timestamp (>300s) -> 400 Bad Request
    let stale_ts = now.saturating_sub(600);
    let r_stale = http
        .post(format!("{base}/v1/network/register-endpoint"))
        .json(&json!({
            "node_pubkey": node2_kp.pubkey().to_string(),
            "endpoint_url": "https://gpu2.example.org",
            "timestamp_unix": stale_ts,
            "signature_base64": sign_reg(&node2_kp, "https://gpu2.example.org", stale_ts),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_stale.status(), 400);

    // 3. Invalid Ed25519 signature -> 401 Unauthorized
    let r_bad_sig = http
        .post(format!("{base}/v1/network/register-endpoint"))
        .json(&json!({
            "node_pubkey": node2_kp.pubkey().to_string(),
            "endpoint_url": "https://gpu2.example.org",
            "timestamp_unix": now,
            "signature_base64": general_purpose::STANDARD.encode([0x11u8; 64]),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_sig.status(), 401);

    // 4. Unbonded node with valid sig -> 403 Forbidden
    let r_unbonded = http
        .post(format!("{base}/v1/network/register-endpoint"))
        .json(&json!({
            "node_pubkey": node5_unbonded_kp.pubkey().to_string(),
            "endpoint_url": "https://unbonded.example.org",
            "timestamp_unix": now,
            "signature_base64": sign_reg(&node5_unbonded_kp, "https://unbonded.example.org", now),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_unbonded.status(), 403);

    // 5. Slashed node and under-bonded (<0.10 SOL) node -> 403 Forbidden
    for (kp, url) in [
        (&node3_slashed_kp, "https://slashed.example.org"),
        (&node4_lowbond_kp, "https://lowbond.example.org"),
    ] {
        let r = http
            .post(format!("{base}/v1/network/register-endpoint"))
            .json(&json!({
                "node_pubkey": kp.pubkey().to_string(),
                "endpoint_url": url,
                "timestamp_unix": now,
                "signature_base64": sign_reg(kp, url, now),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), 403, "expected 403 for ineligible node {url}");
    }

    // 6. Valid Active bonded node (>= 0.10 SOL) + valid Ed25519 sig -> 200 OK
    let r_ok = http
        .post(format!("{base}/v1/network/register-endpoint"))
        .json(&json!({
            "node_pubkey": node2_kp.pubkey().to_string(),
            "endpoint_url": "https://gpu2.example.org",
            "node_name": "Community RTX 4090",
            "gpu_model": "NVIDIA GeForce RTX 4090",
            "timestamp_unix": now,
            "signature_base64": sign_reg(&node2_kp, "https://gpu2.example.org", now),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), 200);
    let ok_json: Value = r_ok.json().await.unwrap();
    assert_eq!(ok_json["registered"], true);
    assert_eq!(ok_json["node_pubkey"], node2_kp.pubkey().to_string());
    assert_eq!(ok_json["endpoint_url"], "https://gpu2.example.org");
    assert_eq!(ok_json["node_name"], "Community RTX 4090");
    assert_eq!(ok_json["gpu_model"], "NVIDIA GeForce RTX 4090");
    assert_eq!(ok_json["bond_status"], "active");
    assert_eq!(ok_json["bond_lamports"], 250_000_000);

    // Persisted atomically to peers.json
    let disk_raw = std::fs::read_to_string(&peers_path).unwrap();
    assert!(disk_raw.contains("https://gpu2.example.org"));

    // 7. GET /v1/network/nodes merges both registered peer AND Genesis Node #1 auto-population!
    let nodes_resp: Value = http
        .get(format!("{base}/v1/network/nodes"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let nodes = nodes_resp["nodes"].as_array().unwrap();
    let node2_entry = nodes
        .iter()
        .find(|n| n["node_pubkey"] == node2_kp.pubkey().to_string())
        .expect("community node2 present in /v1/network/nodes");
    assert_eq!(node2_entry["endpoint_url"], "https://gpu2.example.org");
    assert_eq!(node2_entry["node_name"], "Community RTX 4090");
    assert_eq!(node2_entry["gpu_model"], "NVIDIA GeForce RTX 4090");

    let genesis_entry = nodes
        .iter()
        .find(|n| n["node_pubkey"] == DEFAULT_GENESIS_NODE_PUBKEY)
        .expect("genesis node present in /v1/network/nodes");
    assert_eq!(genesis_entry["endpoint_url"], DEFAULT_GENESIS_ENDPOINT_URL);

    // 8. Landing page advertises SSE streaming (Cursor/Cline/OpenWebUI) & register-endpoint
    let html = http
        .get(format!("{base}/"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(html.contains("\"stream\": true"));
    assert!(html.contains("Cursor"));
    assert!(html.contains("Cline"));
    assert!(html.contains("OpenWebUI"));
    assert!(html.contains("/v1/network/register-endpoint"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn verifiable_client_protocol_no_verify_flag_zero_happy_path_trace_and_lazy_commitment() {
    use base64::Engine as _;
    use unbound_compute_node::binding_receipt::BindingReceipt;

    let mock_llama = spawn_mock_llama_upstream(0).await;
    let (base, node_kp, _program_id, state) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: false,
        max_chat_tokens: 64,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Core Principle #1: server MUST reject any server-side `verify` flag (`true` or `false`)
    for flag in [json!(true), json!(false)] {
        let rej = http
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "unbound-35b-q4_k_m",
                "messages": [{"role": "user", "content": "test"}],
                "verify": flag
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(rej.status(), 400, "server-side verify flag must be rejected");
        let err_json: Value = rej.json().await.unwrap();
        assert!(err_json["error"]
            .as_str()
            .unwrap()
            .contains("client-side"));

        let rej_infer = http
            .post(format!("{base}/v1/infer"))
            .json(&json!({
                "prompt": "test",
                "max_tokens": 4,
                "verify": flag
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(rej_infer.status(), 400);
    }

    // 2. Normal completion returns canonical DAUNTLESS_RCPT_V2 BindingReceipt in body & headers
    //    with ZERO happy-path trace generation overhead (`lazy_traces_generated() == 0`).
    let kv_hex = "aa".repeat(32);
    let prev_hex = "bb".repeat(32);
    let resp = http
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Determinism check"}],
            "kv_checkpoint_hash": kv_hex,
            "prev_receipt_hash": prev_hex
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        state.engine.lazy_traces_generated(),
        0,
        "happy-path completion must NOT build execution traces or Merkle proofs"
    );

    let hdr_binding_b64 = resp
        .headers()
        .get("x-dauntless-binding-receipt")
        .expect("X-Dauntless-Binding-Receipt header present")
        .to_str()
        .unwrap()
        .to_string();
    let hdr_out_hash = resp
        .headers()
        .get("x-dauntless-output-hash")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let hdr_sid = resp
        .headers()
        .get("x-dauntless-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    let body: Value = resp.json().await.unwrap();
    let body_binding: BindingReceipt =
        serde_json::from_value(body["binding_receipt"].clone()).unwrap();
    let hdr_binding: BindingReceipt = serde_json::from_slice(
        &base64::engine::general_purpose::STANDARD
            .decode(&hdr_binding_b64)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body_binding, hdr_binding);
    assert_eq!(body_binding.version, "2");
    assert_eq!(body_binding.output_hash, hdr_out_hash);
    assert_eq!(body_binding.kv_checkpoint_hash, kv_hex);
    assert_eq!(body_binding.prev_receipt_hash, prev_hex);
    assert_eq!(body_binding.node_pubkey, node_kp.pubkey().to_string());
    body_binding.verify_strict().unwrap();

    // 3. Lazy bisection commitment hook ONLY triggers when a dispute challenge arrives!
    let c1: Value = http
        .post(format!("{base}/v1/dispute/commitment"))
        .json(&json!({
            "session_id": hdr_sid,
            "step_index": 32
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(c1["trace_materialized_now"], true);
    assert_eq!(c1["total_steps"], 64);
    assert_eq!(c1["max_rounds"], 6);
    assert_eq!(c1["step_index"], 32);
    assert_eq!(state.engine.lazy_traces_generated(), 1);

    // Second dispute query on the same session reuses cached trace
    let c2: Value = http
        .post(format!("{base}/v1/dispute/commitment"))
        .json(&json!({
            "session_id": hdr_sid,
            "step_index": 48
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(c2["trace_materialized_now"], false);
    assert_eq!(state.engine.lazy_traces_generated(), 1);
}

#[tokio::test]
async fn blind_credits_mint_unblind_redeem_double_spend_and_settle_e2e() {
    use base64::Engine as _;
    use num_bigint::BigUint;
    use unbound_compute_node::blind_credits::{
        fdh_hash_token, mod_inverse, BlindMintPublicKey, UnblindedCreditToken,
    };

    let mock_llama = spawn_mock_llama_upstream(0).await;
    let (base, node_kp, _program_id, _state) = spawn_test_server_with_opts(TestServerOpts {
        llama_server: Some(mock_llama),
        require_payment: true,
        api_keys: vec!["mint-admin-key".to_string()],
        max_chat_tokens: 64,
        ..TestServerOpts::default()
    })
    .await;
    let http = Client::new();

    // 1. Fetch public RSA blind mint key
    let pk_resp: Value = http
        .get(format!("{base}/v1/credits/blind-pubkey"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let pubkey: BlindMintPublicKey =
        serde_json::from_value(pk_resp["public_key"].clone()).unwrap();
    let n = BigUint::parse_bytes(pubkey.n_hex.as_bytes(), 16).unwrap();
    let e = BigUint::parse_bytes(pubkey.e_hex.as_bytes(), 16).unwrap();

    // 2. Client locally blinds a fresh secret token_id (mint never sees token_id!)
    let token_id = [0x9Cu8; 32];
    let m = fdh_hash_token(&token_id, pubkey.denomination_tokens, &n, pubkey.modulus_bytes);
    let r = BigUint::from(123_456_789_101_112_131u128);
    let r_inv = mod_inverse(&r, &n).unwrap();
    let blinded = (&m * r.modpow(&e, &n)) % &n;
    let blinded_hex = hex::encode(blinded.to_bytes_be());

    // 3. Mint signs blinded message using prepaid Bearer auth
    let mint_resp: Value = http
        .post(format!("{base}/v1/credits/blind-mint"))
        .header("Authorization", "Bearer mint-admin-key")
        .json(&json!({ "blinded_message_hex": blinded_hex }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let s_prime_hex = mint_resp["blind_signature_hex"].as_str().unwrap();
    let s_prime = BigUint::parse_bytes(s_prime_hex.as_bytes(), 16).unwrap();
    let s = (&s_prime * &r_inv) % &n;

    let unblinded = UnblindedCreditToken {
        token_id_hex: hex::encode(token_id),
        signature_hex: hex::encode(s.to_bytes_be()),
        denomination_tokens: pubkey.denomination_tokens,
    };
    let hdr_val = base64::engine::general_purpose::STANDARD
        .encode(serde_json::to_vec(&unblinded).unwrap());

    // 4. Redeem unlinkable token on /v1/chat/completions WITHOUT any Authorization / API key!
    let chat_ok = http
        .post(format!("{base}/v1/chat/completions"))
        .header("X-Dauntless-Blind-Credit", &hdr_val)
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Unlinkable blind credit call"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(chat_ok.status(), 200);

    // 5. Replaying the same blind credit token MUST return 402 Payment Required (double-spend blocked!)
    let replay = http
        .post(format!("{base}/v1/chat/completions"))
        .header("X-Dauntless-Blind-Credit", &hdr_val)
        .json(&json!({
            "model": "unbound-35b-q4_k_m",
            "messages": [{"role": "user", "content": "Replay attempt"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(replay.status(), 402);

    // 6. Batch-settle operator payout and verify exact accounting conservation!
    let settle: Value = http
        .post(format!("{base}/v1/credits/blind-settle"))
        .json(&json!({ "operator_id": node_kp.pubkey().to_string() }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(settle["settled_now_tokens"], pubkey.denomination_tokens);
    assert_eq!(settle["accounting"]["conservation_ok"], true);
    assert_eq!(settle["accounting"]["spent_nullifiers_count"], 1);
    assert_eq!(settle["accounting"]["unredeemed_supply_tokens"], 0);
}
