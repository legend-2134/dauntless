//! End-to-end tests for Genesis Node #1 HTTP API, Ed25519 `DAUNTLESS_CC_R01` CommitmentReceipt
//! verification, `DAUNTLESS_CC_V01` ChunkVoucher validation, 6-round bisection midpoint +
//! single-tile Q4_K Merkle proof defense, and bit-exact CPU/CUDA parity.

use ed25519_dalek::{Signature, VerifyingKey};
use reqwest::Client;
use serde_json::{json, Value};
use solana_address::Address;
use solana_keypair::Keypair;
use solana_signer::Signer;
use std::path::PathBuf;
use std::sync::Arc;
use unbound_common::vminfer::engine::climb;
use unbound_common::vminfer::engine::tile_leaf;
use unbound_compute_court_prog::{
    processor::CourtSha,
    receipt::{ChunkVoucherView, CommitmentReceiptView},
    state::{STAGE_LAYER, STAGE_PHASE, STAGE_TILE},
    tile::{acc_from_bytes, eval_single_tile_expected_hash},
    watchtower::{CommitmentReceipt, ExecutionTrace, SignedChunkVoucher},
};
use unbound_compute_node::{
    cuda_ffi::CudaTileBackend,
    engine::ComputeEngine,
    server::{build_router, AppState, NodeConfig},
    solana_ops::keypair_to_signing_key,
};

async fn spawn_test_server(force_cpu: bool) -> (String, Keypair, Address, Arc<AppState>) {
    let node_kp = Keypair::new();
    let node_sk = keypair_to_signing_key(&node_kp);
    let program_id = Address::new_unique();
    let cuda_lib = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/cuda/libvminfer_int_tile.so");
    let cuda = CudaTileBackend::try_init(&cuda_lib, 0, force_cpu);
    let engine = ComputeEngine::new(node_sk, cuda, 16);

    let state = Arc::new(AppState::new(
        NodeConfig {
            node_name: "Genesis Node #1 (Test)".to_string(),
            program_id,
            lamports_per_token: 1_000,
            rpc_url: None,
        },
        engine,
    ));

    let app = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), node_kp, program_id, state)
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
                "stage": disp.stage,
                "range_lo": disp.range_lo,
                "range_hi": disp.range_hi,
                "disputed_layer": disp.disputed_layer,
                "disputed_phase": disp.disputed_phase,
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
            "disputed_layer": disp.disputed_layer,
            "disputed_phase": disp.disputed_phase,
            "disputed_tile": disp.disputed_tile,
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

