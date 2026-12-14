use axum::{extract::State, routing::post, Json, Router};
use base64::Engine;
use litesvm::LiteSVM;
use rand::RngCore;
use serde_json::{json, Value};
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use unbound_blaster::{
    compile_chunk_txv1, compile_finalize_txv1, derive_ephemeral_wallets, derive_manifest_pda,
};
use unbound_cli::car::{stream_chunks_from_car, write_car_v1_tx_slice};
use unbound_cli::deaddrop::{decrypt_dead_drop_from_txv1_wire, encrypt_to_dead_drop_txv1};
use unbound_cli::reconstruct::reconstruct_and_verify_gguf;
use unbound_cli::rpc_pull::{fetch_manifest_pda, pull_chunks_from_rpc};
use unbound_common::onchain::CANONICAL_PROTOCOL_AUTHORITY;
use unbound_common::{
    pack_gguf_to_archive, split_and_cloak_chunks, x25519_public_from_secret,
    FinalizeManifestPayload, ManifestState, MerkleTree, GGML_TYPE_BF16, GGML_TYPE_F32,
    GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, MANIFEST_SIZE, MAX_CHUNK_PAYLOAD,
};

fn sbf_so_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    workspace_root.join("target/deploy/unbound_manifest_prog.so")
}

fn build_synthetic_64_chunk_gguf() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    let specs: &[(&str, &[u64], u32)] = &[
        ("blk.0.attn_q.weight", &[256, 1024], GGML_TYPE_Q4_K),
        ("blk.0.ffn_down.weight", &[256, 512], GGML_TYPE_Q6_K),
        ("blk.0.attn_norm.weight", &[4096], GGML_TYPE_F32),
        ("blk.0.ffn_norm.weight", &[4096], GGML_TYPE_BF16),
    ];
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    let k = b"general.alignment";
    out.extend_from_slice(&(k.len() as u64).to_le_bytes());
    out.extend_from_slice(k);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&32u32.to_le_bytes());

    let mut rel_offset = 0u64;
    let mut payloads = Vec::new();
    let mut rng = rand::thread_rng();
    for (name, dims, gtype) in specs {
        let elems: u64 = dims.iter().product();
        let (be, bb) = unbound_common::archive::ggml_type_layout(*gtype).unwrap();
        let n_bytes = (elems / be) * bb;
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&gtype.to_le_bytes());
        out.extend_from_slice(&rel_offset.to_le_bytes());

        let mut data = vec![0u8; n_bytes as usize];
        rng.fill_bytes(&mut data);
        payloads.push((rel_offset, data));
        let nxt = rel_offset + n_bytes;
        let rem = nxt % 32;
        rel_offset = if rem == 0 { nxt } else { nxt + (32 - rem) };
    }
    let rem = out.len() % 32;
    if rem != 0 {
        out.resize(out.len() + (32 - rem), 0);
    }
    let data_start = out.len();
    for (rel, data) in payloads {
        let target = data_start + rel as usize;
        if out.len() < target {
            out.resize(target, 0);
        }
        out.extend_from_slice(&data);
    }
    out
}

struct MockRpcState {
    manifest_pda: Address,
    program_id: Address,
    manifest_bytes: Vec<u8>,
    txs: HashMap<String, (u64, Vec<u8>)>, // sig -> (slot, wire_bytes)
    sig_order: Vec<(String, u64)>,
    get_tx_v1_checked: AtomicUsize,
}

async fn mock_rpc_handler(State(st): State<Arc<MockRpcState>>, Json(req): Json<Value>) -> Json<Value> {
    let method = req["method"].as_str().unwrap_or("");
    let params = &req["params"];
    let id = req["id"].clone();

    let result = match method {
        "getAccountInfo" => {
            let addr = params[0].as_str().unwrap_or("");
            if addr == st.manifest_pda.to_string() {
                let b64 = base64::engine::general_purpose::STANDARD.encode(&st.manifest_bytes);
                json!({
                    "context": {"slot": 5000},
                    "value": {
                        "owner": st.program_id.to_string(),
                        "lamports": 1_700_000,
                        "data": [b64, "base64"],
                        "executable": false,
                    }
                })
            } else {
                json!({"context": {"slot": 5000}, "value": null})
            }
        }
        "getSignaturesForAddress" => {
            let list: Vec<Value> = st
                .sig_order
                .iter()
                .map(|(sig, slot)| {
                    json!({
                        "signature": sig,
                        "slot": slot,
                        "err": null,
                    })
                })
                .collect();
            json!(list)
        }
        "getTransaction" => {
            // HARD INVARIANT CHECK: maxSupportedTransactionVersion MUST be JSON integer 1!
            let ver = &params[1]["maxSupportedTransactionVersion"];
            assert!(
                ver.is_u64() && ver.as_u64() == Some(1),
                "HARD INVARIANT VIOLATION: maxSupportedTransactionVersion must be JSON integer 1, got {:?}",
                ver
            );
            assert_eq!(params[1]["encoding"].as_str(), Some("base64"));
            st.get_tx_v1_checked.fetch_add(1, Ordering::Relaxed);

            let sig = params[0].as_str().unwrap_or("");
            if let Some((slot, wire)) = st.txs.get(sig) {
                let b64 = base64::engine::general_purpose::STANDARD.encode(wire);
                json!({
                    "slot": slot,
                    "version": 1,
                    "meta": {"err": null},
                    "transaction": [b64, "base64"]
                })
            } else {
                Value::Null
            }
        }
        other => panic!("unexpected mock RPC method: {other}"),
    };

    Json(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    }))
}

#[tokio::test]
async fn m4_e2e_pull_via_rpc_v1_and_car_stream_plus_deaddrop() {
    // 1. Inscribe 64+ chunk synthetic GGUF on LiteSVM using real compiled SBPF v3 program
    let mut svm = LiteSVM::new().with_sigverify(false);
    let program_id = Address::new_unique();
    let so_bytes = std::fs::read(sbf_so_path()).unwrap();
    svm.add_program(program_id, &so_bytes).unwrap();

    let master = Keypair::new();
    let protocol_authority = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    svm.airdrop(&master.pubkey(), 20_000_000_000).unwrap();
    svm.airdrop(&protocol_authority, 10_000_000_000).unwrap();
    let wallets = derive_ephemeral_wallets(&master, 16);
    for w in &wallets {
        svm.airdrop(&w.pubkey(), 5_000_000).unwrap();
    }

    let model_id: u16 = 3;
    let (pda, bump) = derive_manifest_pda(&program_id, model_id);
    svm.set_account(
        pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE),
            data: vec![0u8; MANIFEST_SIZE],
            owner: program_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    let gguf = build_synthetic_64_chunk_gguf();
    let (archive, gguf_sha256) = pack_gguf_to_archive(&gguf, 32_768, 3).unwrap();
    let mut cloak_key = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut cloak_key);
    let chunks = split_and_cloak_chunks(&archive, MAX_CHUNK_PAYLOAD, &cloak_key);
    assert!(chunks.len() >= 64);
    let merkle_root = MerkleTree::from_chunks(&chunks).unwrap().root();

    let mut txs_map: HashMap<String, (u64, Vec<u8>)> = HashMap::new();
    let mut sig_order: Vec<(String, u64)> = Vec::new();
    let mut wire_list: Vec<Vec<u8>> = Vec::new();
    let start_slot = 2000u64;
    let bh = svm.latest_blockhash();

    for (idx, chunk) in chunks.iter().enumerate() {
        let w = &wallets[idx % wallets.len()];
        let compiled =
            compile_chunk_txv1(w, &program_id, model_id, idx as u32, chunk, bh, None).unwrap();
        svm.send_transaction(compiled.tx).unwrap();
        let slot = start_slot + idx as u64;
        let sig_str = compiled.signature.to_string();
        txs_map.insert(sig_str.clone(), (slot, compiled.wire.clone()));
        sig_order.push((sig_str, slot));
        wire_list.push(compiled.wire);
    }
    let end_slot = start_slot + chunks.len() as u64 - 1;

    let finalize_payload = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks: chunks.len() as u32,
        archive_bytes: archive.len() as u64,
        start_slot,
        end_slot,
        merkle_root,
        gguf_sha256,
        cloak_key,
    };
    // Unauthorized signer must be rejected on FinalizeManifest (Flaw #4)
    let rogue_fin_tx =
        compile_finalize_txv1(&master, &program_id, &pda, &finalize_payload, bh, None).unwrap();
    assert!(
        svm.send_transaction(rogue_fin_tx.tx).is_err(),
        "unauthorized signer MUST be rejected on FinalizeManifest"
    );

    // Authorized CANONICAL_PROTOCOL_AUTHORITY finalizes ManifestPDA cleanly
    let fin_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(protocol_authority, true),
            AccountMeta::new(pda, false),
            AccountMeta::new_readonly(Address::new_from_array([0u8; 32]), false),
        ],
        data: finalize_payload.encode().to_vec(),
    };
    let fin_cfg = TransactionConfig::empty()
        .with_compute_unit_limit(25_000)
        .with_loaded_accounts_data_size_limit(65_536);
    let fin_msg =
        V1Message::try_compile_with_config(&protocol_authority, &[fin_ix], bh, fin_cfg).unwrap();
    let fin_tx = VersionedTransaction {
        signatures: vec![Default::default()],
        message: VersionedMessage::V1(fin_msg),
    };
    svm.send_transaction(fin_tx).unwrap();
    let manifest_account_bytes = svm.get_account(&pda).unwrap().data;

    // 2. Start mock Solana JSON-RPC server enforcing integer maxSupportedTransactionVersion: 1
    let rpc_state = Arc::new(MockRpcState {
        manifest_pda: pda,
        program_id,
        manifest_bytes: manifest_account_bytes.clone(),
        txs: txs_map,
        sig_order,
        get_tx_v1_checked: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/", post(mock_rpc_handler))
        .with_state(rpc_state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let rpc_url = format!("http://{addr}/");

    // 3. Path A: Pull via RPC (`maxSupportedTransactionVersion: 1` integer + wincode)
    let (fetched_manifest, owner) = fetch_manifest_pda(&rpc_url, &pda).await.unwrap();
    assert_eq!(owner, program_id);
    assert!(fetched_manifest.is_frozen());
    let rpc_chunks = pull_chunks_from_rpc(&rpc_url, &owner, &fetched_manifest, 16)
        .await
        .unwrap();
    assert_eq!(
        rpc_state.get_tx_v1_checked.load(Ordering::Relaxed),
        chunks.len()
    );
    let (gguf_from_rpc, sha_rpc) =
        reconstruct_and_verify_gguf(&fetched_manifest, &rpc_chunks).unwrap();
    assert_eq!(sha_rpc, gguf_sha256);
    assert_eq!(gguf_from_rpc, gguf);
    println!(
        "[M4] RPC pull (maxSupportedTransactionVersion: 1): {} chunks verified, bit-exact SHA-256={}",
        chunks.len(),
        hex::encode(sha_rpc)
    );

    // 4. Path B: Pull via offline Project Old Faithful CAR v1 stream
    let mut car_buf = Vec::new();
    write_car_v1_tx_slice(&mut car_buf, &wire_list).unwrap();
    let manifest_offline = *ManifestState::from_bytes(&manifest_account_bytes).unwrap();
    let car_chunks = stream_chunks_from_car(
        Cursor::new(&car_buf),
        Some(&program_id),
        manifest_offline.model_id(),
    )
    .unwrap();
    let (gguf_from_car, sha_car) =
        reconstruct_and_verify_gguf(&manifest_offline, &car_chunks).unwrap();
    assert_eq!(sha_car, gguf_sha256);
    assert_eq!(gguf_from_car, gguf);
    println!(
        "[M4] CAR v1 stream pull: {} bytes CAR -> {} chunks verified, bit-exact SHA-256={}",
        car_buf.len(),
        car_chunks.len(),
        hex::encode(sha_car)
    );

    // 5. X25519 + ChaCha20-Poly1305 dead-drop over txv1 calldata round-trip
    let mut recipient_sec = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut recipient_sec);
    let recipient_pub = x25519_public_from_secret(&recipient_sec);
    let secret_msg = b"cypherpunk dead-drop: sovereign weights anchored on solana L1";

    let dd_tx = encrypt_to_dead_drop_txv1(
        &master,
        &program_id,
        &recipient_pub,
        99,
        secret_msg,
        svm.latest_blockhash(),
    )
    .unwrap();
    // Execute the dead-drop txv1 on LiteSVM too to prove the on-chain program accepts it!
    svm.send_transaction(dd_tx.tx).unwrap();
    let decrypted = decrypt_dead_drop_from_txv1_wire(&dd_tx.wire, &recipient_sec).unwrap();
    assert_eq!(decrypted, secret_msg);
    println!("[M4] X25519 dead-drop txv1 round-trip executed on LiteSVM & decrypted cleanly");

    server.abort();
}
