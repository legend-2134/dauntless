use anyhow::Result;
use litesvm::LiteSVM;
use rand::RngCore;
use solana_account::Account;
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signature::Signature;
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use unbound_blaster::transport::{BoxFuture, TxStatus, TxTransport};
use unbound_blaster::{
    compile_chunk_txv1, derive_ephemeral_wallets, derive_manifest_pda, fund_ephemeral_wallets,
    run_blast, send_finalize_manifest, sweep_ephemeral_wallets, BlasterConfig, CompletedBitmap,
};
use unbound_common::onchain::CANONICAL_PROTOCOL_AUTHORITY;
use unbound_common::{
    decode_inscribe_chunk_ix, pack_gguf_to_archive, split_and_cloak_chunks,
    uncloak_chunks_in_place, unpack_archive_to_gguf, FinalizeManifestPayload, ManifestState,
    MerkleTree, ARCHIVE_MAGIC, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,
    MANIFEST_SIZE, MAX_CHUNK_PAYLOAD, TXV1_PREFIX_BYTE,
};

fn sbf_so_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    workspace_root.join("target/deploy/unbound_manifest_prog.so")
}

/// Builds a large synthetic GGUF whose compressed `UNB1` archive spans at least 64 chunks (~250 KB).
fn build_64_chunk_synthetic_gguf() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());

    // Random weights are incompressible so ~256 KB raw => ~65+ chunks of 3,904B!
    let specs: &[(&str, &[u64], u32)] = &[
        ("blk.0.attn_q.weight", &[256, 1024], GGML_TYPE_Q4_K), // 147,456 B
        ("blk.0.ffn_down.weight", &[256, 512], GGML_TYPE_Q6_K), // 107,520 B
        ("blk.0.attn_norm.weight", &[4096], GGML_TYPE_F32),     // 16,384 B
        ("blk.0.ffn_norm.weight", &[4096], GGML_TYPE_BF16),     // 8,192 B
    ];
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes()); // 1 KV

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

struct LiteSvmState {
    svm: LiteSVM,
    slot: u64,
    confirmed: HashMap<Signature, u64>,
    inscribed_wire_txs: Vec<Vec<u8>>,
    drop_chunks_once: HashSet<u32>,
}

struct LiteSvmTransport {
    state: Mutex<LiteSvmState>,
}

impl LiteSvmTransport {
    fn new(svm: LiteSVM, drop_chunks: &[u32]) -> Self {
        Self {
            state: Mutex::new(LiteSvmState {
                svm,
                slot: 1000,
                confirmed: HashMap::new(),
                inscribed_wire_txs: Vec::new(),
                drop_chunks_once: drop_chunks.iter().copied().collect(),
            }),
        }
    }
}

impl TxTransport for LiteSvmTransport {
    fn get_latest_blockhash(&self) -> BoxFuture<'_, Result<Hash>> {
        Box::pin(async move {
            let st = self.state.lock().unwrap();
            Ok(st.svm.latest_blockhash())
        })
    }

    fn get_slot(&self) -> BoxFuture<'_, Result<u64>> {
        Box::pin(async move {
            let st = self.state.lock().unwrap();
            Ok(st.slot)
        })
    }

    fn get_balance(&self, pubkey: &Address) -> BoxFuture<'_, Result<u64>> {
        let pk = *pubkey;
        Box::pin(async move {
            let st = self.state.lock().unwrap();
            Ok(st.svm.get_account(&pk).map(|a| a.lamports).unwrap_or(0))
        })
    }

    fn send_txv1_wire(&self, wire: &[u8]) -> BoxFuture<'_, Result<Signature>> {
        let wire_owned = wire.to_vec();
        Box::pin(async move {
            // Verify wincode txv1 wire format strictly
            assert_eq!(wire_owned[0], TXV1_PREFIX_BYTE);
            assert!(wire_owned.len() <= 4096);
            let tx: VersionedTransaction = wincode::deserialize(&wire_owned)?;
            let sig = tx.signatures[0];

            let mut st = self.state.lock().unwrap();
            // Check if this is a chunk tx we're simulating as dropped on first pass
            if let solana_message::VersionedMessage::V1(ref m) = tx.message {
                if let Some(ix) = m.instructions.first() {
                    if let Ok((_mid, chunk_idx, _payload)) = decode_inscribe_chunk_ix(&ix.data) {
                        if st.drop_chunks_once.remove(&chunk_idx) {
                            // Simulate network drop: return signature as if sent, never confirm!
                            return Ok(sig);
                        }
                    }
                }
            }

            st.svm
                .send_transaction(tx)
                .map_err(|e| anyhow::anyhow!("LiteSVM tx failed: {:?}", e.err))?;
            st.slot += 1;
            let slot = st.slot;
            st.confirmed.insert(sig, slot);
            st.inscribed_wire_txs.push(wire_owned);
            Ok(sig)
        })
    }

    fn get_signature_statuses(&self, sigs: &[Signature]) -> BoxFuture<'_, Result<Vec<TxStatus>>> {
        let list = sigs.to_vec();
        Box::pin(async move {
            let st = self.state.lock().unwrap();
            Ok(list
                .into_iter()
                .map(|s| match st.confirmed.get(&s) {
                    Some(&slot) => TxStatus::Confirmed { slot },
                    None => TxStatus::Pending,
                })
                .collect())
        })
    }

    fn get_leader_schedule_slots(
        &self,
        _validator_pubkey: &Address,
    ) -> BoxFuture<'_, Result<Option<(u64, Vec<u64>)>>> {
        Box::pin(async move { Ok(None) })
    }
}

#[tokio::test]
async fn m3_e2e_64_chunks_16_wallets_drop_restart_finalize_and_sweep() {
    let mut svm = LiteSVM::new().with_sigverify(false);
    let program_id = Address::new_unique();
    let so_bytes = std::fs::read(sbf_so_path()).expect("compiled SBF .so");
    svm.add_program(program_id, &so_bytes).unwrap();

    let master = Keypair::new();
    let protocol_authority = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    svm.airdrop(&master.pubkey(), 50_000_000_000).unwrap();
    svm.airdrop(&protocol_authority, 10_000_000_000).unwrap();

    let model_id: u16 = 7;
    let (pda, bump) = derive_manifest_pda(&program_id, model_id);
    let rent = svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE);
    svm.set_account(
        pda,
        Account {
            lamports: rent,
            data: vec![0u8; MANIFEST_SIZE],
            owner: program_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    // 1. Pack synthetic GGUF into >= 64 ChaCha20-cloaked chunks
    let gguf = build_64_chunk_synthetic_gguf();
    let (archive, gguf_sha256) = pack_gguf_to_archive(&gguf, 32_768, 3).unwrap();
    let mut cloak_key = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut cloak_key);
    let chunks = split_and_cloak_chunks(&archive, MAX_CHUNK_PAYLOAD, &cloak_key);
    assert!(
        chunks.len() >= 64,
        "expected >= 64 chunks, got {}",
        chunks.len()
    );
    assert!(
        !chunks[0].starts_with(&ARCHIVE_MAGIC),
        "cloaked chunk 0 must hide archive magic on wire"
    );
    let merkle_root = MerkleTree::from_chunks(&chunks).unwrap().root();

    // Verify compile_chunk_txv1 exact wire size on a full 3,904B chunk
    let wallets = derive_ephemeral_wallets(&master, 16);
    let sample_compiled = compile_chunk_txv1(
        &wallets[0],
        &program_id,
        model_id,
        0,
        &chunks[0],
        svm.latest_blockhash(),
        None,
    )
    .unwrap();
    assert_eq!(sample_compiled.wire[0], 0x81);
    assert_eq!(sample_compiled.wire.len(), 4093);

    // 2. Fund 16 deterministic ephemeral HD wallets via batched txv1 transfers
    let dropped_chunks = [3u32, 17, 29, 44, 61];
    let transport = Arc::new(LiteSvmTransport::new(svm, &dropped_chunks));
    let fund_sigs = fund_ephemeral_wallets(transport.as_ref(), &master, &wallets, 5_000_000)
        .await
        .unwrap();
    assert_eq!(fund_sigs.len(), 1); // all 16 fit in 1 batched txv1!
    for w in &wallets {
        assert_eq!(transport.get_balance(&w.pubkey()).await.unwrap(), 5_000_000);
    }

    // 3. Simulate first blaster run that crashes BEFORE retrying the 5 dropped chunks!
    let tmp = tempfile::tempdir().unwrap();
    let bitmap_path = tmp.path().join("completed.bitmap");
    {
        let mut bitmap = CompletedBitmap::open_or_create(&bitmap_path, chunks.len() as u32).unwrap();
        let bh = transport.get_latest_blockhash().await.unwrap();
        for (idx, chunk) in chunks.iter().enumerate() {
            let w = &wallets[idx % wallets.len()];
            let compiled =
                compile_chunk_txv1(w, &program_id, model_id, idx as u32, chunk, bh, None).unwrap();
            let sig = transport.send_txv1_wire(&compiled.wire).await.unwrap();
            let st = transport.get_signature_statuses(&[sig]).await.unwrap()[0];
            if matches!(st, TxStatus::Confirmed { .. }) {
                bitmap.mark_completed(idx as u32).unwrap();
            }
        }
        bitmap.flush().unwrap();
        assert_eq!(
            bitmap.missing_indices(),
            dropped_chunks.to_vec(),
            "exactly the 5 dropped chunks must remain missing in mmap bitmap"
        );
    }

    // 4. Restart `run_blast` from `completed.bitmap` -> MUST recover ONLY the 5 missing chunks!
    let mut cfg = BlasterConfig::production(program_id, model_id, bitmap_path.clone());
    cfg.reconcile_interval = Duration::from_millis(5);
    cfg.tx_expiry_timeout = Duration::from_millis(20);
    cfg.blockhash_refresh_interval = Duration::from_millis(20);
    cfg.tps = 10_000.0;

    let report = run_blast(transport.clone(), &wallets, &chunks, &cfg)
        .await
        .unwrap();
    assert_eq!(report.total_chunks, chunks.len() as u32);
    assert_eq!(report.resumed_completed, (chunks.len() - 5) as u32);
    assert_eq!(report.newly_inscribed, 5);
    println!(
        "[M3] Resumed blast: total={}, resumed={}, newly_inscribed={}, slots={}..{}",
        report.total_chunks,
        report.resumed_completed,
        report.newly_inscribed,
        report.start_slot,
        report.end_slot
    );

    // 5a. SECURITY REJECTION (Flaw #4): Unauthorized signer MUST be rejected on FinalizeManifest!
    assert!(
        send_finalize_manifest(
            transport.as_ref(),
            &master,
            &program_id,
            model_id,
            report.total_chunks,
            archive.len() as u64,
            report.start_slot,
            report.end_slot,
            merkle_root,
            gguf_sha256,
            cloak_key,
        )
        .await
        .is_err(),
        "unauthorized signer MUST be rejected on FinalizeManifest"
    );

    // 5b. Finalize & permanently freeze ManifestPDA as CANONICAL_PROTOCOL_AUTHORITY (revealing cloak_key)
    let finalize_payload = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks: report.total_chunks,
        archive_bytes: archive.len() as u64,
        start_slot: report.start_slot,
        end_slot: report.end_slot,
        merkle_root,
        gguf_sha256,
        cloak_key,
    };
    let fin_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(protocol_authority, true),
            AccountMeta::new(pda, false),
            AccountMeta::new_readonly(Address::new_from_array([0u8; 32]), false),
        ],
        data: finalize_payload.encode().to_vec(),
    };
    let bh_fin = transport.get_latest_blockhash().await.unwrap();
    let fin_cfg = TransactionConfig::empty()
        .with_compute_unit_limit(25_000)
        .with_loaded_accounts_data_size_limit(65_536);
    let fin_msg = V1Message::try_compile_with_config(&protocol_authority, &[fin_ix], bh_fin, fin_cfg)
        .unwrap();
    let fin_tx = VersionedTransaction {
        signatures: vec![Signature::default()],
        message: VersionedMessage::V1(fin_msg),
    };
    let fin_wire = wincode::serialize(&fin_tx).unwrap();
    transport.send_txv1_wire(&fin_wire).await.unwrap();

    // Verify on-chain ManifestPDA state
    {
        let st = transport.state.lock().unwrap();
        let acct = st.svm.get_account(&pda).unwrap();
        let manifest = ManifestState::from_bytes(&acct.data).unwrap();
        assert!(manifest.is_frozen());
        assert_eq!(manifest.total_chunks(), chunks.len() as u32);
        assert_eq!(manifest.merkle_root(), merkle_root);
        assert_eq!(manifest.gguf_sha256(), gguf_sha256);
        assert_eq!(manifest.cloak_key(), cloak_key);

        // Verify all chunks reconstructed purely from confirmed wincode txv1 wire + on-chain cloak_key!
        let mut recovered: HashMap<u32, Vec<u8>> = HashMap::new();
        for wire in &st.inscribed_wire_txs {
            let tx: VersionedTransaction = wincode::deserialize(wire).unwrap();
            if let solana_message::VersionedMessage::V1(m) = tx.message {
                if let Some(ix) = m.instructions.first() {
                    if let Ok((mid, cidx, payload)) = decode_inscribe_chunk_ix(&ix.data) {
                        if mid == model_id {
                            recovered.insert(cidx, payload.to_vec());
                        }
                    }
                }
            }
        }
        assert_eq!(recovered.len(), chunks.len());
        let mut ordered: Vec<Vec<u8>> = (0..chunks.len() as u32)
            .map(|i| recovered.remove(&i).unwrap())
            .collect();
        uncloak_chunks_in_place(&mut ordered, &manifest.cloak_key());
        let mut reassembled = Vec::new();
        for c in &ordered {
            reassembled.extend_from_slice(c);
        }
        let (reconstructed_gguf, rec_sha) =
            unpack_archive_to_gguf(&reassembled, Some(&gguf_sha256)).unwrap();
        assert_eq!(rec_sha, gguf_sha256);
        assert_eq!(reconstructed_gguf, gguf);
    }

    // 6. Sweep all 16 ephemeral wallets back to master treasury -> ZERO dust left!
    let master_before_sweep = transport.get_balance(&master.pubkey()).await.unwrap();
    let (reclaimed, swept_count) =
        sweep_ephemeral_wallets(transport.as_ref(), &wallets, &master.pubkey())
            .await
            .unwrap();
    assert_eq!(swept_count, 16);
    assert!(reclaimed > 70_000_000);
    let master_after_sweep = transport.get_balance(&master.pubkey()).await.unwrap();
    assert_eq!(master_after_sweep - master_before_sweep, reclaimed);
    for w in &wallets {
        assert_eq!(
            transport.get_balance(&w.pubkey()).await.unwrap(),
            0,
            "ephemeral wallet must have 0 lamports left after sweep"
        );
    }
    println!(
        "[M3] Swept {} ephemeral wallets cleanly, reclaimed {} lamports (0 dust remaining)",
        swept_count, reclaimed
    );
}
