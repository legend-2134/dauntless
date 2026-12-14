use litesvm::LiteSVM;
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
use std::path::PathBuf;
use unbound_common::onchain::{
    decode_reflex_logits, eval_reflex_bitnet, ReflexWeightsHeader, CANONICAL_BURN_VAULT,
    CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY, CANONICAL_TREASURY,
    IX_REFLEX_FREEZE, IX_REFLEX_INFER_SYNC, IX_REFLEX_INIT, IX_REFLEX_WRITE_CHUNK,
    L1_THRESH_OFFSET, L1_WEIGHTS_OFFSET, L2_THRESH_OFFSET, L2_WEIGHTS_OFFSET, L3_BIASES_OFFSET,
    L3_SCALES_OFFSET, L3_WEIGHTS_OFFSET, REFLEX_H1_DIM, REFLEX_H2_DIM, REFLEX_IN_DIM,
    REFLEX_OUT_DIM, REFLEX_PDA_SIZE, REFLEX_SEED_PREFIX, REFLEX_WEIGHTS_BLOB_SIZE,
};
use unbound_common::{
    ManifestState, MANIFEST_SEED_PREFIX, MANIFEST_SIZE, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE,
};

fn deploy_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/deploy")
}

fn build_txv1(
    payer: &Keypair,
    ix: Instruction,
    bh: solana_hash::Hash,
    cu_limit: u32,
) -> (VersionedTransaction, Vec<u8>) {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(256_000);
    let msg = V1Message::try_compile_with_config(&payer.pubkey(), &[ix], bh, config).unwrap();
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[payer]).unwrap();
    let wire = wincode::serialize(&tx).unwrap();
    assert_eq!(wire[0], TXV1_PREFIX_BYTE);
    assert!(wire.len() <= TXV1_MAX_SIZE);
    (tx, wire)
}

fn build_deterministic_weights() -> Vec<u8> {
    let mut blob = vec![0u8; REFLEX_WEIGHTS_BLOB_SIZE];
    let mut state: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for n in 0..REFLEX_H1_DIM {
        let base = L1_WEIGHTS_OFFSET + n * 64;
        for w in 0..4 {
            let p = next_u64();
            let q = next_u64() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
        let t = ((next_u64() % 10) as i16).to_le_bytes();
        blob[L1_THRESH_OFFSET + n * 2..L1_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&t);
    }
    for n in 0..REFLEX_H2_DIM {
        let base = L2_WEIGHTS_OFFSET + n * 128;
        for w in 0..8 {
            let p = next_u64();
            let q = next_u64() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 64 + w * 8..base + 64 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
        let t = ((next_u64() % 14) as i16).to_le_bytes();
        blob[L2_THRESH_OFFSET + n * 2..L2_THRESH_OFFSET + n * 2 + 2].copy_from_slice(&t);
    }
    for k in 0..REFLEX_OUT_DIM {
        let base = L3_WEIGHTS_OFFSET + k * 64;
        for w in 0..4 {
            let p = next_u64();
            let q = next_u64() & !p;
            blob[base + w * 8..base + w * 8 + 8].copy_from_slice(&p.to_le_bytes());
            blob[base + 32 + w * 8..base + 32 + w * 8 + 8].copy_from_slice(&q.to_le_bytes());
        }
        let scale: i32 = 10 + k as i32;
        let bias: i32 = -15 + (k as i32) * 7;
        blob[L3_SCALES_OFFSET + k * 4..L3_SCALES_OFFSET + k * 4 + 4]
            .copy_from_slice(&scale.to_le_bytes());
        blob[L3_BIASES_OFFSET + k * 4..L3_BIASES_OFFSET + k * 4 + 4]
            .copy_from_slice(&bias.to_le_bytes());
    }
    blob
}

fn build_txv1_unsigned(
    payer: &Address,
    ix: Instruction,
    bh: solana_hash::Hash,
    cu_limit: u32,
) -> (VersionedTransaction, Vec<u8>) {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(256_000);
    let msg = V1Message::try_compile_with_config(payer, &[ix], bh, config).unwrap();
    let num_sigs = msg.header.num_required_signatures as usize;
    let tx = VersionedTransaction {
        signatures: vec![Default::default(); num_sigs],
        message: VersionedMessage::V1(msg),
    };
    let wire = wincode::serialize(&tx).unwrap();
    assert_eq!(wire[0], TXV1_PREFIX_BYTE);
    assert!(wire.len() <= TXV1_MAX_SIZE);
    (tx, wire)
}

#[test]
fn m8_2_reflex_upload_18_txv1_chunks_freeze_and_infer_sync_direct_plus_cpi() {
    let mut svm = LiteSVM::new().with_sigverify(false);
    let reflex_prog_id = Address::new_unique();
    let defi_caller_id = Address::new_unique();
    let manifest_prog_id = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);

    let reflex_so = std::fs::read(deploy_dir().join("unbound_reflex_prog.so"))
        .expect("compile unbound_reflex_prog.so with cargo build-sbf --arch v3");
    let defi_so = std::fs::read(deploy_dir().join("mock_defi_caller.so"))
        .expect("compile mock_defi_caller.so with cargo build-sbf --arch v3");
    svm.add_program(reflex_prog_id, &reflex_so).unwrap();
    svm.add_program(defi_caller_id, &defi_so).unwrap();

    let authority = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    let attacker = Keypair::new();
    let caller = Keypair::new();
    let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);
    let treasury = Address::new_from_array(CANONICAL_TREASURY);
    svm.airdrop(&authority, 20_000_000_000).unwrap();
    svm.airdrop(&attacker.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&caller.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&burn_vault, 1_000_000).unwrap();

    // Seed canonical frozen parent ManifestPDA derived from CANONICAL_MANIFEST_PROGRAM_ID
    let model_id: u16 = 1;
    let (manifest_pda, manifest_bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &manifest_prog_id,
    );
    let manifest =
        ManifestState::new_frozen(model_id, manifest_bump, 72, 280_000, 100, 172, [0xAA; 32], [0xBB; 32]);
    svm.set_account(
        manifest_pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE),
            data: manifest.to_bytes().to_vec(),
            owner: manifest_prog_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    // 1. 0x00 InitReflexPda (creates fresh PDA via pinocchio-system CreateAccount CPI!)
    let (reflex_pda, bump) = Address::find_program_address(
        &[REFLEX_SEED_PREFIX, &model_id.to_le_bytes()],
        &reflex_prog_id,
    );
    let system_prog = Address::new_from_array([0u8; 32]);
    let distill_sha = [0xCCu8; 32];
    let toll_lamports: u64 = 0; // direct & CPI no-toll test first

    let mut init_data = Vec::with_capacity(76);
    init_data.push(IX_REFLEX_INIT);
    init_data.extend_from_slice(&model_id.to_le_bytes());
    init_data.push(bump);
    init_data.extend_from_slice(&distill_sha);
    init_data.extend_from_slice(manifest_prog_id.as_ref());
    init_data.extend_from_slice(&toll_lamports.to_le_bytes());

    // SECURITY REJECTION 1: Unauthorized signer trying to squat ReflexWeightsPDA MUST FAIL!
    let unauth_init_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new(attacker.pubkey(), true),
            AccountMeta::new(reflex_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: init_data.clone(),
    };
    let (tx_unauth, _) = build_txv1(&attacker, unauth_init_ix, svm.latest_blockhash(), 50_000);
    assert!(
        svm.send_transaction(tx_unauth).is_err(),
        "unauthorized signer MUST NOT be able to init ReflexWeightsPDA"
    );

    // SECURITY REJECTION 2: Fake/untrusted manifest_program_id in instruction data MUST FAIL!
    let fake_manifest_prog = Address::new_unique();
    let fake_manifest_pda = Address::new_unique();
    svm.set_account(
        fake_manifest_pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE),
            data: manifest.to_bytes().to_vec(),
            owner: fake_manifest_prog,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();
    let mut bad_prog_data = init_data.clone();
    bad_prog_data[36..68].copy_from_slice(fake_manifest_prog.as_ref());
    let bad_prog_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new(authority, true),
            AccountMeta::new(reflex_pda, false),
            AccountMeta::new_readonly(fake_manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: bad_prog_data,
    };
    let (tx_bad_prog, _) = build_txv1_unsigned(&authority, bad_prog_ix, svm.latest_blockhash(), 50_000);
    assert!(
        svm.send_transaction(tx_bad_prog).is_err(),
        "spoofed manifest_program_id MUST be rejected"
    );

    let init_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new(authority, true),
            AccountMeta::new(reflex_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: init_data,
    };
    let (tx_init, _) = build_txv1_unsigned(&authority, init_ix, svm.latest_blockhash(), 50_000);
    svm.send_transaction(tx_init).expect("InitReflexPda by authorized authority must succeed");

    // 2. Upload 67,648-byte 264,192-parameter ternary weight blob in 18 txv1 chunks (3,880B each)
    let weights_blob = build_deterministic_weights();
    assert_eq!(weights_blob.len(), REFLEX_WEIGHTS_BLOB_SIZE);

    let chunk_size = 3_872usize; // 3-account txv1 wire = 4,093 <= 4,096B; ceil(67,648 / 3,872) = 18 txs
    let mut tx_count = 0usize;
    let mut offset = 0usize;
    while offset < weights_blob.len() {
        let end = (offset + chunk_size).min(weights_blob.len());
        let slice = &weights_blob[offset..end];
        let mut ix_data = Vec::with_capacity(5 + slice.len());
        ix_data.push(IX_REFLEX_WRITE_CHUNK);
        ix_data.extend_from_slice(&(offset as u32).to_le_bytes());
        ix_data.extend_from_slice(slice);

        let ix = Instruction {
            program_id: reflex_prog_id,
            accounts: vec![
                AccountMeta::new_readonly(authority, true),
                AccountMeta::new(reflex_pda, false),
            ],
            data: ix_data,
        };
        let (tx, wire) = build_txv1_unsigned(&authority, ix, svm.latest_blockhash(), 50_000);
        assert!(wire.len() <= 4096);
        svm.send_transaction(tx)
            .unwrap_or_else(|e| panic!("WriteReflexChunk offset={offset} failed: {:?}", e.err));
        offset = end;
        tx_count += 1;
    }
    assert_eq!(tx_count, 18, "67,648B blob / 3,880B chunks = 18 txv1 transactions");

    // 3. 0x02 FreezeReflexPda
    let freeze_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(authority, true),
            AccountMeta::new(reflex_pda, false),
        ],
        data: vec![IX_REFLEX_FREEZE],
    };
    let (tx_freeze, _) = build_txv1_unsigned(&authority, freeze_ix, svm.latest_blockhash(), 20_000);
    svm.send_transaction(tx_freeze).expect("FreezeReflexPda must succeed");

    let pda_acct = svm.get_account(&reflex_pda).unwrap();
    assert_eq!(pda_acct.data.len(), REFLEX_PDA_SIZE);
    let hdr = ReflexWeightsHeader::from_bytes(&pda_acct.data).unwrap();
    assert!(hdr.is_frozen());
    assert_eq!(hdr.uploaded_bytes() as usize, REFLEX_WEIGHTS_BLOB_SIZE);

    // Build deterministic 256-feature i8 vector and compute host ground-truth logits
    let mut features = [0i8; REFLEX_IN_DIM];
    for (i, f) in features.iter_mut().enumerate() {
        *f = (((i as i32 * 41 + 19) % 240) - 120) as i8;
    }
    let expected_logits = eval_reflex_bitnet(&weights_blob, &features).unwrap();

    let mut infer_data = Vec::with_capacity(1 + REFLEX_IN_DIM);
    infer_data.push(IX_REFLEX_INFER_SYNC);
    for &f in &features {
        infer_data.push(f as u8);
    }

    // 4. Direct synchronous InferSync execution inside sBPFv3 VM
    let direct_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![AccountMeta::new_readonly(reflex_pda, false)],
        data: infer_data.clone(),
    };
    let (tx_direct, _) = build_txv1_unsigned(&authority, direct_ix, svm.latest_blockhash(), 450_000);
    let meta_direct = svm
        .send_transaction(tx_direct)
        .expect("Direct sBPFv3 InferSync must succeed");
    println!(
        "[M8.2] Direct sBPFv3 264,192-param Ternary Reflex InferSync CUs = {}",
        meta_direct.compute_units_consumed
    );
    assert!(
        meta_direct.compute_units_consumed < 450_000,
        "InferSync exceeded 450,000 CU hard cap: {}",
        meta_direct.compute_units_consumed
    );
    let direct_logits = decode_reflex_logits(&meta_direct.return_data.data).unwrap();
    assert_eq!(
        direct_logits, expected_logits,
        "sBPFv3 VM logits must match host Rust bit-for-bit!"
    );

    // 5. Cross-program CPI via Mock DeFi Caller reading `get_return_data()` in the same tx!
    let defi_output_acc = Address::new_unique();
    svm.set_account(
        defi_output_acc,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(64),
            data: vec![0u8; 64],
            owner: defi_caller_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    let cpi_ix = Instruction {
        program_id: defi_caller_id,
        accounts: vec![
            AccountMeta::new_readonly(reflex_prog_id, false),
            AccountMeta::new_readonly(reflex_pda, false),
            AccountMeta::new(defi_output_acc, false),
        ],
        data: infer_data.clone(),
    };
    let (tx_cpi, _) = build_txv1_unsigned(&authority, cpi_ix, svm.latest_blockhash(), 450_000);
    let meta_cpi = svm
        .send_transaction(tx_cpi)
        .expect("Mock DeFi Caller CPI -> InferSync -> get_return_data must succeed");
    println!(
        "[M8.2] Cross-Program DeFi CPI -> Reflex InferSync CUs = {} | logits = {:?}",
        meta_cpi.compute_units_consumed, expected_logits
    );
    assert!(meta_cpi.compute_units_consumed < 450_000);

    let out_acct = svm.get_account(&defi_output_acc).unwrap();
    let cpi_logits = decode_reflex_logits(&out_acct.data[0..32]).unwrap();
    assert_eq!(cpi_logits, expected_logits);

    // 6. SECURITY TEST (Flaw #2): Enforced 50/50 canonical BurnVault + Treasury toll split on InferSync!
    let paid_toll: u64 = 200_000;
    let mut paid_acct = svm.get_account(&reflex_pda).unwrap();
    paid_acct.data[112..120].copy_from_slice(&paid_toll.to_le_bytes());
    svm.set_account(reflex_pda, paid_acct).unwrap();

    // 6a. Spoofed burn_vault MUST fail!
    let spoof_burn_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(reflex_pda, false),
            AccountMeta::new(caller.pubkey(), true),
            AccountMeta::new(attacker.pubkey(), false), // spoofed burn_vault!
            AccountMeta::new(treasury, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: infer_data.clone(),
    };
    let (tx_sb, _) = build_txv1(&caller, spoof_burn_ix, svm.latest_blockhash(), 450_000);
    assert!(
        svm.send_transaction(tx_sb).is_err(),
        "spoofed burn_vault in InferSync MUST be rejected"
    );

    // 6b. Spoofed treasury MUST fail!
    let spoof_treasury_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(reflex_pda, false),
            AccountMeta::new(caller.pubkey(), true),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(attacker.pubkey(), false), // spoofed treasury!
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: infer_data.clone(),
    };
    let (tx_st, _) = build_txv1(&caller, spoof_treasury_ix, svm.latest_blockhash(), 450_000);
    assert!(
        svm.send_transaction(tx_st).is_err(),
        "spoofed treasury in InferSync MUST be rejected"
    );

    // 6b-2. Passing authority as non-signer to bypass toll MUST fail!
    let spoof_auth_nonsigner_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(reflex_pda, false),
            AccountMeta::new_readonly(authority, false), // NOT a signer!
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(treasury, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: infer_data.clone(),
    };
    let (tx_ns, _) = build_txv1(
        &caller,
        spoof_auth_nonsigner_ix,
        svm.latest_blockhash(),
        450_000,
    );
    assert!(
        svm.send_transaction(tx_ns).is_err(),
        "non-signer authority bypass on paid InferSync MUST be rejected"
    );

    // 6c. Valid canonical BurnVault + canonical Treasury -> exact 50/50 split!
    let burn_before = svm.get_account(&burn_vault).unwrap().lamports;
    let treas_before = svm.get_account(&treasury).unwrap().lamports;
    let valid_toll_ix = Instruction {
        program_id: reflex_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(reflex_pda, false),
            AccountMeta::new(caller.pubkey(), true),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(treasury, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: infer_data,
    };
    let (tx_vt, _) = build_txv1(&caller, valid_toll_ix, svm.latest_blockhash(), 450_000);
    svm.send_transaction(tx_vt)
        .expect("InferSync with canonical BurnVault + Treasury must succeed");
    assert_eq!(
        svm.get_account(&burn_vault).unwrap().lamports - burn_before,
        paid_toll / 2
    );
    assert_eq!(
        svm.get_account(&treasury).unwrap().lamports - treas_before,
        paid_toll - paid_toll / 2
    );
}
