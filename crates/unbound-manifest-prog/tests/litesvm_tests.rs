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
use unbound_common::onchain::CANONICAL_PROTOCOL_AUTHORITY;
use unbound_common::{
    encode_inscribe_chunk_ix, FinalizeManifestPayload, ManifestState, DEFAULT_COMPUTE_UNIT_LIMIT,
    DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT, MANIFEST_SEED_PREFIX, MANIFEST_SIZE,
    MAX_CHUNK_PAYLOAD, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE,
};

fn sbf_so_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let candidates = [
        workspace_root.join("target/deploy/unbound_manifest_prog.so"),
        manifest_dir.join("target/deploy/unbound_manifest_prog.so"),
    ];
    for path in &candidates {
        if path.exists() {
            return path.clone();
        }
    }
    panic!(
        "unbound_manifest_prog.so not found in {:?}; run `cargo build-sbf` first",
        candidates
    );
}

fn setup_svm() -> (LiteSVM, Address, Keypair, Address) {
    let mut svm = LiteSVM::new().with_sigverify(false);
    let program_id = Address::new_unique();
    let so_bytes = std::fs::read(sbf_so_path()).expect("read compiled SBF .so");
    svm.add_program(program_id, &so_bytes)
        .expect("deploy unbound-manifest-prog to LiteSVM");

    let payer = Keypair::new();
    let admin = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    svm.airdrop(&payer.pubkey(), 10_000_000_000)
        .expect("airdrop payer");
    svm.airdrop(&admin, 10_000_000_000)
        .expect("airdrop canonical protocol authority");
    (svm, program_id, payer, admin)
}

fn build_txv1_unsigned_admin(
    fee_payer: &Address,
    ix: Instruction,
    recent_blockhash: solana_hash::Hash,
    cu_limit: u32,
    loaded_data_limit: u32,
) -> VersionedTransaction {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(loaded_data_limit);
    let msg = V1Message::try_compile_with_config(fee_payer, &[ix], recent_blockhash, config)
        .expect("compile v1 message");
    let num_sigs = msg.header.num_required_signatures as usize;
    VersionedTransaction {
        signatures: vec![Default::default(); num_sigs],
        message: VersionedMessage::V1(msg),
    }
}

fn build_txv1(
    payer: &Keypair,
    ix: Instruction,
    recent_blockhash: solana_hash::Hash,
    cu_limit: u32,
    loaded_data_limit: u32,
) -> (VersionedTransaction, Vec<u8>) {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(loaded_data_limit);
    let msg = V1Message::try_compile_with_config(&payer.pubkey(), &[ix], recent_blockhash, config)
        .expect("compile v1 message");
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[payer])
        .expect("sign txv1");
    let wire = wincode::serialize(&tx).expect("wincode serialize txv1");
    assert_eq!(
        wire[0], TXV1_PREFIX_BYTE,
        "txv1 byte 0 MUST equal 0x81 (129)"
    );
    assert!(
        wire.len() <= TXV1_MAX_SIZE,
        "txv1 wire size {} exceeds 4096 bytes",
        wire.len()
    );
    // Roundtrip wincode deserialization check
    let decoded: VersionedTransaction =
        wincode::deserialize(&wire).expect("wincode deserialize txv1");
    assert_eq!(decoded, tx);
    (tx, wire)
}

#[test]
fn inscribe_chunk_txv1_under_400_cu_cap_and_sub_150_cu_actual() {
    let (mut svm, program_id, payer, _admin) = setup_svm();

    let payload = vec![0xABu8; MAX_CHUNK_PAYLOAD];
    let ix_data = encode_inscribe_chunk_ix(1, 0, &payload).unwrap();
    let ix = Instruction {
        program_id,
        accounts: vec![], // ZERO instruction accounts -> zero write-lock contention!
        data: ix_data,
    };

    assert_eq!(DEFAULT_COMPUTE_UNIT_LIMIT, 96);
    let (tx, wire) = build_txv1(
        &payer,
        ix,
        svm.latest_blockhash(),
        DEFAULT_COMPUTE_UNIT_LIMIT,
        DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT,
    );

    println!(
        "[M1/M7] txv1 full 3904B chunk wire_len={} bytes (prefix=0x{:02x}, cu_limit={})",
        wire.len(),
        wire[0],
        DEFAULT_COMPUTE_UNIT_LIMIT
    );
    assert_eq!(wire[0], 0x81);
    assert_eq!(wire.len(), 4093);

    let meta = svm
        .send_transaction(tx)
        .expect("txv1 0x00 InscribeChunk must succeed under 96 CU cap");
    println!(
        "[M1/M7] 0x00 InscribeChunk compute_units_consumed = {} (cap = {})",
        meta.compute_units_consumed, DEFAULT_COMPUTE_UNIT_LIMIT
    );
    assert!(
        meta.compute_units_consumed < 96,
        "expected < 96 CUs for 0x00 fast path, got {}",
        meta.compute_units_consumed
    );
}

#[test]
fn finalize_manifest_pda_freezes_permanently_and_rejects_remutation() {
    let (mut svm, program_id, payer, admin) = setup_svm();

    let model_id: u16 = 42;
    let (pda, bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &program_id,
    );

    // Pre-allocate rent-exempt 112-byte PDA owned by program_id.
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
    .expect("set pre-allocated manifest PDA");

    let merkle_root = [0x11u8; 32];
    let gguf_sha256 = [0x22u8; 32];
    let cloak_key = [0x77u8; 32];
    let finalize = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks: 64,
        archive_bytes: 245_000,
        start_slot: 100,
        end_slot: 120,
        merkle_root,
        gguf_sha256,
        cloak_key,
    };

    // Unauthorized random signer attempting to squat/finalize ManifestPDA MUST fail!
    let unauth_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(payer.pubkey(), true),
            AccountMeta::new(pda, false),
        ],
        data: finalize.encode().to_vec(),
    };
    let (tx_unauth, _) = build_txv1(&payer, unauth_ix, svm.latest_blockhash(), 10_000, 65_536);
    assert!(
        svm.send_transaction(tx_unauth).is_err(),
        "unauthorized signer MUST NOT be able to finalize or squat a ManifestPDA slot"
    );

    let ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(admin, true),
            AccountMeta::new(pda, false),
        ],
        data: finalize.encode().to_vec(),
    };

    let tx = build_txv1_unsigned_admin(&admin, ix.clone(), svm.latest_blockhash(), 10_000, 65_536);
    let meta = svm
        .send_transaction(tx)
        .expect("0x01 FinalizeManifest by authorized protocol authority must succeed");
    println!(
        "[M1] 0x01 FinalizeManifest compute_units_consumed = {}",
        meta.compute_units_consumed
    );

    let acct = svm.get_account(&pda).expect("manifest PDA must exist");
    let state = ManifestState::from_bytes(&acct.data).expect("zero-copy decode ManifestState");
    assert_eq!(state.model_id(), model_id);
    assert!(state.is_frozen());
    assert_eq!(state.bump(), bump);
    assert_eq!(state.total_chunks(), 64);
    assert_eq!(state.archive_bytes(), 245_000);
    assert_eq!(state.start_slot(), 100);
    assert_eq!(state.end_slot(), 120);
    assert_eq!(state.merkle_root(), merkle_root);
    assert_eq!(state.gguf_sha256(), gguf_sha256);
    assert_eq!(state.cloak_key(), cloak_key);

    // Attempt second finalization with mutated merkle_root -> MUST fail with Immutable!
    let mut mutated = finalize;
    mutated.merkle_root = [0xFFu8; 32];
    let ix2 = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(admin, true),
            AccountMeta::new(pda, false),
        ],
        data: mutated.encode().to_vec(),
    };
    let tx2 = build_txv1_unsigned_admin(&admin, ix2, svm.latest_blockhash(), 10_000, 65_536);
    let err = svm
        .send_transaction(tx2)
        .expect_err("re-finalizing frozen PDA must be rejected");
    println!("[M1] Re-finalization correctly rejected: {:?}", err.err);

    // Verify on-chain state is untouched
    let acct_after = svm.get_account(&pda).unwrap();
    let state_after = ManifestState::from_bytes(&acct_after.data).unwrap();
    assert_eq!(state_after.merkle_root(), merkle_root);
}

#[test]
fn rejects_wrong_owner_and_malformed_or_oversized_calldata() {
    let (mut svm, program_id, payer, admin) = setup_svm();

    // 1. Wrong owner on FinalizeManifest
    let model_id: u16 = 9;
    let (pda, bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &program_id,
    );
    let wrong_owner = Address::new_unique();
    svm.set_account(
        pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE),
            data: vec![0u8; MANIFEST_SIZE],
            owner: wrong_owner,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();
    let finalize = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks: 10,
        archive_bytes: 10_000,
        start_slot: 1,
        end_slot: 2,
        merkle_root: [0x33; 32],
        gguf_sha256: [0x44; 32],
        cloak_key: [0u8; 32],
    };
    let wrong_owner_ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new_readonly(admin, true),
            AccountMeta::new(pda, false),
        ],
        data: finalize.encode().to_vec(),
    };
    let tx_wo = build_txv1_unsigned_admin(&admin, wrong_owner_ix, svm.latest_blockhash(), 10_000, 65_536);
    assert!(
        svm.send_transaction(tx_wo).is_err(),
        "wrong owner must be rejected"
    );

    // 2. Oversized 0x00 chunk calldata (3905 bytes payload -> 3912 bytes total > 3911 limit)
    let mut oversized = vec![0x00u8; 7 + MAX_CHUNK_PAYLOAD + 1];
    oversized[1..3].copy_from_slice(&1u16.to_le_bytes());
    let oversized_ix = Instruction {
        program_id,
        accounts: vec![],
        data: oversized,
    };
    let (tx_over, _) = build_txv1(
        &payer,
        oversized_ix,
        svm.latest_blockhash(),
        DEFAULT_COMPUTE_UNIT_LIMIT,
        DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT,
    );
    assert!(
        svm.send_transaction(tx_over).is_err(),
        "oversized 0x00 payload must be rejected"
    );

    // 3. Empty payload 0x00 (only 7-byte header, 0 payload bytes)
    let empty_chunk_ix = Instruction {
        program_id,
        accounts: vec![],
        data: vec![0x00, 1, 0, 0, 0, 0, 0],
    };
    let (tx_empty, _) = build_txv1(
        &payer,
        empty_chunk_ix,
        svm.latest_blockhash(),
        DEFAULT_COMPUTE_UNIT_LIMIT,
        DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT,
    );
    assert!(
        svm.send_transaction(tx_empty).is_err(),
        "empty chunk payload must be rejected"
    );

    // 4. Unknown instruction tag 0x99
    let bad_tag_ix = Instruction {
        program_id,
        accounts: vec![],
        data: vec![0x99, 1, 2, 3],
    };
    let (tx_bad, _) = build_txv1(
        &payer,
        bad_tag_ix,
        svm.latest_blockhash(),
        DEFAULT_COMPUTE_UNIT_LIMIT,
        DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT,
    );
    assert!(
        svm.send_transaction(tx_bad).is_err(),
        "unknown tag must be rejected"
    );

    // 5. Extra account passed to 0x00 chunk (must be rejected to enforce zero write-lock)
    let extra_acc_ix = Instruction {
        program_id,
        accounts: vec![AccountMeta::new_readonly(pda, false)],
        data: encode_inscribe_chunk_ix(1, 0, b"hello").unwrap(),
    };
    let (tx_extra, _) = build_txv1(
        &payer,
        extra_acc_ix,
        svm.latest_blockhash(),
        DEFAULT_COMPUTE_UNIT_LIMIT,
        DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT,
    );
    assert!(
        svm.send_transaction(tx_extra).is_err(),
        "0x00 with non-empty accounts must be rejected"
    );
}

#[test]
fn finalize_manifest_auto_creates_fresh_pda_via_cpi_for_live_devnet() {
    let (mut svm, program_id, _payer, admin) = setup_svm();
    let model_id: u16 = 77;
    let (pda, bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &program_id,
    );
    assert!(svm.get_account(&pda).is_none());

    let finalize = FinalizeManifestPayload {
        model_id,
        bump,
        total_chunks: 64,
        archive_bytes: 249_856,
        start_slot: 500,
        end_slot: 520,
        merkle_root: [0x55; 32],
        gguf_sha256: [0x66; 32],
        cloak_key: [0x99; 32],
    };
    let system_prog = Address::new_from_array([0u8; 32]);
    let ix = Instruction {
        program_id,
        accounts: vec![
            AccountMeta::new(admin, true),
            AccountMeta::new(pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: finalize.encode().to_vec(),
    };
    let tx = build_txv1_unsigned_admin(&admin, ix, svm.latest_blockhash(), 20_000, 65_536);
    let meta = svm
        .send_transaction(tx)
        .expect("fresh PDA auto-creation via CPI must succeed");
    println!(
        "[M7] 0x01 FinalizeManifest (fresh PDA CPI CreateAccount) CUs = {}",
        meta.compute_units_consumed
    );

    let acct = svm.get_account(&pda).expect("PDA created on-chain");
    assert_eq!(acct.owner, program_id);
    assert_eq!(acct.data.len(), MANIFEST_SIZE);
    let state = ManifestState::from_bytes(&acct.data).unwrap();
    assert!(state.is_frozen());
    assert_eq!(state.model_id(), model_id);
    assert_eq!(state.gguf_sha256(), [0x66; 32]);
    assert_eq!(state.cloak_key(), [0x99; 32]);
}

#[test]
fn m10_opsec_zero_string_scan_across_all_sbpfv3_binaries() {
    let deploy_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/deploy");

    let forbidden = [
        "unbound",
        "dauntless",
        "qwen",
        "gguf",
        "reflex",
        "enclave",
        "obliterat",
        "propamm",
        "brain",
        "jupiter",
    ];
    let binaries = [
        "unbound_manifest_prog.so",
        "unbound_reflex_prog.so",
        "unbound_oracle_prog.so",
        "unbound_propamm_prog.so",
        "unbound_vminfer_prog.so",
    ];
    for bin in binaries {
        let path = deploy_dir.join(bin);
        let raw = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("missing sBPFv3 binary {:?}: {e}", path));
        let lower: Vec<u8> = raw.iter().map(|b| b.to_ascii_lowercase()).collect();
        for needle in forbidden {
            let nbytes = needle.as_bytes();
            let found = lower.windows(nbytes.len()).any(|w| w == nbytes);
            assert!(
                !found,
                "OPSEC VIOLATION: binary {:?} contains forbidden ASCII substring {:?}",
                path, needle
            );
        }
        println!("[M10] OpSec zero-string binary scan CLEAN: {} ({} bytes)", bin, raw.len());
    }
}
