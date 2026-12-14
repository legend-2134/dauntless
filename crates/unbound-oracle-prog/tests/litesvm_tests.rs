use ed25519_dalek::{Signer as DalekSigner, SigningKey};
use litesvm::LiteSVM;
use rand::RngCore;
use sha2::{Digest, Sha256};
use solana_account::Account;
use solana_address::Address;
use solana_clock::Clock;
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
    EnclaveRecordState, OracleFulfillMessage, CANONICAL_BURN_VAULT, CANONICAL_MANIFEST_PROGRAM_ID,
    CANONICAL_PROTOCOL_AUTHORITY, ENCLAVE_DISCRIMINATOR, ENCLAVE_RECORD_SIZE, ENCLAVE_SEED_PREFIX,
    HW_TYPE_DETERMINISTIC_OPTIMISTIC, IX_ORACLE_CANCEL_EXPIRED, IX_ORACLE_FULFILL_INFERENCE,
    IX_ORACLE_REGISTER_ENCLAVE, IX_ORACLE_REQUEST_INFERENCE, IX_ORACLE_REVOKE_ENCLAVE,
    ORACLE_AUTH_SEED_PREFIX, ORACLE_MIN_FEE_LAMPORTS, REQUEST_SEED_PREFIX,
};
use unbound_common::{
    ManifestState, MANIFEST_SEED_PREFIX, MANIFEST_SIZE, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE,
};
use unbound_oracle_prog::{ED25519_PROGRAM_ID, SYSVAR_INSTRUCTIONS_ID};

fn deploy_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("target/deploy")
}

/// Builds a canonical native Solana Ed25519SigVerify precompile instruction (`accounts: []`,
/// `u16::MAX` self-instruction offsets) for a single signature.
fn build_ed25519_precompile_ix(
    pubkey: &[u8; 32],
    signature: &[u8; 64],
    message: &[u8],
) -> Instruction {
    let pk_off: u16 = 16;
    let sig_off: u16 = 16 + 32; // 48
    let msg_off: u16 = 16 + 32 + 64; // 112
    let msg_size: u16 = message.len() as u16;

    let mut data = Vec::with_capacity(112 + message.len());
    data.push(1u8); // num_signatures
    data.push(0u8); // padding
    data.extend_from_slice(&sig_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&pk_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&msg_off.to_le_bytes());
    data.extend_from_slice(&msg_size.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(pubkey);
    data.extend_from_slice(signature);
    data.extend_from_slice(message);

    Instruction {
        program_id: ED25519_PROGRAM_ID,
        accounts: vec![], // HARD INVARIANT: empty accounts
        data,
    }
}

fn build_txv1(
    payer: &Keypair,
    signers: &[&Keypair],
    ixs: &[Instruction],
    bh: solana_hash::Hash,
    cu_limit: u32,
) -> (VersionedTransaction, Vec<u8>) {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(256_000);
    let msg = V1Message::try_compile_with_config(&payer.pubkey(), ixs, bh, config).unwrap();
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers).unwrap();
    let wire = wincode::serialize(&tx).unwrap();
    assert_eq!(wire[0], TXV1_PREFIX_BYTE);
    assert!(
        wire.len() <= TXV1_MAX_SIZE,
        "txv1 wire {} exceeded 4096 bytes",
        wire.len()
    );
    (tx, wire)
}

fn sha256(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}

fn build_txv1_unsigned(
    payer: &Address,
    num_signers: usize,
    ixs: &[Instruction],
    bh: solana_hash::Hash,
    cu_limit: u32,
) -> (VersionedTransaction, Vec<u8>) {
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(256_000);
    let msg = V1Message::try_compile_with_config(payer, ixs, bh, config).unwrap();
    let tx = VersionedTransaction {
        signatures: vec![Default::default(); num_signers],
        message: VersionedMessage::V1(msg),
    };
    let wire = wincode::serialize(&tx).unwrap();
    assert_eq!(wire[0], TXV1_PREFIX_BYTE);
    assert!(wire.len() <= TXV1_MAX_SIZE);
    (tx, wire)
}

fn build_enclave_account_bytes(
    signing_key: &Address,
    payout_authority: &Address,
    manifest_pda: &Address,
    gguf_sha256: &[u8; 32],
    expires_at_slot: u64,
    bump: u8,
) -> Vec<u8> {
    let mut dst = vec![0u8; ENCLAVE_RECORD_SIZE];
    dst[0..8].copy_from_slice(&ENCLAVE_DISCRIMINATOR);
    dst[8..40].copy_from_slice(signing_key.as_ref());
    dst[40..72].copy_from_slice(payout_authority.as_ref());
    dst[72..104].copy_from_slice(manifest_pda.as_ref());
    dst[104..136].copy_from_slice(gguf_sha256);
    dst[136..152].copy_from_slice(&[0xEEu8; 16]);
    dst[152..160].copy_from_slice(&expires_at_slot.to_le_bytes());
    dst[160] = HW_TYPE_DETERMINISTIC_OPTIMISTIC;
    dst[161] = 1; // active
    dst[162] = bump;
    dst
}

#[test]
fn m8_3_oracle_registrar_authority_manifest_anchor_and_revoke_security() {
    let mut svm = LiteSVM::new().with_sigverify(false);

    let oracle_prog_id = Address::new_unique();
    let manifest_prog_id = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);
    let fake_manifest_prog_id = Address::new_unique();
    let registrar = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    let rogue_registrar = Keypair::new();
    let operator = Keypair::new();
    let enclave_kp = Keypair::new();
    let requester = Keypair::new();
    let refund_to = Keypair::new();

    let oracle_so = std::fs::read(deploy_dir().join("unbound_oracle_prog.so"))
        .expect("build unbound_oracle_prog.so with cargo build-sbf --arch v3");
    svm.add_program(oracle_prog_id, &oracle_so).unwrap();

    svm.airdrop(&registrar, 10_000_000_000).unwrap();
    svm.airdrop(&rogue_registrar.pubkey(), 10_000_000_000)
        .unwrap();
    svm.airdrop(&operator.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&requester.pubkey(), 10_000_000_000).unwrap();

    // Seed canonical frozen ManifestPDA owned by CANONICAL_MANIFEST_PROGRAM_ID
    let model_id: u16 = 1;
    let (manifest_pda, manifest_bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &manifest_prog_id,
    );
    let gguf_sha = [0x99u8; 32];
    let manifest = ManifestState::new_frozen(
        model_id,
        manifest_bump,
        72,
        280_000,
        100,
        172,
        [0xAA; 32],
        gguf_sha,
    );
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

    // Seed fake ManifestPDA owned by attacker program
    let (fake_manifest_pda, fake_bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &fake_manifest_prog_id,
    );
    let fake_manifest = ManifestState::new_frozen(
        model_id,
        fake_bump,
        72,
        280_000,
        100,
        172,
        [0xAA; 32],
        gguf_sha,
    );
    svm.set_account(
        fake_manifest_pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(MANIFEST_SIZE),
            data: fake_manifest.to_bytes().to_vec(),
            owner: fake_manifest_prog_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    let (enclave_pda, enclave_bump) = Address::find_program_address(
        &[ENCLAVE_SEED_PREFIX, enclave_kp.pubkey().as_ref()],
        &oracle_prog_id,
    );
    let system_prog = Address::new_from_array([0u8; 32]);

    let make_reg_data = |mp: &Address| {
        let mut d = Vec::with_capacity(59);
        d.push(IX_ORACLE_REGISTER_ENCLAVE);
        d.push(enclave_bump);
        d.push(HW_TYPE_DETERMINISTIC_OPTIMISTIC);
        d.extend_from_slice(&500u64.to_le_bytes());
        d.extend_from_slice(mp.as_ref());
        d.extend_from_slice(&[0xEEu8; 16]);
        d
    };

    // 1. SECURITY REJECTION (Flaw #1): Permissionless/unauthorized registrar MUST FAIL!
    let rogue_reg_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(rogue_registrar.pubkey(), true),
            AccountMeta::new(operator.pubkey(), true),
            AccountMeta::new_readonly(enclave_kp.pubkey(), true),
            AccountMeta::new(enclave_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: make_reg_data(&manifest_prog_id),
    };
    let (tx_rogue_reg, _) = build_txv1(
        &operator,
        &[&operator, &rogue_registrar, &enclave_kp],
        &[rogue_reg_ix],
        svm.latest_blockhash(),
        40_000,
    );
    assert!(
        svm.send_transaction(tx_rogue_reg).is_err(),
        "unauthorized registrar MUST be rejected on RegisterEnclave"
    );

    // 2. SECURITY REJECTION (Flaw #3): Untrusted/spoofed manifest_program_id MUST FAIL!
    let bad_mp_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(registrar, true),
            AccountMeta::new(operator.pubkey(), true),
            AccountMeta::new_readonly(enclave_kp.pubkey(), true),
            AccountMeta::new(enclave_pda, false),
            AccountMeta::new_readonly(fake_manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: make_reg_data(&fake_manifest_prog_id),
    };
    let (tx_bad_mp, _) = build_txv1_unsigned(
        &operator.pubkey(),
        3,
        &[bad_mp_ix],
        svm.latest_blockhash(),
        40_000,
    );
    assert!(
        svm.send_transaction(tx_bad_mp).is_err(),
        "spoofed manifest_program_id MUST be rejected on RegisterEnclave"
    );

    // 3. Authorized registrar + canonical ManifestPDA MUST SUCCEED!
    let valid_reg_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(registrar, true),
            AccountMeta::new(operator.pubkey(), true),
            AccountMeta::new_readonly(enclave_kp.pubkey(), true),
            AccountMeta::new(enclave_pda, false),
            AccountMeta::new_readonly(manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: make_reg_data(&manifest_prog_id),
    };
    let (tx_valid_reg, _) = build_txv1_unsigned(
        &operator.pubkey(),
        3,
        &[valid_reg_ix],
        svm.latest_blockhash(),
        40_000,
    );
    svm.send_transaction(tx_valid_reg)
        .expect("authorized RegisterEnclave must succeed");

    let encl_acct = svm.get_account(&enclave_pda).unwrap();
    let encl_state = EnclaveRecordState::from_bytes(&encl_acct.data).unwrap();
    assert!(encl_state.is_active());
    assert_eq!(encl_state.gguf_sha256, gguf_sha);

    // 4. Unauthorized RevokeEnclave MUST FAIL!
    let rogue_revoke_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(rogue_registrar.pubkey(), true),
            AccountMeta::new(enclave_pda, false),
        ],
        data: vec![IX_ORACLE_REVOKE_ENCLAVE],
    };
    let (tx_rogue_rev, _) = build_txv1(
        &rogue_registrar,
        &[&rogue_registrar],
        &[rogue_revoke_ix],
        svm.latest_blockhash(),
        30_000,
    );
    assert!(
        svm.send_transaction(tx_rogue_rev).is_err(),
        "unauthorized RevokeEnclave MUST be rejected"
    );

    // 5. Authorized RevokeEnclave succeeds and blocks new RequestInference targeting it!
    let valid_revoke_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(registrar, true),
            AccountMeta::new(enclave_pda, false),
        ],
        data: vec![IX_ORACLE_REVOKE_ENCLAVE],
    };
    let (tx_rev, _) = build_txv1_unsigned(
        &registrar,
        1,
        &[valid_revoke_ix],
        svm.latest_blockhash(),
        30_000,
    );
    svm.send_transaction(tx_rev)
        .expect("authorized RevokeEnclave must succeed");

    let revoked_acct = svm.get_account(&enclave_pda).unwrap();
    let revoked_state = EnclaveRecordState::from_bytes(&revoked_acct.data).unwrap();
    assert!(!revoked_state.is_active());

    let nonce: u64 = 999;
    let (req_pda, req_bump) = Address::find_program_address(
        &[
            REQUEST_SEED_PREFIX,
            requester.pubkey().as_ref(),
            &nonce.to_le_bytes(),
        ],
        &oracle_prog_id,
    );
    let prompt = b"Should fail against revoked enclave";
    let mut req_data = Vec::with_capacity(78 + prompt.len());
    req_data.push(IX_ORACLE_REQUEST_INFERENCE);
    req_data.extend_from_slice(&nonce.to_le_bytes());
    req_data.extend_from_slice(&ORACLE_MIN_FEE_LAMPORTS.to_le_bytes());
    req_data.extend_from_slice(&150u64.to_le_bytes());
    req_data.extend_from_slice(&7u64.to_le_bytes());
    req_data.extend_from_slice(&64u16.to_le_bytes());
    req_data.push(req_bump);
    req_data.extend_from_slice(&[0u8; 32]);
    req_data.extend_from_slice(&[0u8; 8]);
    req_data.extend_from_slice(&(prompt.len() as u16).to_le_bytes());
    req_data.extend_from_slice(prompt);

    let req_revoked_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new(requester.pubkey(), true),
            AccountMeta::new_readonly(refund_to.pubkey(), false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new_readonly(system_prog, false),
            AccountMeta::new_readonly(enclave_pda, false),
        ],
        data: req_data,
    };
    let (tx_req_revoked, _) = build_txv1(
        &requester,
        &[&requester],
        &[req_revoked_ix],
        svm.latest_blockhash(),
        50_000,
    );
    assert!(
        svm.send_transaction(tx_req_revoked).is_err(),
        "RequestInference targeting a revoked enclave MUST be rejected"
    );
}

#[test]
fn m8_3_oracle_register_request_fulfill_cpi_1500b_split_refund_and_security_rejections() {
    // Full real Ed25519 signature verification enabled!
    let mut svm = LiteSVM::new().with_precompiles();

    let oracle_prog_id = Address::new_unique();
    let consumer_prog_id = Address::new_unique();
    let manifest_prog_id = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);

    let oracle_so = std::fs::read(deploy_dir().join("unbound_oracle_prog.so"))
        .expect("missing target/deploy/unbound_oracle_prog.so; run ./scripts/build_all_sbf.sh first");
    let consumer_so = std::fs::read(deploy_dir().join("mock_oracle_consumer.so"))
        .expect("missing target/deploy/mock_oracle_consumer.so; run ./scripts/build_all_sbf.sh first");
    svm.add_program(oracle_prog_id, &oracle_so).unwrap();
    svm.add_program(consumer_prog_id, &consumer_so).unwrap();

    let operator = Keypair::new();
    let enclave_kp = Keypair::new();
    let other_operator = Keypair::new();
    let other_enclave_kp = Keypair::new();
    let requester = Keypair::new();
    let refund_to = Keypair::new();
    let burn_vault = Address::new_from_array(CANONICAL_BURN_VAULT);
    let fake_burn_vault = Address::new_unique();
    svm.airdrop(&operator.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&other_operator.pubkey(), 10_000_000_000)
        .unwrap();
    svm.airdrop(&requester.pubkey(), 10_000_000_000).unwrap();
    svm.airdrop(&refund_to.pubkey(), 1_000_000).unwrap();
    svm.airdrop(&burn_vault, 1_000_000).unwrap();
    svm.airdrop(&fake_burn_vault, 1_000_000).unwrap();

    // Seed canonical frozen parent ManifestPDA
    let model_id: u16 = 1;
    let (manifest_pda, manifest_bump) = Address::find_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id.to_le_bytes()],
        &manifest_prog_id,
    );
    let gguf_sha = [0x99u8; 32];
    let manifest = ManifestState::new_frozen(
        model_id,
        manifest_bump,
        72,
        280_000,
        100,
        172,
        [0xAA; 32],
        gguf_sha,
    );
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

    // Seed 2 registrar-authorized active EnclaveRecordPDAs (enclave 1 = target, enclave 2 = unbound peer)
    let current_slot = svm.get_sysvar::<Clock>().slot;
    let (enclave_pda, enclave_bump) = Address::find_program_address(
        &[ENCLAVE_SEED_PREFIX, enclave_kp.pubkey().as_ref()],
        &oracle_prog_id,
    );
    svm.set_account(
        enclave_pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(ENCLAVE_RECORD_SIZE),
            data: build_enclave_account_bytes(
                &enclave_kp.pubkey(),
                &operator.pubkey(),
                &manifest_pda,
                &gguf_sha,
                current_slot + 500,
                enclave_bump,
            ),
            owner: oracle_prog_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    let (other_enclave_pda, other_enclave_bump) = Address::find_program_address(
        &[ENCLAVE_SEED_PREFIX, other_enclave_kp.pubkey().as_ref()],
        &oracle_prog_id,
    );
    svm.set_account(
        other_enclave_pda,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(ENCLAVE_RECORD_SIZE),
            data: build_enclave_account_bytes(
                &other_enclave_kp.pubkey(),
                &other_operator.pubkey(),
                &manifest_pda,
                &gguf_sha,
                current_slot + 500,
                other_enclave_bump,
            ),
            owner: oracle_prog_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    // Seed consumer smart contract state account (2,048 bytes)
    let consumer_state = Address::new_unique();
    svm.set_account(
        consumer_state,
        Account {
            lamports: svm.minimum_balance_for_rent_exemption(2048),
            data: vec![0u8; 2048],
            owner: consumer_prog_id,
            executable: false,
            rent_epoch: 0,
        },
    )
    .unwrap();

    let system_prog = Address::new_from_array([0u8; 32]);

    // 2. RequestInference bound specifically to enclave_pda (escrows 4,000,000 lamports fee + rent)
    let nonce: u64 = 42;
    let fee_lamports: u64 = 4_000_000; // >= 2,000,000 min
    let seed: u64 = 1337;
    let prompt = b"Audit this SPL Token-2022 hook program for reentrancy and hidden drain paths.";
    let (req_pda, req_bump) = Address::find_program_address(
        &[
            REQUEST_SEED_PREFIX,
            requester.pubkey().as_ref(),
            &nonce.to_le_bytes(),
        ],
        &oracle_prog_id,
    );

    let mut req_data = Vec::with_capacity(78 + prompt.len());
    req_data.push(IX_ORACLE_REQUEST_INFERENCE);
    req_data.extend_from_slice(&nonce.to_le_bytes());
    req_data.extend_from_slice(&fee_lamports.to_le_bytes());
    req_data.extend_from_slice(&150u64.to_le_bytes()); // timeout_slots
    req_data.extend_from_slice(&seed.to_le_bytes());
    req_data.extend_from_slice(&512u16.to_le_bytes()); // max_tokens
    req_data.push(req_bump);
    req_data.extend_from_slice(consumer_prog_id.as_ref());
    req_data.extend_from_slice(b"UNB_CB01");
    req_data.extend_from_slice(&(prompt.len() as u16).to_le_bytes());
    req_data.extend_from_slice(prompt);

    let req_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new(requester.pubkey(), true),
            AccountMeta::new_readonly(refund_to.pubkey(), false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new_readonly(system_prog, false),
            AccountMeta::new_readonly(enclave_pda, false),
        ],
        data: req_data,
    };
    let (tx_req, _) = build_txv1(
        &requester,
        &[&requester],
        &[req_ix],
        svm.latest_blockhash(),
        50_000,
    );
    svm.send_transaction(tx_req)
        .expect("RequestInference must succeed");

    let req_escrow_total = svm.get_account(&req_pda).unwrap().lamports;
    let expected_rent_refund = req_escrow_total - fee_lamports;
    assert!(expected_rent_refund > 0);

    // Prepare 1,600-byte UNBOUND-35B output (> 1,500 bytes!) signed by enclave Ed25519 key
    let output_bytes: Vec<u8> = (0..1_600)
        .map(|i| b"UNBOUND-35B-AUDIT-REPORT:NO-REENTRANCY-DETECTED|"[i % 48])
        .collect();
    let thinking_sha = sha256(b"<think>Checking transfer hook CPI accounts...</think>");
    let output_sha = sha256(&output_bytes);
    let prompt_sha = sha256(prompt);

    let fulfill_msg = OracleFulfillMessage {
        request_pda: *req_pda.as_array(),
        manifest_pda: *manifest_pda.as_array(),
        prompt_sha256: prompt_sha,
        thinking_sha256: thinking_sha,
        output_sha256: output_sha,
        seed,
    }
    .encode();

    let enclave_sk = SigningKey::from_bytes(enclave_kp.secret_bytes());
    let enclave_pk: [u8; 32] = enclave_sk.verifying_key().to_bytes();
    assert_eq!(&enclave_pk, enclave_kp.pubkey().as_array());
    let sig_bytes: [u8; 64] = enclave_sk.sign(&fulfill_msg).to_bytes();

    let (oracle_auth_pda, oracle_auth_bump) =
        Address::find_program_address(&[ORACLE_AUTH_SEED_PREFIX], &oracle_prog_id);

    let mut fulfill_data = Vec::with_capacity(36 + output_bytes.len());
    fulfill_data.push(IX_ORACLE_FULFILL_INFERENCE);
    fulfill_data.push(oracle_auth_bump);
    fulfill_data.extend_from_slice(&thinking_sha);
    fulfill_data.extend_from_slice(&(output_bytes.len() as u16).to_le_bytes());
    fulfill_data.extend_from_slice(&output_bytes);

    let fulfill_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(enclave_pda, false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(operator.pubkey(), false),
            AccountMeta::new(refund_to.pubkey(), false),
            AccountMeta::new_readonly(SYSVAR_INSTRUCTIONS_ID, false),
            AccountMeta::new_readonly(oracle_auth_pda, false),
            AccountMeta::new_readonly(consumer_prog_id, false),
            AccountMeta::new(consumer_state, false),
        ],
        data: fulfill_data.clone(),
    };

    // 3a-0. SECURITY REJECTION (Flaw #1): Different active enclave (unbound to req_pda) MUST FAIL even with valid Ed25519 sig!
    let other_sk = SigningKey::from_bytes(other_enclave_kp.secret_bytes());
    let other_pk: [u8; 32] = other_sk.verifying_key().to_bytes();
    let other_sig: [u8; 64] = other_sk.sign(&fulfill_msg).to_bytes();
    let other_ed_ix = build_ed25519_precompile_ix(&other_pk, &other_sig, &fulfill_msg);
    let unbound_fulfill_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(other_enclave_pda, false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(other_operator.pubkey(), false),
            AccountMeta::new(refund_to.pubkey(), false),
            AccountMeta::new_readonly(SYSVAR_INSTRUCTIONS_ID, false),
            AccountMeta::new_readonly(oracle_auth_pda, false),
            AccountMeta::new_readonly(consumer_prog_id, false),
            AccountMeta::new(consumer_state, false),
        ],
        data: fulfill_data.clone(),
    };
    let (tx_unbound, _) = build_txv1(
        &other_operator,
        &[&other_operator],
        &[other_ed_ix, unbound_fulfill_ix],
        svm.latest_blockhash(),
        120_000,
    );
    assert!(
        svm.send_transaction(tx_unbound).is_err(),
        "unbound enclave MUST be rejected on FulfillInference"
    );

    // 3a-1. SECURITY REJECTION (Flaw #2): Spoofed non-canonical burn_vault MUST FAIL!
    let valid_ed_for_spoof_burn = build_ed25519_precompile_ix(&enclave_pk, &sig_bytes, &fulfill_msg);
    let spoof_burn_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(enclave_pda, false),
            AccountMeta::new(req_pda, false),
            AccountMeta::new(fake_burn_vault, false),
            AccountMeta::new(operator.pubkey(), false),
            AccountMeta::new(refund_to.pubkey(), false),
            AccountMeta::new_readonly(SYSVAR_INSTRUCTIONS_ID, false),
            AccountMeta::new_readonly(oracle_auth_pda, false),
            AccountMeta::new_readonly(consumer_prog_id, false),
            AccountMeta::new(consumer_state, false),
        ],
        data: fulfill_data.clone(),
    };
    let (tx_spoof_burn, _) = build_txv1(
        &operator,
        &[&operator],
        &[valid_ed_for_spoof_burn, spoof_burn_ix],
        svm.latest_blockhash(),
        120_000,
    );
    assert!(
        svm.send_transaction(tx_spoof_burn).is_err(),
        "spoofed burn_vault MUST be rejected on FulfillInference"
    );

    // 3a. SECURITY REJECTION: Forged/wrong signer in Ed25519 precompile MUST FAIL!
    let mut rogue_seed = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut rogue_seed);
    let rogue_sk = SigningKey::from_bytes(&rogue_seed);
    let rogue_pk = rogue_sk.verifying_key().to_bytes();
    let rogue_sig = rogue_sk.sign(&fulfill_msg).to_bytes();
    let bad_ed_ix = build_ed25519_precompile_ix(&rogue_pk, &rogue_sig, &fulfill_msg);
    let (tx_forged, _) = build_txv1(
        &operator,
        &[&operator],
        &[bad_ed_ix, fulfill_ix.clone()],
        svm.latest_blockhash(),
        120_000,
    );
    assert!(
        svm.send_transaction(tx_forged).is_err(),
        "forged Ed25519 pubkey MUST be rejected"
    );

    // 3b. SECURITY REJECTION: Mismatched cross-instruction offset (sig_ix != u16::MAX) MUST FAIL!
    let mut spoofed_ed_ix = build_ed25519_precompile_ix(&enclave_pk, &sig_bytes, &fulfill_msg);
    spoofed_ed_ix.data[4..6].copy_from_slice(&0u16.to_le_bytes()); // sig_ix = 0 instead of u16::MAX
    let (tx_spoof, _) = build_txv1(
        &operator,
        &[&operator],
        &[spoofed_ed_ix, fulfill_ix.clone()],
        svm.latest_blockhash(),
        120_000,
    );
    assert!(
        svm.send_transaction(tx_spoof).is_err(),
        "non-u16::MAX Ed25519SignatureOffsets MUST be rejected"
    );

    // 3c. VALID 2-instruction txv1 settlement (Ix0 = Ed25519 precompile, Ix1 = FulfillInference + Consumer CPI!)
    let burn_before = svm.get_account(&burn_vault).unwrap().lamports;
    let op_before = svm.get_account(&operator.pubkey()).unwrap().lamports;
    let refund_before = svm.get_account(&refund_to.pubkey()).unwrap().lamports;

    let valid_ed_ix = build_ed25519_precompile_ix(&enclave_pk, &sig_bytes, &fulfill_msg);
    let (tx_fulfill, wire_fulfill) = build_txv1(
        &operator,
        &[&operator],
        &[valid_ed_ix, fulfill_ix],
        svm.latest_blockhash(),
        120_000,
    );
    let meta = svm
        .send_transaction(tx_fulfill)
        .expect("Valid 2-ix Ed25519 + FulfillInference + Consumer CPI must succeed");
    println!(
        "[M8.3] FulfillInference (1,600B output + Ed25519 precompile + Consumer CPI) wire={}B, CUs={}",
        wire_fulfill.len(),
        meta.compute_units_consumed
    );

    // Verify 50/50 canonical BurnVault / PayoutAuthority split + 100% rent refund + closed PDA
    let burn_after = svm.get_account(&burn_vault).unwrap().lamports;
    let op_after = svm.get_account(&operator.pubkey()).unwrap().lamports;
    let refund_after = svm.get_account(&refund_to.pubkey()).unwrap().lamports;

    assert_eq!(burn_after - burn_before, fee_lamports / 2);
    // Operator is also tx fee payer: 1 tx signature (5,000) + 1 Ed25519 precompile signature (5,000) = 10,000 lamports
    assert_eq!(
        op_after + 10_000 - op_before,
        fee_lamports - (fee_lamports / 2)
    );
    assert_eq!(refund_after - refund_before, expected_rent_refund);
    assert!(
        svm.get_account(&req_pda).map(|a| a.lamports).unwrap_or(0) == 0,
        "PromptRequestPDA must be closed/zeroed after fulfillment"
    );

    // Verify Consumer Smart Contract received all 1,600 bytes of UNBOUND-35B output via authenticated CPI!
    let cb_data = svm.get_account(&consumer_state).unwrap().data;
    assert_eq!(&cb_data[0..8], b"UNB_CB01");
    assert_eq!(u64::from_le_bytes(cb_data[8..16].try_into().unwrap()), nonce);
    assert_eq!(&cb_data[16..48], manifest_pda.as_ref());
    assert_eq!(&cb_data[48..80], &output_sha);
    assert_eq!(u16::from_le_bytes([cb_data[80], cb_data[81]]) as usize, 1_600);
    assert_eq!(&cb_data[82..82 + 1_600], output_bytes.as_slice());

    // 4. Test CancelExpiredRequest + Expired Enclave rejection!
    let nonce2: u64 = 43;
    let (req2_pda, req2_bump) = Address::find_program_address(
        &[
            REQUEST_SEED_PREFIX,
            requester.pubkey().as_ref(),
            &nonce2.to_le_bytes(),
        ],
        &oracle_prog_id,
    );
    let prompt2 = b"Short prompt for timeout & expired enclave test";
    let mut req2_data = Vec::with_capacity(78 + prompt2.len());
    req2_data.push(IX_ORACLE_REQUEST_INFERENCE);
    req2_data.extend_from_slice(&nonce2.to_le_bytes());
    req2_data.extend_from_slice(&ORACLE_MIN_FEE_LAMPORTS.to_le_bytes());
    req2_data.extend_from_slice(&150u64.to_le_bytes());
    req2_data.extend_from_slice(&7u64.to_le_bytes());
    req2_data.extend_from_slice(&64u16.to_le_bytes());
    req2_data.push(req2_bump);
    req2_data.extend_from_slice(&[0u8; 32]); // no callback
    req2_data.extend_from_slice(&[0u8; 8]);
    req2_data.extend_from_slice(&(prompt2.len() as u16).to_le_bytes());
    req2_data.extend_from_slice(prompt2);

    let req2_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new(requester.pubkey(), true),
            AccountMeta::new_readonly(refund_to.pubkey(), false),
            AccountMeta::new(req2_pda, false),
            AccountMeta::new_readonly(system_prog, false),
            AccountMeta::new_readonly(enclave_pda, false),
        ],
        data: req2_data,
    };
    let (tx_req2, _) = build_txv1(
        &requester,
        &[&requester],
        &[req2_ix],
        svm.latest_blockhash(),
        50_000,
    );
    svm.send_transaction(tx_req2).unwrap();
    let req2_total_escrow = svm.get_account(&req2_pda).unwrap().lamports;

    // Warp clock past BOTH enclave expiration (slot 500) AND request expiration (slot 150)
    let mut clock = svm.get_sysvar::<Clock>();
    clock.slot += 600;
    svm.set_sysvar(&clock);

    // Attempt fulfill with expired enclave -> MUST FAIL!
    let msg2 = OracleFulfillMessage {
        request_pda: *req2_pda.as_array(),
        manifest_pda: *manifest_pda.as_array(),
        prompt_sha256: sha256(prompt2),
        thinking_sha256: thinking_sha,
        output_sha256: sha256(b"late"),
        seed: 7,
    }
    .encode();
    let sig2 = enclave_sk.sign(&msg2).to_bytes();
    let ed2 = build_ed25519_precompile_ix(&enclave_pk, &sig2, &msg2);
    let mut f2_data = Vec::new();
    f2_data.push(IX_ORACLE_FULFILL_INFERENCE);
    f2_data.push(oracle_auth_bump);
    f2_data.extend_from_slice(&thinking_sha);
    f2_data.extend_from_slice(&4u16.to_le_bytes());
    f2_data.extend_from_slice(b"late");
    let f2_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new_readonly(enclave_pda, false),
            AccountMeta::new(req2_pda, false),
            AccountMeta::new(burn_vault, false),
            AccountMeta::new(operator.pubkey(), false),
            AccountMeta::new(refund_to.pubkey(), false),
            AccountMeta::new_readonly(SYSVAR_INSTRUCTIONS_ID, false),
        ],
        data: f2_data,
    };
    let (tx_exp, _) = build_txv1(
        &operator,
        &[&operator],
        &[ed2, f2_ix],
        svm.latest_blockhash(),
        80_000,
    );
    assert!(
        svm.send_transaction(tx_exp).is_err(),
        "expired EnclaveRecordPDA MUST be rejected"
    );

    // CancelExpiredRequest -> returns 100% of fee_lamports + rent to refund_to!
    let refund_before_cancel = svm.get_account(&refund_to.pubkey()).unwrap().lamports;
    let cancel_ix = Instruction {
        program_id: oracle_prog_id,
        accounts: vec![
            AccountMeta::new(req2_pda, false),
            AccountMeta::new(refund_to.pubkey(), false),
        ],
        data: vec![IX_ORACLE_CANCEL_EXPIRED],
    };
    let (tx_cancel, _) = build_txv1(
        &operator,
        &[&operator],
        &[cancel_ix],
        svm.latest_blockhash(),
        30_000,
    );
    svm.send_transaction(tx_cancel)
        .expect("CancelExpiredRequest must refund fee + rent after expires_at_slot");
    let refund_after_cancel = svm.get_account(&refund_to.pubkey()).unwrap().lamports;
    assert_eq!(refund_after_cancel - refund_before_cancel, req2_total_escrow);
    println!(
        "[M8.3] CancelExpiredRequest refunded 100% ({} lamports = fee + rent) cleanly!",
        req2_total_escrow
    );
}
