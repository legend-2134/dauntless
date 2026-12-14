use anyhow::{bail, ensure, Result};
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
use solana_system_interface::instruction as system_instruction;
use solana_transaction::versioned::VersionedTransaction;
use unbound_common::{
    encode_inscribe_chunk_ix, FinalizeManifestPayload, DEFAULT_COMPUTE_UNIT_LIMIT,
    DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT, MAX_CHUNK_PAYLOAD, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE,
};

/// Compiled and `wincode`-serialized `txv1` transaction ready for `base64` RPC or QUIC TPU dispatch.
#[derive(Clone, Debug)]
pub struct CompiledTxV1 {
    pub tx: VersionedTransaction,
    pub wire: Vec<u8>,
    pub signature: Signature,
}

/// Compiles a zero-account-contention `0x00` (`InscribeChunk`) `txv1` transaction
/// using the default scheduler-packed CU limit (`96` CUs).
pub fn compile_chunk_txv1(
    payer: &Keypair,
    program_id: &Address,
    model_id: u16,
    chunk_idx: u32,
    payload: &[u8],
    recent_blockhash: Hash,
    priority_microlamports: Option<u64>,
) -> Result<CompiledTxV1> {
    compile_chunk_txv1_with_cu(
        payer,
        program_id,
        model_id,
        chunk_idx,
        payload,
        recent_blockhash,
        DEFAULT_COMPUTE_UNIT_LIMIT,
        priority_microlamports,
    )
}

/// Compiles a zero-account-contention `0x00` (`InscribeChunk`) `txv1` transaction
/// with an explicit `compute_unit_limit` (`--cu-limit`, default `96`).
///
/// Enforces all SIMD-0385 / SIMD-0296 invariants:
/// - ONLY 2 static accounts (`FeePayer` writable signer + `program_id` readonly executable)
/// - `0` instruction account indices (`accounts: vec![]`)
/// - Explicit `TransactionConfig` (`compute_unit_limit = cu_limit`, `loaded_accounts_data_size_limit = 16_384`)
/// - Serialized exclusively via `wincode` (NEVER `bincode`)
/// - Asserts `wire[0] == 0x81` and `wire.len() <= 4096`
#[allow(clippy::too_many_arguments)]
pub fn compile_chunk_txv1_with_cu(
    payer: &Keypair,
    program_id: &Address,
    model_id: u16,
    chunk_idx: u32,
    payload: &[u8],
    recent_blockhash: Hash,
    cu_limit: u32,
    priority_microlamports: Option<u64>,
) -> Result<CompiledTxV1> {
    ensure!(
        !payload.is_empty() && payload.len() <= MAX_CHUNK_PAYLOAD,
        "chunk payload len {} out of bounds (1..={})",
        payload.len(),
        MAX_CHUNK_PAYLOAD
    );
    ensure!(cu_limit > 0, "cu_limit must be > 0 for txv1");

    let ix_data = encode_inscribe_chunk_ix(model_id, chunk_idx, payload)?;
    let ix = Instruction {
        program_id: *program_id,
        accounts: vec![], // ZERO instruction accounts -> zero write-lock contention
        data: ix_data,
    };

    let mut config = TransactionConfig::empty()
        .with_compute_unit_limit(cu_limit)
        .with_loaded_accounts_data_size_limit(DEFAULT_LOADED_ACCOUNTS_DATA_SIZE_LIMIT);

    if let Some(micro) = priority_microlamports {
        let fee_lamports = micro.saturating_mul(cu_limit as u64) / 1_000_000;
        let fee_lamports = if micro > 0 && fee_lamports == 0 {
            1
        } else {
            fee_lamports
        };
        config = config.with_priority_fee(fee_lamports);
    }

    let msg = V1Message::try_compile_with_config(&payer.pubkey(), &[ix], recent_blockhash, config)?;
    ensure!(
        msg.account_keys.len() == 2,
        "chunk txv1 must have exactly 2 static accounts, got {}",
        msg.account_keys.len()
    );
    ensure!(
        msg.instructions.len() == 1 && msg.instructions[0].accounts.is_empty(),
        "chunk txv1 instruction must have 0 account indices"
    );

    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[payer])?;
    let wire = wincode::serialize(&tx)?;

    if wire.is_empty() || wire[0] != TXV1_PREFIX_BYTE {
        bail!(
            "invalid txv1 prefix byte: expected 0x{:02x}, got {:?}",
            TXV1_PREFIX_BYTE,
            wire.first()
        );
    }
    if wire.len() > TXV1_MAX_SIZE {
        bail!(
            "txv1 wire length {} exceeds SIMD-0385 max {} bytes (hint: priority_fee adds 8B config overhead)",
            wire.len(),
            TXV1_MAX_SIZE
        );
    }

    let signature = tx.signatures[0];
    Ok(CompiledTxV1 {
        tx,
        wire,
        signature,
    })
}

/// Compiles `0x01` (`FinalizeManifest`) as a `txv1` transaction.
/// Passes `[authority (writable signer), manifest_pda (writable), system_program (readonly)]`
/// so the program can auto-allocate the 112-byte rent-exempt PDA via CPI on live Devnet/Mainnet
/// if it has not been pre-allocated.
pub fn compile_finalize_txv1(
    authority: &Keypair,
    program_id: &Address,
    manifest_pda: &Address,
    payload: &FinalizeManifestPayload,
    recent_blockhash: Hash,
    priority_fee_lamports: Option<u64>,
) -> Result<CompiledTxV1> {
    let system_prog = Address::new_from_array([0u8; 32]);
    let ix = Instruction {
        program_id: *program_id,
        accounts: vec![
            AccountMeta::new(authority.pubkey(), true),
            AccountMeta::new(*manifest_pda, false),
            AccountMeta::new_readonly(system_prog, false),
        ],
        data: payload.encode().to_vec(),
    };

    let mut config = TransactionConfig::empty()
        .with_compute_unit_limit(20_000)
        .with_loaded_accounts_data_size_limit(65_536);
    if let Some(fee) = priority_fee_lamports {
        config = config.with_priority_fee(fee);
    }

    let msg =
        V1Message::try_compile_with_config(&authority.pubkey(), &[ix], recent_blockhash, config)?;
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[authority])?;
    let wire = wincode::serialize(&tx)?;
    ensure!(wire[0] == TXV1_PREFIX_BYTE && wire.len() <= TXV1_MAX_SIZE);
    let signature = tx.signatures[0];
    Ok(CompiledTxV1 {
        tx,
        wire,
        signature,
    })
}

/// Compiles batched SOL transfers from `payer` to multiple recipients into a `txv1` transaction.
pub fn compile_batch_fund_txv1(
    payer: &Keypair,
    recipients: &[(Address, u64)],
    recent_blockhash: Hash,
) -> Result<CompiledTxV1> {
    ensure!(!recipients.is_empty(), "empty funding batch");
    let ixs: Vec<Instruction> = recipients
        .iter()
        .map(|(to, lamports)| system_instruction::transfer(&payer.pubkey(), to, *lamports))
        .collect();

    let cu = (recipients.len() as u32).saturating_mul(1_500).max(5_000);
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(cu)
        .with_loaded_accounts_data_size_limit(65_536);

    let msg = V1Message::try_compile_with_config(&payer.pubkey(), &ixs, recent_blockhash, config)?;
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[payer])?;
    let wire = wincode::serialize(&tx)?;
    ensure!(wire[0] == TXV1_PREFIX_BYTE && wire.len() <= TXV1_MAX_SIZE);
    let signature = tx.signatures[0];
    Ok(CompiledTxV1 {
        tx,
        wire,
        signature,
    })
}

/// Compiles a sweep transaction returning all leftover lamports (minus base fee) from `wallet` to `treasury`.
pub fn compile_sweep_txv1(
    wallet: &Keypair,
    treasury: &Address,
    sweep_lamports: u64,
    recent_blockhash: Hash,
) -> Result<CompiledTxV1> {
    let ix = system_instruction::transfer(&wallet.pubkey(), treasury, sweep_lamports);
    let config = TransactionConfig::empty()
        .with_compute_unit_limit(2_000)
        .with_loaded_accounts_data_size_limit(16_384);
    let msg =
        V1Message::try_compile_with_config(&wallet.pubkey(), &[ix], recent_blockhash, config)?;
    let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), &[wallet])?;
    let wire = wincode::serialize(&tx)?;
    ensure!(wire[0] == TXV1_PREFIX_BYTE && wire.len() <= TXV1_MAX_SIZE);
    let signature = tx.signatures[0];
    Ok(CompiledTxV1 {
        tx,
        wire,
        signature,
    })
}
