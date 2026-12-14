#![no_std]

use pinocchio::{
    cpi::{invoke_signed_with_bounds, Seed, Signer},
    error::ProgramError,
    instruction::{InstructionAccount, InstructionView},
    sysvars::{clock::Clock, rent::Rent, Sysvar},
    AccountView, Address, ProgramResult,
};
use pinocchio_system::instructions::CreateAccount;
use unbound_common::onchain::{
    EnclaveRecordState, OracleFulfillMessage, PromptRequestHeader, CANONICAL_BURN_VAULT,
    CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY, ENCLAVE_DISCRIMINATOR,
    ENCLAVE_RECORD_SIZE, ENCLAVE_SEED_PREFIX, IX_ORACLE_CANCEL_EXPIRED,
    IX_ORACLE_FULFILL_INFERENCE, IX_ORACLE_REGISTER_ENCLAVE, IX_ORACLE_REQUEST_INFERENCE,
    IX_ORACLE_REVOKE_ENCLAVE, ORACLE_AUTH_SEED_PREFIX, ORACLE_DEFAULT_TIMEOUT_SLOTS,
    ORACLE_FULFILL_MSG_LEN, ORACLE_MAX_PROMPT_BYTES, ORACLE_MIN_FEE_LAMPORTS,
    REQUEST_DISCRIMINATOR, REQUEST_HEADER_SIZE, REQUEST_SEED_PREFIX,
};

pub const SYSTEM_PROGRAM_ID: Address = Address::new_from_array([0u8; 32]);
pub const MANIFEST_DISCRIMINATOR: [u8; 8] = [0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e];
pub const MANIFEST_SEED_PREFIX: &[u8] = &[0xc5, 0xda, 0x46, 0xcc, 0x43, 0x0e, 0xcb, 0x0d];
pub const MANIFEST_MIN_LEN: usize = 144;

/// Native Solana Ed25519 signature verification precompile (`Ed25519SigVerify111111111111111111111111111`).
pub const ED25519_PROGRAM_ID: Address = Address::new_from_array([
    3, 125, 70, 214, 124, 147, 251, 190, 18, 249, 66, 143, 131, 141, 64, 255, 5, 112, 116, 73, 39,
    244, 138, 100, 252, 202, 112, 68, 128, 0, 0, 0,
]);

/// Solana Instructions sysvar (`Sysvar1nstructions1111111111111111111111111`).
pub const SYSVAR_INSTRUCTIONS_ID: Address = Address::new_from_array([
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
]);

/// Maximum callback payload size assembled in SVM scratch heap (82B header + up to 3,500B output).
pub const MAX_CALLBACK_PAYLOAD: usize = 3_600;

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::program_entrypoint!(process_instruction);

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();

#[cfg(all(not(feature = "no-entrypoint"), not(test)))]
pinocchio::nostd_panic_handler!();

#[inline(never)]
pub fn process_instruction(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.is_empty() {
        return Err(ProgramError::InvalidInstructionData);
    }
    match data[0] {
        IX_ORACLE_REGISTER_ENCLAVE => process_register_enclave(program_id, accounts, data),
        IX_ORACLE_REQUEST_INFERENCE => process_request_inference(program_id, accounts, data),
        IX_ORACLE_FULFILL_INFERENCE => process_fulfill_inference(program_id, accounts, data),
        IX_ORACLE_CANCEL_EXPIRED => process_cancel_expired(program_id, accounts),
        IX_ORACLE_REVOKE_ENCLAVE => process_revoke_enclave(program_id, accounts),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

#[cfg(any(target_os = "solana", target_arch = "bpf"))]
#[repr(C)]
struct ShaSlice {
    ptr: *const u8,
    len: u64,
}

#[inline(never)]
fn svm_sha256(input: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    #[cfg(any(target_os = "solana", target_arch = "bpf"))]
    unsafe {
        let slice = ShaSlice {
            ptr: input.as_ptr(),
            len: input.len() as u64,
        };
        pinocchio::syscalls::sol_sha256(
            (&slice as *const ShaSlice).cast::<u8>(),
            1,
            out.as_mut_ptr(),
        );
    }
    #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
    {
        let _ = input;
        out[0] = 0;
    }
    out
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, ProgramError> {
    if off + 2 > buf.len() {
        return Err(ProgramError::InvalidAccountData);
    }
    Ok(u16::from_le_bytes([buf[off], buf[off + 1]]))
}

/// `0x00 RegisterEnclave`:
/// Data (59B): `[0x00, bump(1B), hw_type(1B), ttl_slots(8B LE), manifest_program_id(32B), enclave_measurement(16B)]`
/// Accounts: `[registrar(S), payout_authority(WS), signing_key(S), enclave_pda(W), manifest_pda(R), system_program(R)]`
#[inline(never)]
fn process_register_enclave(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.len() != 59 {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 6 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }

    let (first_four, rest) = accounts.split_at_mut(4);
    let (signers_three, enclave_slice) = first_four.split_at_mut(3);
    let registrar = &signers_three[0];
    let payout_authority = &signers_three[1];
    let signing_key = &signers_three[2];
    let enclave_acc = &mut enclave_slice[0];
    let manifest_acc = &rest[0];
    let sys_prog = &rest[1];
    if sys_prog.address() != &SYSTEM_PROGRAM_ID {
        return Err(ProgramError::IncorrectProgramId);
    }

    if !registrar.is_signer()
        || registrar.address().as_array() != &CANONICAL_PROTOCOL_AUTHORITY
    {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if !payout_authority.is_signer() || !signing_key.is_signer() || !enclave_acc.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }

    let bump = data[1];
    let hw_type = data[2];
    if hw_type > 2 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let ttl_slots = u64::from_le_bytes([
        data[3], data[4], data[5], data[6], data[7], data[8], data[9], data[10],
    ]);
    if ttl_slots == 0 {
        return Err(ProgramError::InvalidInstructionData);
    }

    let mut manifest_prog_bytes = [0u8; 32];
    manifest_prog_bytes.copy_from_slice(&data[11..43]);
    if manifest_prog_bytes != CANONICAL_MANIFEST_PROGRAM_ID {
        return Err(ProgramError::IncorrectProgramId);
    }
    let manifest_prog = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);

    // Verify ManifestPDA is owned by canonical unbound-manifest-prog, matches canonical PDA seeds,
    // and is permanently frozen (frozen == 1).
    if !manifest_acc.owned_by(&manifest_prog) || manifest_acc.data_len() < MANIFEST_MIN_LEN {
        return Err(ProgramError::IllegalOwner);
    }
    let mut gguf_sha256 = [0u8; 32];
    {
        let m_data = manifest_acc.try_borrow()?;
        if m_data[0..8] != MANIFEST_DISCRIMINATOR || m_data[10] != 1 {
            return Err(ProgramError::InvalidAccountData);
        }
        let m_model_id = [m_data[8], m_data[9]];
        let m_bump = [m_data[11]];
        let expected_manifest_pda = Address::create_program_address(
            &[MANIFEST_SEED_PREFIX, &m_model_id, &m_bump],
            &manifest_prog,
        )
        .map_err(|_| ProgramError::InvalidSeeds)?;
        if manifest_acc.address() != &expected_manifest_pda {
            return Err(ProgramError::InvalidSeeds);
        }
        gguf_sha256.copy_from_slice(&m_data[72..104]);
    }

    let bump_seed = [bump];
    let expected_pda = Address::create_program_address(
        &[ENCLAVE_SEED_PREFIX, signing_key.address().as_ref(), &bump_seed],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    if enclave_acc.address() != &expected_pda {
        return Err(ProgramError::InvalidSeeds);
    }

    if enclave_acc.data_len() == 0 {
        let rent = Rent::get()?.try_minimum_balance(ENCLAVE_RECORD_SIZE)?;
        let needed = rent.saturating_sub(enclave_acc.lamports());
        let seeds = [
            Seed::from(ENCLAVE_SEED_PREFIX),
            Seed::from(signing_key.address().as_ref()),
            Seed::from(&bump_seed),
        ];
        let signer = Signer::from(&seeds);
        CreateAccount {
            from: payout_authority,
            to: enclave_acc,
            lamports: needed,
            space: ENCLAVE_RECORD_SIZE as u64,
            owner: program_id,
        }
        .invoke_signed(&[signer])?;
    } else if !enclave_acc.owned_by(program_id) || enclave_acc.data_len() != ENCLAVE_RECORD_SIZE {
        return Err(ProgramError::IllegalOwner);
    }

    let clock = Clock::get()?;
    let expires_at_slot = clock.slot.saturating_add(ttl_slots);

    let mut dst = enclave_acc.try_borrow_mut()?;
    dst[0..8].copy_from_slice(&ENCLAVE_DISCRIMINATOR);
    dst[8..40].copy_from_slice(signing_key.address().as_ref());
    dst[40..72].copy_from_slice(payout_authority.address().as_ref());
    dst[72..104].copy_from_slice(manifest_acc.address().as_ref());
    dst[104..136].copy_from_slice(&gguf_sha256);
    dst[136..152].copy_from_slice(&data[43..59]); // enclave_measurement
    dst[152..160].copy_from_slice(&expires_at_slot.to_le_bytes());
    dst[160] = hw_type;
    dst[161] = 1; // active = 1
    dst[162] = bump;
    dst[163..168].fill(0);

    Ok(())
}

/// `0x01 RequestInference`:
/// Data (78 + prompt_len):
///   `[0x01, nonce(8B), fee_lamports(8B), timeout_slots(8B), seed(8B), max_tokens(2B), bump(1B),
///     callback_program_id(32B), callback_discriminator(8B), prompt_len(2B), prompt_bytes...]`
/// Accounts: `[requester(WS), refund_to(R), request_pda(W), system_program(R), target_enclave_pda(R)]`
#[inline(never)]
fn process_request_inference(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.len() < 79 {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 5 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }

    let (first_three, rest) = accounts.split_at_mut(3);
    let (req_and_refund, pda_slice) = first_three.split_at_mut(2);
    let requester = &req_and_refund[0];
    let refund_to = &req_and_refund[1];
    let request_acc = &mut pda_slice[0];
    let sys_prog = &rest[0];
    let target_enclave_acc = &rest[1];
    if sys_prog.address() != &SYSTEM_PROGRAM_ID {
        return Err(ProgramError::IncorrectProgramId);
    }

    if !requester.is_signer() || !request_acc.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }

    // Validate target_enclave_pda is a live, active, registrar-authorized EnclaveRecordPDA
    let clock = Clock::get()?;
    {
        if !target_enclave_acc.owned_by(program_id)
            || target_enclave_acc.data_len() != ENCLAVE_RECORD_SIZE
        {
            return Err(ProgramError::IllegalOwner);
        }
        let e_data = target_enclave_acc.try_borrow()?;
        let enclave = EnclaveRecordState::from_bytes(&e_data)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if !enclave.is_active() || clock.slot > enclave.expires_at_slot() {
            return Err(ProgramError::InvalidAccountData);
        }
        let e_bump = [enclave.bump];
        let expected_enclave = Address::create_program_address(
            &[ENCLAVE_SEED_PREFIX, &enclave.signing_key, &e_bump],
            program_id,
        )
        .map_err(|_| ProgramError::InvalidSeeds)?;
        if target_enclave_acc.address() != &expected_enclave {
            return Err(ProgramError::InvalidSeeds);
        }
    }

    let nonce_bytes = [
        data[1], data[2], data[3], data[4], data[5], data[6], data[7], data[8],
    ];
    let fee_lamports = u64::from_le_bytes([
        data[9], data[10], data[11], data[12], data[13], data[14], data[15], data[16],
    ]);
    if fee_lamports < ORACLE_MIN_FEE_LAMPORTS {
        return Err(ProgramError::InsufficientFunds);
    }
    let raw_timeout = u64::from_le_bytes([
        data[17], data[18], data[19], data[20], data[21], data[22], data[23], data[24],
    ]);
    let timeout_slots = if raw_timeout == 0 {
        ORACLE_DEFAULT_TIMEOUT_SLOTS
    } else {
        raw_timeout
    };
    let bump = data[35];
    let prompt_len = u16::from_le_bytes([data[76], data[77]]) as usize;
    if prompt_len == 0 || prompt_len > ORACLE_MAX_PROMPT_BYTES || data.len() != 78 + prompt_len {
        return Err(ProgramError::InvalidInstructionData);
    }
    let prompt_bytes = &data[78..];

    let bump_seed = [bump];
    let expected_pda = Address::create_program_address(
        &[
            REQUEST_SEED_PREFIX,
            requester.address().as_ref(),
            &nonce_bytes,
            &bump_seed,
        ],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    if request_acc.address() != &expected_pda {
        return Err(ProgramError::InvalidSeeds);
    }
    if request_acc.data_len() != 0 {
        return Err(ProgramError::AccountAlreadyInitialized);
    }

    let account_space = REQUEST_HEADER_SIZE + prompt_len;
    let rent = Rent::get()?.try_minimum_balance(account_space)?;
    let escrow_total = rent
        .checked_add(fee_lamports)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    let seeds = [
        Seed::from(REQUEST_SEED_PREFIX),
        Seed::from(requester.address().as_ref()),
        Seed::from(&nonce_bytes),
        Seed::from(&bump_seed),
    ];
    let signer = Signer::from(&seeds);
    CreateAccount {
        from: requester,
        to: request_acc,
        lamports: escrow_total,
        space: account_space as u64,
        owner: program_id,
    }
    .invoke_signed(&[signer])?;

    let prompt_sha256 = svm_sha256(prompt_bytes);
    let expires_at_slot = clock.slot.saturating_add(timeout_slots);

    let mut dst = request_acc.try_borrow_mut()?;
    dst[0..8].copy_from_slice(&REQUEST_DISCRIMINATOR);
    dst[8..40].copy_from_slice(requester.address().as_ref());
    dst[40..72].copy_from_slice(refund_to.address().as_ref());
    dst[72..104].copy_from_slice(&data[36..68]); // callback_program_id
    dst[104..112].copy_from_slice(&data[68..76]); // callback_discriminator
    dst[112..144].copy_from_slice(&prompt_sha256);
    dst[144..152].copy_from_slice(&nonce_bytes); // nonce
    dst[152..160].copy_from_slice(&fee_lamports.to_le_bytes());
    dst[160..168].copy_from_slice(&expires_at_slot.to_le_bytes());
    dst[168..176].copy_from_slice(&data[25..33]); // seed
    dst[176..178].copy_from_slice(&data[33..35]); // max_tokens
    dst[178..180].copy_from_slice(&(prompt_len as u16).to_le_bytes());
    dst[180] = bump;
    dst[181] = 0; // fulfilled = 0
    dst[182..184].fill(0);
    dst[184..216].copy_from_slice(target_enclave_acc.address().as_ref());
    dst[REQUEST_HEADER_SIZE..account_space].copy_from_slice(prompt_bytes);

    Ok(())
}

/// Introspects `Sysvar1nstructions1111111111111111111111111` to verify the immediately preceding
/// instruction is a native `Ed25519SigVerify` precompile with `accounts.is_empty()`, `u16::MAX`
/// self-instruction offsets, `pubkey == expected_signing_key`, and `message == expected_msg`.
#[inline(never)]
fn verify_preceding_ed25519_precompile(
    ix_sysvar: &AccountView,
    expected_signing_key: &[u8; 32],
    expected_msg: &[u8; ORACLE_FULFILL_MSG_LEN],
) -> ProgramResult {
    if ix_sysvar.address() != &SYSVAR_INSTRUCTIONS_ID {
        return Err(ProgramError::InvalidArgument);
    }
    let sys_data = ix_sysvar.try_borrow()?;
    if sys_data.len() < 4 {
        return Err(ProgramError::InvalidAccountData);
    }

    let num_ixs = read_u16_le(&sys_data, 0)? as usize;
    let cur_ix = read_u16_le(&sys_data, sys_data.len() - 2)? as usize;
    if cur_ix == 0 || cur_ix >= num_ixs {
        return Err(ProgramError::InvalidInstructionData);
    }

    let prev_ix = cur_ix - 1;
    let prev_off = read_u16_le(&sys_data, 2 + prev_ix * 2)? as usize;
    let prev_num_accounts = read_u16_le(&sys_data, prev_off)? as usize;
    // HARD INVARIANT: Ed25519 precompile MUST have zero accounts
    if prev_num_accounts != 0 {
        return Err(ProgramError::InvalidInstructionData);
    }

    let prog_off = prev_off + 2;
    if prog_off + 34 > sys_data.len() {
        return Err(ProgramError::InvalidAccountData);
    }
    if &sys_data[prog_off..prog_off + 32] != ED25519_PROGRAM_ID.as_ref() {
        return Err(ProgramError::IncorrectProgramId);
    }

    let ix_data_len = read_u16_le(&sys_data, prog_off + 32)? as usize;
    let ix_data_start = prog_off + 34;
    if ix_data_start + ix_data_len > sys_data.len() {
        return Err(ProgramError::InvalidAccountData);
    }
    let ed_data = &sys_data[ix_data_start..ix_data_start + ix_data_len];

    // Validate Ed25519 header & Ed25519SignatureOffsets (16 bytes total)
    if ed_data.len() < 16 {
        return Err(ProgramError::InvalidInstructionData);
    }
    if ed_data[0] != 1 || ed_data[1] != 0 {
        return Err(ProgramError::InvalidInstructionData);
    }

    let sig_off = read_u16_le(ed_data, 2)? as usize;
    let sig_ix = read_u16_le(ed_data, 4)?;
    let pk_off = read_u16_le(ed_data, 6)? as usize;
    let pk_ix = read_u16_le(ed_data, 8)?;
    let msg_off = read_u16_le(ed_data, 10)? as usize;
    let msg_size = read_u16_le(ed_data, 12)? as usize;
    let msg_ix = read_u16_le(ed_data, 14)?;

    // Enforce u16::MAX self-instruction indices (prevents cross-instruction spoofing!)
    if sig_ix != u16::MAX || pk_ix != u16::MAX || msg_ix != u16::MAX {
        return Err(ProgramError::InvalidInstructionData);
    }
    if msg_size != ORACLE_FULFILL_MSG_LEN {
        return Err(ProgramError::InvalidInstructionData);
    }
    if sig_off.saturating_add(64) > ed_data.len()
        || pk_off.saturating_add(32) > ed_data.len()
        || msg_off.saturating_add(ORACLE_FULFILL_MSG_LEN) > ed_data.len()
    {
        return Err(ProgramError::InvalidInstructionData);
    }

    if &ed_data[pk_off..pk_off + 32] != expected_signing_key {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if &ed_data[msg_off..msg_off + ORACLE_FULFILL_MSG_LEN] != expected_msg {
        return Err(ProgramError::InvalidInstructionData);
    }

    Ok(())
}

/// Assembles the callback CPI payload in SVM scratch heap (zero stack frame cost!) and invokes
/// `callback_program` signed by `OracleAuthorityPDA` (`[b"oracle_auth", &[oracle_auth_bump]]`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn invoke_consumer_callback(
    program_id: &Address,
    oracle_auth_bump: u8,
    callback_program_id: &Address,
    callback_discriminator: &[u8; 8],
    nonce: u64,
    manifest_pda: &[u8; 32],
    output_sha256: &[u8; 32],
    output_bytes: &[u8],
    oracle_auth_acc: &AccountView,
    callback_prog_acc: &AccountView,
    extra_accounts: &[AccountView],
) -> ProgramResult {
    if callback_prog_acc.address() != callback_program_id {
        return Err(ProgramError::IncorrectProgramId);
    }
    let bump_seed = [oracle_auth_bump];
    let expected_auth =
        Address::create_program_address(&[ORACLE_AUTH_SEED_PREFIX, &bump_seed], program_id)
            .map_err(|_| ProgramError::InvalidSeeds)?;
    if oracle_auth_acc.address() != &expected_auth {
        return Err(ProgramError::InvalidSeeds);
    }

    let payload_len = 82 + output_bytes.len();
    if payload_len > MAX_CALLBACK_PAYLOAD {
        return Err(ProgramError::InvalidInstructionData);
    }

    // Write CPI payload into SVM 32KB heap region (0x300000000) -> 0 bytes of stack!
    #[cfg(any(target_os = "solana", target_arch = "bpf"))]
    let cpi_buf: &mut [u8] = unsafe {
        let heap_ptr = pinocchio::entrypoint::HEAP_START_ADDRESS as *mut u8;
        core::slice::from_raw_parts_mut(heap_ptr, payload_len)
    };
    #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
    let mut host_dummy = [0u8; 82];
    #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
    let cpi_buf: &mut [u8] = &mut host_dummy;

    cpi_buf[0..8].copy_from_slice(callback_discriminator);
    cpi_buf[8..16].copy_from_slice(&nonce.to_le_bytes());
    cpi_buf[16..48].copy_from_slice(manifest_pda);
    cpi_buf[48..80].copy_from_slice(output_sha256);
    cpi_buf[80..82].copy_from_slice(&(output_bytes.len() as u16).to_le_bytes());
    #[cfg(any(target_os = "solana", target_arch = "bpf"))]
    cpi_buf[82..payload_len].copy_from_slice(output_bytes);

    // Support OracleAuthorityPDA signer + up to 4 consumer state accounts
    let extra_cnt = extra_accounts.len();
    if extra_cnt > 4 {
        return Err(ProgramError::InvalidArgument);
    }

    let mut ix_metas = [
        InstructionAccount::readonly_signer(oracle_auth_acc.address()),
        InstructionAccount::readonly(oracle_auth_acc.address()),
        InstructionAccount::readonly(oracle_auth_acc.address()),
        InstructionAccount::readonly(oracle_auth_acc.address()),
        InstructionAccount::readonly(oracle_auth_acc.address()),
    ];
    let mut cpi_views: [&AccountView; 5] = [
        oracle_auth_acc,
        oracle_auth_acc,
        oracle_auth_acc,
        oracle_auth_acc,
        oracle_auth_acc,
    ];
    let mut i = 0usize;
    while i < extra_cnt {
        let acc = &extra_accounts[i];
        ix_metas[1 + i] = InstructionAccount::new(acc.address(), acc.is_writable(), acc.is_signer());
        cpi_views[1 + i] = acc;
        i += 1;
    }

    let total_accs = 1 + extra_cnt;
    let cpi_ix = InstructionView {
        program_id: callback_program_id,
        accounts: &ix_metas[..total_accs],
        data: cpi_buf,
    };
    let seeds = [Seed::from(ORACLE_AUTH_SEED_PREFIX), Seed::from(&bump_seed)];
    let signer = Signer::from(&seeds);
    invoke_signed_with_bounds::<5, _>(&cpi_ix, &cpi_views[..total_accs], &[signer])
}

/// `0x02 FulfillInference`:
/// Data (36 + output_len): `[0x02, oracle_auth_bump(1B), thinking_sha256(32B), output_len(2B), output_bytes...]`
/// Accounts:
///   0: `enclave_pda` (R)
///   1: `request_pda` (W)
///   2: `burn_vault` (W)
///   3: `payout_authority` (W)
///   4: `refund_to` (W)
///   5: `instructions_sysvar` (R)
///   Optional if `callback_program_id != [0u8; 32]`:
///   6: `oracle_auth_pda` (R), 7: `callback_program` (R/exec), 8..: consumer accounts
#[inline(never)]
fn process_fulfill_inference(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.len() < 36 {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 6 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }

    let oracle_auth_bump = data[1];
    let mut thinking_sha256 = [0u8; 32];
    thinking_sha256.copy_from_slice(&data[2..34]);
    let output_len = u16::from_le_bytes([data[34], data[35]]) as usize;
    if data.len() != 36 + output_len {
        return Err(ProgramError::InvalidInstructionData);
    }
    let output_bytes = &data[36..];

    // 1. Validate EnclaveRecordPDA (ownership, canonical PDA seeds, active, non-expired)
    let (enclave_signing_key, enclave_payout, manifest_pda) = {
        let enclave_acc = &accounts[0];
        if !enclave_acc.owned_by(program_id) || enclave_acc.data_len() != ENCLAVE_RECORD_SIZE {
            return Err(ProgramError::IllegalOwner);
        }
        let e_data = enclave_acc.try_borrow()?;
        let enclave = EnclaveRecordState::from_bytes(&e_data)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if !enclave.is_active() {
            return Err(ProgramError::InvalidAccountData);
        }
        let clock = Clock::get()?;
        if clock.slot > enclave.expires_at_slot() {
            return Err(ProgramError::InvalidAccountData);
        }
        let e_bump = [enclave.bump];
        let expected_enclave = Address::create_program_address(
            &[ENCLAVE_SEED_PREFIX, &enclave.signing_key, &e_bump],
            program_id,
        )
        .map_err(|_| ProgramError::InvalidSeeds)?;
        if enclave_acc.address() != &expected_enclave {
            return Err(ProgramError::InvalidSeeds);
        }
        (enclave.signing_key, enclave.payout_authority, enclave.manifest_pda)
    };

    // 2. Validate PromptRequestPDA & enforce target_enclave_pda binding
    let (
        req_refund_to,
        callback_program_bytes,
        callback_disc,
        prompt_sha256,
        nonce,
        fee_lamports,
        seed,
        target_enclave_pda,
    ) = {
        let req_acc = &accounts[1];
        if !req_acc.owned_by(program_id) || req_acc.data_len() < REQUEST_HEADER_SIZE {
            return Err(ProgramError::IllegalOwner);
        }
        let r_data = req_acc.try_borrow()?;
        let hdr = PromptRequestHeader::from_bytes(&r_data)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if hdr.fulfilled != 0 {
            return Err(ProgramError::Immutable);
        }
        (
            hdr.refund_to,
            hdr.callback_program_id,
            hdr.callback_discriminator,
            hdr.prompt_sha256,
            hdr.nonce(),
            hdr.fee_lamports(),
            hdr.seed(),
            hdr.target_enclave_pda,
        )
    };

    // Enforce request-to-enclave binding: only the bound authorized EnclaveRecordPDA may fulfill!
    if accounts[0].address().as_array() != &target_enclave_pda {
        return Err(ProgramError::InvalidArgument);
    }

    // Enforce canonical burn_vault, payout_authority, refund_to writability & account distinctness
    if !accounts[1].is_writable()
        || !accounts[2].is_writable()
        || !accounts[3].is_writable()
        || !accounts[4].is_writable()
    {
        return Err(ProgramError::InvalidAccountData);
    }
    if accounts[2].address().as_array() != &CANONICAL_BURN_VAULT {
        return Err(ProgramError::InvalidArgument);
    }
    if accounts[3].address().as_array() != &enclave_payout {
        return Err(ProgramError::InvalidArgument);
    }
    if accounts[4].address().as_array() != &req_refund_to {
        return Err(ProgramError::InvalidArgument);
    }
    if accounts[1].address() == accounts[2].address()
        || accounts[1].address() == accounts[3].address()
        || accounts[1].address() == accounts[4].address()
        || accounts[2].address() == accounts[3].address()
        || accounts[2].address() == accounts[4].address()
    {
        return Err(ProgramError::InvalidAccountData);
    }

    // 3. Compute output_sha256 on-chain and verify preceding native Ed25519 precompile!
    let output_sha256 = svm_sha256(output_bytes);
    let expected_msg = OracleFulfillMessage {
        request_pda: *accounts[1].address().as_array(),
        manifest_pda,
        prompt_sha256,
        thinking_sha256,
        output_sha256,
        seed,
    }
    .encode();

    verify_preceding_ed25519_precompile(&accounts[5], &enclave_signing_key, &expected_msg)?;

    // 4. Optional Consumer Smart Contract CPI callback (signed by OracleAuthorityPDA)
    if callback_program_bytes != [0u8; 32] {
        if accounts.len() < 8 {
            return Err(ProgramError::NotEnoughAccountKeys);
        }
        let cb_prog = Address::new_from_array(callback_program_bytes);
        invoke_consumer_callback(
            program_id,
            oracle_auth_bump,
            &cb_prog,
            &callback_disc,
            nonce,
            &manifest_pda,
            &output_sha256,
            output_bytes,
            &accounts[6],
            &accounts[7],
            &accounts[8..],
        )?;
    }

    // 5. Route fee_lamports 50/50 (canonical BurnVault / payout_authority), zero PDA, refund 100% rent!
    let total_lamports = accounts[1].lamports();
    if total_lamports < fee_lamports {
        return Err(ProgramError::InsufficientFunds);
    }
    let burn_share = fee_lamports
        .checked_div(2)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    let operator_share = fee_lamports
        .checked_sub(burn_share)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    let rent_refund = total_lamports
        .checked_sub(fee_lamports)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    // Zero all request PDA bytes to prevent replay/revival
    {
        let mut r_data = accounts[1].try_borrow_mut()?;
        r_data.fill(0);
    }
    accounts[1].set_lamports(0);
    accounts[2].set_lamports(
        accounts[2]
            .lamports()
            .checked_add(burn_share)
            .ok_or(ProgramError::ArithmeticOverflow)?,
    );
    accounts[3].set_lamports(
        accounts[3]
            .lamports()
            .checked_add(operator_share)
            .ok_or(ProgramError::ArithmeticOverflow)?,
    );
    accounts[4].set_lamports(
        accounts[4]
            .lamports()
            .checked_add(rent_refund)
            .ok_or(ProgramError::ArithmeticOverflow)?,
    );

    Ok(())
}

/// `0x03 CancelExpiredRequest`:
/// Refunds 100% of `fee_lamports + rent` to `request.refund_to` once `clock.slot > expires_at_slot`.
/// Accounts: `[request_pda(W), refund_to(W)]`
#[inline(never)]
fn process_cancel_expired(program_id: &Address, accounts: &mut [AccountView]) -> ProgramResult {
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let (req_slice, rest) = accounts.split_at_mut(1);
    let req_acc = &mut req_slice[0];
    let refund_acc = &mut rest[0];

    if !req_acc.is_writable() || !refund_acc.is_writable() || req_acc.address() == refund_acc.address() {
        return Err(ProgramError::InvalidAccountData);
    }
    if !req_acc.owned_by(program_id) || req_acc.data_len() < REQUEST_HEADER_SIZE {
        return Err(ProgramError::IllegalOwner);
    }
    let (expected_refund, expires_at_slot) = {
        let r_data = req_acc.try_borrow()?;
        let hdr = PromptRequestHeader::from_bytes(&r_data)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if hdr.fulfilled != 0 {
            return Err(ProgramError::Immutable);
        }
        (hdr.refund_to, hdr.expires_at_slot())
    };

    if refund_acc.address().as_array() != &expected_refund {
        return Err(ProgramError::InvalidArgument);
    }
    let clock = Clock::get()?;
    if clock.slot <= expires_at_slot {
        return Err(ProgramError::InvalidArgument);
    }

    let total = req_acc.lamports();
    {
        let mut r_data = req_acc.try_borrow_mut()?;
        r_data.fill(0);
    }
    req_acc.set_lamports(0);
    refund_acc.set_lamports(
        refund_acc
            .lamports()
            .checked_add(total)
            .ok_or(ProgramError::ArithmeticOverflow)?,
    );
    Ok(())
}

/// `0x04 RevokeEnclave`:
/// Immediately deactivates an `EnclaveRecordPDA` (`active = 0`) by the authorized protocol registrar.
/// Accounts: `[registrar(S), enclave_pda(W)]`
#[inline(never)]
fn process_revoke_enclave(program_id: &Address, accounts: &mut [AccountView]) -> ProgramResult {
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let (reg_slice, rest) = accounts.split_at_mut(1);
    let registrar = &reg_slice[0];
    let enclave_acc = &mut rest[0];
    if !registrar.is_signer()
        || registrar.address().as_array() != &CANONICAL_PROTOCOL_AUTHORITY
    {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if !enclave_acc.is_writable()
        || !enclave_acc.owned_by(program_id)
        || enclave_acc.data_len() != ENCLAVE_RECORD_SIZE
    {
        return Err(ProgramError::IllegalOwner);
    }
    let mut dst = enclave_acc.try_borrow_mut()?;
    if dst[0..8] != ENCLAVE_DISCRIMINATOR {
        return Err(ProgramError::InvalidAccountData);
    }
    dst[161] = 0; // active = 0
    Ok(())
}
