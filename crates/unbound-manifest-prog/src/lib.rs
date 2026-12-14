#![no_std]

use pinocchio::{
    cpi::{invoke_signed, Seed, Signer},
    entrypoint::lazy::{InstructionContext, MaybeAccount},
    error::ProgramError,
    instruction::{InstructionAccount, InstructionView},
    sysvars::{rent::Rent, Sysvar},
    Address, ProgramResult,
};

pub const SYSTEM_PROGRAM_ID: Address = Address::new_from_array([0u8; 32]);

/// Authorized protocol authority required to finalize new `ManifestPDA` slots (`95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`).
pub const CANONICAL_PROTOCOL_AUTHORITY: [u8; 32] = [
    119, 238, 86, 240, 245, 255, 44, 1, 69, 44, 4, 205, 190, 130, 11, 131, 119, 214, 172, 150, 174,
    185, 167, 2, 40, 170, 13, 247, 151, 185, 202, 110,
];

pub const MANIFEST_DISCRIMINATOR: [u8; 8] = [0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e];
pub const MANIFEST_SEED_PREFIX: &[u8] = &[0xc5, 0xda, 0x46, 0xcc, 0x43, 0x0e, 0xcb, 0x0d];
pub const MANIFEST_SIZE: usize = 144;

pub const IX_INSCRIBE_CHUNK: u8 = 0x00;
pub const IX_FINALIZE_MANIFEST: u8 = 0x01;

pub const CHUNK_HEADER_SIZE: usize = 7;
pub const MAX_CHUNK_PAYLOAD: usize = 3904;
pub const FINALIZE_IX_DATA_LEN: usize = 128;

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::lazy_program_entrypoint!(process_instruction);

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();

#[cfg(all(not(feature = "no-entrypoint"), not(test)))]
pinocchio::nostd_panic_handler!();

/// Entrypoint using Pinocchio v0.12 `lazy_program_entrypoint!` (SIMD-0321 `r2` direct
/// instruction-data access).
///
/// - `0x00` (`InscribeChunk`): zero-account fast path validating
///   `[0x00, model_id (2B), chunk_idx (4B), payload (1..=3904B)]` without deserializing
///   any accounts (<100 CUs).
/// - `0x01` (`FinalizeManifest`): verifies signer, PDA ownership, PDA seed derivation,
///   and `frozen == 0`, writes the 112-byte `ManifestState` with `frozen = 1`, and
///   permanently rejects all subsequent mutations with `ProgramError::Immutable`.
pub fn process_instruction(mut ctx: InstructionContext) -> ProgramResult {
    let data = ctx.instruction_data();
    if data.is_empty() {
        return Err(ProgramError::InvalidInstructionData);
    }

    match data[0] {
        IX_INSCRIBE_CHUNK => process_inscribe_chunk(data, ctx.remaining()),
        IX_FINALIZE_MANIFEST => {
            if data.len() != FINALIZE_IX_DATA_LEN {
                return Err(ProgramError::InvalidInstructionData);
            }
            let mut ix_buf = [0u8; FINALIZE_IX_DATA_LEN];
            ix_buf.copy_from_slice(data);
            process_finalize_manifest(&mut ctx, &ix_buf)
        }
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

#[inline(always)]
fn process_inscribe_chunk(data: &[u8], num_accounts: u64) -> ProgramResult {
    // Enforce zero instruction accounts to guarantee zero write-lock contention.
    if num_accounts != 0 {
        return Err(ProgramError::InvalidAccountData);
    }
    let len = data.len();
    if len <= CHUNK_HEADER_SIZE || len > CHUNK_HEADER_SIZE + MAX_CHUNK_PAYLOAD {
        return Err(ProgramError::InvalidInstructionData);
    }
    Ok(())
}

fn process_finalize_manifest(ctx: &mut InstructionContext, data: &[u8]) -> ProgramResult {
    if data.len() != FINALIZE_IX_DATA_LEN {
        return Err(ProgramError::InvalidInstructionData);
    }

    let model_id_bytes = [data[1], data[2]];
    let bump = data[3];
    let total_chunks = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    let archive_bytes = u64::from_le_bytes([
        data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
    ]);
    let start_slot = u64::from_le_bytes([
        data[16], data[17], data[18], data[19], data[20], data[21], data[22], data[23],
    ]);
    let end_slot = u64::from_le_bytes([
        data[24], data[25], data[26], data[27], data[28], data[29], data[30], data[31],
    ]);

    if total_chunks == 0 || archive_bytes == 0 || end_slot < start_slot {
        return Err(ProgramError::InvalidInstructionData);
    }

    let authority = match ctx.next_account()? {
        MaybeAccount::Account(acc) => acc,
        MaybeAccount::Duplicated(_) => return Err(ProgramError::InvalidAccountData),
    };
    if !authority.is_signer() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if authority.address().as_array() != &CANONICAL_PROTOCOL_AUTHORITY {
        return Err(ProgramError::MissingRequiredSignature);
    }

    let mut manifest_acc = match ctx.next_account()? {
        MaybeAccount::Account(acc) => acc,
        MaybeAccount::Duplicated(_) => return Err(ProgramError::InvalidAccountData),
    };
    if !manifest_acc.is_writable() {
        return Err(ProgramError::InvalidAccountData);
    }

    let program_id = Address::new_from_array(*ctx.program_id().as_array());
    let bump_seed = [bump];
    let expected_pda = Address::create_program_address(
        &[MANIFEST_SEED_PREFIX, &model_id_bytes, &bump_seed],
        &program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    if manifest_acc.address() != &expected_pda {
        return Err(ProgramError::InvalidSeeds);
    }

    // If the PDA has not been pre-allocated yet (fresh Devnet/Mainnet account owned by
    // SystemProgram with 0 bytes), create & fund it via signed SystemProgram::CreateAccount CPI.
    if manifest_acc.owned_by(&SYSTEM_PROGRAM_ID) && manifest_acc.data_len() == 0 {
        if !authority.is_writable() {
            return Err(ProgramError::InvalidAccountData);
        }
        let sys_acc = match ctx.next_account()? {
            MaybeAccount::Account(acc) => acc,
            MaybeAccount::Duplicated(_) => return Err(ProgramError::InvalidAccountData),
        };
        if sys_acc.address() != &SYSTEM_PROGRAM_ID {
            return Err(ProgramError::IncorrectProgramId);
        }

        let rent = Rent::get()?;
        let required_lamports = rent.try_minimum_balance(MANIFEST_SIZE)?;
        let existing_lamports = manifest_acc.lamports();
        let transfer_lamports = required_lamports.saturating_sub(existing_lamports);

        let mut create_data = [0u8; 52];
        // SystemInstruction::CreateAccount = 0u32 LE
        create_data[0..4].copy_from_slice(&0u32.to_le_bytes());
        create_data[4..12].copy_from_slice(&transfer_lamports.to_le_bytes());
        create_data[12..20].copy_from_slice(&(MANIFEST_SIZE as u64).to_le_bytes());
        create_data[20..52].copy_from_slice(program_id.as_ref());

        let ix_accounts = [
            InstructionAccount::writable_signer(authority.address()),
            InstructionAccount::writable_signer(manifest_acc.address()),
        ];
        let create_ix = InstructionView {
            program_id: &SYSTEM_PROGRAM_ID,
            accounts: &ix_accounts,
            data: &create_data,
        };
        let seeds = [
            Seed::from(MANIFEST_SEED_PREFIX),
            Seed::from(&model_id_bytes),
            Seed::from(&bump_seed),
        ];
        let signer = Signer::from(&seeds);
        invoke_signed(&create_ix, &[&authority, &manifest_acc], &[signer])?;
    } else if !manifest_acc.owned_by(&program_id) {
        return Err(ProgramError::IllegalOwner);
    }

    if manifest_acc.data_len() != MANIFEST_SIZE {
        return Err(ProgramError::InvalidAccountData);
    }

    let mut account_data = manifest_acc.try_borrow_mut()?;
    // Permanently reject any mutation once frozen != 0.
    if account_data[10] != 0 {
        return Err(ProgramError::Immutable);
    }

    account_data[0..8].copy_from_slice(&MANIFEST_DISCRIMINATOR);
    account_data[8..10].copy_from_slice(&model_id_bytes);
    account_data[10] = 1; // frozen = 1 (permanent)
    account_data[11] = bump;
    account_data[12..16].copy_from_slice(&data[4..8]); // total_chunks
    account_data[16..24].copy_from_slice(&data[8..16]); // archive_bytes
    account_data[24..32].copy_from_slice(&data[16..24]); // start_slot
    account_data[32..40].copy_from_slice(&data[24..32]); // end_slot
    account_data[40..72].copy_from_slice(&data[32..64]); // merkle_root
    account_data[72..104].copy_from_slice(&data[64..96]); // gguf_sha256
    account_data[104..136].copy_from_slice(&data[96..128]); // cloak_key (ChaCha20 reveal)
    account_data[136..144].fill(0); // reserved

    Ok(())
}
