#![no_std]

use pinocchio::{
    cpi::{set_return_data, Seed, Signer},
    error::ProgramError,
    sysvars::{rent::Rent, Sysvar},
    AccountView, Address, ProgramResult, Resize,
};
use pinocchio_system::instructions::{CreateAccount, Transfer};
use unbound_common::onchain::{
    encode_reflex_logits, eval_reflex_bitnet, ReflexWeightsHeader, CANONICAL_BURN_VAULT,
    CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY, CANONICAL_TREASURY,
    IX_REFLEX_FREEZE, IX_REFLEX_INFER_SYNC, IX_REFLEX_INIT, IX_REFLEX_WRITE_CHUNK,
    REFLEX_DISCRIMINATOR, REFLEX_HEADER_SIZE, REFLEX_IN_DIM, REFLEX_PDA_SIZE, REFLEX_SEED_PREFIX,
    REFLEX_WEIGHTS_BLOB_SIZE,
};

pub const SYSTEM_PROGRAM_ID: Address = Address::new_from_array([0u8; 32]);
pub const MANIFEST_DISCRIMINATOR: [u8; 8] = [0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e];
pub const MANIFEST_SEED_PREFIX: &[u8] = &[0xc5, 0xda, 0x46, 0xcc, 0x43, 0x0e, 0xcb, 0x0d];
pub const MANIFEST_MIN_LEN: usize = 144;
pub const INITIAL_CREATE_SPACE: usize = 10_240; // Solana SVM MAX_PERMITTED_DATA_INCREASE per ix
pub const MAX_REFLEX_CHUNK_BYTES: usize = 3_880; // Fits comfortably inside 4,096B txv1

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::program_entrypoint!(process_instruction);

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();

#[cfg(all(not(feature = "no-entrypoint"), not(test)))]
pinocchio::nostd_panic_handler!();

pub fn process_instruction(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.is_empty() {
        return Err(ProgramError::InvalidInstructionData);
    }
    match data[0] {
        IX_REFLEX_INIT => process_init(program_id, accounts, data),
        IX_REFLEX_WRITE_CHUNK => process_write_chunk(program_id, accounts, data),
        IX_REFLEX_FREEZE => process_freeze(program_id, accounts),
        IX_REFLEX_INFER_SYNC => process_infer_sync(program_id, accounts, data),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

/// `0x00 InitReflexPda`:
/// Data (76B): `[0x00, model_id(2B), bump(1B), distill_sha256(32B), manifest_program_id(32B), toll_lamports(8B)]`
/// Accounts: `[authority(WS), reflex_pda(W), parent_manifest_pda(R), system_program(R, opt if prealloc)]`
#[inline(never)]
fn process_init(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != 76 {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 3 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }

    let (first_two, rest) = accounts.split_at_mut(2);
    let (auth_slice, reflex_slice) = first_two.split_at_mut(1);
    let authority = &auth_slice[0];
    let reflex_acc = &mut reflex_slice[0];
    let manifest_acc = &rest[0];
    let has_sys_prog = rest.len() >= 2;

    if !authority.is_signer() || !reflex_acc.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if authority.address().as_array() != &CANONICAL_PROTOCOL_AUTHORITY {
        return Err(ProgramError::MissingRequiredSignature);
    }

    let model_id_bytes = [data[1], data[2]];
    let bump = data[3];
    let mut manifest_prog_bytes = [0u8; 32];
    manifest_prog_bytes.copy_from_slice(&data[36..68]);
    if manifest_prog_bytes != CANONICAL_MANIFEST_PROGRAM_ID {
        return Err(ProgramError::IncorrectProgramId);
    }
    let manifest_prog = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);

    // Verify parent ManifestPDA is owned by canonical unbound-manifest-prog, matches canonical PDA seeds
    // for this exact model_id, and is permanently frozen (frozen == 1).
    if !manifest_acc.owned_by(&manifest_prog) || manifest_acc.data_len() < MANIFEST_MIN_LEN {
        return Err(ProgramError::IllegalOwner);
    }
    {
        let m_data = manifest_acc.try_borrow()?;
        if m_data[0..8] != MANIFEST_DISCRIMINATOR || m_data[10] != 1 {
            return Err(ProgramError::InvalidAccountData);
        }
        if m_data[8..10] != model_id_bytes {
            return Err(ProgramError::InvalidAccountData);
        }
        let m_bump = [m_data[11]];
        let expected_manifest_pda = Address::create_program_address(
            &[MANIFEST_SEED_PREFIX, &model_id_bytes, &m_bump],
            &manifest_prog,
        )
        .map_err(|_| ProgramError::InvalidSeeds)?;
        if manifest_acc.address() != &expected_manifest_pda {
            return Err(ProgramError::InvalidSeeds);
        }
    }

    // Verify ReflexWeightsPDA canonical derivation
    let bump_seed = [bump];
    let expected_pda = Address::create_program_address(
        &[REFLEX_SEED_PREFIX, &model_id_bytes, &bump_seed],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    if reflex_acc.address() != &expected_pda {
        return Err(ProgramError::InvalidSeeds);
    }

    // Create PDA on-chain with full 67,776-byte rent-exempt balance and 10,240B initial space
    // (grown incrementally to 67,776B across WriteReflexChunk txs, respecting SVM 10KB growth cap)
    if reflex_acc.data_len() == 0 {
        if !has_sys_prog {
            return Err(ProgramError::NotEnoughAccountKeys);
        }
        if rest[1].address() != &SYSTEM_PROGRAM_ID {
            return Err(ProgramError::IncorrectProgramId);
        }
        let full_rent = Rent::get()?.try_minimum_balance(REFLEX_PDA_SIZE)?;
        let needed = full_rent.saturating_sub(reflex_acc.lamports());
        let seeds = [
            Seed::from(REFLEX_SEED_PREFIX),
            Seed::from(&model_id_bytes),
            Seed::from(&bump_seed),
        ];
        let signer = Signer::from(&seeds);
        CreateAccount {
            from: authority,
            to: reflex_acc,
            lamports: needed,
            space: INITIAL_CREATE_SPACE as u64,
            owner: program_id,
        }
        .invoke_signed(&[signer])?;
    } else if !reflex_acc.owned_by(program_id) || reflex_acc.data_len() < REFLEX_HEADER_SIZE {
        return Err(ProgramError::IllegalOwner);
    }

    let mut dst = reflex_acc.try_borrow_mut()?;
    if dst[0..8] == REFLEX_DISCRIMINATOR {
        return Err(ProgramError::AccountAlreadyInitialized);
    }

    dst[0..8].copy_from_slice(&REFLEX_DISCRIMINATOR);
    dst[8..10].copy_from_slice(&model_id_bytes);
    dst[10] = 0; // frozen = 0
    dst[11] = bump;
    dst[12..44].copy_from_slice(manifest_acc.address().as_ref());
    dst[44..76].copy_from_slice(&data[4..36]); // distill_sha256
    dst[76..80].copy_from_slice(&0u32.to_le_bytes()); // uploaded_bytes
    dst[80..112].copy_from_slice(authority.address().as_ref());
    dst[112..120].copy_from_slice(&data[68..76]); // toll_lamports
    dst[120..128].fill(0);

    Ok(())
}

/// `0x01 WriteReflexChunk`:
/// Data: `[0x01, offset: u32 LE, chunk_bytes (1..=3880B)]`
/// Accounts: `[authority(S), reflex_pda(W)]`
#[inline(never)]
fn process_write_chunk(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if data.len() <= 5 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let chunk = &data[5..];
    if chunk.len() > MAX_REFLEX_CHUNK_BYTES {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }

    let (auth_slice, rest) = accounts.split_at_mut(1);
    let authority = &auth_slice[0];
    let reflex_acc = &mut rest[0];
    if !authority.is_signer() || !reflex_acc.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if !reflex_acc.owned_by(program_id) || reflex_acc.data_len() < REFLEX_HEADER_SIZE {
        return Err(ProgramError::IllegalOwner);
    }

    let offset = u32::from_le_bytes([data[1], data[2], data[3], data[4]]) as usize;
    let end_in_blob = offset
        .checked_add(chunk.len())
        .ok_or(ProgramError::InvalidInstructionData)?;
    if end_in_blob > REFLEX_WEIGHTS_BLOB_SIZE {
        return Err(ProgramError::InvalidInstructionData);
    }
    let target_account_len = REFLEX_HEADER_SIZE + end_in_blob;

    // Validate header before any resize/write
    let prev_uploaded: u32 = {
        let cur = reflex_acc.try_borrow()?;
        let hdr = ReflexWeightsHeader::from_bytes(&cur)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if hdr.is_frozen() {
            return Err(ProgramError::Immutable);
        }
        if hdr.authority != *authority.address().as_array() {
            return Err(ProgramError::MissingRequiredSignature);
        }
        hdr.uploaded_bytes()
    };

    // Grow PDA incrementally if needed (<= 3,880B per tx, well under 10,240B SVM limit)
    if reflex_acc.data_len() < target_account_len {
        reflex_acc.resize(target_account_len)?;
    }

    let mut dst = reflex_acc.try_borrow_mut()?;
    let write_start = REFLEX_HEADER_SIZE + offset;
    dst[write_start..target_account_len].copy_from_slice(chunk);

    let new_uploaded = if (end_in_blob as u32) > prev_uploaded {
        end_in_blob as u32
    } else {
        prev_uploaded
    };
    dst[76..80].copy_from_slice(&new_uploaded.to_le_bytes());
    Ok(())
}

/// `0x02 FreezeReflexPda`:
/// Data: `[0x02]`
/// Accounts: `[authority(S), reflex_pda(W)]`
#[inline(never)]
fn process_freeze(program_id: &Address, accounts: &mut [AccountView]) -> ProgramResult {
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let (auth_slice, rest) = accounts.split_at_mut(1);
    let authority = &auth_slice[0];
    let reflex_acc = &mut rest[0];
    if !authority.is_signer() || !reflex_acc.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if !reflex_acc.owned_by(program_id) || reflex_acc.data_len() != REFLEX_PDA_SIZE {
        return Err(ProgramError::InvalidAccountData);
    }

    let mut dst = reflex_acc.try_borrow_mut()?;
    let hdr = ReflexWeightsHeader::from_bytes(&dst).map_err(|_| ProgramError::InvalidAccountData)?;
    if hdr.is_frozen() {
        return Err(ProgramError::Immutable);
    }
    if hdr.authority != *authority.address().as_array() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if hdr.uploaded_bytes() != REFLEX_WEIGHTS_BLOB_SIZE as u32 {
        return Err(ProgramError::InvalidAccountData);
    }

    dst[10] = 1; // Permanently frozen
    Ok(())
}

/// `0x03 InferSync`:
/// Data (257B): `[0x03, features_i8 (256B)]`
/// Accounts:
///   0: `reflex_pda` (R, frozen)
///   Optional if `toll_lamports > 0` and caller != authority:
///   1: `caller` (WS), 2: `burn_vault` (W), 3: `treasury` (W), 4: `system_program` (R)
#[inline(never)]
fn process_infer_sync(program_id: &Address, accounts: &[AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != 1 + REFLEX_IN_DIM {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.is_empty() {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let reflex_acc = &accounts[0];
    if !reflex_acc.owned_by(program_id) || reflex_acc.data_len() != REFLEX_PDA_SIZE {
        return Err(ProgramError::InvalidAccountData);
    }

    let (toll_lamports, authority_bytes) = {
        let acc_data = reflex_acc.try_borrow()?;
        let hdr = ReflexWeightsHeader::from_bytes(&acc_data)
            .map_err(|_| ProgramError::InvalidAccountData)?;
        if !hdr.is_frozen() {
            return Err(ProgramError::InvalidAccountData);
        }
        (hdr.toll_lamports(), hdr.authority)
    };

    // Enforced 50/50 canonical BurnVault + canonical Treasury micro-toll
    if toll_lamports > 0 {
        if accounts.len() < 2 {
            return Err(ProgramError::NotEnoughAccountKeys);
        }
        let caller = &accounts[1];
        if !caller.is_signer() {
            return Err(ProgramError::MissingRequiredSignature);
        }
        if caller.address().as_array() != &authority_bytes {
            if accounts.len() < 5 {
                return Err(ProgramError::NotEnoughAccountKeys);
            }
            let burn_vault = &accounts[2];
            let treasury = &accounts[3];
            let sys_prog = &accounts[4];
            if !burn_vault.is_writable()
                || burn_vault.address().as_array() != &CANONICAL_BURN_VAULT
            {
                return Err(ProgramError::InvalidArgument);
            }
            if !treasury.is_writable()
                || treasury.address().as_array() != &CANONICAL_TREASURY
            {
                return Err(ProgramError::InvalidArgument);
            }
            if sys_prog.address() != &SYSTEM_PROGRAM_ID {
                return Err(ProgramError::IncorrectProgramId);
            }
            let burn_share = toll_lamports
                .checked_div(2)
                .ok_or(ProgramError::ArithmeticOverflow)?;
            let treasury_share = toll_lamports
                .checked_sub(burn_share)
                .ok_or(ProgramError::ArithmeticOverflow)?;
            if burn_share > 0 {
                Transfer {
                    from: caller,
                    to: burn_vault,
                    lamports: burn_share,
                }
                .invoke()?;
            }
            if treasury_share > 0 {
                Transfer {
                    from: caller,
                    to: treasury,
                    lamports: treasury_share,
                }
                .invoke()?;
            }
        }
    }

    // Copy 256-byte i8 input vector (256 bytes on stack — strictly < 1,024B)
    let mut features = [0i8; REFLEX_IN_DIM];
    let mut i = 0usize;
    while i < REFLEX_IN_DIM {
        features[i] = data[1 + i] as i8;
        i += 1;
    }

    let acc_data = reflex_acc.try_borrow()?;
    let weights_blob = &acc_data[REFLEX_HEADER_SIZE..REFLEX_PDA_SIZE];
    let logits = eval_reflex_bitnet(weights_blob, &features)
        .map_err(|_| ProgramError::InvalidAccountData)?;
    let ret = encode_reflex_logits(&logits);
    set_return_data(&ret);
    Ok(())
}
