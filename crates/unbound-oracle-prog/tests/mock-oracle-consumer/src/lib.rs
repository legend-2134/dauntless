#![no_std]

use pinocchio::{error::ProgramError, AccountView, Address, ProgramResult};

pinocchio::program_entrypoint!(process_instruction);
pinocchio::no_allocator!();
pinocchio::nostd_panic_handler!();

pub const EXPECTED_CALLBACK_DISC: [u8; 8] = *b"UNB_CB01";

/// Mock Consumer Smart Contract receiving `UNBOUND-35B` oracle output via authenticated CPI.
///
/// Accounts:
///   0: `oracle_auth_pda` (SIGNER — proves callback originated from `unbound-oracle-prog`!)
///   1: `consumer_state` (W — stores `[disc(8) || nonce(8) || manifest_pda(32) || output_sha256(32) || output_len(2) || output_bytes]`)
#[inline(never)]
pub fn process_instruction(
    _program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if accounts.len() < 2 || data.len() < 82 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let (auth_slice, rest) = accounts.split_at_mut(1);
    let oracle_auth = &auth_slice[0];
    let state_acc = &mut rest[0];

    // 1-check cryptographic authentication of oracle callback!
    if !oracle_auth.is_signer() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if &data[0..8] != &EXPECTED_CALLBACK_DISC {
        return Err(ProgramError::InvalidInstructionData);
    }
    let output_len = u16::from_le_bytes([data[80], data[81]]) as usize;
    if data.len() != 82 + output_len {
        return Err(ProgramError::InvalidInstructionData);
    }

    let mut dst = state_acc.try_borrow_mut()?;
    if dst.len() < data.len() {
        return Err(ProgramError::AccountDataTooSmall);
    }
    dst[0..data.len()].copy_from_slice(data);
    Ok(())
}
