#![no_std]

use pinocchio::{
    cpi::{get_return_data, invoke, set_return_data},
    error::ProgramError,
    instruction::{InstructionAccount, InstructionView},
    AccountView, Address, ProgramResult,
};

pinocchio::program_entrypoint!(process_instruction);
pinocchio::no_allocator!();
pinocchio::nostd_panic_handler!();

/// Mock DeFi Caller program that synchronously CPIs into `unbound-reflex-prog::InferSync`,
/// reads the 32-byte `[i32; 8]` logits via `get_return_data()`, writes them into `output_acc`,
/// and re-emits them via `set_return_data`.
///
/// Accounts:
///   0: `reflex_program` (executable)
///   1: `reflex_pda` (readonly)
///   2: `output_acc` (writable, owned by this mock caller, len >= 32)
#[inline(never)]
pub fn process_instruction(
    _program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    if accounts.len() < 3 || data.len() != 257 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let (first_two, rest) = accounts.split_at_mut(2);
    let reflex_prog = &first_two[0];
    let reflex_pda = &first_two[1];
    let output_acc = &mut rest[0];

    let ix_accounts = [InstructionAccount::readonly(reflex_pda.address())];
    let cpi_ix = InstructionView {
        program_id: reflex_prog.address(),
        accounts: &ix_accounts,
        data,
    };
    invoke(&cpi_ix, &[reflex_pda])?;

    let ret = get_return_data().ok_or(ProgramError::InvalidAccountData)?;
    if ret.program_id() != reflex_prog.address() {
        return Err(ProgramError::IncorrectProgramId);
    }
    let ret_slice = ret.as_slice();
    if ret_slice.len() != 32 {
        return Err(ProgramError::InvalidAccountData);
    }

    let mut out = output_acc.try_borrow_mut()?;
    if out.len() < 32 {
        return Err(ProgramError::InvalidAccountData);
    }
    out[0..32].copy_from_slice(ret_slice);
    set_return_data(ret_slice);
    Ok(())
}
