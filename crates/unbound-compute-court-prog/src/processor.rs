//! Pinocchio sBPFv3 instruction processor for `ComputeCourt`.
//!
//! All handlers are strictly `#![no_std]`, zero-allocation, zero-floating-point, and respect
//! Solana's 4KB sBPFv3 stack frame budget.

use crate::receipt::{ChunkVoucherView, CommitmentReceiptView, VOUCHER_PREIMAGE_LEN};
use crate::state::*;
use crate::tile::{
    acc_from_bytes, compute_initial_state_hash, eval_single_tile_expected_hash, state_hash,
    ACC_BYTES, Q4K_BLOCK_BYTES, X_Q20_BYTES,
};
use pinocchio::{
    cpi::{Seed, Signer},
    error::ProgramError,
    sysvars::{clock::Clock, rent::Rent, Sysvar},
    AccountView, Address, ProgramResult,
};
use pinocchio_system::instructions::{Allocate, Assign, CreateAccount, Transfer};
use unbound_common::onchain::{CANONICAL_BURN_VAULT, CANONICAL_TREASURY};
use unbound_common::vminfer::engine::{climb, tile_leaf, tree_depth, Sha};

pub const LOTTERY_COMMIT_DOMAIN: &[u8; 12] = b"CC_LOTR_V1\0\0";

/// SHA-256 implementation backed by `sol_sha256` syscall on sBPFv3 and `sha2::Sha256` on host.
pub struct CourtSha;

impl Sha for CourtSha {
    #[inline(always)]
    fn hashv(parts: &[&[u8]]) -> [u8; 32] {
        #[cfg(any(target_os = "solana", target_arch = "bpf"))]
        {
            let mut out = [0u8; 32];
            // SAFETY: Rust slice fat pointers have the `(ptr, len)` layout read by `sol_sha256`.
            unsafe {
                pinocchio::syscalls::sol_sha256(
                    parts.as_ptr().cast::<u8>(),
                    parts.len() as u64,
                    out.as_mut_ptr(),
                );
            }
            out
        }
        #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
        {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            for p in parts {
                h.update(p);
            }
            h.finalize().into()
        }
    }
}

#[inline(never)]
pub fn process_instruction(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    let Some(&ix) = data.first() else {
        return Err(ProgramError::InvalidInstructionData);
    };
    match ix {
        IX_REGISTER_NODE => process_register_node(program_id, accounts, data),
        IX_TOP_UP_BOND => process_top_up_bond(program_id, accounts, data),
        IX_REQUEST_UNBOND => process_request_unbond(program_id, accounts, data),
        IX_WITHDRAW_BOND => process_withdraw_bond(program_id, accounts, data),
        IX_OPEN_DISPUTE => process_open_dispute(program_id, accounts, data),
        IX_BISECT_STEP => process_bisect_step(program_id, accounts, data),
        IX_TIMEOUT_SLASH => process_timeout_slash(program_id, accounts, data),
        IX_RESOLVE_SINGLE_TILE => process_resolve_single_tile(program_id, accounts, data),
        IX_OPEN_SESSION_ESCROW => process_open_session_escrow(program_id, accounts, data),
        IX_SETTLE_CHUNK_VOUCHER => process_settle_chunk_voucher(program_id, accounts, data),
        IX_CLOSE_SESSION_ESCROW => process_close_session_escrow(program_id, accounts, data),
        IX_LOTTERY_COMMIT => process_lottery_commit(program_id, accounts, data),
        IX_LOTTERY_REVEAL => process_lottery_reveal(program_id, accounts, data),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

// ============================================================================
// Shared Helpers
// ============================================================================

#[inline(always)]
fn check(ok: bool, err: ProgramError) -> ProgramResult {
    if ok {
        Ok(())
    } else {
        Err(err)
    }
}

#[inline(always)]
fn read_u16_checked(buf: &[u8], off: usize) -> Result<u16, ProgramError> {
    if off + 2 > buf.len() {
        return Err(ProgramError::InvalidAccountData);
    }
    Ok(u16::from_le_bytes([buf[off], buf[off + 1]]))
}

/// Dust-safe PDA creation funding `rent_minimum(space) + extra_lamports`.
#[inline(never)]
fn create_pda_with_extra(
    payer: &AccountView,
    to: &AccountView,
    space: usize,
    extra_lamports: u64,
    owner: &Address,
    seeds: &[Seed],
) -> ProgramResult {
    check(to.data_len() == 0 && !to.owned_by(owner), ProgramError::AccountAlreadyInitialized)?;
    let rent = Rent::get()?.try_minimum_balance(space)?;
    let target = rent
        .checked_add(extra_lamports)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    let signer = [Signer::from(seeds)];
    let have = to.lamports();
    if have == 0 {
        return CreateAccount {
            from: payer,
            to,
            lamports: target,
            space: space as u64,
            owner,
        }
        .invoke_signed(&signer);
    }
    if have < target {
        Transfer {
            from: payer,
            to,
            lamports: target - have,
        }
        .invoke()?;
    }
    Allocate {
        account: to,
        space: space as u64,
    }
    .invoke_signed(&signer)?;
    Assign { account: to, owner }.invoke_signed(&signer)
}

/// Transfers `amount` lamports from a program-owned PDA while preserving rent exemption.
#[inline(never)]
fn transfer_from_pda(
    program_id: &Address,
    from: &mut AccountView,
    to: &mut AccountView,
    amount: u64,
) -> ProgramResult {
    if amount == 0 {
        return Ok(());
    }
    check(from.owned_by(program_id), ProgramError::IllegalOwner)?;
    check(from.is_writable() && to.is_writable(), ProgramError::InvalidAccountData)?;
    check(from.address() != to.address(), ProgramError::InvalidAccountData)?;
    let rent_min = Rent::get()?.try_minimum_balance(from.data_len())?;
    let from_bal = from.lamports();
    let remaining = from_bal
        .checked_sub(amount)
        .ok_or(ProgramError::InsufficientFunds)?;
    check(remaining >= rent_min, ProgramError::InsufficientFunds)?;
    let to_new = to
        .lamports()
        .checked_add(amount)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    from.set_lamports(remaining);
    to.set_lamports(to_new);
    Ok(())
}

/// Hardened Ed25519 precompile sysvar introspection.
///
/// Enforces:
/// - Immediately preceding instruction (`cur_ix - 1`) is `Ed25519SigVerify`
/// - Zero accounts on the Ed25519 precompile instruction
/// - Single signature (`num_signatures == 1`, `padding == 0`)
/// - `u16::MAX` self-instruction offsets for signature, pubkey, and message
/// - Exact byte-for-byte match on `expected_signing_key` and `expected_msg`
#[inline(never)]
fn verify_preceding_ed25519_precompile(
    ix_sysvar: &AccountView,
    expected_signing_key: &[u8; 32],
    expected_msg: &[u8],
) -> ProgramResult {
    check(ix_sysvar.address() == &SYSVAR_INSTRUCTIONS_ID, ProgramError::InvalidArgument)?;
    let sys_data = ix_sysvar.try_borrow()?;
    check(sys_data.len() >= 4, ProgramError::InvalidAccountData)?;

    let num_ixs = read_u16_checked(&sys_data, 0)? as usize;
    let cur_ix = read_u16_checked(&sys_data, sys_data.len() - 2)? as usize;
    check(cur_ix > 0 && cur_ix < num_ixs, ProgramError::InvalidInstructionData)?;

    let prev_ix = cur_ix - 1;
    let prev_off = read_u16_checked(&sys_data, 2 + prev_ix * 2)? as usize;
    let prev_num_accounts = read_u16_checked(&sys_data, prev_off)? as usize;
    check(prev_num_accounts == 0, ProgramError::InvalidInstructionData)?;

    let prog_off = prev_off + 2;
    check(prog_off + 34 <= sys_data.len(), ProgramError::InvalidAccountData)?;
    check(
        &sys_data[prog_off..prog_off + 32] == ED25519_PROGRAM_ID.as_ref(),
        ProgramError::IncorrectProgramId,
    )?;

    let ix_data_len = read_u16_checked(&sys_data, prog_off + 32)? as usize;
    let ix_data_start = prog_off + 34;
    check(ix_data_start + ix_data_len <= sys_data.len(), ProgramError::InvalidAccountData)?;
    let ed_data = &sys_data[ix_data_start..ix_data_start + ix_data_len];

    check(ed_data.len() >= 16, ProgramError::InvalidInstructionData)?;
    check(ed_data[0] == 1 && ed_data[1] == 0, ProgramError::InvalidInstructionData)?;

    let sig_off = read_u16_checked(ed_data, 2)? as usize;
    let sig_ix = read_u16_checked(ed_data, 4)?;
    let pk_off = read_u16_checked(ed_data, 6)? as usize;
    let pk_ix = read_u16_checked(ed_data, 8)?;
    let msg_off = read_u16_checked(ed_data, 10)? as usize;
    let msg_size = read_u16_checked(ed_data, 12)? as usize;
    let msg_ix = read_u16_checked(ed_data, 14)?;

    check(
        sig_ix == u16::MAX && pk_ix == u16::MAX && msg_ix == u16::MAX,
        ProgramError::InvalidInstructionData,
    )?;
    check(msg_size == expected_msg.len(), ProgramError::InvalidInstructionData)?;
    check(
        sig_off.saturating_add(64) <= ed_data.len()
            && pk_off.saturating_add(32) <= ed_data.len()
            && msg_off.saturating_add(msg_size) <= ed_data.len(),
        ProgramError::InvalidInstructionData,
    )?;
    check(
        &ed_data[pk_off..pk_off + 32] == expected_signing_key,
        ProgramError::MissingRequiredSignature,
    )?;
    check(
        &ed_data[msg_off..msg_off + msg_size] == expected_msg,
        ProgramError::InvalidInstructionData,
    )?;
    Ok(())
}

fn verify_node_pda(
    program_id: &Address,
    node_acc: &AccountView,
    expected_node_key: Option<&[u8; 32]>,
) -> Result<NodeBondAccount, ProgramError> {
    check(node_acc.owned_by(program_id), ProgramError::IllegalOwner)?;
    let data = node_acc.try_borrow()?;
    let node = NodeBondAccount::from_bytes(&data)?;
    if let Some(k) = expected_node_key {
        check(&node.node_pubkey == k, ProgramError::InvalidAccountData)?;
    }
    let bump = [node.bump];
    let expected = Address::create_program_address(&[NODE_SEED, &node.node_pubkey, &bump], program_id)
        .map_err(|_| ProgramError::InvalidSeeds)?;
    check(node_acc.address() == &expected, ProgramError::InvalidSeeds)?;
    Ok(node)
}

fn verify_dispute_pda(
    program_id: &Address,
    dispute_acc: &AccountView,
) -> Result<DisputeAccount, ProgramError> {
    check(dispute_acc.owned_by(program_id), ProgramError::IllegalOwner)?;
    let data = dispute_acc.try_borrow()?;
    let disp = DisputeAccount::from_bytes(&data)?;
    let bump = [disp.bump];
    let expected =
        Address::create_program_address(&[DISPUTE_SEED, &disp.session_id, &bump], program_id)
            .map_err(|_| ProgramError::InvalidSeeds)?;
    check(dispute_acc.address() == &expected, ProgramError::InvalidSeeds)?;
    Ok(disp)
}

fn verify_escrow_pda(
    program_id: &Address,
    escrow_acc: &AccountView,
) -> Result<SessionEscrowAccount, ProgramError> {
    check(escrow_acc.owned_by(program_id), ProgramError::IllegalOwner)?;
    let data = escrow_acc.try_borrow()?;
    let escr = SessionEscrowAccount::from_bytes(&data)?;
    let bump = [escr.bump];
    let expected =
        Address::create_program_address(&[ESCROW_SEED, &escr.session_id, &bump], program_id)
            .map_err(|_| ProgramError::InvalidSeeds)?;
    check(escrow_acc.address() == &expected, ProgramError::InvalidSeeds)?;
    Ok(escr)
}

fn verify_lottery_pda(
    program_id: &Address,
    lottery_acc: &AccountView,
) -> Result<WatchtowerLotteryPool, ProgramError> {
    check(lottery_acc.owned_by(program_id), ProgramError::IllegalOwner)?;
    let data = lottery_acc.try_borrow()?;
    let pool = WatchtowerLotteryPool::from_bytes(&data)?;
    let bump = [pool.bump];
    let expected = Address::create_program_address(&[LOTTERY_SEED, &bump], program_id)
        .map_err(|_| ProgramError::InvalidSeeds)?;
    check(lottery_acc.address() == &expected, ProgramError::InvalidSeeds)?;
    Ok(pool)
}

#[inline(always)]
fn is_pow2_ge2(n: u16) -> bool {
    n >= 2 && (n & (n - 1)) == 0
}

#[inline(always)]
fn log2_u16(n: u16) -> u8 {
    n.trailing_zeros() as u8
}

/// Applies the node-slashed outcome: 50% of `slash_stake` from `node_pda` to challenger,
/// 50% to protocol treasury/burn (`CANONICAL_BURN_VAULT`), and refunds challenger's counter-bond
/// from `dispute_pda`.
#[inline(never)]
fn execute_slash_node(
    program_id: &Address,
    dispute_acc: &mut AccountView,
    node_acc: &mut AccountView,
    challenger_payout: &mut AccountView,
    treasury: &mut AccountView,
    dispute: &mut DisputeAccount,
    node: &mut NodeBondAccount,
) -> ProgramResult {
    let stake = dispute.slash_stake;
    node.bond_lamports = node
        .bond_lamports
        .checked_sub(stake)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    node.locked_bond_lamports = node
        .locked_bond_lamports
        .checked_sub(stake)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    node.active_disputes = node.active_disputes.saturating_sub(1);
    node.slashed_count = node.slashed_count.saturating_add(1);
    if node.bond_lamports < MIN_NODE_BOND_LAMPORTS {
        node.status = NODE_STATUS_SLASHED;
    }

    let challenger_reward = stake / 2;
    let treasury_burn = stake - challenger_reward;

    // 50% of slashed bond -> challenger; 50% -> protocol burn/treasury
    transfer_from_pda(program_id, node_acc, challenger_payout, challenger_reward)?;
    transfer_from_pda(program_id, node_acc, treasury, treasury_burn)?;
    // Return challenger's symmetric counter-bond from dispute PDA
    transfer_from_pda(program_id, dispute_acc, challenger_payout, stake)?;

    dispute.status = DISPUTE_STATUS_NODE_SLASHED;
    {
        let mut n_dst = node_acc.try_borrow_mut()?;
        node.write_to(&mut n_dst)?;
    }
    {
        let mut d_dst = dispute_acc.try_borrow_mut()?;
        dispute.write_to(&mut d_dst)?;
    }
    Ok(())
}

/// Applies the false-challenger-slashed outcome: unlocks defender's locked bond and forfeits
/// 100% of challenger's counter-bond straight into the honest node's bond PDA.
#[inline(never)]
fn execute_slash_challenger(
    program_id: &Address,
    dispute_acc: &mut AccountView,
    node_acc: &mut AccountView,
    dispute: &mut DisputeAccount,
    node: &mut NodeBondAccount,
) -> ProgramResult {
    let stake = dispute.slash_stake;
    node.locked_bond_lamports = node
        .locked_bond_lamports
        .checked_sub(stake)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    node.active_disputes = node.active_disputes.saturating_sub(1);
    node.bond_lamports = node
        .bond_lamports
        .checked_add(stake)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    // 100% of challenger counter-bond -> honest node bond PDA
    transfer_from_pda(program_id, dispute_acc, node_acc, stake)?;

    dispute.status = DISPUTE_STATUS_CHALLENGER_SLASHED;
    {
        let mut n_dst = node_acc.try_borrow_mut()?;
        node.write_to(&mut n_dst)?;
    }
    {
        let mut d_dst = dispute_acc.try_borrow_mut()?;
        dispute.write_to(&mut d_dst)?;
    }
    Ok(())
}

// ============================================================================
// 1. Bonded GPU Node Registry Handlers
// ============================================================================

/// `0x00 RegisterNode`
/// Data (10B): `[0x00, bump(1B), bond_lamports(8B LE)]`
/// Accounts: `[operator(W,S), node_pubkey(S), node_pda(W), system_program(R)]`
#[inline(never)]
fn process_register_node(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 10, ProgramError::InvalidInstructionData)?;
    let [operator, node_key, node_acc, sys_prog, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(sys_prog.address() == &SYSTEM_PROGRAM_ID, ProgramError::IncorrectProgramId)?;
    check(
        operator.is_signer() && node_key.is_signer() && node_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let bump = data[1];
    let bond_lamports = read_u64(data, 2);
    check(bond_lamports >= MIN_NODE_BOND_LAMPORTS, CourtError::BondBelowMinimum.into())?;

    let bump_seed = [bump];
    let expected = Address::create_program_address(
        &[NODE_SEED, node_key.address().as_ref(), &bump_seed],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    check(node_acc.address() == &expected, ProgramError::InvalidSeeds)?;

    let seeds = [
        Seed::from(NODE_SEED),
        Seed::from(node_key.address().as_ref()),
        Seed::from(&bump_seed),
    ];
    create_pda_with_extra(operator, node_acc, NODE_BOND_SIZE, bond_lamports, program_id, &seeds)?;

    let node = NodeBondAccount {
        node_pubkey: *node_key.address().as_array(),
        operator: *operator.address().as_array(),
        bond_lamports,
        locked_bond_lamports: 0,
        unbond_requested_slot: 0,
        unbond_ready_slot: 0,
        active_disputes: 0,
        slashed_count: 0,
        status: NODE_STATUS_ACTIVE,
        bump,
    };
    let mut dst = node_acc.try_borrow_mut()?;
    node.write_to(&mut dst)
}

/// `0x01 TopUpBond`
/// Data (9B): `[0x01, amount_lamports(8B LE)]`
/// Accounts: `[funder(W,S), node_pda(W), system_program(R)]`
#[inline(never)]
fn process_top_up_bond(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 9, ProgramError::InvalidInstructionData)?;
    let [funder, node_acc, sys_prog, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(sys_prog.address() == &SYSTEM_PROGRAM_ID, ProgramError::IncorrectProgramId)?;
    check(funder.is_signer() && node_acc.is_writable(), ProgramError::MissingRequiredSignature)?;

    let amount = read_u64(data, 1);
    check(amount > 0, ProgramError::InvalidInstructionData)?;

    let mut node = verify_node_pda(program_id, node_acc, None)?;
    check(
        node.status == NODE_STATUS_ACTIVE
            || node.status == NODE_STATUS_SLASHED
            || node.status == NODE_STATUS_INACTIVE,
        CourtError::InvalidNodeStatus.into(),
    )?;

    Transfer {
        from: funder,
        to: node_acc,
        lamports: amount,
    }
    .invoke()?;

    node.bond_lamports = node
        .bond_lamports
        .checked_add(amount)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    if node.status != NODE_STATUS_ACTIVE && node.available_bond() >= MIN_NODE_BOND_LAMPORTS {
        node.status = NODE_STATUS_ACTIVE;
    }

    let mut dst = node_acc.try_borrow_mut()?;
    node.write_to(&mut dst)
}

/// `0x02 RequestUnbond`
/// Data (1B): `[0x02]`
/// Accounts: `[operator(S), node_pda(W)]`
#[inline(never)]
fn process_request_unbond(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 1, ProgramError::InvalidInstructionData)?;
    let [operator, node_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(operator.is_signer() && node_acc.is_writable(), ProgramError::MissingRequiredSignature)?;

    let mut node = verify_node_pda(program_id, node_acc, None)?;
    check(
        operator.address().as_array() == &node.operator,
        ProgramError::MissingRequiredSignature,
    )?;
    check(
        node.status == NODE_STATUS_ACTIVE || node.status == NODE_STATUS_SLASHED,
        CourtError::InvalidNodeStatus.into(),
    )?;
    check(node.active_disputes == 0, CourtError::ActiveDisputesRemain.into())?;

    let slot = Clock::get()?.slot;
    node.status = NODE_STATUS_UNBONDING;
    node.unbond_requested_slot = slot;
    node.unbond_ready_slot = slot.saturating_add(UNBOND_COOLDOWN_SLOTS);

    let mut dst = node_acc.try_borrow_mut()?;
    node.write_to(&mut dst)
}

/// `0x03 WithdrawBond`
/// Data (1B): `[0x03]`
/// Accounts: `[operator(W,S), node_pda(W)]`
#[inline(never)]
fn process_withdraw_bond(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 1, ProgramError::InvalidInstructionData)?;
    let [operator, node_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(
        operator.is_signer() && operator.is_writable() && node_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut node = verify_node_pda(program_id, node_acc, None)?;
    check(
        operator.address().as_array() == &node.operator,
        ProgramError::MissingRequiredSignature,
    )?;
    check(node.status == NODE_STATUS_UNBONDING, CourtError::InvalidNodeStatus.into())?;
    check(
        node.active_disputes == 0 && node.locked_bond_lamports == 0,
        CourtError::ActiveDisputesRemain.into(),
    )?;

    let slot = Clock::get()?.slot;
    check(slot >= node.unbond_ready_slot, CourtError::UnbondCooldownActive.into())?;

    let withdraw_amt = node.bond_lamports;
    node.bond_lamports = 0;
    node.status = NODE_STATUS_INACTIVE;
    node.unbond_requested_slot = 0;
    node.unbond_ready_slot = 0;

    transfer_from_pda(program_id, node_acc, operator, withdraw_amt)?;

    let mut dst = node_acc.try_borrow_mut()?;
    node.write_to(&mut dst)
}

// ============================================================================
// 2. Interactive 6-Round Bisection Court Handlers
// ============================================================================

/// `0x04 OpenDispute`
/// Data (51 + receipt_preimage_len):
///   `[0x04, bump(1B), slash_stake(8B), layer_count(2B), phase_count(2B), tile_count(2B),
///     round_shift(1B), model_weight_root(32B), receipt_len(2B), receipt_preimage...]`
/// Accounts: `[challenger(W,S), node_pda(W), dispute_pda(W), instructions_sysvar(R), system_program(R)]`
/// Preceding instruction MUST be `Ed25519SigVerify` for `(receipt.node_pubkey, receipt_preimage)`.
#[inline(never)]
fn process_open_dispute(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() >= 51, ProgramError::InvalidInstructionData)?;
    let [challenger, node_acc, dispute_acc, ix_sysvar, sys_prog, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(sys_prog.address() == &SYSTEM_PROGRAM_ID, ProgramError::IncorrectProgramId)?;
    check(
        challenger.is_signer() && node_acc.is_writable() && dispute_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let bump = data[1];
    let slash_stake = read_u64(data, 2);
    let layer_count = read_u16(data, 10);
    let phase_count = read_u16(data, 12);
    let tile_count = read_u16(data, 14);
    let round_shift = data[16];
    let model_weight_root = read_32(data, 17);
    let receipt_len = read_u16(data, 49) as usize;
    check(data.len() == 51 + receipt_len, ProgramError::InvalidInstructionData)?;

    check(
        is_pow2_ge2(layer_count) && is_pow2_ge2(phase_count) && is_pow2_ge2(tile_count),
        CourtError::InvalidBisectionGeometry.into(),
    )?;
    let total_rounds = log2_u16(layer_count) + log2_u16(phase_count) + log2_u16(tile_count);
    check(total_rounds == BISECTION_TOTAL_ROUNDS, CourtError::InvalidBisectionGeometry.into())?;
    check(round_shift > 0 && round_shift < 64, CourtError::InvalidRoundShift.into())?;

    let receipt_bytes = &data[51..];
    let receipt = CommitmentReceiptView::parse(receipt_bytes)?;
    check(
        challenger.address().as_array() != &receipt.node_pubkey
            && challenger.address().as_array() != &CANONICAL_BURN_VAULT,
        ProgramError::InvalidArgument,
    )?;

    // Verify native Solana Ed25519 signature of the node over the Commitment Receipt
    verify_preceding_ed25519_precompile(ix_sysvar, &receipt.node_pubkey, receipt_bytes)?;

    // Validate bonded GPU node PDA and lock symmetric stake
    let mut node = verify_node_pda(program_id, node_acc, Some(&receipt.node_pubkey))?;
    check(
        node.status == NODE_STATUS_ACTIVE || node.status == NODE_STATUS_UNBONDING,
        CourtError::InvalidNodeStatus.into(),
    )?;
    check(slash_stake >= MIN_NODE_BOND_LAMPORTS, CourtError::BondBelowMinimum.into())?;
    check(
        node.available_bond() >= slash_stake,
        CourtError::InsufficientAvailableBond.into(),
    )?;

    let bump_seed = [bump];
    let expected_dispute = Address::create_program_address(
        &[DISPUTE_SEED, &receipt.session_id, &bump_seed],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    check(dispute_acc.address() == &expected_dispute, ProgramError::InvalidSeeds)?;

    // Create Dispute PDA funded with rent + challenger's symmetric counter-bond
    let seeds = [
        Seed::from(DISPUTE_SEED),
        Seed::from(&receipt.session_id),
        Seed::from(&bump_seed),
    ];
    create_pda_with_extra(challenger, dispute_acc, DISPUTE_SIZE, slash_stake, program_id, &seeds)?;

    // Lock symmetric stake on node bond PDA
    node.locked_bond_lamports = node
        .locked_bond_lamports
        .checked_add(slash_stake)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    node.active_disputes = node
        .active_disputes
        .checked_add(1)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    {
        let mut n_dst = node_acc.try_borrow_mut()?;
        node.write_to(&mut n_dst)?;
    }

    // Derive H[0] deterministically on-chain so neither party can spoof an unprovable pre-state
    let initial_state_hash =
        compute_initial_state_hash::<CourtSha>(&receipt.session_id, receipt.model_id, &receipt.prompt_hash);
    let slot = Clock::get()?.slot;

    let dispute = DisputeAccount {
        session_id: receipt.session_id,
        node_pubkey: receipt.node_pubkey,
        challenger: *challenger.address().as_array(),
        model_weight_root,
        prompt_hash: receipt.prompt_hash,
        logits_sha256: receipt.logits_sha256,
        left_hash: initial_state_hash,
        right_hash: receipt.layer_merkle_root,
        pending_mid_hash: [0u8; 32],
        slash_stake,
        deadline_slot: slot.saturating_add(BISECTION_TIMEOUT_SLOTS),
        model_id: receipt.model_id,
        layer_count,
        phase_count,
        tile_count,
        range_lo: 0,
        range_hi: layer_count,
        disputed_layer: 0,
        disputed_phase: 0,
        disputed_tile: 0,
        stage: STAGE_LAYER,
        round: 0,
        turn: TURN_DEFENDER,
        status: DISPUTE_STATUS_ACTIVE,
        round_shift,
        bump,
    };

    let mut d_dst = dispute_acc.try_borrow_mut()?;
    dispute.write_to(&mut d_dst)
}

/// `0x05 BisectStep`
/// Accounts: `[actor(S), dispute_pda(W)]`
/// Data:
/// - When `turn == TURN_DEFENDER`:   `[0x05, mid_hash(32B)]` (33 bytes)
/// - When `turn == TURN_CHALLENGER`: `[0x05, choose_right(1B)]` (2 bytes; 0=left, 1=right)
#[inline(never)]
fn process_bisect_step(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    let [actor, dispute_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(actor.is_signer() && dispute_acc.is_writable(), ProgramError::MissingRequiredSignature)?;

    let mut dispute = verify_dispute_pda(program_id, dispute_acc)?;
    check(dispute.status == DISPUTE_STATUS_ACTIVE, CourtError::InvalidDisputeStatus.into())?;

    let slot = Clock::get()?.slot;
    check(slot <= dispute.deadline_slot, CourtError::DeadlineExpired.into())?;

    if dispute.turn == TURN_DEFENDER {
        check(
            actor.address().as_array() == &dispute.node_pubkey,
            CourtError::WrongTurnActor.into(),
        )?;
        check(data.len() == 33, ProgramError::InvalidInstructionData)?;
        dispute.pending_mid_hash = read_32(data, 1);
        dispute.turn = TURN_CHALLENGER;
        dispute.deadline_slot = slot.saturating_add(BISECTION_TIMEOUT_SLOTS);
    } else {
        check(
            actor.address().as_array() == &dispute.challenger,
            CourtError::WrongTurnActor.into(),
        )?;
        check(data.len() == 2 && data[1] <= 1, ProgramError::InvalidInstructionData)?;
        let choose_right = data[1] == 1;
        let mid = dispute.range_lo + (dispute.range_hi - dispute.range_lo) / 2;
        if choose_right {
            dispute.range_lo = mid;
            dispute.left_hash = dispute.pending_mid_hash;
        } else {
            dispute.range_hi = mid;
            dispute.right_hash = dispute.pending_mid_hash;
        }
        dispute.pending_mid_hash = [0u8; 32];
        dispute.round = dispute.round.saturating_add(1);

        if dispute.range_hi - dispute.range_lo == 1 {
            match dispute.stage {
                STAGE_LAYER => {
                    dispute.disputed_layer = dispute.range_lo;
                    dispute.stage = STAGE_PHASE;
                    dispute.range_lo = 0;
                    dispute.range_hi = dispute.phase_count;
                    dispute.turn = TURN_DEFENDER;
                }
                STAGE_PHASE => {
                    dispute.disputed_phase = dispute.range_lo;
                    dispute.stage = STAGE_TILE;
                    dispute.range_lo = 0;
                    dispute.range_hi = dispute.tile_count;
                    dispute.turn = TURN_DEFENDER;
                }
                _ => {
                    dispute.disputed_tile = dispute.range_lo;
                    dispute.status = DISPUTE_STATUS_READY_TO_RESOLVE;
                    dispute.turn = TURN_DEFENDER;
                }
            }
        } else {
            dispute.turn = TURN_DEFENDER;
        }
        dispute.deadline_slot = slot.saturating_add(BISECTION_TIMEOUT_SLOTS);
    }

    let mut d_dst = dispute_acc.try_borrow_mut()?;
    dispute.write_to(&mut d_dst)
}

/// `0x06 TimeoutSlash`
/// Data (1B): `[0x06]`
/// Accounts: `[caller(S), dispute_pda(W), node_pda(W), challenger_payout(W), treasury(W)]`
///
/// Triggered permissionlessly once `clock.slot > dispute.deadline_slot` (strictly past 150 slots).
/// Slashes whichever party currently holds the turn (`TURN_DEFENDER` or `TURN_CHALLENGER`).
#[inline(never)]
fn process_timeout_slash(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 1, ProgramError::InvalidInstructionData)?;
    let [caller, dispute_acc, node_acc, challenger_payout, treasury, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(
        caller.is_signer()
            && dispute_acc.is_writable()
            && node_acc.is_writable()
            && challenger_payout.is_writable()
            && treasury.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut dispute = verify_dispute_pda(program_id, dispute_acc)?;
    check(
        dispute.status == DISPUTE_STATUS_ACTIVE
            || dispute.status == DISPUTE_STATUS_READY_TO_RESOLVE,
        CourtError::InvalidDisputeStatus.into(),
    )?;

    let slot = Clock::get()?.slot;
    check(slot > dispute.deadline_slot, CourtError::DeadlineNotReached.into())?;

    let mut node = verify_node_pda(program_id, node_acc, Some(&dispute.node_pubkey))?;
    check(
        challenger_payout.address().as_array() == &dispute.challenger,
        ProgramError::InvalidAccountData,
    )?;
    check(
        treasury.address().as_array() == &CANONICAL_BURN_VAULT,
        ProgramError::InvalidAccountData,
    )?;

    if dispute.turn == TURN_DEFENDER {
        execute_slash_node(
            program_id,
            dispute_acc,
            node_acc,
            challenger_payout,
            treasury,
            &mut dispute,
            &mut node,
        )
    } else {
        execute_slash_challenger(program_id, dispute_acc, node_acc, &mut dispute, &mut node)
    }
}

/// `0x07 ResolveSingleTile`
/// Data: `[0x07, proof_depth(1B), proof_nodes(32 * depth), chain_in(32B), x_q20(1024B), acc_in(16B), q4k_block(144B)]`
/// Accounts: `[caller(S), dispute_pda(W), node_pda(W), challenger_payout(W), treasury(W)]`
///
/// Re-executes the single isolated 20-bit integer Q4_K_M tile on-chain using the exact
/// `unbound-vminfer-prog` tile accumulator math (`kernels::tile_dot` + `acc_round`), verifies the
/// pre-state commitment and weight Merkle proof, and atomically slashes the guilty party.
#[inline(never)]
fn process_resolve_single_tile(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() >= 2, ProgramError::InvalidInstructionData)?;
    let [caller, dispute_acc, node_acc, challenger_payout, treasury, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(
        caller.is_signer()
            && dispute_acc.is_writable()
            && node_acc.is_writable()
            && challenger_payout.is_writable()
            && treasury.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut dispute = verify_dispute_pda(program_id, dispute_acc)?;
    check(
        dispute.status == DISPUTE_STATUS_READY_TO_RESOLVE,
        CourtError::InvalidDisputeStatus.into(),
    )?;
    let slot = Clock::get()?.slot;
    check(slot <= dispute.deadline_slot, CourtError::DeadlineExpired.into())?;

    let mut node = verify_node_pda(program_id, node_acc, Some(&dispute.node_pubkey))?;
    check(
        challenger_payout.address().as_array() == &dispute.challenger,
        ProgramError::InvalidAccountData,
    )?;
    check(
        treasury.address().as_array() == &CANONICAL_BURN_VAULT,
        ProgramError::InvalidAccountData,
    )?;

    let proof_depth = data[1] as usize;
    let expected_depth = tree_depth(dispute.total_tiles()) as usize;
    check(proof_depth == expected_depth, CourtError::InvalidWeightMerkleProof.into())?;

    let proof_end = 2 + proof_depth * 32;
    let chain_end = proof_end + 32;
    let x_end = chain_end + X_Q20_BYTES;
    let acc_end = x_end + ACC_BYTES;
    let block_end = acc_end + Q4K_BLOCK_BYTES;
    check(data.len() == block_end, ProgramError::InvalidInstructionData)?;

    let proof_nodes = &data[2..proof_end];
    let chain_in = read_32(data, proof_end);
    let x_q20_bytes = &data[chain_end..x_end];
    let acc_in_slice = &data[x_end..acc_end];
    let q4k_block = &data[acc_end..block_end];

    let mut acc_in_bytes = [0u8; ACC_BYTES];
    acc_in_bytes.copy_from_slice(acc_in_slice);
    let acc_in = acc_from_bytes(&acc_in_bytes);

    let global_idx = dispute.global_disputed_tile_idx();

    // 1. Verify pre-state hash matches agreed `dispute.left_hash`
    let pre_hash = state_hash::<CourtSha>(
        &dispute.session_id,
        dispute.model_id,
        global_idx,
        &chain_in,
        x_q20_bytes,
        &acc_in_bytes,
    );
    check(pre_hash == dispute.left_hash, CourtError::InvalidPreStateHash.into())?;

    // 2. Verify Q4_K weight block inclusion against `dispute.model_weight_root`
    let leaf = tile_leaf::<CourtSha>(0, global_idx, q4k_block);
    let computed_root = climb::<CourtSha>(leaf, global_idx, proof_nodes);
    check(
        computed_root == dispute.model_weight_root,
        CourtError::InvalidWeightMerkleProof.into(),
    )?;

    // 3. Re-execute exact 20-bit integer Q4_K_M tile accumulator math on-chain
    let (expected_right_hash, _acc_out, _y_q24) = eval_single_tile_expected_hash::<CourtSha>(
        &dispute.session_id,
        dispute.model_id,
        global_idx,
        dispute.tile_count,
        dispute.round_shift,
        &chain_in,
        x_q20_bytes,
        acc_in,
        q4k_block,
    )?;

    // 4. Verdict: bit-exact match proves honest node (slash false challenger); mismatch proves cheater (slash node)
    if expected_right_hash == dispute.right_hash {
        execute_slash_challenger(program_id, dispute_acc, node_acc, &mut dispute, &mut node)
    } else {
        execute_slash_node(
            program_id,
            dispute_acc,
            node_acc,
            challenger_payout,
            treasury,
            &mut dispute,
            &mut node,
        )
    }
}

// ============================================================================
// 3. Per-Chunk Payment Voucher Escrow & Watchtower Lottery Pool Handlers
// ============================================================================

/// `0x08 OpenSessionEscrow`
/// Data (53B):
///   `[0x08, escrow_bump(1B), lottery_bump(1B), session_id(32B), deposit_lamports(8B),
///     protocol_fee_bps(2B), ttl_slots(8B)]`
/// Accounts: `[user(W,S), node_pda(R), escrow_pda(W), lottery_pool_pda(W), system_program(R)]`
#[inline(never)]
fn process_open_session_escrow(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 53, ProgramError::InvalidInstructionData)?;
    let [user, node_acc, escrow_acc, lottery_acc, sys_prog, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(sys_prog.address() == &SYSTEM_PROGRAM_ID, ProgramError::IncorrectProgramId)?;
    check(
        user.is_signer() && escrow_acc.is_writable() && lottery_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let escrow_bump = data[1];
    let lottery_bump = data[2];
    let session_id = read_32(data, 3);
    let deposit_lamports = read_u64(data, 35);
    let protocol_fee_bps = read_u16(data, 43);
    let ttl_slots = read_u64(data, 45);

    check(deposit_lamports > 0 && ttl_slots > 0, ProgramError::InvalidInstructionData)?;
    check(
        (MIN_PROTOCOL_FEE_BPS..=MAX_PROTOCOL_FEE_BPS).contains(&protocol_fee_bps),
        CourtError::InvalidFeeBps.into(),
    )?;

    let node = verify_node_pda(program_id, node_acc, None)?;
    check(node.status == NODE_STATUS_ACTIVE, CourtError::InvalidNodeStatus.into())?;

    // Lazily initialize singleton WatchtowerLotteryPool PDA if not yet created
    let lottery_bump_seed = [lottery_bump];
    let expected_lottery =
        Address::create_program_address(&[LOTTERY_SEED, &lottery_bump_seed], program_id)
            .map_err(|_| ProgramError::InvalidSeeds)?;
    check(lottery_acc.address() == &expected_lottery, ProgramError::InvalidSeeds)?;
    if lottery_acc.data_len() == 0 {
        let l_seeds = [Seed::from(LOTTERY_SEED), Seed::from(&lottery_bump_seed)];
        create_pda_with_extra(user, lottery_acc, LOTTERY_SIZE, 0, program_id, &l_seeds)?;
        let pool = WatchtowerLotteryPool {
            total_collected_lamports: 0,
            available_lamports: 0,
            epoch: 0,
            active_commit_hash: [0u8; 32],
            active_committer: [0u8; 32],
            commit_slot: 0,
            bump: lottery_bump,
        };
        let mut l_dst = lottery_acc.try_borrow_mut()?;
        pool.write_to(&mut l_dst)?;
    } else {
        let _ = verify_lottery_pda(program_id, lottery_acc)?;
    }

    let escrow_bump_seed = [escrow_bump];
    let expected_escrow = Address::create_program_address(
        &[ESCROW_SEED, &session_id, &escrow_bump_seed],
        program_id,
    )
    .map_err(|_| ProgramError::InvalidSeeds)?;
    check(escrow_acc.address() == &expected_escrow, ProgramError::InvalidSeeds)?;

    let e_seeds = [
        Seed::from(ESCROW_SEED),
        Seed::from(&session_id),
        Seed::from(&escrow_bump_seed),
    ];
    create_pda_with_extra(user, escrow_acc, ESCROW_SIZE, deposit_lamports, program_id, &e_seeds)?;

    let slot = Clock::get()?.slot;
    let escrow = SessionEscrowAccount {
        session_id,
        user: *user.address().as_array(),
        node_pubkey: node.node_pubkey,
        deposited_lamports: deposit_lamports,
        settled_lamports: 0,
        expiry_slot: slot.saturating_add(ttl_slots),
        last_chunk_index: 0,
        settled_tokens: 0,
        protocol_fee_bps,
        closed: 0,
        bump: escrow_bump,
    };
    let mut e_dst = escrow_acc.try_borrow_mut()?;
    escrow.write_to(&mut e_dst)
}

/// `0x09 SettleChunkVoucher`
/// Data (165B): `[0x09, voucher_preimage(164B)]`
/// Accounts: `[node_signer(S), escrow_pda(W), node_payout(W), treasury(W), lottery_pool_pda(W), instructions_sysvar(R)]`
/// Preceding instruction MUST be `Ed25519SigVerify` for `(escrow.user, voucher_preimage)`.
#[inline(never)]
fn process_settle_chunk_voucher(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 1 + VOUCHER_PREIMAGE_LEN, ProgramError::InvalidInstructionData)?;
    let [node_signer, escrow_acc, node_payout, treasury, lottery_acc, ix_sysvar, ..] = accounts
    else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };

    check(
        node_signer.is_signer()
            && escrow_acc.is_writable()
            && node_payout.is_writable()
            && treasury.is_writable()
            && lottery_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut escrow = verify_escrow_pda(program_id, escrow_acc)?;
    check(escrow.closed == 0, CourtError::EscrowAlreadyClosed.into())?;
    check(
        node_signer.address().as_array() == &escrow.node_pubkey,
        ProgramError::MissingRequiredSignature,
    )?;
    check(
        treasury.address().as_array() == &CANONICAL_TREASURY,
        ProgramError::InvalidAccountData,
    )?;
    check(
        node_payout.address() != escrow_acc.address()
            && node_payout.address() != treasury.address()
            && node_payout.address() != lottery_acc.address(),
        ProgramError::InvalidAccountData,
    )?;

    let mut pool = verify_lottery_pda(program_id, lottery_acc)?;

    let voucher_bytes = &data[1..];
    let voucher = ChunkVoucherView::parse(voucher_bytes)?;
    check(
        voucher.session_id == escrow.session_id
            && voucher.user_pubkey == escrow.user
            && voucher.node_pubkey == escrow.node_pubkey,
        CourtError::InvalidVoucherFormat.into(),
    )?;
    check(
        (MIN_CHUNK_TOKENS..=MAX_CHUNK_TOKENS).contains(&voucher.chunk_tokens),
        CourtError::InvalidChunkGranularity.into(),
    )?;
    check(
        voucher.chunk_index > escrow.last_chunk_index
            && voucher.cumulative_tokens > escrow.settled_tokens
            && voucher.cumulative_lamports > escrow.settled_lamports,
        CourtError::NonMonotonicVoucher.into(),
    )?;
    let token_delta = voucher.cumulative_tokens - escrow.settled_tokens;
    check(token_delta >= MIN_CHUNK_TOKENS, CourtError::InvalidChunkGranularity.into())?;
    check(
        voucher.cumulative_lamports <= escrow.deposited_lamports,
        CourtError::EscrowInsufficientBalance.into(),
    )?;

    // Verify user's Ed25519 signature over the canonical 164-byte chunk voucher preimage
    verify_preceding_ed25519_precompile(ix_sysvar, &escrow.user, voucher_bytes)?;

    let delta = voucher.cumulative_lamports - escrow.settled_lamports;
    let protocol_fee = (delta as u128 * escrow.protocol_fee_bps as u128 / 10_000) as u64;
    let lottery_fee = (delta as u128 * WATCHTOWER_LOTTERY_BPS as u128 / 10_000) as u64;
    let node_net = delta
        .checked_sub(protocol_fee)
        .and_then(|v| v.checked_sub(lottery_fee))
        .ok_or(ProgramError::ArithmeticOverflow)?;

    transfer_from_pda(program_id, escrow_acc, treasury, protocol_fee)?;
    transfer_from_pda(program_id, escrow_acc, lottery_acc, lottery_fee)?;
    transfer_from_pda(program_id, escrow_acc, node_payout, node_net)?;

    escrow.settled_lamports = voucher.cumulative_lamports;
    escrow.last_chunk_index = voucher.chunk_index;
    escrow.settled_tokens = voucher.cumulative_tokens;

    pool.total_collected_lamports = pool
        .total_collected_lamports
        .checked_add(lottery_fee)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    pool.available_lamports = pool
        .available_lamports
        .checked_add(lottery_fee)
        .ok_or(ProgramError::ArithmeticOverflow)?;

    {
        let mut e_dst = escrow_acc.try_borrow_mut()?;
        escrow.write_to(&mut e_dst)?;
    }
    {
        let mut l_dst = lottery_acc.try_borrow_mut()?;
        pool.write_to(&mut l_dst)?;
    }
    Ok(())
}

/// `0x0A CloseSessionEscrow`
/// Data (1B): `[0x0A]`
/// Accounts: `[user(W,S), escrow_pda(W)]`
#[inline(never)]
fn process_close_session_escrow(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 1, ProgramError::InvalidInstructionData)?;
    let [user, escrow_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    check(
        user.is_signer() && user.is_writable() && escrow_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut escrow = verify_escrow_pda(program_id, escrow_acc)?;
    check(escrow.closed == 0, CourtError::EscrowAlreadyClosed.into())?;
    check(
        user.address().as_array() == &escrow.user,
        ProgramError::MissingRequiredSignature,
    )?;

    let slot = Clock::get()?.slot;
    check(slot >= escrow.expiry_slot, CourtError::EscrowNotExpired.into())?;

    let refund = escrow
        .deposited_lamports
        .checked_sub(escrow.settled_lamports)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    escrow.closed = 1;

    transfer_from_pda(program_id, escrow_acc, user, refund)?;
    let mut e_dst = escrow_acc.try_borrow_mut()?;
    escrow.write_to(&mut e_dst)
}

/// `0x0B LotteryCommitSpotCheck`
/// Data (33B): `[0x0B, commit_hash(32B)]`
/// Accounts: `[watchtower(S), lottery_pool_pda(W)]`
#[inline(never)]
fn process_lottery_commit(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 33, ProgramError::InvalidInstructionData)?;
    let [watchtower, lottery_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    check(
        watchtower.is_signer() && lottery_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let commit_hash = read_32(data, 1);
    check(commit_hash != [0u8; 32], CourtError::InvalidLotteryCommit.into())?;

    let mut pool = verify_lottery_pda(program_id, lottery_acc)?;
    let slot = Clock::get()?.slot;
    let can_overwrite = pool.active_commit_hash == [0u8; 32]
        || slot > pool.commit_slot.saturating_add(BISECTION_TIMEOUT_SLOTS);
    check(can_overwrite, CourtError::InvalidLotteryCommit.into())?;

    pool.active_commit_hash = commit_hash;
    pool.active_committer = *watchtower.address().as_array();
    pool.commit_slot = slot;

    let mut l_dst = lottery_acc.try_borrow_mut()?;
    pool.write_to(&mut l_dst)
}

/// `0x0C LotteryRevealSpotCheck`
/// Data (65B): `[0x0C, session_id(32B), secret_nonce(32B)]`
/// Accounts: `[watchtower(W,S), lottery_pool_pda(W)]`
#[inline(never)]
fn process_lottery_reveal(
    program_id: &Address,
    accounts: &mut [AccountView],
    data: &[u8],
) -> ProgramResult {
    check(data.len() == 65, ProgramError::InvalidInstructionData)?;
    let [watchtower, lottery_acc, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    check(
        watchtower.is_signer() && watchtower.is_writable() && lottery_acc.is_writable(),
        ProgramError::MissingRequiredSignature,
    )?;

    let mut pool = verify_lottery_pda(program_id, lottery_acc)?;
    check(pool.active_commit_hash != [0u8; 32], CourtError::InvalidLotteryCommit.into())?;
    check(
        watchtower.address().as_array() == &pool.active_committer,
        ProgramError::MissingRequiredSignature,
    )?;

    let slot = Clock::get()?.slot;
    check(slot > pool.commit_slot, CourtError::LotteryRevealTooEarly.into())?;
    check(
        slot <= pool.commit_slot.saturating_add(BISECTION_TIMEOUT_SLOTS),
        CourtError::DeadlineExpired.into(),
    )?;

    let session_id = &data[1..33];
    let secret_nonce = &data[33..65];
    let expected = CourtSha::hashv(&[
        LOTTERY_COMMIT_DOMAIN,
        watchtower.address().as_ref(),
        session_id,
        secret_nonce,
    ]);
    check(expected == pool.active_commit_hash, CourtError::InvalidLotteryCommit.into())?;

    let reward = (pool.available_lamports as u128 * WATCHTOWER_SPOT_REWARD_BPS as u128 / 10_000) as u64;
    pool.available_lamports = pool
        .available_lamports
        .checked_sub(reward)
        .ok_or(ProgramError::ArithmeticOverflow)?;
    pool.epoch = pool.epoch.saturating_add(1);
    pool.active_commit_hash = [0u8; 32];
    pool.active_committer = [0u8; 32];
    pool.commit_slot = 0;

    transfer_from_pda(program_id, lottery_acc, watchtower, reward)?;

    let mut l_dst = lottery_acc.try_borrow_mut()?;
    pool.write_to(&mut l_dst)
}
