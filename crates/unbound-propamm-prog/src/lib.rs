//! DAUNTLESS-PROPAMM: open-weight neural market maker (sBPFv3, pinocchio 0.12).
//!
//! The pool prices every swap with the in-program ternary BitNet kernel
//! (`unbound_common::onchain::eval_reflex_bitnet`) over a deterministic feature vector, then
//! settles with SPL Token CPIs. All pricing lives in `unbound_common::propamm`, shared bit for
//! bit with the off-chain quoter. No CPI into any other program besides System and SPL Token.
#![no_std]

use pinocchio::{
    cpi::{invoke_signed, set_return_data, Seed, Signer},
    error::ProgramError,
    instruction::{InstructionAccount, InstructionView},
    sysvars::{clock::Clock, rent::Rent, Sysvar},
    AccountView, Address, ProgramResult, Resize,
};
use pinocchio_system::instructions::CreateAccount;
use unbound_common::propamm::{
    apply_repeg, apply_repeg_params, apply_swap, brain_chunk_range, plan_repeg, price_with_logits,
    precheck, rotation_message, BrainHeader, PoolState, PropError, RepegParams, BRAIN_ALL_CHUNKS,
    BRAIN_DISCRIMINATOR, DEPOSIT_V2_DATA_LEN, IX_REPEG, IX_SET_ORACLE_KEEPER, IX_SET_REPEG_PARAMS,
    REPEG_DATA_LEN, SET_ORACLE_KEEPER_DATA_LEN,
    BRAIN_HEADER_SIZE, BRAIN_PDA_SIZE, BRAIN_SEED_PREFIX, DEPOSIT_DATA_LEN, ED25519_PROGRAM_ID,
    INIT_POOL_DATA_LEN, IX_ACTIVATE_BRAIN_ROTATION, IX_DEPOSIT_AND_RECENTER, IX_INIT_POOL,
    IX_SET_PAUSED, IX_STAGE_BRAIN_ROTATION, IX_SWAP, IX_UPDATE_MICROPRICE,
    IX_WITHDRAW_LIQUIDITY, IX_WRITE_STANDBY_BRAIN_CHUNK, MAX_EFFECTIVE_RESERVE, NO_PENDING_SLOT,
    POOL_DISCRIMINATOR, POOL_SEED_PREFIX, POOL_STATE_SIZE, ROTATION_MSG_LEN,
    ROTATION_TIMELOCK_SLOTS, SPL_TOKEN_PROGRAM_ID, STAGE_DATA_LEN, SWAP_DATA_LEN,
    SYSVAR_INSTRUCTIONS_ID, UPDATE_MICROPRICE_DATA_LEN, WITHDRAW_DATA_LEN,
    WRITE_CHUNK_HEADER_LEN,
};

const SYSTEM_PROGRAM_ID: Address = Address::new_from_array([0u8; 32]);
const TOKEN_PROGRAM: Address = Address::new_from_array(SPL_TOKEN_PROGRAM_ID);
/// SVM cap on account growth per instruction.
const INITIAL_BRAIN_SPACE: usize = 10_240;
/// SPL Token account / mint layout.
const TOKEN_ACCOUNT_LEN: usize = 165;
const MINT_LEN: usize = 82;
const TOKEN_IX_TRANSFER: u8 = 3;
const TOKEN_IX_BURN: u8 = 8;

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::program_entrypoint!(process_instruction);
#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();
#[cfg(all(not(feature = "no-entrypoint"), not(test)))]
pinocchio::nostd_panic_handler!();

#[inline(always)]
fn cu_mark() {
    #[cfg(all(feature = "cu-trace", any(target_os = "solana", target_arch = "bpf")))]
    unsafe {
        pinocchio::syscalls::sol_log_compute_units_();
    }
}

#[inline(always)]
fn err(e: PropError) -> ProgramError {
    ProgramError::Custom(e as u32)
}

pub fn process_instruction(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.is_empty() {
        return Err(ProgramError::InvalidInstructionData);
    }
    match data[0] {
        IX_SWAP => process_swap(program_id, accounts, data),
        IX_UPDATE_MICROPRICE => process_update_microprice(program_id, accounts, data),
        IX_INIT_POOL => process_init_pool(program_id, accounts, data),
        IX_WRITE_STANDBY_BRAIN_CHUNK => process_write_chunk(program_id, accounts, data),
        IX_STAGE_BRAIN_ROTATION => process_stage(program_id, accounts, data),
        IX_ACTIVATE_BRAIN_ROTATION => process_activate(program_id, accounts),
        IX_SET_PAUSED => process_set_paused(program_id, accounts, data),
        IX_WITHDRAW_LIQUIDITY => process_withdraw(program_id, accounts, data),
        IX_DEPOSIT_AND_RECENTER => process_deposit(program_id, accounts, data),
        IX_REPEG => process_repeg(program_id, accounts, data),
        IX_SET_REPEG_PARAMS => process_set_repeg_params(program_id, accounts, data),
        IX_SET_ORACLE_KEEPER => process_set_oracle_keeper(program_id, accounts, data),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

#[inline(always)]
fn rd_u64(d: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[off..off + 8]);
    u64::from_le_bytes(b)
}

#[inline(always)]
fn rd_u32(d: &[u8], off: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&d[off..off + 4]);
    u32::from_le_bytes(b)
}

#[inline(always)]
fn rd_u16(d: &[u8], off: usize) -> Result<u16, ProgramError> {
    if off + 2 > d.len() {
        return Err(ProgramError::InvalidAccountData);
    }
    Ok(u16::from_le_bytes([d[off], d[off + 1]]))
}

#[inline(never)]
fn load_pool(program_id: &Address, pool_acc: &AccountView) -> Result<PoolState, ProgramError> {
    if !pool_acc.owned_by(program_id) || pool_acc.data_len() != POOL_STATE_SIZE {
        return Err(err(PropError::BadAccount));
    }
    let d = pool_acc.try_borrow()?;
    PoolState::load(&d).map_err(err)
}

#[inline(never)]
fn store_pool(pool_acc: &mut AccountView, pool: &PoolState) -> ProgramResult {
    let mut d = pool_acc.try_borrow_mut()?;
    pool.store(&mut d).map_err(err)
}

#[inline(always)]
fn require_authority(pool: &PoolState, signer: &AccountView) -> ProgramResult {
    if !signer.is_signer() || signer.address().as_array() != &pool.authority {
        return Err(ProgramError::MissingRequiredSignature);
    }
    Ok(())
}

/// Reads the token amount (`u64` at offset 64) of an SPL token account.
#[inline(never)]
fn token_amount(acc: &AccountView) -> Result<u64, ProgramError> {
    if !acc.owned_by(&TOKEN_PROGRAM) || acc.data_len() != TOKEN_ACCOUNT_LEN {
        return Err(err(PropError::BadAccount));
    }
    let d = acc.try_borrow()?;
    Ok(rd_u64(&d, 64))
}

/// SPL Token `Transfer` (`[3, amount]`), optionally signed by the pool PDA.
#[inline(never)]
fn token_transfer(
    token_program: &AccountView,
    from: &AccountView,
    to: &AccountView,
    authority: &AccountView,
    amount: u64,
    pool_signer: Option<&[Seed]>,
) -> ProgramResult {
    if amount == 0 {
        return Ok(());
    }
    let mut data = [0u8; 9];
    data[0] = TOKEN_IX_TRANSFER;
    data[1..9].copy_from_slice(&amount.to_le_bytes());
    let metas = [
        InstructionAccount::writable(from.address()),
        InstructionAccount::writable(to.address()),
        InstructionAccount::readonly_signer(authority.address()),
    ];
    let ix = InstructionView { program_id: token_program.address(), accounts: &metas, data: &data };
    match pool_signer {
        Some(seeds) => invoke_signed::<3, _>(&ix, &[from, to, authority], &[Signer::from(seeds)]),
        None => invoke_signed::<3, _>(&ix, &[from, to, authority], &[]),
    }
}

/// SPL Token `Burn` (`[8, amount]`) from the base vault, signed by the pool PDA.
#[inline(never)]
fn token_burn(
    token_program: &AccountView,
    vault: &AccountView,
    mint: &AccountView,
    pool_acc: &AccountView,
    amount: u64,
    seeds: &[Seed],
) -> ProgramResult {
    if amount == 0 {
        return Ok(());
    }
    let mut data = [0u8; 9];
    data[0] = TOKEN_IX_BURN;
    data[1..9].copy_from_slice(&amount.to_le_bytes());
    let metas = [
        InstructionAccount::writable(vault.address()),
        InstructionAccount::writable(mint.address()),
        InstructionAccount::readonly_signer(pool_acc.address()),
    ];
    let ix = InstructionView { program_id: token_program.address(), accounts: &metas, data: &data };
    invoke_signed::<3, _>(&ix, &[vault, mint, pool_acc], &[Signer::from(seeds)])
}

/// Validates an SPL token vault: token-program owned, initialised, given mint, owned by the pool.
#[inline(never)]
fn check_vault(vault: &AccountView, mint: &[u8; 32], pool: &Address) -> ProgramResult {
    if !vault.owned_by(&TOKEN_PROGRAM) || vault.data_len() != TOKEN_ACCOUNT_LEN {
        return Err(err(PropError::BadAccount));
    }
    let d = vault.try_borrow()?;
    // mint(0..32) owner(32..64) amount(64..72) delegate tag(72..76) state(108) close_auth tag(129..133)
    if &d[0..32] != mint || &d[32..64] != pool.as_array() || d[108] != 1 {
        return Err(err(PropError::BadAccount));
    }
    if rd_u32(&d, 72) != 0 || rd_u32(&d, 129) != 0 {
        return Err(err(PropError::BadAccount));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 0x00 InitPool
// Accounts: [authority(WS), pool(W), brain_a(W), brain_b(W), base_mint, quote_mint, base_vault,
//            quote_vault, system_program]
// Data: [0x00, max_clip_bps u16, max_oracle_staleness_slots u32, oracle_keeper 32,
//        brain_signer 32, pool_bump, brain_a_bump, brain_b_bump]
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_init_pool(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != INIT_POOL_DATA_LEN {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 9 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let max_clip_bps = u16::from_le_bytes([data[1], data[2]]);
    let staleness = rd_u32(data, 3);
    if max_clip_bps == 0 || max_clip_bps > 10_000 || staleness == 0 {
        return Err(err(PropError::BadParams));
    }
    let pool_bump = [data[71]];
    let brain_bumps = [[data[72]], [data[73]]];

    let authority = &accounts[0];
    if !authority.is_signer() || !authority.is_writable() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    if accounts[8].address() != &SYSTEM_PROGRAM_ID {
        return Err(ProgramError::IncorrectProgramId);
    }
    let base_mint = *accounts[4].address().as_array();
    let quote_mint = *accounts[5].address().as_array();
    if base_mint == quote_mint {
        return Err(err(PropError::BadParams));
    }
    let mut decimals = [0u8; 2];
    let mut i = 0usize;
    while i < 2 {
        let m = &accounts[4 + i];
        if !m.owned_by(&TOKEN_PROGRAM) || m.data_len() != MINT_LEN {
            return Err(err(PropError::BadAccount));
        }
        let d = m.try_borrow()?;
        if d[45] != 1 {
            return Err(err(PropError::BadAccount));
        }
        decimals[i] = d[44];
        i += 1;
    }

    let pool_addr = Address::create_program_address(&[POOL_SEED_PREFIX, &base_mint, &quote_mint, &pool_bump], program_id)
        .map_err(|_| ProgramError::InvalidSeeds)?;
    if accounts[1].address() != &pool_addr || !accounts[1].is_writable() {
        return Err(ProgramError::InvalidSeeds);
    }
    check_vault(&accounts[6], &base_mint, &pool_addr)?;
    check_vault(&accounts[7], &quote_mint, &pool_addr)?;
    if accounts[1].data_len() != 0 {
        return Err(ProgramError::AccountAlreadyInitialized);
    }

    let rent = Rent::get()?;
    // Pool PDA
    {
        let seeds = [Seed::from(POOL_SEED_PREFIX), Seed::from(&base_mint), Seed::from(&quote_mint), Seed::from(&pool_bump)];
        let needed = rent.try_minimum_balance(POOL_STATE_SIZE)?.saturating_sub(accounts[1].lamports());
        CreateAccount { from: &accounts[0], to: &accounts[1], lamports: needed, space: POOL_STATE_SIZE as u64, owner: program_id }
            .invoke_signed(&[Signer::from(&seeds)])?;
    }
    // Two reusable brain PDAs (full rent paid once; space grows during chunk writes)
    let mut brains = [[0u8; 32]; 2];
    let full_brain_rent = rent.try_minimum_balance(BRAIN_PDA_SIZE)?;
    let mut s = 0usize;
    while s < 2 {
        let idx = [s as u8];
        let addr = Address::create_program_address(&[BRAIN_SEED_PREFIX, pool_addr.as_array(), &idx, &brain_bumps[s]], program_id)
            .map_err(|_| ProgramError::InvalidSeeds)?;
        {
            let acc = &accounts[2 + s];
            if acc.address() != &addr || !acc.is_writable() || acc.data_len() != 0 {
                return Err(ProgramError::InvalidSeeds);
            }
            let seeds = [Seed::from(BRAIN_SEED_PREFIX), Seed::from(pool_addr.as_array()), Seed::from(&idx), Seed::from(&brain_bumps[s])];
            CreateAccount {
                from: &accounts[0],
                to: acc,
                lamports: full_brain_rent.saturating_sub(acc.lamports()),
                space: INITIAL_BRAIN_SPACE as u64,
                owner: program_id,
            }
            .invoke_signed(&[Signer::from(&seeds)])?;
        }
        let acc = &mut accounts[2 + s];
        let mut h = BrainHeader::zeroed();
        h.discriminator = BRAIN_DISCRIMINATOR;
        h.pool = *pool_addr.as_array();
        h.slot_index = s as u8;
        h.bump = brain_bumps[s][0];
        {
            let mut d = acc.try_borrow_mut()?;
            h.store(&mut d).map_err(err)?;
        }
        brains[s] = *addr.as_array();
        s += 1;
    }

    let mut pool = PoolState::zeroed();
    pool.discriminator = POOL_DISCRIMINATOR;
    pool.authority = *accounts[0].address().as_array();
    pool.oracle_keeper.copy_from_slice(&data[7..39]);
    pool.brain_signer.copy_from_slice(&data[39..71]);
    pool.base_mint = base_mint;
    pool.quote_mint = quote_mint;
    pool.base_vault = *accounts[6].address().as_array();
    pool.quote_vault = *accounts[7].address().as_array();
    pool.brains = brains;
    pool.max_clip_bps = max_clip_bps;
    pool.max_oracle_staleness_slots = staleness;
    pool.version = 1;
    pool.pool_bump = pool_bump[0];
    pool.brain_bumps = [brain_bumps[0][0], brain_bumps[1][0]];
    pool.pending_slot = NO_PENDING_SLOT;
    pool.base_decimals = decimals[0];
    pool.quote_decimals = decimals[1];
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x01 Swap (ExactIn)
// Accounts: [user(S), pool(W), active_brain, user_src(W), user_dst(W), base_vault(W),
//            quote_vault(W), base_mint(W), token_program]
// Data: [0x01, in_amount u64, min_out u64, quote_to_base u8]
// Return data: [out u64, fee u64, burn u64, fee_bps u32, logits 8 x i32] (60 bytes)
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_swap(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != SWAP_DATA_LEN {
        return Err(ProgramError::InvalidInstructionData);
    }
    if accounts.len() < 9 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let in_amount = rd_u64(data, 1);
    let min_out = rd_u64(data, 9);
    let quote_to_base = match data[17] {
        0 => false,
        1 => true,
        _ => return Err(ProgramError::InvalidInstructionData),
    };
    if !accounts[0].is_signer() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    if accounts[2].address().as_array() != pool.active_brain()
        || accounts[5].address().as_array() != &pool.base_vault
        || accounts[6].address().as_array() != &pool.quote_vault
        || accounts[7].address().as_array() != &pool.base_mint
        || accounts[8].address() != &TOKEN_PROGRAM
    {
        return Err(err(PropError::BadAccount));
    }
    precheck(&pool, in_amount, quote_to_base).map_err(err)?;
    let slot = Clock::get()?.slot;
    cu_mark();

    let (logits, pre) = eval_active_brain(program_id, &accounts[2], &pool, slot, in_amount, quote_to_base)?;
    cu_mark();
    let q = price_with_logits(&pool, &logits, pre, in_amount, quote_to_base).map_err(err)?;
    cu_mark();
    if q.out_amount < min_out {
        return Err(err(PropError::SlippageExceeded));
    }

    let (vault_in, vault_out) = if quote_to_base { (6usize, 5usize) } else { (5usize, 6usize) };
    let bump = [pool.pool_bump];
    let seeds = [Seed::from(POOL_SEED_PREFIX), Seed::from(&pool.base_mint), Seed::from(&pool.quote_mint), Seed::from(&bump)];
    token_transfer(&accounts[8], &accounts[3], &accounts[vault_in], &accounts[0], in_amount, None)?;
    token_transfer(&accounts[8], &accounts[vault_out], &accounts[4], &accounts[1], q.out_amount, Some(&seeds))?;
    if !quote_to_base {
        token_burn(&accounts[8], &accounts[5], &accounts[7], &accounts[1], q.burn_amount, &seeds)?;
    }

    cu_mark();
    apply_swap(&mut pool, slot, &q).map_err(err)?;
    store_pool(&mut accounts[1], &pool)?;
    cu_mark();

    let mut ret = [0u8; 60];
    ret[0..8].copy_from_slice(&q.out_amount.to_le_bytes());
    ret[8..16].copy_from_slice(&q.fee_amount.to_le_bytes());
    ret[16..24].copy_from_slice(&q.burn_amount.to_le_bytes());
    ret[24..28].copy_from_slice(&q.fee_bps.to_le_bytes());
    let mut k = 0usize;
    while k < 8 {
        ret[28 + k * 4..32 + k * 4].copy_from_slice(&q.logits[k].to_le_bytes());
        k += 1;
    }
    set_return_data(&ret);
    Ok(())
}

/// Builds features and runs the BitNet kernel over the active brain, in its own frame.
#[inline(never)]
fn eval_active_brain(
    program_id: &Address,
    brain: &AccountView,
    pool: &PoolState,
    slot: u64,
    in_amount: u64,
    quote_to_base: bool,
) -> Result<([i32; 8], unbound_common::propamm::PreTrade), ProgramError> {
    if !brain.owned_by(program_id) || brain.data_len() != BRAIN_PDA_SIZE {
        return Err(err(PropError::BrainNotReady));
    }
    let d = brain.try_borrow()?;
    let h = BrainHeader::load(&d).map_err(err)?;
    if h.sealed != 1 || h.generation != pool.active_generation {
        return Err(err(PropError::BrainNotReady));
    }
    let mut features = [0i8; 256];
    cu_mark();
    let pre = unbound_common::propamm::build_features(pool, slot, in_amount, quote_to_base, &mut features).map_err(err)?;
    cu_mark();
    let logits = unbound_common::onchain::eval_reflex_bitnet_fast(&d[BRAIN_HEADER_SIZE..], &features)
        .map_err(|_| err(PropError::BrainNotReady))?;
    Ok((logits, pre))
}

// ---------------------------------------------------------------------------
// 0x02 WriteStandbyBrainChunk
// Accounts: [authority(S), pool, standby_brain(W)]   Data: [0x02, chunk_index, bytes...]
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_write_chunk(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() <= WRITE_CHUNK_HEADER_LEN || accounts.len() < 3 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let idx = data[1] as usize;
    let (start, end) = brain_chunk_range(idx).ok_or(err(PropError::BadChunk))?;
    let chunk = &data[WRITE_CHUNK_HEADER_LEN..];
    if chunk.len() != end - start {
        return Err(err(PropError::BadChunk));
    }
    let pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    if pool.pending_slot != NO_PENDING_SLOT {
        return Err(err(PropError::RotationPending));
    }
    let standby = pool.standby_slot();
    let brain = &mut accounts[2];
    if brain.address().as_array() != &pool.brains[standby as usize] || !brain.owned_by(program_id) || !brain.is_writable() {
        return Err(err(PropError::BadAccount));
    }
    let mut h = {
        let d = brain.try_borrow()?;
        BrainHeader::load(&d).map_err(err)?
    };
    if h.sealed != 0 {
        // Recycling a retired brain: wipe its seal before new bytes land.
        h.sealed = 0;
        h.chunk_bitmap = 0;
        h.generation = 0;
        h.weights_sha256 = [0u8; 32];
    }
    let target = BRAIN_HEADER_SIZE + end;
    if brain.data_len() < target {
        brain.resize(target)?;
    }
    h.chunk_bitmap |= 1u32 << idx;
    let mut d = brain.try_borrow_mut()?;
    d[BRAIN_HEADER_SIZE + start..BRAIN_HEADER_SIZE + end].copy_from_slice(chunk);
    h.store(&mut d).map_err(err)
}

// ---------------------------------------------------------------------------
// 0x03 StageBrainRotation
// Accounts: [authority(S), pool(W), standby_brain(W), instructions_sysvar]
// Data: [0x03, generation u32]
// The preceding instruction must be an Ed25519SigVerify over `rotation_message(..)` by
// `pool.brain_signer`.
// ---------------------------------------------------------------------------

#[repr(C)]
struct ShaSlice {
    ptr: *const u8,
    len: u64,
}

#[inline(never)]
#[allow(unused_mut)]
fn svm_sha256(input: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    #[cfg(any(target_os = "solana", target_arch = "bpf"))]
    unsafe {
        let slice = ShaSlice { ptr: input.as_ptr(), len: input.len() as u64 };
        pinocchio::syscalls::sol_sha256((&slice as *const ShaSlice).cast::<u8>(), 1, out.as_mut_ptr());
    }
    #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
    {
        let _ = (input, ShaSlice { ptr: core::ptr::null(), len: 0 });
    }
    out
}

#[inline(never)]
fn process_stage(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != STAGE_DATA_LEN || accounts.len() < 4 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let generation = rd_u32(data, 1);
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    if pool.pending_slot != NO_PENDING_SLOT {
        return Err(err(PropError::RotationPending));
    }
    if generation != pool.active_generation.wrapping_add(1) || generation == 0 {
        return Err(err(PropError::BadGeneration));
    }
    let standby = pool.standby_slot();
    let brain = &accounts[2];
    if brain.address().as_array() != &pool.brains[standby as usize]
        || !brain.owned_by(program_id)
        || !brain.is_writable()
        || brain.data_len() != BRAIN_PDA_SIZE
    {
        return Err(err(PropError::BadAccount));
    }
    let (mut h, hash) = {
        let d = brain.try_borrow()?;
        let h = BrainHeader::load(&d).map_err(err)?;
        if h.sealed != 0 || h.chunk_bitmap != BRAIN_ALL_CHUNKS {
            return Err(err(PropError::BadChunk));
        }
        (h, svm_sha256(&d[BRAIN_HEADER_SIZE..]))
    };
    let msg = rotation_message(program_id.as_array(), accounts[1].address().as_array(), standby, generation, &hash, pool.rotation_nonce);
    verify_preceding_ed25519(&accounts[3], &pool.brain_signer, &msg)?;

    let slot = Clock::get()?.slot;
    h.weights_sha256 = hash;
    h.generation = generation;
    h.sealed = 1;
    {
        let mut d = accounts[2].try_borrow_mut()?;
        h.store(&mut d).map_err(err)?;
    }
    pool.pending_slot = standby;
    pool.pending_generation = generation;
    pool.pending_activation_slot = slot.checked_add(ROTATION_TIMELOCK_SLOTS).ok_or(err(PropError::MathOverflow))?;
    pool.rotation_nonce = pool.rotation_nonce.wrapping_add(1);
    store_pool(&mut accounts[1], &pool)
}

/// Requires the instruction right before this one to be a single-signature Ed25519SigVerify with
/// self-referencing offsets, `pubkey == signer` and `message == msg`.
#[inline(never)]
fn verify_preceding_ed25519(ix_sysvar: &AccountView, signer: &[u8; 32], msg: &[u8; ROTATION_MSG_LEN]) -> ProgramResult {
    if ix_sysvar.address().as_array() != &SYSVAR_INSTRUCTIONS_ID {
        return Err(err(PropError::BadSignature));
    }
    let sys = ix_sysvar.try_borrow()?;
    if sys.len() < 4 {
        return Err(err(PropError::BadSignature));
    }
    let num_ixs = rd_u16(&sys, 0)? as usize;
    let cur = rd_u16(&sys, sys.len() - 2)? as usize;
    if cur == 0 || cur >= num_ixs {
        return Err(err(PropError::BadSignature));
    }
    let off = rd_u16(&sys, 2 + (cur - 1) * 2)? as usize;
    if rd_u16(&sys, off)? != 0 {
        return Err(err(PropError::BadSignature));
    }
    let prog = off + 2;
    if prog + 34 > sys.len() || sys[prog..prog + 32] != ED25519_PROGRAM_ID {
        return Err(err(PropError::BadSignature));
    }
    let len = rd_u16(&sys, prog + 32)? as usize;
    let start = prog + 34;
    if start + len > sys.len() || len < 16 {
        return Err(err(PropError::BadSignature));
    }
    let ed = &sys[start..start + len];
    if ed[0] != 1 || ed[1] != 0 {
        return Err(err(PropError::BadSignature));
    }
    let sig_off = rd_u16(ed, 2)? as usize;
    let pk_off = rd_u16(ed, 6)? as usize;
    let msg_off = rd_u16(ed, 10)? as usize;
    let msg_len = rd_u16(ed, 12)? as usize;
    if rd_u16(ed, 4)? != u16::MAX || rd_u16(ed, 8)? != u16::MAX || rd_u16(ed, 14)? != u16::MAX {
        return Err(err(PropError::BadSignature));
    }
    if msg_len != ROTATION_MSG_LEN || sig_off + 64 > len || pk_off + 32 > len || msg_off + ROTATION_MSG_LEN > len {
        return Err(err(PropError::BadSignature));
    }
    if &ed[pk_off..pk_off + 32] != signer || &ed[msg_off..msg_off + ROTATION_MSG_LEN] != msg {
        return Err(err(PropError::BadSignature));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 0x04 ActivateBrainRotation (permissionless crank after the 100-slot timelock)
// Accounts: [pool(W), pending_brain]
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_activate(program_id: &Address, accounts: &mut [AccountView]) -> ProgramResult {
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let mut pool = load_pool(program_id, &accounts[0])?;
    if pool.pending_slot == NO_PENDING_SLOT {
        return Err(err(PropError::NoPendingRotation));
    }
    let slot = Clock::get()?.slot;
    if slot < pool.pending_activation_slot {
        return Err(err(PropError::TimelockActive));
    }
    let ps = (pool.pending_slot & 1) as usize;
    if accounts[1].address().as_array() != &pool.brains[ps] || !accounts[1].owned_by(program_id) {
        return Err(err(PropError::BadAccount));
    }
    {
        let d = accounts[1].try_borrow()?;
        let h = BrainHeader::load(&d).map_err(err)?;
        if h.sealed != 1 || h.generation != pool.pending_generation {
            return Err(err(PropError::BrainNotReady));
        }
    }
    pool.active_slot = ps as u8;
    pool.active_generation = pool.pending_generation;
    pool.pending_slot = NO_PENDING_SLOT;
    pool.pending_generation = 0;
    pool.pending_activation_slot = 0;
    store_pool(&mut accounts[0], &pool)
}

// ---------------------------------------------------------------------------
// 0x05 UpdateMicroprice (fast path, in place)
// Accounts: [oracle_keeper(S), pool(W)]   Data: [0x05, price_q64 u128]
// ---------------------------------------------------------------------------

const OFF_KEEPER: usize = 40;
const OFF_ORACLE_PRICE: usize = 336;
const OFF_ORACLE_SLOT: usize = 352;
const _: () = assert!(core::mem::offset_of!(PoolState, oracle_keeper) == OFF_KEEPER);
const _: () = assert!(core::mem::offset_of!(PoolState, oracle_price_q64) == OFF_ORACLE_PRICE);
const _: () = assert!(core::mem::offset_of!(PoolState, oracle_updated_slot) == OFF_ORACLE_SLOT);

#[inline(never)]
fn process_update_microprice(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != UPDATE_MICROPRICE_DATA_LEN || accounts.len() < 2 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let (head, tail) = accounts.split_at_mut(1);
    let keeper = &head[0];
    let pool_acc = &mut tail[0];
    if !keeper.is_signer() || !pool_acc.owned_by(program_id) || pool_acc.data_len() != POOL_STATE_SIZE {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let slot = Clock::get()?.slot;
    let mut d = pool_acc.try_borrow_mut()?;
    if d[0..8] != POOL_DISCRIMINATOR || &d[OFF_KEEPER..OFF_KEEPER + 32] != keeper.address().as_array() {
        return Err(ProgramError::MissingRequiredSignature);
    }
    d[OFF_ORACLE_PRICE..OFF_ORACLE_PRICE + 16].copy_from_slice(&data[1..17]);
    d[OFF_ORACLE_SLOT..OFF_ORACLE_SLOT + 8].copy_from_slice(&slot.to_le_bytes());
    Ok(())
}

// ---------------------------------------------------------------------------
// 0x06 SetPaused     Accounts: [authority(S), pool(W)]   Data: [0x06, paused u8]
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_set_paused(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != 2 || data[1] > 1 || accounts.len() < 2 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    pool.paused = data[1];
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x07 WithdrawLiquidity
// Accounts: [authority(S), pool(W), base_vault(W), quote_vault(W), dst_base(W), dst_quote(W),
//            token_program]
// Data: [0x07, base_amount u64, quote_amount u64]; both u64::MAX = 100% emergency exit
// (whole vault balances, reserves and burn accumulator zeroed, pool paused).
// Partial quote withdrawals draw from the burn accumulator first.
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_withdraw(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != WITHDRAW_DATA_LEN || accounts.len() < 7 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    if accounts[2].address().as_array() != &pool.base_vault
        || accounts[3].address().as_array() != &pool.quote_vault
        || accounts[6].address() != &TOKEN_PROGRAM
    {
        return Err(err(PropError::BadAccount));
    }
    let mut base_amt = rd_u64(data, 1);
    let mut quote_amt = rd_u64(data, 9);
    if base_amt == u64::MAX && quote_amt == u64::MAX {
        base_amt = token_amount(&accounts[2])?;
        quote_amt = token_amount(&accounts[3])?;
        pool.reserve_base = 0;
        pool.reserve_quote = 0;
        pool.quote_burn_accumulator = 0;
        pool.inventory_anchor_base = 0;
        pool.min_real_quote_floor = 0;
        pool.paused = 1;
    } else {
        pool.reserve_base = pool.reserve_base.checked_sub(base_amt).ok_or(err(PropError::BadParams))?;
        let from_acc = core::cmp::min(quote_amt, pool.quote_burn_accumulator);
        pool.quote_burn_accumulator -= from_acc;
        pool.reserve_quote = pool.reserve_quote.checked_sub(quote_amt - from_acc).ok_or(err(PropError::BadParams))?;
        if pool.reserve_base < pool.min_real_token_floor {
            pool.min_real_token_floor = pool.reserve_base;
        }
        if pool.reserve_quote < pool.min_real_quote_floor {
            pool.min_real_quote_floor = pool.reserve_quote;
        }
    }
    let bump = [pool.pool_bump];
    let seeds = [Seed::from(POOL_SEED_PREFIX), Seed::from(&pool.base_mint), Seed::from(&pool.quote_mint), Seed::from(&bump)];
    token_transfer(&accounts[6], &accounts[2], &accounts[4], &accounts[1], base_amt, Some(&seeds))?;
    token_transfer(&accounts[6], &accounts[3], &accounts[5], &accounts[1], quote_amt, Some(&seeds))?;
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x08 DepositAndRecenter
// Accounts: [authority(S), pool(W), base_vault(W), quote_vault(W), src_base(W), src_quote(W),
//            token_program]
// Data: [0x08, base_amount u64, quote_amount u64, virtual_token_offset u64, min_real_token_floor u64,
//        (v2, optional) virtual_quote_offset u64]. The 33-byte form sets the virtual quote to 0.
// On a v2 pool the peg anchor moves to the new spot and the re-peg budget window resets.
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_deposit(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if (data.len() != DEPOSIT_DATA_LEN && data.len() != DEPOSIT_V2_DATA_LEN) || accounts.len() < 7 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    if accounts[2].address().as_array() != &pool.base_vault
        || accounts[3].address().as_array() != &pool.quote_vault
        || accounts[6].address() != &TOKEN_PROGRAM
    {
        return Err(err(PropError::BadAccount));
    }
    let base_amt = rd_u64(data, 1);
    let quote_amt = rd_u64(data, 9);
    let offset = rd_u64(data, 17);
    let floor = rd_u64(data, 25);
    let vquote = if data.len() == DEPOSIT_V2_DATA_LEN { rd_u64(data, 33) } else { 0 };
    let new_base = pool.reserve_base.checked_add(base_amt).ok_or(err(PropError::MathOverflow))?;
    let new_quote = pool.reserve_quote.checked_add(quote_amt).ok_or(err(PropError::MathOverflow))?;
    let eff_base = new_base.checked_add(offset).ok_or(err(PropError::MathOverflow))?;
    let eff_quote = new_quote.checked_add(vquote).ok_or(err(PropError::MathOverflow))?;
    if eff_base > MAX_EFFECTIVE_RESERVE || eff_quote > MAX_EFFECTIVE_RESERVE {
        return Err(err(PropError::ReserveTooLarge));
    }
    if floor > new_base {
        return Err(err(PropError::BadParams));
    }
    token_transfer(&accounts[6], &accounts[4], &accounts[2], &accounts[0], base_amt, None)?;
    token_transfer(&accounts[6], &accounts[5], &accounts[3], &accounts[0], quote_amt, None)?;
    pool.reserve_base = new_base;
    pool.reserve_quote = new_quote;
    pool.virtual_token_offset = offset;
    pool.virtual_quote_offset = vquote;
    pool.min_real_token_floor = floor;
    pool.inventory_anchor_base = new_base;
    if pool.min_real_quote_floor > new_quote {
        pool.min_real_quote_floor = new_quote;
    }
    if new_quote > 0 && eff_base > 0 {
        let spot = pool.spot_q64().map_err(err)?;
        pool.set_twap(spot);
        if pool.version >= 2 {
            pool.set_peg_anchor(spot);
            pool.repeg_window_start_slot = Clock::get()?.slot;
            pool.repeg_window_used_bps = 0;
        }
    }
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x09 Repeg   Accounts: [oracle_keeper(S), pool(W)]   Data: [0x09]
// Steps the curve toward the stored oracle (cooldown, staleness, trigger, step, band and window
// budget all enforced in `plan_repeg`). Only the two virtual offsets, the TWAP and the re-peg
// bookkeeping change: no account other than the pool is touched, no tokens move.
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_repeg(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != REPEG_DATA_LEN || accounts.len() < 2 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    if !accounts[0].is_signer() || accounts[0].address().as_array() != &pool.oracle_keeper {
        return Err(ProgramError::MissingRequiredSignature);
    }
    let slot = Clock::get()?.slot;
    let plan = plan_repeg(&pool, slot).map_err(err)?;
    apply_repeg(&mut pool, slot, &plan);
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x0A SetRepegParams   Accounts: [authority(S), pool(W)]
// Data: [0x0A, band u16, step u16, trigger u16, cooldown u16, max_staleness u16, window_budget u16,
//        min_real_quote_floor u64]. Re-anchors the peg at the live spot; reserves untouched.
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_set_repeg_params(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if accounts.len() < 2 {
        return Err(ProgramError::NotEnoughAccountKeys);
    }
    let params = RepegParams::decode(data).map_err(|_| ProgramError::InvalidInstructionData)?;
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    let slot = Clock::get()?.slot;
    apply_repeg_params(&mut pool, slot, &params).map_err(err)?;
    store_pool(&mut accounts[1], &pool)
}

// ---------------------------------------------------------------------------
// 0x0B SetOracleKeeper   Accounts: [authority(S), pool(W)]   Data: [0x0B, new_keeper 32]
// ---------------------------------------------------------------------------

#[inline(never)]
fn process_set_oracle_keeper(program_id: &Address, accounts: &mut [AccountView], data: &[u8]) -> ProgramResult {
    if data.len() != SET_ORACLE_KEEPER_DATA_LEN || accounts.len() < 2 {
        return Err(ProgramError::InvalidInstructionData);
    }
    let mut pool = load_pool(program_id, &accounts[1])?;
    require_authority(&pool, &accounts[0])?;
    if data[1..33] == [0u8; 32] {
        return Err(err(PropError::BadParams));
    }
    pool.oracle_keeper.copy_from_slice(&data[1..33]);
    store_pool(&mut accounts[1], &pool)
}

#[cfg(test)]
mod tests {
    #[test]
    fn chunk_count_matches_spec() {
        assert_eq!(unbound_common::propamm::BRAIN_CHUNK_COUNT, 18);
    }
}
