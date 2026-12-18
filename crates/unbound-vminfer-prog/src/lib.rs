#![no_std]
//! In-VM transformer inference. Instruction handlers only check accounts; all math and the
//! state machine live in `unbound_common::vminfer`, which the host reference runner shares.

use pinocchio::{
    cpi::{Seed, Signer},
    entrypoint::lazy::{InstructionContext, MaybeAccount},
    error::ProgramError,
    sysvars::{clock::Clock, rent::Rent, Sysvar},
    AccountView, Address, ProgramResult, Resize,
};
use pinocchio_system::instructions::{Allocate, Assign, CreateAccount, Transfer};
use unbound_common::onchain::{CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY};
use unbound_common::vminfer::{arch::*, engine::*, layout::*};

const SYSTEM_PROGRAM: Address = Address::new_from_array([0; 32]);
const MANIFEST_DISC: [u8; 8] = [0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e];
const MANIFEST_LEN: usize = 144;

/// `[ix, bump, n_phases u32, cfg, tree root]`
pub const FREEZE_LEN: usize = 6 + CFG_BYTES + 32;
/// `[ix, nonce u64, header bump, lane bumps, n_prompt, max_new, refund, tree root, cfg, prompt..]`
pub const INIT_FIXED: usize = 10 + LANES + 2 + 64 + CFG_BYTES;

#[cfg(not(feature = "no-entrypoint"))]
pinocchio::lazy_program_entrypoint!(process_instruction);
#[cfg(not(feature = "no-entrypoint"))]
pinocchio::no_allocator!();
#[cfg(all(not(feature = "no-entrypoint"), not(test), any(target_os = "solana", target_arch = "bpf")))]
pinocchio::nostd_panic_handler!();

struct SvmSha;
impl Sha for SvmSha {
    #[inline(always)]
    fn hashv(parts: &[&[u8]]) -> [u8; 32] {
        let mut out = [0u8; 32];
        #[cfg(any(target_os = "solana", target_arch = "bpf"))]
        // SAFETY: a slice of fat pointers has the (address, length) layout the syscall reads.
        unsafe {
            pinocchio::syscalls::sol_sha256(
                parts.as_ptr().cast::<u8>(),
                parts.len() as u64,
                out.as_mut_ptr(),
            );
        }
        #[cfg(not(any(target_os = "solana", target_arch = "bpf")))]
        {
            let _ = parts;
            out[0] = 0;
        }
        out
    }
}

#[cold]
fn fault(f: Fault) -> ProgramError {
    ProgramError::Custom(f as u32)
}

pub fn process_instruction(mut ctx: InstructionContext) -> ProgramResult {
    let data = ctx.instruction_data();
    // SAFETY: instruction data is a separate, read-only part of the input that reading
    // accounts from `ctx` never touches.
    let data = unsafe { core::slice::from_raw_parts(data.as_ptr(), data.len()) };
    match data.first() {
        Some(&IX_STREAM_TILE) => stream(&mut ctx, data),
        Some(&IX_ADVANCE) => barrier(&mut ctx, data),
        Some(&IX_BEGIN_PHASE) => begin(&mut ctx, data),
        Some(&IX_INIT_SESSION) => init(&mut ctx, data),
        Some(&IX_CLOSE) => close(&mut ctx, data),
        Some(&IX_GROW_LANES) => grow(&mut ctx, data),
        Some(&IX_FREEZE_INDEX) => freeze(&mut ctx, data),
        _ => Err(ProgramError::InvalidInstructionData),
    }
}

/// Next account; the same account listed twice is never legitimate here.
#[inline(always)]
fn next(ctx: &mut InstructionContext) -> Result<AccountView, ProgramError> {
    match ctx.next_account()? {
        MaybeAccount::Account(a) => Ok(a),
        MaybeAccount::Duplicated(_) => Err(ProgramError::InvalidAccountData),
    }
}

#[inline(always)]
fn check(ok: bool, e: ProgramError) -> ProgramResult {
    if ok {
        Ok(())
    } else {
        Err(e)
    }
}

#[inline(always)]
fn program_id(ctx: &InstructionContext) -> Address {
    Address::new_from_array(*ctx.program_id().as_array())
}

#[inline(always)]
fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

#[inline(always)]
fn u64_at(d: &[u8], at: usize) -> u64 {
    u32_at(d, at) as u64 | (u32_at(d, at + 4) as u64) << 32
}

#[inline(always)]
fn key_at(d: &[u8], at: usize) -> [u8; 32] {
    let mut k = [0; 32];
    k.copy_from_slice(&d[at..at + 32]);
    k
}

/// Data of an account that no other live reference covers: `next` rejects duplicates and every
/// handler takes each account's data once.
#[inline(always)]
#[allow(clippy::mut_from_ref)]
fn bytes_mut(a: &AccountView) -> &mut [u8] {
    // SAFETY: see above; the pointer and length come from the runtime.
    unsafe { core::slice::from_raw_parts_mut(a.data_ptr() as *mut u8, a.data_len()) }
}

#[inline(always)]
fn bytes(a: &AccountView) -> &[u8] {
    // SAFETY: as for `bytes_mut`.
    unsafe { core::slice::from_raw_parts(a.data_ptr(), a.data_len()) }
}

/// Session header owned by this program.
#[inline(always)]
fn header<'a>(a: &'a AccountView, pid: &Address) -> Result<&'a Header, ProgramError> {
    check(a.owned_by(pid), ProgramError::IllegalOwner)?;
    check(a.data_len() == HEADER_SIZE, ProgramError::InvalidAccountData)?;
    let h: &Header = cast(bytes(a)).ok_or(ProgramError::InvalidAccountData)?;
    check(h.disc == HEADER_DISC, ProgramError::InvalidAccountData)?;
    Ok(h)
}

#[inline(always)]
#[allow(clippy::mut_from_ref)]
fn header_mut<'a>(a: &'a AccountView, pid: &Address) -> Result<&'a mut Header, ProgramError> {
    header(a, pid)?;
    check(a.is_writable(), ProgramError::InvalidAccountData)?;
    cast_mut(bytes_mut(a)).ok_or(ProgramError::InvalidAccountData)
}

/// The slab is bound by address; only this program could have created the binding.
#[inline(always)]
fn check_slab(a: &AccountView, h: &Header, pid: &Address) -> ProgramResult {
    check(a.address().as_array() == &h.slab, ProgramError::InvalidAccountData)?;
    check(a.owned_by(pid), ProgramError::IllegalOwner)
}

#[inline(always)]
fn check_lane(a: &AccountView, hdr: &AccountView, k: u32, pid: &Address) -> ProgramResult {
    check(a.data_len() == LANE_SIZE, ProgramError::InvalidAccountData)?;
    check_lane_any_size(a, hdr, k, pid)
}

/// A lane of this session, grown or not: closing must work even if GrowLanes never ran.
#[inline(always)]
fn check_lane_any_size(a: &AccountView, hdr: &AccountView, k: u32, pid: &Address) -> ProgramResult {
    check(a.owned_by(pid), ProgramError::IllegalOwner)?;
    check(a.data_len() == LANE_SIZE || a.data_len() == LANE_OPEN, ProgramError::InvalidAccountData)?;
    let l: &LaneHead = cast(bytes(a)).ok_or(ProgramError::InvalidAccountData)?;
    check(
        l.disc == LANE_DISC && l.lane == k && &l.header == hdr.address().as_array(),
        ProgramError::InvalidAccountData,
    )
}

/// `0x03` accounts: `[header, slab, lane (W)]`, data: `[ix, lane, tile u16, depth, path, tile bytes]`.
/// Header and slab stay read-only so all lanes run in parallel.
#[inline(never)]
fn stream(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() > 5, ProgramError::InvalidInstructionData)?;
    let (hdr, slab, lane) = (next(ctx)?, next(ctx)?, next(ctx)?);
    let pid = program_id(ctx);
    let h = header(&hdr, &pid)?;
    check_slab(&slab, h, &pid)?;
    let k = d[1] as u32;
    check_lane(&lane, &hdr, k, &pid)?;
    check(lane.is_writable(), ProgramError::InvalidAccountData)?;
    let tile = u16::from_le_bytes([d[2], d[3]]) as u32;
    let split = 5 + 32 * d[4] as usize;
    check(d.len() > split, ProgramError::InvalidInstructionData)?;
    let (path, payload) = (&d[5..split], &d[split..]);
    stream_tile::<SvmSha>(h, bytes(&slab), bytes_mut(&lane), k, tile, path, payload, true)
        .map_err(fault)?;
    Ok(())
}

/// `0x02` accounts: `[header (W), slab (W), 32 lanes (W)]`,
/// data: `[ix, type, cursor u64, 32 lane roots, path]`.
#[inline(never)]
fn begin(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    const FIXED: usize = 10 + 32 * LANES;
    check(d.len() >= FIXED, ProgramError::InvalidInstructionData)?;
    let (hdr, slab) = (next(ctx)?, next(ctx)?);
    // the program id sits behind the accounts, so collect the lanes first
    let lanes = take_lanes(ctx)?;
    let pid = program_id(ctx);
    let h = header_mut(&hdr, &pid)?;
    check_slab(&slab, h, &pid)?;
    check(slab.is_writable(), ProgramError::InvalidAccountData)?;
    check(u64_at(d, 2) == h.cursor(), fault(Fault::Cursor))?;
    begin_phase::<SvmSha>(h, bytes_mut(&slab), d[1] as u32, &d[10..FIXED], &d[FIXED..], true)
        .map_err(fault)?;
    for (k, lane) in lanes.iter().enumerate() {
        check_lane(lane, &hdr, k as u32, &pid)?;
        check(lane.is_writable(), ProgramError::InvalidAccountData)?;
        clear_lane(h, bytes_mut(lane)).map_err(fault)?;
    }
    Ok(())
}

/// `0x04` accounts: `[header (W), slab (W)]`, plus the 32 lanes when a matrix is being reduced.
/// Data: `[ix, cursor u64]`.
#[inline(never)]
fn barrier(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() == 9, ProgramError::InvalidInstructionData)?;
    let with_lanes = ctx.remaining() == 2 + LANES as u64;
    let (hdr, slab) = (next(ctx)?, next(ctx)?);
    let cursor = u64_at(d, 1);
    if with_lanes {
        let lanes = take_lanes(ctx)?;
        let pid = program_id(ctx);
        for (k, lane) in lanes.iter().enumerate() {
            check_lane(lane, &hdr, k as u32, &pid)?;
        }
        step(&hdr, &slab, &lanes, cursor, &pid)
    } else {
        check(ctx.remaining() == 0, ProgramError::InvalidAccountData)?;
        let pid = program_id(ctx);
        step(&hdr, &slab, &[], cursor, &pid)
    }
}

#[inline(never)]
fn take_lanes(ctx: &mut InstructionContext) -> Result<[AccountView; LANES], ProgramError> {
    let first = next(ctx)?;
    let mut lanes: [AccountView; LANES] = core::array::from_fn(|_| first.clone());
    for l in lanes.iter_mut().skip(1) {
        *l = next(ctx)?;
    }
    Ok(lanes)
}

#[inline(never)]
fn step(
    hdr: &AccountView,
    slab: &AccountView,
    lanes: &[AccountView],
    cursor: u64,
    pid: &Address,
) -> ProgramResult {
    let h = header_mut(hdr, pid)?;
    check_slab(slab, h, pid)?;
    check(slab.is_writable(), ProgramError::InvalidAccountData)?;
    let slot = match h.op() {
        Op::Vec(VecOp::Finish) => Clock::get()?.slot,
        _ => 0,
    };
    let mut views: [&[u8]; LANES] = [&[]; LANES];
    for (v, l) in views.iter_mut().zip(lanes) {
        *v = bytes(l);
    }
    advance::<SvmSha>(h, bytes_mut(slab), &views[..lanes.len()], cursor, slot).map_err(fault)?;
    Ok(())
}

/// `0x00` accounts: `[authority (W, S), index PDA (W), frozen manifest, system program]`.
#[inline(never)]
fn freeze(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() == FREEZE_LEN, ProgramError::InvalidInstructionData)?;
    let (auth, index, manifest, system) = (next(ctx)?, next(ctx)?, next(ctx)?, next(ctx)?);
    let pid = program_id(ctx);
    check(
        auth.is_signer() && auth.address().as_array() == &CANONICAL_PROTOCOL_AUTHORITY,
        ProgramError::MissingRequiredSignature,
    )?;
    check(system.address() == &SYSTEM_PROGRAM, ProgramError::IncorrectProgramId)?;
    check(
        manifest.owned_by(&Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID)),
        ProgramError::IllegalOwner,
    )?;
    let m = bytes(&manifest);
    // [10] is the manifest's frozen flag, [72..104] the SHA-256 of the model file
    check(
        m.len() == MANIFEST_LEN && m[..8] == MANIFEST_DISC && m[10] == 1,
        ProgramError::InvalidAccountData,
    )?;

    let bump = [d[1]];
    let seeds: [&[u8]; 3] = [INDEX_SEED, manifest.address().as_array(), &bump];
    let want = Address::create_program_address(&seeds, &pid).map_err(|_| ProgramError::InvalidSeeds)?;
    check(index.address() == &want, ProgramError::InvalidSeeds)?;
    if index.owned_by(&pid) {
        return Err(ProgramError::Immutable);
    }
    let mut raw = [0u8; CFG_BYTES];
    raw.copy_from_slice(&d[6..6 + CFG_BYTES]);
    let cfg = Cfg::from_bytes(&raw);
    check(cfg.valid() && cfg.n_phases() == u32_at(d, 2), fault(Fault::Config))?;

    let seeds = seeds.map(Seed::from);
    create(&auth, &index, INDEX_SIZE, INDEX_SIZE, &pid, &seeds)?;
    let ix: &mut TensorIndex = cast_mut(bytes_mut(&index)).ok_or(ProgramError::InvalidAccountData)?;
    ix.disc = INDEX_DISC;
    ix.frozen = 1;
    ix.bump = bump[0];
    ix.n_phases = cfg.n_phases();
    ix.manifest = *manifest.address().as_array();
    ix.gguf_sha256 = key_at(m, 72);
    ix.cfg_hash.copy_from_slice(&SvmSha::hashv(&[&raw])[..16]);
    ix.phase_root = bind_root::<SvmSha>(&key_at(d, 6 + CFG_BYTES), &cfg);
    Ok(())
}

/// Creates a program-derived account. These addresses are predictable and `CreateAccount` refuses
/// one that already holds lamports, so anybody could block it with a tiny transfer; such an
/// account is topped up, sized and assigned instead.
#[inline(never)]
/// Creates `to` with `space` bytes and the rent of `funded` bytes, so it can grow to that later.
fn create(
    payer: &AccountView,
    to: &AccountView,
    space: usize,
    funded: usize,
    owner: &Address,
    seeds: &[Seed],
) -> ProgramResult {
    let lamports = Rent::get()?.try_minimum_balance(funded)?;
    let signer = [Signer::from(seeds)];
    let have = to.lamports();
    if have == 0 {
        return CreateAccount { from: payer, to, lamports, space: space as u64, owner }
            .invoke_signed(&signer);
    }
    if have < lamports {
        Transfer { from: payer, to, lamports: lamports - have }.invoke()?;
    }
    Allocate { account: to, space: space as u64 }.invoke_signed(&signer)?;
    Assign { account: to, owner }.invoke_signed(&signer)
}

/// `0x01` accounts: `[payer (W, S), header PDA (W), slab (W, S), index, system, 32 lane PDAs (W)]`.
/// The slab signs so that nobody else can bind it (and later collect its rent).
#[inline(never)]
fn init(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() >= INIT_FIXED, ProgramError::InvalidInstructionData)?;
    let (payer, hdr, slab, index, system) = (next(ctx)?, next(ctx)?, next(ctx)?, next(ctx)?, next(ctx)?);
    let lanes = take_lanes(ctx)?;
    let pid = program_id(ctx);
    check(payer.is_signer() && slab.is_signer(), ProgramError::MissingRequiredSignature)?;
    check(system.address() == &SYSTEM_PROGRAM, ProgramError::IncorrectProgramId)?;

    let bump = [d[9]];
    let seeds: [&[u8]; 4] = [HEADER_SEED, payer.address().as_array(), &d[1..9], &bump];
    create(&payer, &hdr, HEADER_SIZE, HEADER_SIZE, &pid, &seeds.map(Seed::from))?;
    start(&payer, &hdr, &slab, &index, d, &pid)?;
    for (k, lane) in lanes.iter().enumerate() {
        open_lane(&payer, &hdr, lane, k as u8, d[10 + k], &pid)?;
    }
    Ok(())
}

/// `0x06` accounts: lanes (W), data: `[ix]`. Extends lanes that InitSession opened at
/// `LANE_OPEN` bytes to `LANE_SIZE` with zeros; their rent was paid for the full size. It only
/// adds zeros to this program's own lanes, so anyone may send it, and a grown lane is left alone.
#[inline(never)]
fn grow(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() == 1, ProgramError::InvalidInstructionData)?;
    let pid = program_id(ctx);
    for _ in 0..ctx.remaining() {
        let mut lane = next(ctx)?;
        check(lane.owned_by(&pid) && lane.is_writable(), ProgramError::IllegalOwner)?;
        let n = lane.data_len();
        check(n == LANE_OPEN || n == LANE_SIZE, ProgramError::InvalidAccountData)?;
        let l: &LaneHead = cast(bytes(&lane)).ok_or(ProgramError::InvalidAccountData)?;
        check(l.disc == LANE_DISC, ProgramError::InvalidAccountData)?;
        lane.resize(LANE_SIZE)?;
    }
    Ok(())
}

#[inline(never)]
fn open_lane(
    payer: &AccountView,
    hdr: &AccountView,
    lane: &AccountView,
    k: u8,
    bump: u8,
    pid: &Address,
) -> ProgramResult {
    let (id, bump) = ([k], [bump]);
    let seeds: [&[u8]; 4] = [LANE_SEED, hdr.address().as_array(), &id, &bump];
    create(payer, lane, LANE_OPEN, LANE_SIZE, pid, &seeds.map(Seed::from))?;
    let l: &mut LaneHead = cast_mut(bytes_mut(lane)).ok_or(ProgramError::InvalidAccountData)?;
    l.disc = LANE_DISC;
    l.header = *hdr.address().as_array();
    l.lane = k as u32;
    Ok(())
}

#[inline(never)]
fn start(
    payer: &AccountView,
    hdr: &AccountView,
    slab: &AccountView,
    index: &AccountView,
    d: &[u8],
    pid: &Address,
) -> ProgramResult {
    check(index.owned_by(pid) && index.data_len() == INDEX_SIZE, ProgramError::IllegalOwner)?;
    let ix: &TensorIndex = cast(bytes(index)).ok_or(ProgramError::InvalidAccountData)?;
    check(ix.disc == INDEX_DISC && ix.frozen == 1, ProgramError::InvalidAccountData)?;
    let at = 10 + LANES;
    let (n_prompt, max_new) = (d[at] as usize, d[at + 1] as u32);
    check(d.len() == INIT_FIXED + 4 * n_prompt, ProgramError::InvalidInstructionData)?;
    check(n_prompt <= MAX_TOKENS, fault(Fault::Prompt))?;
    let root = key_at(d, at + 34);
    let mut raw = [0u8; CFG_BYTES];
    raw.copy_from_slice(&d[at + 66..INIT_FIXED]);
    let cfg = Cfg::from_bytes(&raw);
    // the index commits to the tree root together with the geometry
    check(bind_root::<SvmSha>(&root, &cfg) == ix.phase_root, fault(Fault::Config))?;

    let mut prompt = [0u32; MAX_TOKENS];
    for (i, p) in prompt[..n_prompt].iter_mut().enumerate() {
        *p = u32_at(d, INIT_FIXED + 4 * i);
    }
    let h: &mut Header = cast_mut(bytes_mut(hdr)).ok_or(ProgramError::InvalidAccountData)?;
    h.start(&cfg, &prompt[..n_prompt], max_new).map_err(fault)?;
    h.index = *index.address().as_array();
    h.receipt.index = h.index;
    h.receipt.start_slot = Clock::get()?.slot;
    h.manifest = ix.manifest;
    h.gguf_sha256 = ix.gguf_sha256;
    h.phase_root = root;
    h.slab = *slab.address().as_array();
    h.authority = *payer.address().as_array();
    h.refund_to = key_at(d, at + 2);
    h.nonce = u64_at(d, 1);
    h.bump = d[9];
    h.lane_bumps.copy_from_slice(&d[10..at]);

    check(slab.owned_by(pid) && slab.is_writable(), ProgramError::IllegalOwner)?;
    let want = h.regions().bytes();
    check(slab.data_len() == want, ProgramError::AccountDataTooSmall)?;
    let head: &mut [i64] =
        cast_slice_mut(&mut bytes_mut(slab)[..8 * SLAB_HEAD_WORDS]).ok_or(ProgramError::InvalidAccountData)?;
    check(head[0] == 0, ProgramError::AccountAlreadyInitialized)?;
    head[0] = SLAB_DISC as i64;
    Ok(())
}

/// `0x05` accounts: `[authority (W, S), refund_to (W), header (W), slab (W), 32 lanes (W)]` and,
/// to keep a permanent receipt, `[receipt PDA (W), system program]`. Data: `[ix, keep, bump]`.
/// Works in any state, so an interrupted run never strands rent.
#[inline(never)]
fn close(ctx: &mut InstructionContext, d: &[u8]) -> ProgramResult {
    check(d.len() == 3, ProgramError::InvalidInstructionData)?;
    let auth = next(ctx)?;
    // refund_to may be the authority itself
    let mut refund = match ctx.next_account()? {
        MaybeAccount::Account(a) => a,
        MaybeAccount::Duplicated(0) => auth.clone(),
        MaybeAccount::Duplicated(_) => return Err(ProgramError::InvalidAccountData),
    };
    let (mut hdr, mut slab) = (next(ctx)?, next(ctx)?);
    let mut lanes = take_lanes(ctx)?;
    let keep = d[1] != 0;
    let extra = if keep { Some((next(ctx)?, next(ctx)?)) } else { None };
    let pid = program_id(ctx);
    let h = header_mut(&hdr, &pid)?;
    check(
        auth.is_signer() && auth.address().as_array() == &h.authority,
        ProgramError::MissingRequiredSignature,
    )?;
    check(refund.address().as_array() == &h.refund_to, ProgramError::InvalidAccountData)?;
    check_slab(&slab, h, &pid)?;
    for (k, lane) in lanes.iter().enumerate() {
        check_lane_any_size(lane, &hdr, k as u32, &pid)?;
    }
    if let Some((receipt, system)) = &extra {
        check(h.mode == MODE_DONE, fault(Fault::Mode))?;
        check(system.address() == &SYSTEM_PROGRAM, ProgramError::IncorrectProgramId)?;
        let bump = [d[2]];
        let seeds: [&[u8]; 3] = [RECEIPT_SEED, hdr.address().as_array(), &bump];
        create(&auth, receipt, RECEIPT_SIZE, RECEIPT_SIZE, &pid, &seeds.map(Seed::from))?;
        h.receipt.bump = d[2];
        bytes_mut(receipt).copy_from_slice(bytes_of(&h.receipt));
    }
    h.disc = 0;
    h.mode = 0;
    bytes_mut(&slab)[..8].fill(0);
    drain(&mut hdr, &mut refund)?;
    drain(&mut slab, &mut refund)?;
    for lane in &mut lanes {
        bytes_mut(lane)[..8].fill(0);
        drain(lane, &mut refund)?;
    }
    Ok(())
}

/// Moves every lamport out and hands the empty account back to the system program.
#[inline(never)]
fn drain(from: &mut AccountView, to: &mut AccountView) -> ProgramResult {
    let sum = to.lamports().checked_add(from.lamports()).ok_or(ProgramError::ArithmeticOverflow)?;
    to.set_lamports(sum);
    from.set_lamports(0);
    from.close()
}
