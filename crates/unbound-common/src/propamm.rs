//! `#![no_std]` shared core of the DAUNTLESS-PROPAMM neural market maker.
//!
//! One implementation of the pool/brain account layouts, the deterministic `[i8; 256]` feature
//! builder, the logit -> fee/slope mapping and the asymmetric virtual-reserve curve. It is linked
//! unchanged into the on-chain program (`unbound-propamm-prog`), the off-chain quoter
//! (`dauntless-jupiter-sdk`), the CLI and the parity-vector exporter, so a quote computed
//! off-chain is the exact integer result the program will produce for the same state and slot.
//!
//! INVARIANTS:
//! - No floats, no heap, no host clock, no randomness, no instruction introspection.
//! - All money math is `u128` with explicit checks; any overflow is an error, never a wrap.
//! - Helpers that carry arrays are `#[inline(never)]` and keep frames well under 1 KiB.

use crate::onchain::{eval_reflex_bitnet_fast, REFLEX_HEADER_SIZE, REFLEX_OUT_DIM, REFLEX_PDA_SIZE};

// ---------------------------------------------------------------------------
// Tags, seeds and canonical addresses (opaque bytes: zero ASCII in `.rodata`)
// ---------------------------------------------------------------------------

pub const POOL_DISCRIMINATOR: [u8; 8] = [0x5d, 0xbd, 0x3f, 0x36, 0x10, 0x3b, 0x7a, 0x9d];
pub const BRAIN_DISCRIMINATOR: [u8; 8] = [0x87, 0x27, 0x08, 0x10, 0xd0, 0x8d, 0x9e, 0x86];
/// Pool PDA seeds: `[POOL_SEED_PREFIX, base_mint, quote_mint, [bump]]`.
pub const POOL_SEED_PREFIX: &[u8] = &[0x84, 0x55, 0x5c, 0x9c, 0xda, 0x44, 0x2d, 0x68];
/// Brain PDA seeds: `[BRAIN_SEED_PREFIX, pool, [slot_index], [bump]]`.
pub const BRAIN_SEED_PREFIX: &[u8] = &[0x68, 0x7b, 0x5e, 0x60, 0xf8, 0x6d, 0x1c, 0x6d];
/// Domain tag of the Ed25519-signed brain rotation payload.
pub const ROTATION_DOMAIN: [u8; 16] = [
    0x26, 0xa2, 0x02, 0xe5, 0x2b, 0x9a, 0xb8, 0xf2, 0xbe, 0xfb, 0x5a, 0xe7, 0xf9, 0x52, 0xe4, 0x7a,
];

/// Frozen ARK #0001 manifest PDA (`56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`). Every rotation
/// payload is bound to it, so a signed brain cannot be replayed under another ark.
pub const ARK_0001_MANIFEST: [u8; 32] = [
    60, 195, 103, 27, 29, 254, 42, 48, 89, 63, 221, 67, 43, 178, 53, 158, 180, 157, 196, 127, 8,
    130, 198, 150, 192, 124, 28, 137, 169, 249, 86, 55,
];
/// SPL Token program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`).
pub const SPL_TOKEN_PROGRAM_ID: [u8; 32] = [
    6, 221, 246, 225, 215, 101, 161, 147, 217, 203, 225, 70, 206, 235, 121, 172, 28, 180, 133, 237,
    95, 91, 55, 145, 58, 140, 245, 133, 126, 255, 0, 169,
];
/// `Ed25519SigVerify111111111111111111111111111`.
pub const ED25519_PROGRAM_ID: [u8; 32] = [
    3, 125, 70, 214, 124, 147, 251, 190, 18, 249, 66, 143, 131, 141, 64, 255, 5, 112, 116, 73, 39,
    244, 138, 100, 252, 202, 112, 68, 128, 0, 0, 0,
];
/// `Sysvar1nstructions1111111111111111111111111`.
pub const SYSVAR_INSTRUCTIONS_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
];
/// Mainnet quote mints the CLI accepts (the program itself takes any classic SPL mint).
pub const WSOL_MINT: [u8; 32] = [
    6, 155, 136, 87, 254, 171, 129, 132, 251, 104, 127, 99, 70, 24, 192, 53, 218, 196, 57, 220, 26,
    235, 59, 85, 152, 160, 240, 0, 0, 0, 0, 1,
];
pub const USDC_MINT: [u8; 32] = [
    198, 250, 122, 243, 190, 219, 173, 58, 61, 101, 243, 106, 171, 201, 116, 49, 177, 187, 228,
    194, 210, 246, 224, 228, 124, 166, 2, 3, 69, 47, 93, 97,
];
/// `$DAUNTLESS` base mint (`EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa`).
pub const DAUNTLESS_MINT: [u8; 32] = [
    203, 252, 179, 108, 21, 68, 148, 157, 124, 63, 180, 25, 7, 213, 251, 25, 121, 184, 22, 90, 60,
    254, 16, 43, 55, 72, 29, 212, 88, 97, 247, 119,
];

// ---------------------------------------------------------------------------
// Instructions
// ---------------------------------------------------------------------------

pub const IX_INIT_POOL: u8 = 0x00;
pub const IX_SWAP: u8 = 0x01;
pub const IX_WRITE_STANDBY_BRAIN_CHUNK: u8 = 0x02;
pub const IX_STAGE_BRAIN_ROTATION: u8 = 0x03;
pub const IX_ACTIVATE_BRAIN_ROTATION: u8 = 0x04;
pub const IX_UPDATE_MICROPRICE: u8 = 0x05;
pub const IX_SET_PAUSED: u8 = 0x06;
pub const IX_WITHDRAW_LIQUIDITY: u8 = 0x07;
pub const IX_DEPOSIT_AND_RECENTER: u8 = 0x08;
pub const IX_REPEG: u8 = 0x09;
pub const IX_SET_REPEG_PARAMS: u8 = 0x0A;
pub const IX_SET_ORACLE_KEEPER: u8 = 0x0B;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

pub const BPS: u64 = 10_000;
pub const MIN_FEE_BPS: u32 = 5;
pub const MAX_BASE_FEE_BPS: u32 = 500;
pub const MAX_SURGE_BPS: u32 = 500;
pub const MAX_FEE_BPS: u32 = 1_000;
pub const STALE_ORACLE_FEE_FLOOR_BPS: u32 = 250;
pub const FX_SHIELD_MARGIN_BPS: u32 = 15;
/// Adverse oracle gap above which the adverse direction is rejected outright: past this point
/// the 1,000 bps fee cap cannot cover the spread after the shield margin.
pub const ADVERSE_BREAKER_BPS: u32 = 900;
/// Re-peg budget window (~24 h at 217 ms slots).
pub const REPEG_WINDOW_SLOTS: u64 = 400_000;
/// Hard bounds on `SetRepegParams`.
pub const MAX_REPEG_STEP_BPS: u16 = 250;
pub const MIN_REPEG_TRIGGER_BPS: u16 = 100;
pub const MIN_REPEG_COOLDOWN_SLOTS: u16 = 100;
pub const MAX_REPEG_STALENESS_SLOTS: u16 = 150;
pub const MAX_REPEG_BAND_BPS: u16 = 5_000;
pub const MAX_REPEG_WINDOW_BUDGET_BPS: u16 = 20_000;
/// Share of each fee that is burned (`$DAUNTLESS` fee) or set aside for buyback (quote fee).
pub const BURN_SHARE_BPS: u64 = 3_000;
pub const SLOPE_MIN_Q32: u64 = 3_650_722_201; // floor(0.85 * 2^32)
pub const SLOPE_MAX_Q32: u64 = 6_442_450_944; // 1.50 * 2^32
pub const DEFAULT_MAX_CLIP_BPS: u16 = 1_000;
pub const DEFAULT_MAX_ORACLE_STALENESS_SLOTS: u32 = 150;
pub const ROTATION_TIMELOCK_SLOTS: u64 = 100;
/// Each effective reserve stays below 2^62 so every `in * out` style product fits in `u128`.
pub const MAX_EFFECTIVE_RESERVE: u64 = 1 << 62;
/// Logit window mapped linearly onto each output range.
pub const LOGIT_HALF_RANGE: i64 = 2_048;

pub const BRAIN_CHUNK_COUNT: usize = 18;
/// `ceil(67,648 / 18)`; the last chunk carries the remaining 3,728 bytes.
pub const BRAIN_CHUNK_BYTES: usize = 3_760;
pub const NO_PENDING_SLOT: u8 = 0xFF;

/// `[0x00, max_clip_bps u16, max_oracle_staleness_slots u32, oracle_keeper 32, brain_signer 32,
///   pool_bump, brain_a_bump, brain_b_bump]`
pub const INIT_POOL_DATA_LEN: usize = 1 + 2 + 4 + 32 + 32 + 3;
/// `[0x01, in_amount u64, min_out u64, quote_to_base u8]`
pub const SWAP_DATA_LEN: usize = 1 + 8 + 8 + 1;
/// `[0x02, chunk_index u8, bytes...]`
pub const WRITE_CHUNK_HEADER_LEN: usize = 2;
/// `[0x03, generation u32]` (the weights hash and nonce come from the account state).
pub const STAGE_DATA_LEN: usize = 1 + 4;
/// `[0x05, price_q64 u128]`
pub const UPDATE_MICROPRICE_DATA_LEN: usize = 1 + 16;
/// `[0x07, base_amount u64, quote_amount u64]` (`u64::MAX` on both = full emergency exit)
pub const WITHDRAW_DATA_LEN: usize = 1 + 8 + 8;
/// `[0x08, base_amount u64, quote_amount u64, virtual_token_offset u64, min_real_token_floor u64]`
pub const DEPOSIT_DATA_LEN: usize = 1 + 8 * 4;
/// v2 form of `0x08`: the same fields plus a trailing `virtual_quote_offset u64`.
pub const DEPOSIT_V2_DATA_LEN: usize = DEPOSIT_DATA_LEN + 8;
/// `[0x09]`: the target is the oracle already stored in the pool.
pub const REPEG_DATA_LEN: usize = 1;
/// `[0x0A, band u16, step u16, trigger u16, cooldown u16, max_staleness u16, window_budget u16,
///   min_real_quote_floor u64]`
pub const SET_REPEG_PARAMS_DATA_LEN: usize = 1 + 2 * 6 + 8;
/// `[0x0B, new_oracle_keeper 32]`
pub const SET_ORACLE_KEEPER_DATA_LEN: usize = 1 + 32;

// ---------------------------------------------------------------------------
// Errors (program custom codes)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PropError {
    Paused = 1,
    ZeroAmount = 2,
    ClipExceeded = 3,
    CeilingBreached = 4,
    SlippageExceeded = 5,
    ZeroOutput = 6,
    MathOverflow = 7,
    BrainNotReady = 8,
    InvariantViolated = 9,
    EmptyReserves = 10,
    BadAccount = 11,
    BadSignature = 12,
    TimelockActive = 13,
    NoPendingRotation = 14,
    RotationPending = 15,
    BadChunk = 16,
    BadGeneration = 17,
    ReserveTooLarge = 18,
    BadParams = 19,
    AdverseGapBreaker = 20,
    RepegDisabled = 21,
    RepegCooldown = 22,
    RepegOracleStale = 23,
    RepegBelowTrigger = 24,
    RepegBandExhausted = 25,
    RepegBudgetExhausted = 26,
}

// ---------------------------------------------------------------------------
// Pool state (repr(C), all-integer fields, no implicit padding; 704 bytes)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolState {
    pub discriminator: [u8; 8],
    pub authority: [u8; 32],
    pub oracle_keeper: [u8; 32],
    pub brain_signer: [u8; 32],
    pub base_mint: [u8; 32],
    pub quote_mint: [u8; 32],
    pub base_vault: [u8; 32],
    pub quote_vault: [u8; 32],
    pub brains: [[u8; 32]; 2],
    // 296
    pub reserve_base: u64,
    pub reserve_quote: u64,
    pub virtual_token_offset: u64,
    pub min_real_token_floor: u64,
    pub inventory_anchor_base: u64,
    pub oracle_price_q64: [u64; 2],
    pub oracle_updated_slot: u64,
    pub twap_q64: [u64; 2],
    pub last_swap_slot: u64,
    pub intra_slot_signed_flow: i64,
    pub ema4: i64,
    pub ema16: i64,
    pub ema64: i64,
    pub quote_burn_accumulator: u64,
    pub base_burned_total: u64,
    pub quote_fees_total: u64,
    pub base_fees_total: u64,
    pub swap_count: u64,
    pub pending_activation_slot: u64,
    pub rotation_nonce: u64,
    // 472
    pub median_size_bps: u32,
    pub intra_slot_fills: u32,
    pub active_generation: u32,
    pub pending_generation: u32,
    pub max_oracle_staleness_slots: u32,
    pub max_clip_bps: u16,
    pub streak: i16,
    // 496
    pub version: u8,
    pub pool_bump: u8,
    pub active_slot: u8,
    pub pending_slot: u8,
    pub paused: u8,
    pub base_decimals: u8,
    pub quote_decimals: u8,
    pub ring_head: u8,
    pub last_dir: i8,
    pub brain_bumps: [u8; 2],
    pub reserved0: [u8; 5],
    // 512
    pub ring: [[i8; 8]; 16],
    // 640: v2 fields, in what was 64 zeroed reserved bytes (all zero = v1 behaviour, re-peg off)
    pub virtual_quote_offset: u64,
    pub min_real_quote_floor: u64,
    pub last_repeg_slot: u64,
    pub peg_anchor_q64: [u64; 2],
    pub repeg_window_start_slot: u64,
    // 688
    pub repeg_band_bps: u16,
    pub repeg_step_bps: u16,
    pub repeg_trigger_bps: u16,
    pub repeg_cooldown_slots: u16,
    pub repeg_max_staleness_slots: u16,
    pub repeg_window_used_bps: u16,
    pub repeg_window_budget_bps: u16,
    pub reserved2: [u8; 2],
}

pub const POOL_STATE_SIZE: usize = 704;
const _: () = assert!(core::mem::size_of::<PoolState>() == POOL_STATE_SIZE);

impl PoolState {
    pub const fn zeroed() -> Self {
        // SAFETY: every field is an integer or an integer array; all-zero is a valid value.
        unsafe { core::mem::MaybeUninit::<Self>::zeroed().assume_init() }
    }

    /// Copies the state out of account bytes (any alignment).
    pub fn load(bytes: &[u8]) -> Result<Self, PropError> {
        if bytes.len() < POOL_STATE_SIZE {
            return Err(PropError::BadAccount);
        }
        // SAFETY: length checked; `PoolState` is plain integers, every bit pattern is valid.
        let s = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const PoolState) };
        if s.discriminator != POOL_DISCRIMINATOR {
            return Err(PropError::BadAccount);
        }
        Ok(s)
    }

    /// Writes the state back into account bytes (any alignment).
    pub fn store(&self, bytes: &mut [u8]) -> Result<(), PropError> {
        if bytes.len() < POOL_STATE_SIZE {
            return Err(PropError::BadAccount);
        }
        // SAFETY: length checked; plain integer struct.
        unsafe { core::ptr::write_unaligned(bytes.as_mut_ptr() as *mut PoolState, *self) };
        Ok(())
    }

    pub fn oracle_price(&self) -> u128 {
        (self.oracle_price_q64[0] as u128) | ((self.oracle_price_q64[1] as u128) << 64)
    }
    pub fn set_oracle_price(&mut self, p: u128) {
        self.oracle_price_q64 = [p as u64, (p >> 64) as u64];
    }
    pub fn twap(&self) -> u128 {
        (self.twap_q64[0] as u128) | ((self.twap_q64[1] as u128) << 64)
    }
    pub fn set_twap(&mut self, p: u128) {
        self.twap_q64 = [p as u64, (p >> 64) as u64];
    }
    pub fn effective_base(&self) -> Result<u64, PropError> {
        self.reserve_base.checked_add(self.virtual_token_offset).ok_or(PropError::MathOverflow)
    }
    /// Curve quote reserve: real quote plus the v2 virtual quote offset (0 on v1 accounts).
    pub fn effective_quote(&self) -> Result<u64, PropError> {
        self.reserve_quote.checked_add(self.virtual_quote_offset).ok_or(PropError::MathOverflow)
    }
    pub fn peg_anchor(&self) -> u128 {
        (self.peg_anchor_q64[0] as u128) | ((self.peg_anchor_q64[1] as u128) << 64)
    }
    pub fn set_peg_anchor(&mut self, p: u128) {
        self.peg_anchor_q64 = [p as u64, (p >> 64) as u64];
    }
    pub fn active_brain(&self) -> &[u8; 32] {
        &self.brains[(self.active_slot & 1) as usize]
    }
    pub fn standby_slot(&self) -> u8 {
        1 - (self.active_slot & 1)
    }
    /// Spot price of base in quote raw units, Q64 (`eff_quote * 2^64 / eff_token`).
    pub fn spot_q64(&self) -> Result<u128, PropError> {
        spot_q64(self.effective_quote()?, self.effective_base()?)
    }
}

// ---------------------------------------------------------------------------
// Brain PDA header (128 bytes) + 67,648-byte weights blob = 67,776 bytes
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrainHeader {
    pub discriminator: [u8; 8],
    pub pool: [u8; 32],
    pub weights_sha256: [u8; 32],
    pub generation: u32,
    pub chunk_bitmap: u32,
    pub slot_index: u8,
    pub sealed: u8,
    pub bump: u8,
    pub reserved: [u8; 45],
}

pub const BRAIN_HEADER_SIZE: usize = REFLEX_HEADER_SIZE;
pub const BRAIN_PDA_SIZE: usize = REFLEX_PDA_SIZE;
pub const BRAIN_ALL_CHUNKS: u32 = (1u32 << BRAIN_CHUNK_COUNT) - 1;
const _: () = assert!(core::mem::size_of::<BrainHeader>() == BRAIN_HEADER_SIZE);

impl BrainHeader {
    pub const fn zeroed() -> Self {
        // SAFETY: plain integers.
        unsafe { core::mem::MaybeUninit::<Self>::zeroed().assume_init() }
    }
    pub fn load(bytes: &[u8]) -> Result<Self, PropError> {
        if bytes.len() < BRAIN_HEADER_SIZE {
            return Err(PropError::BadAccount);
        }
        // SAFETY: length checked; plain integers.
        let h = unsafe { core::ptr::read_unaligned(bytes.as_ptr() as *const BrainHeader) };
        if h.discriminator != BRAIN_DISCRIMINATOR {
            return Err(PropError::BadAccount);
        }
        Ok(h)
    }
    pub fn store(&self, bytes: &mut [u8]) -> Result<(), PropError> {
        if bytes.len() < BRAIN_HEADER_SIZE {
            return Err(PropError::BadAccount);
        }
        // SAFETY: length checked; plain integers.
        unsafe { core::ptr::write_unaligned(bytes.as_mut_ptr() as *mut BrainHeader, *self) };
        Ok(())
    }
}

/// Byte range of chunk `idx` inside the 67,648-byte weights blob.
pub fn brain_chunk_range(idx: usize) -> Option<(usize, usize)> {
    if idx >= BRAIN_CHUNK_COUNT {
        return None;
    }
    let start = idx * BRAIN_CHUNK_BYTES;
    let end = core::cmp::min(start + BRAIN_CHUNK_BYTES, BRAIN_PDA_SIZE - BRAIN_HEADER_SIZE);
    Some((start, end))
}

// ---------------------------------------------------------------------------
// Rotation payload (signed off-chain by `pool.brain_signer`, checked via Ed25519 introspection)
// ---------------------------------------------------------------------------

pub const ROTATION_MSG_LEN: usize = 16 + 32 + 32 + 32 + 1 + 4 + 32 + 8;

/// `domain(16) | program_id(32) | pool(32) | ARK_0001_MANIFEST(32) | standby_slot(1) |
///  generation u32 | weights_sha256(32) | rotation_nonce u64`
pub fn rotation_message(
    program_id: &[u8; 32],
    pool: &[u8; 32],
    standby_slot: u8,
    generation: u32,
    weights_sha256: &[u8; 32],
    rotation_nonce: u64,
) -> [u8; ROTATION_MSG_LEN] {
    let mut m = [0u8; ROTATION_MSG_LEN];
    m[0..16].copy_from_slice(&ROTATION_DOMAIN);
    m[16..48].copy_from_slice(program_id);
    m[48..80].copy_from_slice(pool);
    m[80..112].copy_from_slice(&ARK_0001_MANIFEST);
    m[112] = standby_slot;
    m[113..117].copy_from_slice(&generation.to_le_bytes());
    m[117..149].copy_from_slice(weights_sha256);
    m[149..157].copy_from_slice(&rotation_nonce.to_le_bytes());
    m
}

// ---------------------------------------------------------------------------
// Integer helpers
// ---------------------------------------------------------------------------

/// Quarter-octave log2: `4 * floor(log2 x) + next two mantissa bits` (0 for x = 0).
#[inline(always)]
pub fn flog(x: u64) -> i32 {
    if x == 0 {
        return 0;
    }
    let l = 63 - x.leading_zeros();
    let frac = if l >= 2 { (x >> (l - 2)) & 3 } else { (x << (2 - l)) & 3 };
    (l * 4) as i32 + frac as i32
}

#[inline(always)]
fn clamp_i32(v: i64, lo: i32, hi: i32) -> i32 {
    if v < lo as i64 {
        lo
    } else if v > hi as i64 {
        hi
    } else {
        v as i32
    }
}

#[inline(always)]
fn to_i8(v: i64) -> i8 {
    clamp_i32(v, -127, 127) as i8
}

/// Signed log magnitude of `v` relative to `reference`, in `[-64, 64]`.
#[inline(always)]
pub fn slog(v: i64, reference: u64) -> i32 {
    if v == 0 || reference == 0 {
        return 0;
    }
    let mag = clamp_i32((flog(v.unsigned_abs()) - flog(reference) + 56) as i64, 0, 64);
    if v < 0 {
        -mag
    } else {
        mag
    }
}

/// `a * b / d` in u128 with no intermediate overflow for `a, b < 2^64`.
#[inline(always)]
fn mul_div_u64(a: u64, b: u64, d: u64) -> Result<u128, PropError> {
    if d == 0 {
        return Err(PropError::MathOverflow);
    }
    Ok((a as u128) * (b as u128) / (d as u128))
}

/// `eff_quote * 2^64 / eff_token`, saturated at `2^126` so signed differences fit `i128`.
pub fn spot_q64(eff_quote: u64, eff_token: u64) -> Result<u128, PropError> {
    if eff_token == 0 {
        return Err(PropError::EmptyReserves);
    }
    let p = if eff_token <= MAX_EFFECTIVE_RESERVE {
        q64_div_small(eff_quote, eff_token)
    } else {
        ((eff_quote as u128) << 64) / (eff_token as u128)
    };
    Ok(core::cmp::min(p, 1u128 << 126))
}

/// Exact `floor(a * 2^64 / t)` for `0 < t <= 2^62` using 64-bit hardware division only:
/// integer part `a / t`, then 32 radix-4 long-division steps (the remainder stays below
/// `t <= 2^62`, so `r << 2` never overflows).
#[inline(always)]
fn q64_div_small(a: u64, t: u64) -> u128 {
    let int = a / t;
    let mut r = a % t;
    let mut frac = 0u64;
    let mut i = 0;
    while i < 32 {
        r <<= 2;
        let d = r / t;
        r -= d * t;
        frac = (frac << 2) | d;
        i += 1;
    }
    ((int as u128) << 64) | frac as u128
}

/// Significant bits kept by [`div_bps`] after normalising both prices.
pub const DIV_BPS_BITS: u32 = 40;

/// Signed divergence of `price` from `reference` in bps, clamped to `+-1,000,000`.
///
/// Both values are shifted right by the same amount so the larger fits in 40 bits, then
/// `floor(|p - r| * 10_000 / r)` is taken in `u64` (one hardware division on sBPF instead of a
/// software `u128` loop). Relative precision 2^-40 is far below one bps; the definition is
/// shared by the program, the SDK, Python and TypeScript, so all sides agree bit for bit.
pub fn div_bps(price: u128, reference: u128) -> i64 {
    if reference == 0 {
        return 0;
    }
    let top = if price > reference { price } else { reference };
    let bits = 128 - top.leading_zeros();
    let shift = bits.saturating_sub(DIV_BPS_BITS);
    let p = (price >> shift) as u64;
    let r = (reference >> shift) as u64;
    if r == 0 {
        return if price >= reference { 1_000_000 } else { -1_000_000 };
    }
    let (d, neg) = if p >= r { (p - r, false) } else { (r - p, true) };
    // d < 2^40, so d * 10_000 < 2^54: no overflow.
    let m = core::cmp::min(d * BPS / r, 1_000_000) as i64;
    if neg {
        -m
    } else {
        m
    }
}

/// Adverse oracle gap of a trade in bps (0 when favourable, or when the oracle is unset/stale).
/// `oracle_div_bps` is `div_bps(spot, oracle)` before the trade.
#[inline(always)]
pub fn adverse_gap_bps(oracle_div_bps: i64, oracle_stale: bool, quote_to_base: bool) -> u32 {
    if oracle_stale {
        return 0;
    }
    let a = if quote_to_base { -oracle_div_bps } else { oracle_div_bps };
    if a > 0 {
        core::cmp::min(a, 1_000_000) as u32
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// v2 re-peg: keeper-signed, moves no funds, steps the curve toward the stored oracle
// ---------------------------------------------------------------------------

/// `floor(x * m / 10_000)` for `x: u128`, `m <= 20_000`, without overflowing for `x < 2^127`.
#[inline(always)]
fn scale_bps_u128(x: u128, m: u64) -> u128 {
    (x / BPS as u128) * m as u128 + (x % BPS as u128) * m as u128 / BPS as u128
}

/// `(floor(a * b / 2^64), remainder != 0)`, `None` on overflow.
#[inline(always)]
fn mul_shr64(a: u128, b: u64) -> Option<(u128, bool)> {
    let lo = (a as u64 as u128) * b as u128;
    let hi = (a >> 64).checked_mul(b as u128)?;
    let q = hi.checked_add(lo >> 64)?;
    Some((q, lo as u64 != 0))
}

/// Re-peg parameters as written by `SetRepegParams`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepegParams {
    pub band_bps: u16,
    pub step_bps: u16,
    pub trigger_bps: u16,
    pub cooldown_slots: u16,
    pub max_staleness_slots: u16,
    pub window_budget_bps: u16,
    pub min_real_quote_floor: u64,
}

impl RepegParams {
    pub fn decode(data: &[u8]) -> Result<Self, PropError> {
        if data.len() != SET_REPEG_PARAMS_DATA_LEN || data[0] != IX_SET_REPEG_PARAMS {
            return Err(PropError::BadParams);
        }
        let u16_at = |o: usize| u16::from_le_bytes([data[o], data[o + 1]]);
        let mut f = [0u8; 8];
        f.copy_from_slice(&data[13..21]);
        Ok(RepegParams {
            band_bps: u16_at(1),
            step_bps: u16_at(3),
            trigger_bps: u16_at(5),
            cooldown_slots: u16_at(7),
            max_staleness_slots: u16_at(9),
            window_budget_bps: u16_at(11),
            min_real_quote_floor: u64::from_le_bytes(f),
        })
    }

    pub fn encode(&self) -> [u8; SET_REPEG_PARAMS_DATA_LEN] {
        let mut d = [0u8; SET_REPEG_PARAMS_DATA_LEN];
        d[0] = IX_SET_REPEG_PARAMS;
        let vals = [self.band_bps, self.step_bps, self.trigger_bps, self.cooldown_slots, self.max_staleness_slots, self.window_budget_bps];
        let mut i = 0usize;
        while i < 6 {
            d[1 + i * 2..3 + i * 2].copy_from_slice(&vals[i].to_le_bytes());
            i += 1;
        }
        d[13..21].copy_from_slice(&self.min_real_quote_floor.to_le_bytes());
        d
    }

    /// The pool's current parameters (what `reset-anchor` re-submits).
    pub fn of(pool: &PoolState) -> Self {
        RepegParams {
            band_bps: pool.repeg_band_bps,
            step_bps: pool.repeg_step_bps,
            trigger_bps: pool.repeg_trigger_bps,
            cooldown_slots: pool.repeg_cooldown_slots,
            max_staleness_slots: pool.repeg_max_staleness_slots,
            window_budget_bps: pool.repeg_window_budget_bps,
            min_real_quote_floor: pool.min_real_quote_floor,
        }
    }

    /// Hard bounds. `band_bps == 0` (re-peg off) skips the step/trigger/cooldown checks.
    pub fn validate(&self, pool: &PoolState) -> Result<(), PropError> {
        if self.min_real_quote_floor > pool.reserve_quote
            || self.band_bps > MAX_REPEG_BAND_BPS
            || self.window_budget_bps > MAX_REPEG_WINDOW_BUDGET_BPS
        {
            return Err(PropError::BadParams);
        }
        if self.band_bps == 0 {
            return Ok(());
        }
        let min_trigger = core::cmp::max(self.step_bps, MIN_REPEG_TRIGGER_BPS);
        if self.step_bps == 0
            || self.step_bps > MAX_REPEG_STEP_BPS
            || self.trigger_bps < min_trigger
            || self.cooldown_slots < MIN_REPEG_COOLDOWN_SLOTS
            || self.max_staleness_slots == 0
            || self.max_staleness_slots > MAX_REPEG_STALENESS_SLOTS
        {
            return Err(PropError::BadParams);
        }
        Ok(())
    }
}

/// Writes validated parameters, re-anchors the peg at the live spot, resets the budget window
/// and marks the pool as v2. Reserves and offsets are untouched.
pub fn apply_repeg_params(pool: &mut PoolState, slot: u64, p: &RepegParams) -> Result<(), PropError> {
    p.validate(pool)?;
    let spot = pool.spot_q64()?;
    pool.repeg_band_bps = p.band_bps;
    pool.repeg_step_bps = p.step_bps;
    pool.repeg_trigger_bps = p.trigger_bps;
    pool.repeg_cooldown_slots = p.cooldown_slots;
    pool.repeg_max_staleness_slots = p.max_staleness_slots;
    pool.repeg_window_budget_bps = p.window_budget_bps;
    pool.min_real_quote_floor = p.min_real_quote_floor;
    pool.set_peg_anchor(spot);
    pool.repeg_window_start_slot = slot;
    pool.repeg_window_used_bps = 0;
    if pool.version < 2 {
        pool.version = 2;
    }
    Ok(())
}

/// Offsets that put the spot at `target` (Q64 quote-per-base raw) for fixed real reserves:
/// virtual base when the real quote alone is enough, else virtual quote. Floor rounding.
pub fn solve_offsets(reserve_quote: u64, reserve_base: u64, target: u128) -> Result<(u64, u64), PropError> {
    if target == 0 || reserve_quote == 0 || reserve_base == 0 {
        return Err(PropError::BadParams);
    }
    let eff_base = ((reserve_quote as u128) << 64) / target;
    if eff_base >= reserve_base as u128 {
        if eff_base > MAX_EFFECTIVE_RESERVE as u128 {
            return Err(PropError::ReserveTooLarge);
        }
        return Ok(((eff_base as u64) - reserve_base, 0));
    }
    let (q, rem) = mul_shr64(target, reserve_base).ok_or(PropError::ReserveTooLarge)?;
    let eff_quote = if rem { q + 1 } else { q };
    if eff_quote > MAX_EFFECTIVE_RESERVE as u128 {
        return Err(PropError::ReserveTooLarge);
    }
    let vq = (eff_quote as u64).saturating_sub(reserve_quote);
    Ok((0, vq))
}

/// A planned re-peg step (pure; the program and the keeper both call [`plan_repeg`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepegPlan {
    pub spot_q64: u128,
    pub target_q64: u128,
    pub new_spot_q64: u128,
    pub virtual_token_offset: u64,
    pub virtual_quote_offset: u64,
    /// `|div_bps(target, spot)|`, charged to the window budget.
    pub step_bps: u16,
    pub window_start_slot: u64,
    pub window_used_bps: u16,
}

pub fn plan_repeg(pool: &PoolState, slot: u64) -> Result<RepegPlan, PropError> {
    if pool.paused != 0 {
        return Err(PropError::Paused);
    }
    let anchor = pool.peg_anchor();
    if pool.version < 2 || pool.repeg_band_bps == 0 || anchor == 0 {
        return Err(PropError::RepegDisabled);
    }
    let oracle = pool.oracle_price();
    if oracle == 0 || slot.saturating_sub(pool.oracle_updated_slot) > pool.repeg_max_staleness_slots as u64 {
        return Err(PropError::RepegOracleStale);
    }
    if pool.last_repeg_slot != 0 && slot.saturating_sub(pool.last_repeg_slot) < pool.repeg_cooldown_slots as u64 {
        return Err(PropError::RepegCooldown);
    }
    let spot = pool.spot_q64()?;
    let gap = div_bps(spot, oracle);
    if gap.unsigned_abs() < pool.repeg_trigger_bps as u64 {
        return Err(PropError::RepegBelowTrigger);
    }
    let step = pool.repeg_step_bps as u64;
    let band = pool.repeg_band_bps as u64;
    let up = gap < 0; // spot below the oracle
    let mut target = if gap.unsigned_abs() <= step {
        oracle
    } else if up {
        scale_bps_u128(spot, BPS + step)
    } else {
        scale_bps_u128(spot, BPS - step)
    };
    if up {
        let hi = scale_bps_u128(anchor, BPS + band);
        if target > hi {
            target = hi;
        }
        if target <= spot {
            return Err(PropError::RepegBandExhausted);
        }
    } else {
        let lo = scale_bps_u128(anchor, BPS - band);
        if target < lo {
            target = lo;
        }
        if target >= spot {
            return Err(PropError::RepegBandExhausted);
        }
    }
    let step_used = core::cmp::max(1, core::cmp::min(div_bps(target, spot).unsigned_abs(), u16::MAX as u64)) as u16;
    let (start, used) = if slot.saturating_sub(pool.repeg_window_start_slot) >= REPEG_WINDOW_SLOTS {
        (slot, 0u16)
    } else {
        (pool.repeg_window_start_slot, pool.repeg_window_used_bps)
    };
    let new_used = used as u32 + step_used as u32;
    if new_used > pool.repeg_window_budget_bps as u32 {
        return Err(PropError::RepegBudgetExhausted);
    }
    let (vb, vq) = solve_offsets(pool.reserve_quote, pool.reserve_base, target)?;
    let eff_q = pool.reserve_quote.checked_add(vq).ok_or(PropError::MathOverflow)?;
    let eff_b = pool.reserve_base.checked_add(vb).ok_or(PropError::MathOverflow)?;
    let new_spot = spot_q64(eff_q, eff_b)?;
    if div_bps(new_spot, target).unsigned_abs() > 1 {
        return Err(PropError::BadParams);
    }
    Ok(RepegPlan {
        spot_q64: spot,
        target_q64: target,
        new_spot_q64: new_spot,
        virtual_token_offset: vb,
        virtual_quote_offset: vq,
        step_bps: step_used,
        window_start_slot: start,
        window_used_bps: new_used as u16,
    })
}

/// Writes a planned step. EMAs, ring, floors and the inventory anchor are untouched.
pub fn apply_repeg(pool: &mut PoolState, slot: u64, plan: &RepegPlan) {
    pool.virtual_token_offset = plan.virtual_token_offset;
    pool.virtual_quote_offset = plan.virtual_quote_offset;
    pool.last_repeg_slot = slot;
    pool.repeg_window_start_slot = plan.window_start_slot;
    pool.repeg_window_used_bps = plan.window_used_bps;
    pool.set_twap(plan.new_spot_q64);
}

/// `x * bps / 10_000` (floor) for `x < 2^64`, `bps <= 10_000`, in u64 arithmetic only.
#[inline(always)]
fn bps_floor(x: u64, bps: u64) -> u64 {
    (x / BPS) * bps + (x % BPS) * bps / BPS
}

/// Inventory skew `(reserve - anchor) * 10_000 / anchor` clamped to `+-1,000,000`.
#[inline(always)]
fn skew_bps(reserve: u64, anchor: u64) -> i64 {
    if anchor == 0 {
        return 0;
    }
    let d = reserve as i128 - anchor as i128;
    let v = if d.unsigned_abs() < (1u128 << 49) && anchor <= i64::MAX as u64 {
        (d as i64 * BPS as i64 / anchor as i64) as i128
    } else {
        d * BPS as i128 / anchor as i128
    };
    v.clamp(-1_000_000, 1_000_000) as i64
}

// ---------------------------------------------------------------------------
// Deterministic feature vector `[i8; 256]`
// ---------------------------------------------------------------------------

/// Thermometer thresholds: each scalar in `[-64, 64]` becomes eight `+-127` bits.
pub const THERMO: [i32; 8] = [-56, -40, -24, -8, 8, 24, 40, 56];

#[inline(always)]
fn thermo(out: &mut [i8; 256], base: usize, q: i32) {
    let mut j = 0usize;
    while j < 8 {
        out[base + j] = if q > THERMO[j] { 127 } else { -127 };
        j += 1;
    }
}

/// Scalars derived from state before a swap; shared by the feature builder and `apply_swap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreTrade {
    pub slot_delta: u64,
    pub same_slot: bool,
    pub size_bps: u32,
    pub spot_q64: u128,
    pub oracle_div_bps: i64,
    pub oracle_stale: bool,
    pub staleness: u64,
    pub twap_div_bps: i64,
    pub skew_bps: i64,
}

pub fn pre_trade(pool: &PoolState, slot: u64, in_amount: u64, quote_to_base: bool) -> Result<PreTrade, PropError> {
    let spot = pool.spot_q64()?;
    let real_in = if quote_to_base { pool.reserve_quote } else { pool.reserve_base };
    let size_bps = if real_in == 0 {
        u32::MAX
    } else {
        let v = match in_amount.checked_mul(BPS) {
            Some(x) => (x / real_in) as u128,
            None => mul_div_u64(in_amount, BPS, real_in)?,
        };
        core::cmp::min(v, u32::MAX as u128) as u32
    };
    let oracle = pool.oracle_price();
    let staleness = slot.saturating_sub(pool.oracle_updated_slot);
    let oracle_stale = oracle == 0 || staleness > pool.max_oracle_staleness_slots as u64;
    let twap = pool.twap();
    let skew_bps = skew_bps(pool.reserve_base, pool.inventory_anchor_base);
    let slot_delta = if pool.swap_count == 0 { u64::MAX } else { slot.saturating_sub(pool.last_swap_slot) };
    Ok(PreTrade {
        slot_delta,
        same_slot: pool.swap_count != 0 && slot_delta == 0,
        size_bps,
        spot_q64: spot,
        oracle_div_bps: div_bps(spot, oracle),
        oracle_stale,
        staleness: if oracle == 0 { u64::MAX } else { staleness },
        twap_div_bps: if twap == 0 { 0 } else { div_bps(spot, twap) },
        skew_bps,
    })
}

/// Builds the 256 features strictly from `(PoolState, slot, in_amount, direction)`.
///
/// Layout (each scalar is a thermometer of 8 entries unless noted):
/// - `[0..32)`   direction, log2(in / eff_reserve_in), clip vs rolling median, same-side streak
/// - `[32..96)`  slot delta, intra-slot fills, intra-slot signed flow, 4/16/64-slot flow EMAs,
///               same-slot reversal (sandwich back-run), same-slot same-side burst
/// - `[96..128)` spot vs oracle bps, oracle staleness, spot vs internal TWAP bps, inventory skew
/// - `[128..256)` last 16 swaps, newest first, 8 raw bytes each
///   `[dir, size_bucket, slot_gap, impact, fee, oracle_div, post_skew, flags]`
#[inline(never)]
pub fn build_features(
    pool: &PoolState,
    slot: u64,
    in_amount: u64,
    quote_to_base: bool,
    out: &mut [i8; 256],
) -> Result<PreTrade, PropError> {
    let pt = pre_trade(pool, slot, in_amount, quote_to_base)?;
    let dir: i32 = if quote_to_base { 1 } else { -1 };
    let eff_in = if quote_to_base { pool.reserve_quote } else { pool.effective_base()? };

    // Block A
    thermo(out, 0, dir * 64);
    thermo(out, 8, clamp_i32((flog(in_amount) - flog(eff_in) + 40) as i64, -64, 64));
    let med = pool.median_size_bps as u64;
    thermo(out, 16, clamp_i32(((flog(pt.size_bps as u64 + 1) - flog(med + 1)) * 2) as i64, -64, 64));
    let streak_aligned = pool.streak as i64 * dir as i64;
    thermo(out, 24, clamp_i32(streak_aligned * 8, -64, 64));

    // Block B
    let gap_q = if pt.same_slot {
        -64
    } else if pt.slot_delta == u64::MAX {
        64
    } else {
        clamp_i32((flog(pt.slot_delta) * 2 - 32) as i64, -64, 64)
    };
    thermo(out, 32, gap_q);
    let fills = if pt.same_slot { pool.intra_slot_fills } else { 0 };
    thermo(out, 40, clamp_i32(core::cmp::min(fills, 8) as i64 * 16 - 64, -64, 64));
    let flow = if pt.same_slot { pool.intra_slot_signed_flow } else { 0 };
    let rq = pool.reserve_quote;
    thermo(out, 48, slog(flow, rq) * dir);
    thermo(out, 56, slog(pool.ema4, rq) * dir);
    thermo(out, 64, slog(pool.ema16, rq) * dir);
    thermo(out, 72, slog(pool.ema64, rq) * dir);
    let reversal = pt.same_slot && pool.last_dir as i32 == -dir;
    let burst = pt.same_slot && pool.last_dir as i32 == dir;
    thermo(out, 80, if reversal { 64 } else { -64 });
    thermo(out, 88, if burst { 64 } else { -64 });

    // Block C
    thermo(out, 96, if pool.oracle_price() == 0 { 0 } else { clamp_i32(pt.oracle_div_bps / 8, -64, 64) * dir });
    let stale_q = if pt.staleness == u64::MAX {
        64
    } else {
        clamp_i32((flog(pt.staleness) * 2 - 32) as i64, -64, 64)
    };
    thermo(out, 104, stale_q);
    thermo(out, 112, clamp_i32(pt.twap_div_bps / 8, -64, 64) * dir);
    thermo(out, 120, clamp_i32(pt.skew_bps / 64, -64, 64));

    // Block D: ring buffer, newest first
    let mut k = 0usize;
    while k < 16 {
        let idx = (pool.ring_head as usize + 15 - k) & 15;
        let e = &pool.ring[idx];
        out[128 + k * 8..136 + k * 8].copy_from_slice(e);
        k += 1;
    }
    Ok(pt)
}

// ---------------------------------------------------------------------------
// Logits -> fee / surge / slope
// ---------------------------------------------------------------------------

#[inline(always)]
fn map_logit(logit: i32, lo: u64, hi: u64) -> u64 {
    let t = (logit as i64 + LOGIT_HALF_RANGE).clamp(0, 2 * LOGIT_HALF_RANGE) as u64;
    lo + (hi - lo) * t / (2 * LOGIT_HALF_RANGE as u64)
}

/// Logit roles: `[0]` buy base fee, `[1]` sell base fee, `[2]` burst surge, `[3]` sandwich surge,
/// `[4]` buy slope, `[5]` sell slope, `[6]` inventory bias (telemetry), `[7]` confidence (telemetry).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeuralTerms {
    pub base_fee_bps: u32,
    pub surge_bps: u32,
    pub slope_q32: u64,
}

pub fn map_logits(logits: &[i32; REFLEX_OUT_DIM], quote_to_base: bool) -> NeuralTerms {
    let (fee_l, slope_l) = if quote_to_base { (logits[0], logits[4]) } else { (logits[1], logits[5]) };
    let surge_l = core::cmp::max(logits[2], logits[3]);
    NeuralTerms {
        base_fee_bps: map_logit(fee_l, MIN_FEE_BPS as u64, MAX_BASE_FEE_BPS as u64) as u32,
        surge_bps: map_logit(surge_l, 0, MAX_SURGE_BPS as u64) as u32,
        slope_q32: map_logit(slope_l, SLOPE_MIN_Q32, SLOPE_MAX_Q32),
    }
}

// ---------------------------------------------------------------------------
// Quote
// ---------------------------------------------------------------------------

pub const FLAG_SAME_SLOT: u8 = 1;
pub const FLAG_STALE_FLOOR: u8 = 2;
pub const FLAG_FX_SHIELD: u8 = 4;
pub const FLAG_SURGE: u8 = 8;
pub const FLAG_SLOPE_K_BOUND: u8 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapQuote {
    pub in_amount: u64,
    pub quote_to_base: bool,
    pub out_amount: u64,
    pub fee_amount: u64,
    pub burn_amount: u64,
    pub retained_fee: u64,
    pub fee_bps: u32,
    pub neural_fee_bps: u32,
    pub adverse_oracle_div_bps: u32,
    pub terms: NeuralTerms,
    pub logits: [i32; REFLEX_OUT_DIM],
    pub flags: u8,
    pub pre: PreTrade,
}

/// Checks that need no brain: pause, amount, reserves, clip cap.
pub fn precheck(pool: &PoolState, in_amount: u64, quote_to_base: bool) -> Result<(), PropError> {
    if pool.paused != 0 {
        return Err(PropError::Paused);
    }
    if pool.active_generation == 0 {
        return Err(PropError::BrainNotReady);
    }
    if in_amount == 0 {
        return Err(PropError::ZeroAmount);
    }
    if pool.reserve_quote == 0 || pool.reserve_base == 0 {
        return Err(PropError::EmptyReserves);
    }
    let real_in = if quote_to_base { pool.reserve_quote } else { pool.reserve_base };
    if (in_amount as u128) * (BPS as u128) > (real_in as u128) * (pool.max_clip_bps as u128) {
        return Err(PropError::ClipExceeded);
    }
    Ok(())
}

/// Full deterministic quote: features -> BitNet logits -> fees -> curve. `weights_blob` is the
/// active brain's 67,648-byte blob (account bytes after the 128-byte header).
#[inline(never)]
pub fn quote_swap(
    pool: &PoolState,
    weights_blob: &[u8],
    slot: u64,
    in_amount: u64,
    quote_to_base: bool,
) -> Result<SwapQuote, PropError> {
    precheck(pool, in_amount, quote_to_base)?;
    let mut features = [0i8; 256];
    let pre = build_features(pool, slot, in_amount, quote_to_base, &mut features)?;
    let logits = eval_reflex_bitnet_fast(weights_blob, &features).map_err(|_| PropError::BrainNotReady)?;
    price_with_logits(pool, &logits, pre, in_amount, quote_to_base)
}

/// Second half of `quote_swap`, split out so the program can keep each frame small.
#[inline(never)]
pub fn price_with_logits(
    pool: &PoolState,
    logits: &[i32; REFLEX_OUT_DIM],
    pre: PreTrade,
    in_amount: u64,
    quote_to_base: bool,
) -> Result<SwapQuote, PropError> {
    let terms = map_logits(logits, quote_to_base);
    let eff_base = pool.effective_base()?;
    let eff_quote = pool.effective_quote()?;
    let (eff_in, eff_out) = if quote_to_base { (eff_quote, eff_base) } else { (eff_base, eff_quote) };
    if eff_in > MAX_EFFECTIVE_RESERVE || eff_out > MAX_EFFECTIVE_RESERVE {
        return Err(PropError::ReserveTooLarge);
    }
    let mut flags = 0u8;
    if pre.same_slot {
        flags |= FLAG_SAME_SLOT;
    }
    if terms.surge_bps > 0 {
        flags |= FLAG_SURGE;
    }
    let neural = (terms.base_fee_bps + terms.surge_bps).clamp(MIN_FEE_BPS, MAX_FEE_BPS);
    let mut fee_bps = neural;
    if pre.oracle_stale && fee_bps < STALE_ORACLE_FEE_FLOOR_BPS {
        fee_bps = STALE_ORACLE_FEE_FLOOR_BPS;
        flags |= FLAG_STALE_FLOOR;
    }

    // Oracle-lag shield on the pre-trade gap. A buy is adverse to the pool when the pool sells
    // base below the oracle (spot < oracle); a sell when it buys base above the oracle. Off when
    // the oracle is stale (the stale floor applies instead).
    let adverse = adverse_gap_bps(pre.oracle_div_bps, pre.oracle_stale, quote_to_base);
    if adverse > ADVERSE_BREAKER_BPS {
        return Err(PropError::AdverseGapBreaker);
    }
    if adverse > 0 {
        let shield = core::cmp::min(MAX_FEE_BPS, core::cmp::max(neural, adverse.saturating_add(FX_SHIELD_MARGIN_BPS)));
        if shield > fee_bps {
            fee_bps = shield;
            flags |= FLAG_FX_SHIELD;
        }
    }
    let fee_bps = core::cmp::min(fee_bps, MAX_FEE_BPS);

    // ceil(in * fee_bps / 10_000) without u128 division.
    let fee_floor = bps_floor(in_amount, fee_bps as u64);
    let fee_amount = if (in_amount % BPS) * fee_bps as u64 % BPS != 0 { fee_floor + 1 } else { fee_floor };
    let burn_amount = bps_floor(fee_amount, BURN_SHARE_BPS);
    let retained_fee = fee_amount - burn_amount;
    let net = in_amount - fee_amount;

    // Slope-scaled curve, bounded by `k_after >= k_before` with the retained fee counted.
    let scaled_in = ((eff_in as u128) * (terms.slope_q32 as u128)) >> 32;
    let out_slope = (eff_out as u128) * (net as u128) / (scaled_in + net as u128);
    let k_before = (eff_in as u128) * (eff_out as u128);
    let new_in = eff_in as u128 + net as u128 + retained_fee as u128;
    let min_out_reserve = (k_before + new_in - 1) / new_in;
    let out_kmax = (eff_out as u128).saturating_sub(min_out_reserve);
    let out = if out_slope > out_kmax {
        flags |= FLAG_SLOPE_K_BOUND;
        out_kmax
    } else {
        out_slope
    } as u64;
    if out == 0 {
        return Err(PropError::ZeroOutput);
    }
    if quote_to_base {
        if out > pool.reserve_base.saturating_sub(pool.min_real_token_floor) {
            return Err(PropError::CeilingBreached);
        }
    } else if out >= pool.reserve_quote.saturating_sub(pool.min_real_quote_floor) {
        return Err(PropError::CeilingBreached);
    }
    // Hard invariant, recomputed independently of the bound above.
    if new_in * (eff_out as u128 - out as u128) < k_before {
        return Err(PropError::InvariantViolated);
    }

    Ok(SwapQuote {
        in_amount,
        quote_to_base,
        out_amount: out,
        fee_amount,
        burn_amount,
        retained_fee,
        fee_bps,
        neural_fee_bps: neural,
        adverse_oracle_div_bps: adverse,
        terms,
        logits: *logits,
        flags,
        pre,
    })
}

// ---------------------------------------------------------------------------
// State transition after a successful swap
// ---------------------------------------------------------------------------

/// `ema - trunc(ema * min(gap, n) / n)`; i64 fast path when the product cannot overflow.
#[inline(always)]
fn decay(ema: i64, gap: u64, n: u64) -> i64 {
    let g = core::cmp::min(gap, n) as i64;
    if ema.unsigned_abs() < (1u64 << 56) {
        ema - ema * g / n as i64
    } else {
        let e = ema as i128;
        (e - e * g as i128 / n as i128) as i64
    }
}

/// Applies a quoted swap to the pool. The program calls this after the token CPIs succeed; the
/// off-chain quoter calls it to roll state forward between simulated swaps.
#[inline(never)]
pub fn apply_swap(pool: &mut PoolState, slot: u64, q: &SwapQuote) -> Result<(), PropError> {
    let dir: i64 = if q.quote_to_base { 1 } else { -1 };
    let net_plus_retained = q.in_amount - q.burn_amount;

    // Reserves and fee flywheel.
    if q.quote_to_base {
        pool.reserve_quote = pool.reserve_quote.checked_add(net_plus_retained).ok_or(PropError::MathOverflow)?;
        pool.reserve_base = pool.reserve_base.checked_sub(q.out_amount).ok_or(PropError::MathOverflow)?;
        pool.quote_burn_accumulator = pool.quote_burn_accumulator.saturating_add(q.burn_amount);
        pool.quote_fees_total = pool.quote_fees_total.saturating_add(q.fee_amount);
    } else {
        pool.reserve_base = pool.reserve_base.checked_add(net_plus_retained).ok_or(PropError::MathOverflow)?;
        pool.reserve_quote = pool.reserve_quote.checked_sub(q.out_amount).ok_or(PropError::MathOverflow)?;
        pool.base_burned_total = pool.base_burned_total.saturating_add(q.burn_amount);
        pool.base_fees_total = pool.base_fees_total.saturating_add(q.fee_amount);
    }

    // Flow in quote-equivalent units.
    let quote_leg = if q.quote_to_base { q.in_amount } else { q.out_amount };
    let signed = (core::cmp::min(quote_leg, i64::MAX as u64) as i64) * dir;
    let gap = if pool.swap_count == 0 { u64::MAX } else { slot.saturating_sub(pool.last_swap_slot) };
    if gap == 0 {
        pool.intra_slot_fills = pool.intra_slot_fills.saturating_add(1);
        pool.intra_slot_signed_flow = pool.intra_slot_signed_flow.saturating_add(signed);
    } else {
        pool.intra_slot_fills = 1;
        pool.intra_slot_signed_flow = signed;
    }
    pool.ema4 = decay(pool.ema4, gap, 4).saturating_add(signed);
    pool.ema16 = decay(pool.ema16, gap, 16).saturating_add(signed);
    pool.ema64 = decay(pool.ema64, gap, 64).saturating_add(signed);

    // Streak and rolling median of size (bps of the real input reserve).
    if pool.last_dir as i64 == dir {
        pool.streak = (pool.streak as i64 + dir).clamp(-32_767, 32_767) as i16;
    } else {
        pool.streak = dir as i16;
    }
    let size = core::cmp::min(q.pre.size_bps, 65_535);
    if pool.median_size_bps == 0 {
        pool.median_size_bps = size;
    } else {
        let step = core::cmp::max(1, pool.median_size_bps / 8);
        if size > pool.median_size_bps {
            pool.median_size_bps = core::cmp::min(pool.median_size_bps + step, size);
        } else if size < pool.median_size_bps {
            pool.median_size_bps = core::cmp::max(pool.median_size_bps.saturating_sub(step), size);
        }
    }

    // Gap-weighted TWAP of the pre-trade spot.
    let spot = q.pre.spot_q64;
    let twap = pool.twap();
    if twap == 0 || pool.swap_count == 0 {
        pool.set_twap(spot);
    } else {
        // twap + trunc((spot - twap) * w / 32), written with unsigned shifts (no i128 division).
        let w = core::cmp::min(gap.saturating_add(1), 32) as u128;
        // floor(d * w / 32) == (d >> 5) * w + ((d & 31) * w >> 5), overflow-free for d < 2^126.
        let step = |d: u128| (d >> 5) * w + (((d & 31) * w) >> 5);
        let t = if spot >= twap { twap + step(spot - twap) } else { twap - step(twap - spot) };
        pool.set_twap(t);
    }

    // Ring entry.
    let post_spot = pool.spot_q64()?;
    let impact = div_bps(post_spot, spot);
    let post_div = div_bps(post_spot, pool.oracle_price());
    let skew = skew_bps(pool.reserve_base, pool.inventory_anchor_base);
    let slot_gap = if gap == 0 {
        -127
    } else if gap == u64::MAX {
        127
    } else {
        to_i8((flog(gap) * 6 - 60) as i64)
    };
    let mut flags = q.flags as i64 & 0x1F;
    if flags > 127 {
        flags = 127;
    }
    let entry: [i8; 8] = [
        (dir * 127) as i8,
        to_i8((flog(q.pre.size_bps as u64 + 1) * 3 - 60) as i64),
        slot_gap,
        to_i8(impact / 4),
        to_i8(q.fee_bps as i64 / 8),
        to_i8(post_div / 8),
        to_i8(skew / 64),
        flags as i8 * 4,
    ];
    let head = (pool.ring_head & 15) as usize;
    pool.ring[head] = entry;
    pool.ring_head = ((head + 1) & 15) as u8;

    pool.last_dir = dir as i8;
    pool.last_swap_slot = slot;
    pool.swap_count = pool.swap_count.saturating_add(1);
    Ok(())
}

/// Deterministic synthetic brain (tests, parity vectors, drills). Ternary weights from an
/// xorshift stream; layer-3 scales/biases put the logits in sensible fee/slope ranges while
/// still reacting to the features. Not a trained model.
pub fn synthetic_weights(seed: u64, blob: &mut [u8]) {
    use crate::onchain::*;
    assert!(blob.len() >= REFLEX_WEIGHTS_BLOB_SIZE);
    blob[..REFLEX_WEIGHTS_BLOB_SIZE].fill(0);
    let mut state: u64 = 0xD1B5_4A32_D192_ED03 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let put = |blob: &mut [u8], off: usize, v: &[u8]| blob[off..off + v.len()].copy_from_slice(v);
    for n in 0..REFLEX_H1_DIM {
        let base = L1_WEIGHTS_OFFSET + n * 64;
        for w in 0..4 {
            let p = next() & next();
            let q = next() & next() & !p;
            put(blob, base + w * 8, &p.to_le_bytes());
            put(blob, base + 32 + w * 8, &q.to_le_bytes());
        }
        put(blob, L1_THRESH_OFFSET + n * 2, &((next() % 6) as i16).to_le_bytes());
    }
    for n in 0..REFLEX_H2_DIM {
        let base = L2_WEIGHTS_OFFSET + n * 128;
        for w in 0..8 {
            let p = next() & next();
            let q = next() & next() & !p;
            put(blob, base + w * 8, &p.to_le_bytes());
            put(blob, base + 64 + w * 8, &q.to_le_bytes());
        }
        put(blob, L2_THRESH_OFFSET + n * 2, &((next() % 8) as i16).to_le_bytes());
    }
    for k in 0..REFLEX_OUT_DIM {
        let base = L3_WEIGHTS_OFFSET + k * 64;
        for w in 0..4 {
            let p = next() & next();
            let q = next() & next() & !p;
            put(blob, base + w * 8, &p.to_le_bytes());
            put(blob, base + 32 + w * 8, &q.to_le_bytes());
        }
    }
    let scales: [i32; 8] = [24, 24, 40, 40, 30, 30, 8, 8];
    let biases: [i32; 8] = [-1_900, -1_900, -2_300, -2_300, 0, 0, 0, 0];
    for k in 0..8 {
        put(blob, L3_SCALES_OFFSET + k * 4, &scales[k].to_le_bytes());
        put(blob, L3_BIASES_OFFSET + k * 4, &biases[k].to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onchain::REFLEX_WEIGHTS_BLOB_SIZE;

    fn pool() -> PoolState {
        let mut p = PoolState::zeroed();
        p.discriminator = POOL_DISCRIMINATOR;
        p.reserve_base = 400_000_000_000_000; // 400M base at 6 dec
        p.reserve_quote = 50_000_000_000; // 50 SOL
        p.virtual_token_offset = 600_000_000_000_000;
        p.min_real_token_floor = 10_000_000_000_000;
        p.inventory_anchor_base = p.reserve_base;
        p.max_clip_bps = DEFAULT_MAX_CLIP_BPS;
        p.max_oracle_staleness_slots = DEFAULT_MAX_ORACLE_STALENESS_SLOTS;
        p.active_generation = 1;
        p.pending_slot = NO_PENDING_SLOT;
        p
    }

    #[test]
    fn layout_roundtrip() {
        let p = pool();
        let mut buf = [0u8; POOL_STATE_SIZE + 3];
        p.store(&mut buf[3..]).unwrap();
        assert_eq!(PoolState::load(&buf[3..]).unwrap(), p);
        assert_eq!(core::mem::offset_of!(PoolState, reserve_base), 296);
        assert_eq!(core::mem::offset_of!(PoolState, median_size_bps), 472);
        assert_eq!(core::mem::offset_of!(PoolState, version), 496);
        assert_eq!(core::mem::offset_of!(PoolState, ring), 512);
    }

    #[test]
    fn q64_div_matches_u128() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let a = x >> (x % 40);
            let t = ((x.rotate_left(17) >> 2) >> (x % 50)).max(1);
            assert_eq!(q64_div_small(a, t), ((a as u128) << 64) / t as u128, "a={a} t={t}");
        }
        assert_eq!(q64_div_small(u64::MAX, 1 << 62), ((u64::MAX as u128) << 64) / (1u128 << 62));
    }

    #[test]
    fn flog_and_div() {
        assert_eq!(flog(1), 0);
        assert_eq!(flog(2), 4);
        assert_eq!(flog(3), 6);
        assert_eq!(flog(1 << 40), 160);
        assert_eq!(div_bps(10_100, 10_000), 100);
        assert_eq!(div_bps(9_900, 10_000), -100);
    }

    #[test]
    fn zero_brain_quote_respects_bounds_and_k() {
        let p = pool();
        let blob = [0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        for (amt, buy) in [(1_000_000u64, true), (100_000_000, true), (1_000_000_000_000, false)] {
            let q = quote_swap(&p, &blob, 100, amt, buy).unwrap();
            assert!(q.fee_bps >= MIN_FEE_BPS && q.fee_bps <= MAX_FEE_BPS);
            // stale oracle (never set) => floor
            assert!(q.fee_bps >= STALE_ORACLE_FEE_FLOOR_BPS);
            let mut p2 = p;
            apply_swap(&mut p2, 100, &q).unwrap();
            let k0 = p.reserve_quote as u128 * p.effective_base().unwrap() as u128;
            let k1 = p2.reserve_quote as u128 * p2.effective_base().unwrap() as u128;
            assert!(k1 >= k0);
        }
    }

    #[test]
    fn clip_and_ceiling() {
        let p = pool();
        let blob = [0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        assert_eq!(quote_swap(&p, &blob, 1, 5_000_000_001, true).unwrap_err(), PropError::ClipExceeded);
        let mut thin = p;
        thin.reserve_base = 11_000_000_000_000; // only 1M above the floor
        assert_eq!(quote_swap(&thin, &blob, 1, 5_000_000_000, true).unwrap_err(), PropError::CeilingBreached);
    }

    fn fresh_oracle(p: &mut PoolState, rel_bps: i64, slot: u64) {
        let spot = p.spot_q64().unwrap();
        let px = (spot as i128 + spot as i128 * rel_bps as i128 / 10_000) as u128;
        p.set_oracle_price(px);
        p.oracle_updated_slot = slot;
    }

    #[test]
    fn shield_charges_the_adverse_side_only() {
        let blob = [0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        // Pool 4% under the oracle: buys are adverse, sells favourable.
        let mut p = pool();
        fresh_oracle(&mut p, 400, 100);
        let g = div_bps(p.spot_q64().unwrap(), p.oracle_price());
        let b = quote_swap(&p, &blob, 100, 1_000_000_000, true).unwrap();
        assert_eq!(b.adverse_oracle_div_bps as i64, -g);
        assert_eq!(b.fee_bps, core::cmp::max(b.neural_fee_bps, b.adverse_oracle_div_bps + FX_SHIELD_MARGIN_BPS));
        assert_eq!(b.flags & FLAG_FX_SHIELD != 0, b.adverse_oracle_div_bps + FX_SHIELD_MARGIN_BPS > b.neural_fee_bps);
        let s = quote_swap(&p, &blob, 100, 1_000_000_000_000, false).unwrap();
        assert_eq!(s.adverse_oracle_div_bps, 0);
        assert_eq!(s.fee_bps, s.neural_fee_bps);
        assert!(s.flags & FLAG_FX_SHIELD == 0);
        // Pool 4% over the oracle: the mirror image.
        let mut p = pool();
        fresh_oracle(&mut p, -400, 100);
        let b = quote_swap(&p, &blob, 100, 1_000_000_000, true).unwrap();
        assert_eq!(b.adverse_oracle_div_bps, 0);
        let s = quote_swap(&p, &blob, 100, 1_000_000_000_000, false).unwrap();
        assert!(s.adverse_oracle_div_bps >= 399);
        assert_eq!(s.fee_bps, core::cmp::max(s.neural_fee_bps, s.adverse_oracle_div_bps + FX_SHIELD_MARGIN_BPS));
        // Stale oracle: no shield, stale floor instead.
        let mut p = pool();
        fresh_oracle(&mut p, 400, 100);
        let q = quote_swap(&p, &blob, 100 + DEFAULT_MAX_ORACLE_STALENESS_SLOTS as u64 + 1, 1_000_000_000, true).unwrap();
        assert_eq!(q.adverse_oracle_div_bps, 0);
        assert!(q.fee_bps >= STALE_ORACLE_FEE_FLOOR_BPS);
        assert_eq!(q.flags & FLAG_STALE_FLOOR != 0, q.neural_fee_bps < STALE_ORACLE_FEE_FLOOR_BPS);
    }

    #[test]
    fn breaker_rejects_only_the_adverse_direction() {
        let blob = [0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        let mut p = pool();
        fresh_oracle(&mut p, 1_000, 100); // ~-909 bps gap: past the breaker
        assert_eq!(quote_swap(&p, &blob, 100, 1_000_000_000, true).unwrap_err(), PropError::AdverseGapBreaker);
        assert!(quote_swap(&p, &blob, 100, 1_000_000_000_000, false).is_ok());
        let mut p = pool();
        fresh_oracle(&mut p, 980, 100); // ~-892 bps: under the breaker, fee capped at 1,000 bps... or gap + 15
        let q = quote_swap(&p, &blob, 100, 1_000_000_000, true).unwrap();
        assert!(q.adverse_oracle_div_bps <= ADVERSE_BREAKER_BPS);
        assert_eq!(q.fee_bps, core::cmp::min(MAX_FEE_BPS, q.adverse_oracle_div_bps + FX_SHIELD_MARGIN_BPS).max(q.neural_fee_bps));
        let mut p = pool();
        fresh_oracle(&mut p, -5_000, 100); // pool far over the oracle: sells blocked, buys fine
        assert_eq!(quote_swap(&p, &blob, 100, 1_000_000_000_000, false).unwrap_err(), PropError::AdverseGapBreaker);
        assert!(quote_swap(&p, &blob, 100, 1_000_000_000, true).is_ok());
    }

    #[test]
    fn virtual_quote_offset_moves_spot_and_floors_hold() {
        let blob = [0u8; REFLEX_WEIGHTS_BLOB_SIZE];
        let mut p = pool();
        p.virtual_token_offset = 0;
        p.virtual_quote_offset = 25_000_000_000;
        let spot = p.spot_q64().unwrap();
        assert_eq!(spot, spot_q64(75_000_000_000, p.reserve_base).unwrap());
        let q = quote_swap(&p, &blob, 100, 1_000_000_000, true).unwrap();
        let mut p2 = p;
        apply_swap(&mut p2, 100, &q).unwrap();
        let k0 = p.effective_quote().unwrap() as u128 * p.effective_base().unwrap() as u128;
        let k1 = p2.effective_quote().unwrap() as u128 * p2.effective_base().unwrap() as u128;
        assert!(k1 >= k0);
        // A sell can never pay out more real quote than reserve - floor.
        p.min_real_quote_floor = p.reserve_quote - 1_000_000;
        let e = quote_swap(&p, &blob, 100, 4_000_000_000_000, false).unwrap_err();
        assert_eq!(e, PropError::CeilingBreached);
    }

    fn v2_pool() -> PoolState {
        let mut p = pool();
        let params = RepegParams {
            band_bps: 3_000,
            step_bps: 250,
            trigger_bps: 300,
            cooldown_slots: 140,
            max_staleness_slots: 50,
            window_budget_bps: 6_000,
            min_real_quote_floor: p.reserve_quote / 20,
        };
        apply_repeg_params(&mut p, 1_000, &params).unwrap();
        p
    }

    #[test]
    fn repeg_params_bounds_and_encoding() {
        let p = pool();
        let good = RepegParams {
            band_bps: 3_000, step_bps: 250, trigger_bps: 300, cooldown_slots: 140,
            max_staleness_slots: 50, window_budget_bps: 6_000, min_real_quote_floor: 1,
        };
        assert!(good.validate(&p).is_ok());
        assert_eq!(RepegParams::decode(&good.encode()).unwrap(), good);
        for bad in [
            RepegParams { step_bps: 251, ..good },
            RepegParams { trigger_bps: 249, ..good },
            RepegParams { cooldown_slots: 99, ..good },
            RepegParams { max_staleness_slots: 151, ..good },
            RepegParams { max_staleness_slots: 0, ..good },
            RepegParams { band_bps: 5_001, ..good },
            RepegParams { window_budget_bps: 20_001, ..good },
            RepegParams { min_real_quote_floor: p.reserve_quote + 1, ..good },
        ] {
            assert_eq!(bad.validate(&p), Err(PropError::BadParams), "{bad:?}");
        }
        let off = RepegParams { band_bps: 0, step_bps: 0, trigger_bps: 0, cooldown_slots: 0, ..good };
        assert!(off.validate(&p).is_ok());
        let v2 = v2_pool();
        assert_eq!(v2.version, 2);
        assert_eq!(v2.peg_anchor(), v2.spot_q64().unwrap());
    }

    #[test]
    fn repeg_steps_toward_the_oracle_with_cooldown_band_and_budget() {
        let mut p = v2_pool();
        // Disabled on a v1 pool.
        assert_eq!(plan_repeg(&pool(), 2_000).unwrap_err(), PropError::RepegDisabled);
        // Below trigger.
        fresh_oracle(&mut p, 200, 2_000);
        assert_eq!(plan_repeg(&p, 2_000).unwrap_err(), PropError::RepegBelowTrigger);
        // Stale oracle.
        fresh_oracle(&mut p, 1_000, 2_000);
        assert_eq!(plan_repeg(&p, 2_051).unwrap_err(), PropError::RepegOracleStale);
        // One 250 bps step up.
        let s0 = p.spot_q64().unwrap();
        let plan = plan_repeg(&p, 2_010).unwrap();
        assert!(div_bps(plan.new_spot_q64, s0) >= 249 && div_bps(plan.new_spot_q64, s0) <= 250);
        assert_eq!(plan.virtual_quote_offset, 0);
        apply_repeg(&mut p, 2_010, &plan);
        assert_eq!(p.spot_q64().unwrap(), plan.new_spot_q64);
        // Cooldown.
        p.oracle_updated_slot = 2_100;
        assert_eq!(plan_repeg(&p, 2_100).unwrap_err(), PropError::RepegCooldown);
        // Walk up until the oracle (+10%) is reached without overshoot.
        let oracle = p.oracle_price();
        let mut slot = 2_010;
        loop {
            slot += 140;
            p.oracle_updated_slot = slot;
            match plan_repeg(&p, slot) {
                Ok(pl) => {
                    assert!(pl.target_q64 <= oracle);
                    apply_repeg(&mut p, slot, &pl);
                }
                Err(e) => {
                    assert_eq!(e, PropError::RepegBelowTrigger);
                    break;
                }
            }
        }
        assert!(div_bps(p.spot_q64().unwrap(), oracle).abs() < 300);
        // Band: oracle at +60% of the anchor stops at +30%.
        let anchor = p.peg_anchor();
        p.set_oracle_price(scale_bps_u128(anchor, 16_000));
        let mut steps = 0;
        let err = loop {
            slot += 140;
            p.oracle_updated_slot = slot;
            match plan_repeg(&p, slot) {
                Ok(pl) => {
                    apply_repeg(&mut p, slot, &pl);
                    steps += 1;
                }
                Err(e) => break e,
            }
        };
        assert!(err == PropError::RepegBandExhausted || err == PropError::RepegBudgetExhausted, "{err:?}");
        assert!(steps > 0);
        assert!(p.spot_q64().unwrap() <= scale_bps_u128(anchor, 13_000) + 1);
        assert!(p.repeg_window_used_bps <= p.repeg_window_budget_bps);
    }

    #[test]
    fn repeg_budget_and_virtual_quote_regime() {
        let mut p = v2_pool();
        p.repeg_window_budget_bps = 400;
        fresh_oracle(&mut p, 1_000, 2_000);
        let pl = plan_repeg(&p, 2_000).unwrap();
        apply_repeg(&mut p, 2_000, &pl);
        p.oracle_updated_slot = 2_140;
        assert_eq!(plan_repeg(&p, 2_140).unwrap_err(), PropError::RepegBudgetExhausted);
        // A new window restores the budget.
        let s = 2_000 + REPEG_WINDOW_SLOTS;
        p.oracle_updated_slot = s;
        assert!(plan_repeg(&p, s).is_ok());
        // Tiny virtual base: a step up must switch to virtual quote.
        let mut p = v2_pool();
        p.virtual_token_offset = 1_000_000;
        p.repeg_band_bps = 5_000;
        p.set_peg_anchor(p.spot_q64().unwrap());
        fresh_oracle(&mut p, 1_000, 2_000);
        let pl = plan_repeg(&p, 2_000).unwrap();
        assert_eq!(pl.virtual_token_offset, 0);
        assert!(pl.virtual_quote_offset > 0);
        assert!(div_bps(pl.new_spot_q64, pl.target_q64).abs() <= 1);
    }

    #[test]
    fn solve_offsets_property() {
        let mut x: u64 = 0x1234_5678_9ABC_DEF1;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let rq = (x >> (x % 30)).max(1_000_000) >> 4;
            let rb = (x.rotate_left(21) >> (x % 25)).max(1_000_000) >> 4;
            let spot = spot_q64(rq, rb).unwrap();
            let rel = 5_000 + (x % 15_000); // 0.5x .. 2x
            let target = scale_bps_u128(spot, rel);
            let (vb, vq) = match solve_offsets(rq, rb, target) {
                Ok(v) => v,
                Err(PropError::ReserveTooLarge) => continue,
                Err(e) => panic!("{e:?}"),
            };
            assert!(vb == 0 || vq == 0);
            let s = spot_q64(rq + vq, rb + vb).unwrap();
            assert!(div_bps(s, target).abs() <= 1, "rq={rq} rb={rb} rel={rel}");
        }
    }

    #[test]
    fn v2_layout_offsets() {
        use core::mem::offset_of;
        assert_eq!(offset_of!(PoolState, virtual_quote_offset), 640);
        assert_eq!(offset_of!(PoolState, min_real_quote_floor), 648);
        assert_eq!(offset_of!(PoolState, last_repeg_slot), 656);
        assert_eq!(offset_of!(PoolState, peg_anchor_q64), 664);
        assert_eq!(offset_of!(PoolState, repeg_window_start_slot), 680);
        assert_eq!(offset_of!(PoolState, repeg_band_bps), 688);
        assert_eq!(offset_of!(PoolState, repeg_window_budget_bps), 700);
        assert_eq!(offset_of!(PoolState, reserved2), 702);
    }

    #[test]
    fn rotation_message_layout() {
        let m = rotation_message(&[1; 32], &[2; 32], 1, 7, &[3; 32], 9);
        assert_eq!(&m[80..112], &ARK_0001_MANIFEST);
        assert_eq!(m[112], 1);
        assert_eq!(u64::from_le_bytes(m[149..157].try_into().unwrap()), 9);
    }

    #[test]
    fn chunk_ranges_cover_blob() {
        let mut total = 0;
        for i in 0..BRAIN_CHUNK_COUNT {
            let (s, e) = brain_chunk_range(i).unwrap();
            assert_eq!(s, total);
            total = e;
        }
        assert_eq!(total, REFLEX_WEIGHTS_BLOB_SIZE);
        assert!(brain_chunk_range(18).is_none());
    }
}
