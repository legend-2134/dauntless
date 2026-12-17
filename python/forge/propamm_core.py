#!/usr/bin/env python3
"""
Exact Python port of the DAUNTLESS-PROPAMM shared core (`crates/unbound-common/src/propamm.rs`).

Everything is Python ints with Rust semantics emulated explicitly:
- `/` on i64/i128 truncates toward zero (`tdiv`), on unsigned values it floors (`//`);
- saturating / checked arithmetic is spelled out where Rust uses it;
- errors are raised as `PropError(name)` with the Rust variant name.

The BitNet forward pass uses `BitnetEval`, a numpy port of `eval_reflex_bitnet` (bit-exact with
`distill_reflex_bitnet.eval_reflex_bitnet_py`, but unpacks the blob once and evaluates batches).
"""

from __future__ import annotations

import copy
import hashlib
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:  # This box runs with fragmented memory: THP compaction on big arrays costs minutes of sys time.
    np._core.multiarray._set_madvise_hugepage(False)  # type: ignore[attr-defined]
except Exception:  # pragma: no cover - older / newer numpy layouts
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

U8_MAX = (1 << 8) - 1
U16_MAX = (1 << 16) - 1
U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)
I32_MAX = (1 << 31) - 1
I32_MIN = -(1 << 31)

POOL_DISCRIMINATOR = bytes([0x5D, 0xBD, 0x3F, 0x36, 0x10, 0x3B, 0x7A, 0x9D])
BRAIN_DISCRIMINATOR = bytes([0x87, 0x27, 0x08, 0x10, 0xD0, 0x8D, 0x9E, 0x86])
POOL_SEED_PREFIX = bytes([0x84, 0x55, 0x5C, 0x9C, 0xDA, 0x44, 0x2D, 0x68])
BRAIN_SEED_PREFIX = bytes([0x68, 0x7B, 0x5E, 0x60, 0xF8, 0x6D, 0x1C, 0x6D])
ROTATION_DOMAIN = bytes(
    [0x26, 0xA2, 0x02, 0xE5, 0x2B, 0x9A, 0xB8, 0xF2, 0xBE, 0xFB, 0x5A, 0xE7, 0xF9, 0x52, 0xE4, 0x7A]
)
ARK_0001_MANIFEST = bytes(
    [60, 195, 103, 27, 29, 254, 42, 48, 89, 63, 221, 67, 43, 178, 53, 158, 180, 157, 196, 127, 8,
     130, 198, 150, 192, 124, 28, 137, 169, 249, 86, 55]
)

BPS = 10_000
MIN_FEE_BPS = 5
MAX_BASE_FEE_BPS = 500
MAX_SURGE_BPS = 500
MAX_FEE_BPS = 1_000
STALE_ORACLE_FEE_FLOOR_BPS = 250
FX_SHIELD_MARGIN_BPS = 15
ADVERSE_BREAKER_BPS = 900
REPEG_WINDOW_SLOTS = 400_000
MAX_REPEG_STEP_BPS = 250
MIN_REPEG_TRIGGER_BPS = 100
MIN_REPEG_COOLDOWN_SLOTS = 100
MAX_REPEG_STALENESS_SLOTS = 150
MAX_REPEG_BAND_BPS = 5_000
MAX_REPEG_WINDOW_BUDGET_BPS = 20_000
BURN_SHARE_BPS = 3_000
SLOPE_MIN_Q32 = 3_650_722_201
SLOPE_MAX_Q32 = 6_442_450_944
DEFAULT_MAX_CLIP_BPS = 1_000
DEFAULT_MAX_ORACLE_STALENESS_SLOTS = 150
ROTATION_TIMELOCK_SLOTS = 100
MAX_EFFECTIVE_RESERVE = 1 << 62
LOGIT_HALF_RANGE = 2_048
DIV_BPS_BITS = 40
THERMO = (-56, -40, -24, -8, 8, 24, 40, 56)

BRAIN_CHUNK_COUNT = 18
BRAIN_CHUNK_BYTES = 3_760
NO_PENDING_SLOT = 0xFF
BRAIN_HEADER_SIZE = 128
WEIGHTS_BLOB_SIZE = 67_648
BRAIN_PDA_SIZE = BRAIN_HEADER_SIZE + WEIGHTS_BLOB_SIZE
POOL_STATE_SIZE = 704
ROTATION_MSG_LEN = 16 + 32 + 32 + 32 + 1 + 4 + 32 + 8

FLAG_SAME_SLOT = 1
FLAG_STALE_FLOOR = 2
FLAG_FX_SHIELD = 4
FLAG_SURGE = 8
FLAG_SLOPE_K_BOUND = 16

# BitNet blob layout (crates/unbound-common/src/onchain.rs)
IN_DIM, H1_DIM, H2_DIM, OUT_DIM = 256, 512, 256, 8
INPUT_DEADZONE = 16
L1_WEIGHTS_OFFSET = 0
L1_THRESH_OFFSET = 32_768
L2_WEIGHTS_OFFSET = 33_792
L2_THRESH_OFFSET = 66_560
L3_WEIGHTS_OFFSET = 67_072
L3_SCALES_OFFSET = 67_584
L3_BIASES_OFFSET = 67_616


class PropError(Exception):
    """Mirror of the Rust `PropError` enum; `.name` is the variant name."""

    CODES = {
        "Paused": 1, "ZeroAmount": 2, "ClipExceeded": 3, "CeilingBreached": 4, "SlippageExceeded": 5,
        "ZeroOutput": 6, "MathOverflow": 7, "BrainNotReady": 8, "InvariantViolated": 9,
        "EmptyReserves": 10, "BadAccount": 11, "BadSignature": 12, "TimelockActive": 13,
        "NoPendingRotation": 14, "RotationPending": 15, "BadChunk": 16, "BadGeneration": 17,
        "ReserveTooLarge": 18, "BadParams": 19, "AdverseGapBreaker": 20, "RepegDisabled": 21,
        "RepegCooldown": 22, "RepegOracleStale": 23, "RepegBelowTrigger": 24, "RepegBandExhausted": 25,
        "RepegBudgetExhausted": 26,
    }

    def __init__(self, name: str):
        assert name in self.CODES, name
        super().__init__(name)
        self.name = name

    @property
    def code(self) -> int:
        return self.CODES[self.name]


# ---------------------------------------------------------------------------
# Pool state layout (repr(C), little-endian, 704 bytes)
# ---------------------------------------------------------------------------

# (name, offset, struct format, count) ; count > 1 means a fixed array of that element format.
_POOL_FIELDS: List[Tuple[str, int, str, int]] = [
    ("discriminator", 0, "8s", 1),
    ("authority", 8, "32s", 1),
    ("oracle_keeper", 40, "32s", 1),
    ("brain_signer", 72, "32s", 1),
    ("base_mint", 104, "32s", 1),
    ("quote_mint", 136, "32s", 1),
    ("base_vault", 168, "32s", 1),
    ("quote_vault", 200, "32s", 1),
    ("brains", 232, "32s", 2),
    ("reserve_base", 296, "Q", 1),
    ("reserve_quote", 304, "Q", 1),
    ("virtual_token_offset", 312, "Q", 1),
    ("min_real_token_floor", 320, "Q", 1),
    ("inventory_anchor_base", 328, "Q", 1),
    ("oracle_price_q64", 336, "Q", 2),
    ("oracle_updated_slot", 352, "Q", 1),
    ("twap_q64", 360, "Q", 2),
    ("last_swap_slot", 376, "Q", 1),
    ("intra_slot_signed_flow", 384, "q", 1),
    ("ema4", 392, "q", 1),
    ("ema16", 400, "q", 1),
    ("ema64", 408, "q", 1),
    ("quote_burn_accumulator", 416, "Q", 1),
    ("base_burned_total", 424, "Q", 1),
    ("quote_fees_total", 432, "Q", 1),
    ("base_fees_total", 440, "Q", 1),
    ("swap_count", 448, "Q", 1),
    ("pending_activation_slot", 456, "Q", 1),
    ("rotation_nonce", 464, "Q", 1),
    ("median_size_bps", 472, "I", 1),
    ("intra_slot_fills", 476, "I", 1),
    ("active_generation", 480, "I", 1),
    ("pending_generation", 484, "I", 1),
    ("max_oracle_staleness_slots", 488, "I", 1),
    ("max_clip_bps", 492, "H", 1),
    ("streak", 494, "h", 1),
    ("version", 496, "B", 1),
    ("pool_bump", 497, "B", 1),
    ("active_slot", 498, "B", 1),
    ("pending_slot", 499, "B", 1),
    ("paused", 500, "B", 1),
    ("base_decimals", 501, "B", 1),
    ("quote_decimals", 502, "B", 1),
    ("ring_head", 503, "B", 1),
    ("last_dir", 504, "b", 1),
    ("brain_bumps", 505, "B", 2),
    ("reserved0", 507, "5s", 1),
    ("ring", 512, "8b", 16),
    # v2 tail (was 64 zeroed reserved bytes)
    ("virtual_quote_offset", 640, "Q", 1),
    ("min_real_quote_floor", 648, "Q", 1),
    ("last_repeg_slot", 656, "Q", 1),
    ("peg_anchor_q64", 664, "Q", 2),
    ("repeg_window_start_slot", 680, "Q", 1),
    ("repeg_band_bps", 688, "H", 1),
    ("repeg_step_bps", 690, "H", 1),
    ("repeg_trigger_bps", 692, "H", 1),
    ("repeg_cooldown_slots", 694, "H", 1),
    ("repeg_max_staleness_slots", 696, "H", 1),
    ("repeg_window_used_bps", 698, "H", 1),
    ("repeg_window_budget_bps", 700, "H", 1),
    ("reserved2", 702, "2s", 1),
]
POOL_FIELD_OFFSETS = {name: off for name, off, _, _ in _POOL_FIELDS}


@dataclass
class PoolState:
    discriminator: bytes = POOL_DISCRIMINATOR
    authority: bytes = bytes(32)
    oracle_keeper: bytes = bytes(32)
    brain_signer: bytes = bytes(32)
    base_mint: bytes = bytes(32)
    quote_mint: bytes = bytes(32)
    base_vault: bytes = bytes(32)
    quote_vault: bytes = bytes(32)
    brains: List[bytes] = field(default_factory=lambda: [bytes(32), bytes(32)])
    reserve_base: int = 0
    reserve_quote: int = 0
    virtual_token_offset: int = 0
    min_real_token_floor: int = 0
    inventory_anchor_base: int = 0
    oracle_price_q64: List[int] = field(default_factory=lambda: [0, 0])
    oracle_updated_slot: int = 0
    twap_q64: List[int] = field(default_factory=lambda: [0, 0])
    last_swap_slot: int = 0
    intra_slot_signed_flow: int = 0
    ema4: int = 0
    ema16: int = 0
    ema64: int = 0
    quote_burn_accumulator: int = 0
    base_burned_total: int = 0
    quote_fees_total: int = 0
    base_fees_total: int = 0
    swap_count: int = 0
    pending_activation_slot: int = 0
    rotation_nonce: int = 0
    median_size_bps: int = 0
    intra_slot_fills: int = 0
    active_generation: int = 0
    pending_generation: int = 0
    max_oracle_staleness_slots: int = 0
    max_clip_bps: int = 0
    streak: int = 0
    version: int = 0
    pool_bump: int = 0
    active_slot: int = 0
    pending_slot: int = 0
    paused: int = 0
    base_decimals: int = 0
    quote_decimals: int = 0
    ring_head: int = 0
    last_dir: int = 0
    brain_bumps: List[int] = field(default_factory=lambda: [0, 0])
    reserved0: bytes = bytes(5)
    ring: List[List[int]] = field(default_factory=lambda: [[0] * 8 for _ in range(16)])
    virtual_quote_offset: int = 0
    min_real_quote_floor: int = 0
    last_repeg_slot: int = 0
    peg_anchor_q64: List[int] = field(default_factory=lambda: [0, 0])
    repeg_window_start_slot: int = 0
    repeg_band_bps: int = 0
    repeg_step_bps: int = 0
    repeg_trigger_bps: int = 0
    repeg_cooldown_slots: int = 0
    repeg_max_staleness_slots: int = 0
    repeg_window_used_bps: int = 0
    repeg_window_budget_bps: int = 0
    reserved2: bytes = bytes(2)

    # -- (de)serialisation -------------------------------------------------
    @classmethod
    def load(cls, data: bytes) -> "PoolState":
        if len(data) < POOL_STATE_SIZE:
            raise PropError("BadAccount")
        p = cls()
        for name, off, fmt, count in _POOL_FIELDS:
            size = struct.calcsize("<" + fmt)
            if count == 1:
                vals = struct.unpack_from("<" + fmt, data, off)
                setattr(p, name, list(vals) if len(vals) > 1 else vals[0])
            else:
                items = []
                for i in range(count):
                    vals = struct.unpack_from("<" + fmt, data, off + i * size)
                    items.append(list(vals) if len(vals) > 1 else vals[0])
                setattr(p, name, items)
        if p.discriminator != POOL_DISCRIMINATOR:
            raise PropError("BadAccount")
        return p

    def to_bytes(self) -> bytes:
        out = bytearray(POOL_STATE_SIZE)
        for name, off, fmt, count in _POOL_FIELDS:
            size = struct.calcsize("<" + fmt)
            v = getattr(self, name)
            items = [v] if count == 1 else v
            for i, item in enumerate(items):
                if isinstance(item, list):
                    struct.pack_into("<" + fmt, out, off + i * size, *item)
                else:
                    struct.pack_into("<" + fmt, out, off + i * size, item)
        return bytes(out)

    def clone(self) -> "PoolState":
        return copy.deepcopy(self)

    # -- accessors ---------------------------------------------------------
    def oracle_price(self) -> int:
        return self.oracle_price_q64[0] | (self.oracle_price_q64[1] << 64)

    def set_oracle_price(self, p: int) -> None:
        p &= (1 << 128) - 1
        self.oracle_price_q64 = [p & U64_MAX, p >> 64]

    def twap(self) -> int:
        return self.twap_q64[0] | (self.twap_q64[1] << 64)

    def set_twap(self, p: int) -> None:
        p &= (1 << 128) - 1
        self.twap_q64 = [p & U64_MAX, p >> 64]

    def effective_base(self) -> int:
        v = self.reserve_base + self.virtual_token_offset
        if v > U64_MAX:
            raise PropError("MathOverflow")
        return v

    def effective_quote(self) -> int:
        v = self.reserve_quote + self.virtual_quote_offset
        if v > U64_MAX:
            raise PropError("MathOverflow")
        return v

    def peg_anchor(self) -> int:
        return self.peg_anchor_q64[0] | (self.peg_anchor_q64[1] << 64)

    def set_peg_anchor(self, p: int) -> None:
        p &= (1 << 128) - 1
        self.peg_anchor_q64 = [p & U64_MAX, p >> 64]

    def standby_slot(self) -> int:
        return 1 - (self.active_slot & 1)

    def spot_q64(self) -> int:
        return spot_q64(self.effective_quote(), self.effective_base())


def default_pool(quote_decimals: int = 9, scale_num: int = 1, scale_den: int = 1) -> PoolState:
    """The parity-vector reference pool (400M base, 50 SOL / 8,000 USDC), optionally scaled."""
    p = PoolState()
    p.version = 1
    p.pending_slot = NO_PENDING_SLOT
    p.base_decimals = 6
    p.quote_decimals = quote_decimals
    p.reserve_base = 400_000_000_000_000 * scale_num // scale_den
    p.reserve_quote = (50_000_000_000 if quote_decimals == 9 else 8_000_000_000) * scale_num // scale_den
    p.virtual_token_offset = 600_000_000_000_000 * scale_num // scale_den
    p.min_real_token_floor = 20_000_000_000_000 * scale_num // scale_den
    p.inventory_anchor_base = p.reserve_base
    p.max_clip_bps = DEFAULT_MAX_CLIP_BPS
    p.max_oracle_staleness_slots = DEFAULT_MAX_ORACLE_STALENESS_SLOTS
    p.active_generation = 1
    p.set_twap(p.spot_q64())
    return p


# ---------------------------------------------------------------------------
# Integer helpers
# ---------------------------------------------------------------------------


def tdiv(a: int, b: int) -> int:
    """Rust signed integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def sat_u64(v: int) -> int:
    return 0 if v < 0 else (U64_MAX if v > U64_MAX else v)


def sat_i64(v: int) -> int:
    return I64_MIN if v < I64_MIN else (I64_MAX if v > I64_MAX else v)


def wrap_i64(v: int) -> int:
    v &= U64_MAX
    return v - (1 << 64) if v >= (1 << 63) else v


def flog(x: int) -> int:
    """Quarter-octave log2: `4 * floor(log2 x) + next two mantissa bits` (0 for x = 0)."""
    if x == 0:
        return 0
    l = x.bit_length() - 1
    frac = ((x >> (l - 2)) & 3) if l >= 2 else ((x << (2 - l)) & 3)
    return l * 4 + frac


def clamp_i32(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def to_i8(v: int) -> int:
    return clamp_i32(v, -127, 127)


def slog(v: int, reference: int) -> int:
    if v == 0 or reference == 0:
        return 0
    mag = clamp_i32(flog(abs(v)) - flog(reference) + 56, 0, 64)
    return -mag if v < 0 else mag


def mul_div_u64(a: int, b: int, d: int) -> int:
    if d == 0:
        raise PropError("MathOverflow")
    return a * b // d


def spot_q64(eff_quote: int, eff_token: int) -> int:
    """`eff_quote * 2^64 / eff_token` (floor), saturated at 2^126."""
    if eff_token == 0:
        raise PropError("EmptyReserves")
    # Both Rust paths (radix-4 long division / u128) compute the exact floor.
    return min((eff_quote << 64) // eff_token, 1 << 126)


def div_bps(price: int, reference: int) -> int:
    """Signed divergence of `price` from `reference` in bps (normalised to 40 bits), +-1e6 clamp."""
    if reference == 0:
        return 0
    top = price if price > reference else reference
    bits = top.bit_length()
    shift = max(0, bits - DIV_BPS_BITS)
    p = price >> shift
    r = reference >> shift
    if r == 0:
        return 1_000_000 if price >= reference else -1_000_000
    if p >= r:
        d, neg = p - r, False
    else:
        d, neg = r - p, True
    m = min(d * BPS // r, 1_000_000)
    return -m if neg else m


def bps_floor(x: int, bps: int) -> int:
    return (x // BPS) * bps + (x % BPS) * bps // BPS


def skew_bps(reserve: int, anchor: int) -> int:
    if anchor == 0:
        return 0
    d = reserve - anchor
    # Both Rust paths truncate toward zero.
    v = tdiv(d * BPS, anchor)
    return max(-1_000_000, min(1_000_000, v))


# ---------------------------------------------------------------------------
# Feature vector
# ---------------------------------------------------------------------------


@dataclass
class PreTrade:
    slot_delta: int
    same_slot: bool
    size_bps: int
    spot_q64: int
    oracle_div_bps: int
    oracle_stale: bool
    staleness: int
    twap_div_bps: int
    skew_bps: int


def pre_trade(pool: PoolState, slot: int, in_amount: int, quote_to_base: bool) -> PreTrade:
    spot = pool.spot_q64()
    real_in = pool.reserve_quote if quote_to_base else pool.reserve_base
    if real_in == 0:
        size_bps = U32_MAX
    else:
        size_bps = min(in_amount * BPS // real_in, U32_MAX)
    oracle = pool.oracle_price()
    staleness = max(0, slot - pool.oracle_updated_slot)
    oracle_stale = oracle == 0 or staleness > pool.max_oracle_staleness_slots
    twap = pool.twap()
    sk = skew_bps(pool.reserve_base, pool.inventory_anchor_base)
    slot_delta = U64_MAX if pool.swap_count == 0 else max(0, slot - pool.last_swap_slot)
    return PreTrade(
        slot_delta=slot_delta,
        same_slot=pool.swap_count != 0 and slot_delta == 0,
        size_bps=size_bps,
        spot_q64=spot,
        oracle_div_bps=div_bps(spot, oracle),
        oracle_stale=oracle_stale,
        staleness=U64_MAX if oracle == 0 else staleness,
        twap_div_bps=0 if twap == 0 else div_bps(spot, twap),
        skew_bps=sk,
    )


def _thermo(out: List[int], base: int, q: int) -> None:
    for j in range(8):
        out[base + j] = 127 if q > THERMO[j] else -127


def build_features(pool: PoolState, slot: int, in_amount: int, quote_to_base: bool) -> Tuple[List[int], PreTrade]:
    pt = pre_trade(pool, slot, in_amount, quote_to_base)
    out = [0] * 256
    d = 1 if quote_to_base else -1
    eff_in = pool.reserve_quote if quote_to_base else pool.effective_base()

    # Block A
    _thermo(out, 0, d * 64)
    _thermo(out, 8, clamp_i32(flog(in_amount) - flog(eff_in) + 40, -64, 64))
    med = pool.median_size_bps
    _thermo(out, 16, clamp_i32((flog(pt.size_bps + 1) - flog(med + 1)) * 2, -64, 64))
    _thermo(out, 24, clamp_i32(pool.streak * d * 8, -64, 64))

    # Block B
    if pt.same_slot:
        gap_q = -64
    elif pt.slot_delta == U64_MAX:
        gap_q = 64
    else:
        gap_q = clamp_i32(flog(pt.slot_delta) * 2 - 32, -64, 64)
    _thermo(out, 32, gap_q)
    fills = pool.intra_slot_fills if pt.same_slot else 0
    _thermo(out, 40, clamp_i32(min(fills, 8) * 16 - 64, -64, 64))
    flow = pool.intra_slot_signed_flow if pt.same_slot else 0
    rq = pool.reserve_quote
    _thermo(out, 48, slog(flow, rq) * d)
    _thermo(out, 56, slog(pool.ema4, rq) * d)
    _thermo(out, 64, slog(pool.ema16, rq) * d)
    _thermo(out, 72, slog(pool.ema64, rq) * d)
    reversal = pt.same_slot and pool.last_dir == -d
    burst = pt.same_slot and pool.last_dir == d
    _thermo(out, 80, 64 if reversal else -64)
    _thermo(out, 88, 64 if burst else -64)

    # Block C
    _thermo(out, 96, 0 if pool.oracle_price() == 0 else clamp_i32(tdiv(pt.oracle_div_bps, 8), -64, 64) * d)
    if pt.staleness == U64_MAX:
        stale_q = 64
    else:
        stale_q = clamp_i32(flog(pt.staleness) * 2 - 32, -64, 64)
    _thermo(out, 104, stale_q)
    _thermo(out, 112, clamp_i32(tdiv(pt.twap_div_bps, 8), -64, 64) * d)
    _thermo(out, 120, clamp_i32(tdiv(pt.skew_bps, 64), -64, 64))

    # Block D: ring buffer, newest first
    for k in range(16):
        idx = (pool.ring_head + 15 - k) & 15
        out[128 + k * 8: 136 + k * 8] = list(pool.ring[idx])
    return out, pt


# ---------------------------------------------------------------------------
# BitNet (numpy, cached unpack, batched)
# ---------------------------------------------------------------------------


def _unpack_ternary(blob: bytes, offset: int, out_dim: int, in_dim: int) -> np.ndarray:
    n_words = in_dim // 64
    nbytes = out_dim * n_words * 16
    raw = np.frombuffer(blob, dtype=np.uint8, count=nbytes, offset=offset).reshape(out_dim, 2, n_words * 8)
    bits = np.unpackbits(raw, axis=2, bitorder="little")  # (out, 2, in_dim)
    return bits[:, 0, :].astype(np.int32) - bits[:, 1, :].astype(np.int32)


class BitnetEval:
    """Bit-exact batched port of `eval_reflex_bitnet` with the blob unpacked once."""

    def __init__(self, blob: bytes):
        if len(blob) < WEIGHTS_BLOB_SIZE:
            raise PropError("BrainNotReady")
        blob = bytes(blob[:WEIGHTS_BLOB_SIZE])
        self.blob = blob
        self.w1 = _unpack_ternary(blob, L1_WEIGHTS_OFFSET, H1_DIM, IN_DIM)
        self.t1 = np.frombuffer(blob, dtype="<i2", count=H1_DIM, offset=L1_THRESH_OFFSET).astype(np.int32)
        self.w2 = _unpack_ternary(blob, L2_WEIGHTS_OFFSET, H2_DIM, H1_DIM)
        self.t2 = np.frombuffer(blob, dtype="<i2", count=H2_DIM, offset=L2_THRESH_OFFSET).astype(np.int32)
        self.w3 = _unpack_ternary(blob, L3_WEIGHTS_OFFSET, OUT_DIM, H2_DIM)
        self.s3 = np.frombuffer(blob, dtype="<i4", count=OUT_DIM, offset=L3_SCALES_OFFSET).astype(np.int64)
        self.b3 = np.frombuffer(blob, dtype="<i4", count=OUT_DIM, offset=L3_BIASES_OFFSET).astype(np.int64)

    @staticmethod
    def quantize(feats: np.ndarray) -> np.ndarray:
        f = np.asarray(feats)
        return ((f > INPUT_DEADZONE).astype(np.int8) - (f < -INPUT_DEADZONE).astype(np.int8))

    def hidden(self, feats: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (h1, h2) ternary activations for a batch `(n, 256)`."""
        return ternary_forward(np.atleast_2d(feats), self.w1, self.t1, self.w2, self.t2)

    def logits_from_h2(self, h2: np.ndarray) -> np.ndarray:
        acc3 = (np.atleast_2d(h2).astype(np.int64) @ self.w3.T.astype(np.int64))
        prod = np.clip(acc3 * self.s3, I32_MIN, I32_MAX)
        return np.clip(prod + self.b3, I32_MIN, I32_MAX).astype(np.int64)

    def batch(self, feats: np.ndarray) -> np.ndarray:
        _, h2 = self.hidden(feats)
        return self.logits_from_h2(h2)

    def __call__(self, feats: Sequence[int]) -> List[int]:
        return [int(v) for v in self.batch(np.asarray(feats, dtype=np.int32).reshape(1, IN_DIM))[0]]


def ternary_forward(feats: np.ndarray, w1: np.ndarray, t1: np.ndarray, w2: np.ndarray,
                    t2: np.ndarray, chunk: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    """L1/L2 of the kernel for a batch. The dot products are ternary sums bounded by 512, so
    float32 BLAS is exact; done in row chunks to keep temporaries small."""
    w1f = np.asarray(w1, dtype=np.float32).T
    w2f = np.asarray(w2, dtype=np.float32).T
    t1i = np.asarray(t1, dtype=np.int32)
    t2i = np.asarray(t2, dtype=np.int32)
    n = feats.shape[0]
    h1 = np.empty((n, w1f.shape[1]), dtype=np.int8)
    h2 = np.empty((n, w2f.shape[1]), dtype=np.int8)
    for s in range(0, n, chunk):
        x0 = BitnetEval.quantize(feats[s:s + chunk]).astype(np.float32)
        a1 = np.rint(x0 @ w1f).astype(np.int32)
        b1 = ((a1 > t1i).astype(np.int8) - (a1 < -t1i).astype(np.int8))
        a2 = np.rint(b1.astype(np.float32) @ w2f).astype(np.int32)
        h1[s:s + chunk] = b1
        h2[s:s + chunk] = (a2 > t2i).astype(np.int8) - (a2 < -t2i).astype(np.int8)
    return h1, h2


_EVAL_CACHE: Dict[bytes, BitnetEval] = {}


def bitnet_for(blob: bytes) -> BitnetEval:
    key = hashlib.sha256(bytes(blob[:WEIGHTS_BLOB_SIZE])).digest()
    ev = _EVAL_CACHE.get(key)
    if ev is None:
        if len(_EVAL_CACHE) > 32:
            _EVAL_CACHE.clear()
        ev = BitnetEval(blob)
        _EVAL_CACHE[key] = ev
    return ev


# ---------------------------------------------------------------------------
# Logits -> fee / surge / slope
# ---------------------------------------------------------------------------


@dataclass
class NeuralTerms:
    base_fee_bps: int
    surge_bps: int
    slope_q32: int


def map_logit(logit: int, lo: int, hi: int) -> int:
    t = max(0, min(2 * LOGIT_HALF_RANGE, logit + LOGIT_HALF_RANGE))
    return lo + (hi - lo) * t // (2 * LOGIT_HALF_RANGE)


def map_logits(logits: Sequence[int], quote_to_base: bool) -> NeuralTerms:
    fee_l, slope_l = (logits[0], logits[4]) if quote_to_base else (logits[1], logits[5])
    surge_l = max(logits[2], logits[3])
    return NeuralTerms(
        base_fee_bps=map_logit(fee_l, MIN_FEE_BPS, MAX_BASE_FEE_BPS),
        surge_bps=map_logit(surge_l, 0, MAX_SURGE_BPS),
        slope_q32=map_logit(slope_l, SLOPE_MIN_Q32, SLOPE_MAX_Q32),
    )


# ---------------------------------------------------------------------------
# Quote
# ---------------------------------------------------------------------------


@dataclass
class SwapQuote:
    in_amount: int
    quote_to_base: bool
    out_amount: int
    fee_amount: int
    burn_amount: int
    retained_fee: int
    fee_bps: int
    neural_fee_bps: int
    adverse_oracle_div_bps: int
    terms: NeuralTerms
    logits: List[int]
    flags: int
    pre: PreTrade


def precheck(pool: PoolState, in_amount: int, quote_to_base: bool) -> None:
    if pool.paused != 0:
        raise PropError("Paused")
    if pool.active_generation == 0:
        raise PropError("BrainNotReady")
    if in_amount == 0:
        raise PropError("ZeroAmount")
    if pool.reserve_quote == 0 or pool.reserve_base == 0:
        raise PropError("EmptyReserves")
    real_in = pool.reserve_quote if quote_to_base else pool.reserve_base
    if in_amount * BPS > real_in * pool.max_clip_bps:
        raise PropError("ClipExceeded")


def quote_swap(pool: PoolState, weights_blob: bytes, slot: int, in_amount: int, quote_to_base: bool) -> SwapQuote:
    precheck(pool, in_amount, quote_to_base)
    feats, pre = build_features(pool, slot, in_amount, quote_to_base)
    if len(weights_blob) < WEIGHTS_BLOB_SIZE:
        raise PropError("BrainNotReady")
    logits = bitnet_for(weights_blob)(feats)
    return price_with_logits(pool, logits, pre, in_amount, quote_to_base)


def price_with_logits(pool: PoolState, logits: Sequence[int], pre: PreTrade, in_amount: int,
                      quote_to_base: bool) -> SwapQuote:
    terms = map_logits(logits, quote_to_base)
    eff_base = pool.effective_base()
    eff_quote = pool.effective_quote()
    eff_in, eff_out = (eff_quote, eff_base) if quote_to_base else (eff_base, eff_quote)
    if eff_in > MAX_EFFECTIVE_RESERVE or eff_out > MAX_EFFECTIVE_RESERVE:
        raise PropError("ReserveTooLarge")
    flags = 0
    if pre.same_slot:
        flags |= FLAG_SAME_SLOT
    if terms.surge_bps > 0:
        flags |= FLAG_SURGE
    neural = max(MIN_FEE_BPS, min(MAX_FEE_BPS, terms.base_fee_bps + terms.surge_bps))
    fee_bps = neural
    if pre.oracle_stale and fee_bps < STALE_ORACLE_FEE_FLOOR_BPS:
        fee_bps = STALE_ORACLE_FEE_FLOOR_BPS
        flags |= FLAG_STALE_FLOOR

    adverse = adverse_gap_bps(pre.oracle_div_bps, pre.oracle_stale, quote_to_base)
    if adverse > ADVERSE_BREAKER_BPS:
        raise PropError("AdverseGapBreaker")
    if adverse > 0:
        shield = min(MAX_FEE_BPS, max(neural, min(adverse + FX_SHIELD_MARGIN_BPS, U32_MAX)))
        if shield > fee_bps:
            fee_bps = shield
            flags |= FLAG_FX_SHIELD
    fee_bps = min(fee_bps, MAX_FEE_BPS)

    fee_floor = bps_floor(in_amount, fee_bps)
    fee_amount = fee_floor + 1 if (in_amount % BPS) * fee_bps % BPS != 0 else fee_floor
    burn_amount = bps_floor(fee_amount, BURN_SHARE_BPS)
    retained_fee = fee_amount - burn_amount
    net = in_amount - fee_amount

    scaled_in = (eff_in * terms.slope_q32) >> 32
    out_slope = eff_out * net // (scaled_in + net)
    k_before = eff_in * eff_out
    new_in = eff_in + net + retained_fee
    min_out_reserve = (k_before + new_in - 1) // new_in
    out_kmax = max(0, eff_out - min_out_reserve)
    if out_slope > out_kmax:
        flags |= FLAG_SLOPE_K_BOUND
        out = out_kmax
    else:
        out = out_slope
    out &= U64_MAX
    if out == 0:
        raise PropError("ZeroOutput")
    if quote_to_base:
        if out > max(0, pool.reserve_base - pool.min_real_token_floor):
            raise PropError("CeilingBreached")
    elif out >= max(0, pool.reserve_quote - pool.min_real_quote_floor):
        raise PropError("CeilingBreached")
    if new_in * (eff_out - out) < k_before:
        raise PropError("InvariantViolated")

    return SwapQuote(
        in_amount=in_amount, quote_to_base=quote_to_base, out_amount=out, fee_amount=fee_amount,
        burn_amount=burn_amount, retained_fee=retained_fee, fee_bps=fee_bps, neural_fee_bps=neural,
        adverse_oracle_div_bps=adverse, terms=terms, logits=list(logits), flags=flags, pre=pre,
    )


def adverse_gap_bps(oracle_div_bps: int, oracle_stale: bool, quote_to_base: bool) -> int:
    if oracle_stale:
        return 0
    a = -oracle_div_bps if quote_to_base else oracle_div_bps
    return min(a, 1_000_000) if a > 0 else 0


# ---------------------------------------------------------------------------
# v2 re-peg (mirrors `plan_repeg` / `apply_repeg` / `solve_offsets` / `RepegParams`)
# ---------------------------------------------------------------------------


def scale_bps_u128(x: int, m: int) -> int:
    return (x // BPS) * m + (x % BPS) * m // BPS


@dataclass
class RepegParams:
    band_bps: int
    step_bps: int
    trigger_bps: int
    cooldown_slots: int
    max_staleness_slots: int
    window_budget_bps: int
    min_real_quote_floor: int

    def validate(self, pool: PoolState) -> None:
        if (self.min_real_quote_floor > pool.reserve_quote or self.band_bps > MAX_REPEG_BAND_BPS
                or self.window_budget_bps > MAX_REPEG_WINDOW_BUDGET_BPS):
            raise PropError("BadParams")
        if self.band_bps == 0:
            return
        if (self.step_bps == 0 or self.step_bps > MAX_REPEG_STEP_BPS
                or self.trigger_bps < max(self.step_bps, MIN_REPEG_TRIGGER_BPS)
                or self.cooldown_slots < MIN_REPEG_COOLDOWN_SLOTS
                or self.max_staleness_slots == 0 or self.max_staleness_slots > MAX_REPEG_STALENESS_SLOTS):
            raise PropError("BadParams")


DEFAULT_REPEG_PARAMS = dict(band_bps=3_000, step_bps=250, trigger_bps=300, cooldown_slots=140,
                            max_staleness_slots=50, window_budget_bps=6_000)


def apply_repeg_params(pool: PoolState, slot: int, p: RepegParams) -> None:
    p.validate(pool)
    spot = pool.spot_q64()
    pool.repeg_band_bps, pool.repeg_step_bps, pool.repeg_trigger_bps = p.band_bps, p.step_bps, p.trigger_bps
    pool.repeg_cooldown_slots, pool.repeg_max_staleness_slots = p.cooldown_slots, p.max_staleness_slots
    pool.repeg_window_budget_bps, pool.min_real_quote_floor = p.window_budget_bps, p.min_real_quote_floor
    pool.set_peg_anchor(spot)
    pool.repeg_window_start_slot = slot
    pool.repeg_window_used_bps = 0
    if pool.version < 2:
        pool.version = 2


def solve_offsets(reserve_quote: int, reserve_base: int, target: int) -> Tuple[int, int]:
    if target == 0 or reserve_quote == 0 or reserve_base == 0:
        raise PropError("BadParams")
    eff_base = (reserve_quote << 64) // target
    if eff_base >= reserve_base:
        if eff_base > MAX_EFFECTIVE_RESERVE:
            raise PropError("ReserveTooLarge")
        return eff_base - reserve_base, 0
    prod = target * reserve_base
    eff_quote = (prod >> 64) + (1 if prod & U64_MAX else 0)
    if eff_quote > MAX_EFFECTIVE_RESERVE:
        raise PropError("ReserveTooLarge")
    return 0, max(0, eff_quote - reserve_quote)


@dataclass
class RepegPlan:
    spot_q64: int
    target_q64: int
    new_spot_q64: int
    virtual_token_offset: int
    virtual_quote_offset: int
    step_bps: int
    window_start_slot: int
    window_used_bps: int


def plan_repeg(pool: PoolState, slot: int) -> RepegPlan:
    if pool.paused != 0:
        raise PropError("Paused")
    anchor = pool.peg_anchor()
    if pool.version < 2 or pool.repeg_band_bps == 0 or anchor == 0:
        raise PropError("RepegDisabled")
    oracle = pool.oracle_price()
    if oracle == 0 or max(0, slot - pool.oracle_updated_slot) > pool.repeg_max_staleness_slots:
        raise PropError("RepegOracleStale")
    if pool.last_repeg_slot != 0 and max(0, slot - pool.last_repeg_slot) < pool.repeg_cooldown_slots:
        raise PropError("RepegCooldown")
    spot = pool.spot_q64()
    gap = div_bps(spot, oracle)
    if abs(gap) < pool.repeg_trigger_bps:
        raise PropError("RepegBelowTrigger")
    step, band, up = pool.repeg_step_bps, pool.repeg_band_bps, gap < 0
    if abs(gap) <= step:
        target = oracle
    else:
        target = scale_bps_u128(spot, BPS + step) if up else scale_bps_u128(spot, BPS - step)
    if up:
        target = min(target, scale_bps_u128(anchor, BPS + band))
        if target <= spot:
            raise PropError("RepegBandExhausted")
    else:
        target = max(target, scale_bps_u128(anchor, BPS - band))
        if target >= spot:
            raise PropError("RepegBandExhausted")
    step_used = max(1, min(abs(div_bps(target, spot)), U16_MAX))
    if max(0, slot - pool.repeg_window_start_slot) >= REPEG_WINDOW_SLOTS:
        start, used = slot, 0
    else:
        start, used = pool.repeg_window_start_slot, pool.repeg_window_used_bps
    if used + step_used > pool.repeg_window_budget_bps:
        raise PropError("RepegBudgetExhausted")
    vb, vq = solve_offsets(pool.reserve_quote, pool.reserve_base, target)
    new_spot = spot_q64(pool.reserve_quote + vq, pool.reserve_base + vb)
    if abs(div_bps(new_spot, target)) > 1:
        raise PropError("BadParams")
    return RepegPlan(spot, target, new_spot, vb, vq, step_used, start, used + step_used)


def apply_repeg(pool: PoolState, slot: int, plan: RepegPlan) -> None:
    pool.virtual_token_offset = plan.virtual_token_offset
    pool.virtual_quote_offset = plan.virtual_quote_offset
    pool.last_repeg_slot = slot
    pool.repeg_window_start_slot = plan.window_start_slot
    pool.repeg_window_used_bps = plan.window_used_bps
    pool.set_twap(plan.new_spot_q64)


# ---------------------------------------------------------------------------
# State transition
# ---------------------------------------------------------------------------


def _decay(ema: int, gap: int, n: int) -> int:
    g = min(gap, n)
    return wrap_i64(ema - tdiv(ema * g, n))


def apply_swap(pool: PoolState, slot: int, q: SwapQuote) -> None:
    """Applies a quoted swap in place (mirrors Rust, including partial mutation before errors)."""
    d = 1 if q.quote_to_base else -1
    net_plus_retained = q.in_amount - q.burn_amount

    if q.quote_to_base:
        rq = pool.reserve_quote + net_plus_retained
        if rq > U64_MAX:
            raise PropError("MathOverflow")
        pool.reserve_quote = rq
        rb = pool.reserve_base - q.out_amount
        if rb < 0:
            raise PropError("MathOverflow")
        pool.reserve_base = rb
        pool.quote_burn_accumulator = sat_u64(pool.quote_burn_accumulator + q.burn_amount)
        pool.quote_fees_total = sat_u64(pool.quote_fees_total + q.fee_amount)
    else:
        rb = pool.reserve_base + net_plus_retained
        if rb > U64_MAX:
            raise PropError("MathOverflow")
        pool.reserve_base = rb
        rq = pool.reserve_quote - q.out_amount
        if rq < 0:
            raise PropError("MathOverflow")
        pool.reserve_quote = rq
        pool.base_burned_total = sat_u64(pool.base_burned_total + q.burn_amount)
        pool.base_fees_total = sat_u64(pool.base_fees_total + q.fee_amount)

    quote_leg = q.in_amount if q.quote_to_base else q.out_amount
    signed = min(quote_leg, I64_MAX) * d
    gap = U64_MAX if pool.swap_count == 0 else max(0, slot - pool.last_swap_slot)
    if gap == 0:
        pool.intra_slot_fills = min(pool.intra_slot_fills + 1, U32_MAX)
        pool.intra_slot_signed_flow = sat_i64(pool.intra_slot_signed_flow + signed)
    else:
        pool.intra_slot_fills = 1
        pool.intra_slot_signed_flow = signed
    pool.ema4 = sat_i64(_decay(pool.ema4, gap, 4) + signed)
    pool.ema16 = sat_i64(_decay(pool.ema16, gap, 16) + signed)
    pool.ema64 = sat_i64(_decay(pool.ema64, gap, 64) + signed)

    if pool.last_dir == d:
        pool.streak = max(-32_767, min(32_767, pool.streak + d))
    else:
        pool.streak = d
    size = min(q.pre.size_bps, 65_535)
    if pool.median_size_bps == 0:
        pool.median_size_bps = size
    else:
        step = max(1, pool.median_size_bps // 8)
        if size > pool.median_size_bps:
            pool.median_size_bps = min(pool.median_size_bps + step, size)
        elif size < pool.median_size_bps:
            pool.median_size_bps = max(max(0, pool.median_size_bps - step), size)

    spot = q.pre.spot_q64
    twap = pool.twap()
    if twap == 0 or pool.swap_count == 0:
        pool.set_twap(spot)
    else:
        w = min(min(gap + 1, U64_MAX), 32)

        def step_fn(dd: int) -> int:
            return (dd >> 5) * w + (((dd & 31) * w) >> 5)

        t = twap + step_fn(spot - twap) if spot >= twap else twap - step_fn(twap - spot)
        pool.set_twap(t)

    post_spot = pool.spot_q64()
    impact = div_bps(post_spot, spot)
    post_div = div_bps(post_spot, pool.oracle_price())
    sk = skew_bps(pool.reserve_base, pool.inventory_anchor_base)
    if gap == 0:
        slot_gap = -127
    elif gap == U64_MAX:
        slot_gap = 127
    else:
        slot_gap = to_i8(flog(gap) * 6 - 60)
    flags = min(q.flags & 0x1F, 127)
    entry = [
        d * 127,
        to_i8(flog(q.pre.size_bps + 1) * 3 - 60),
        slot_gap,
        to_i8(tdiv(impact, 4)),
        to_i8(q.fee_bps // 8),
        to_i8(tdiv(post_div, 8)),
        to_i8(tdiv(sk, 64)),
        flags * 4,
    ]
    head = pool.ring_head & 15
    pool.ring[head] = entry
    pool.ring_head = (head + 1) & 15

    pool.last_dir = d
    pool.last_swap_slot = slot
    pool.swap_count = min(pool.swap_count + 1, U64_MAX)


def simulate_exact_in(pool: PoolState, weights_blob: bytes, slot: int, in_amount: int,
                      quote_to_base: bool) -> SwapQuote:
    q = quote_swap(pool, weights_blob, slot, in_amount, quote_to_base)
    apply_swap(pool, slot, q)
    return q


# ---------------------------------------------------------------------------
# Rotation payload, chunking, synthetic brain
# ---------------------------------------------------------------------------


def rotation_message(program_id: bytes, pool: bytes, standby_slot: int, generation: int,
                     weights_sha256: bytes, rotation_nonce: int) -> bytes:
    assert len(program_id) == 32 and len(pool) == 32 and len(weights_sha256) == 32
    m = (ROTATION_DOMAIN + bytes(program_id) + bytes(pool) + ARK_0001_MANIFEST + bytes([standby_slot & 0xFF])
         + struct.pack("<I", generation & U32_MAX) + bytes(weights_sha256) + struct.pack("<Q", rotation_nonce & U64_MAX))
    assert len(m) == ROTATION_MSG_LEN
    return m


def brain_chunk_range(idx: int) -> Optional[Tuple[int, int]]:
    if idx < 0 or idx >= BRAIN_CHUNK_COUNT:
        return None
    start = idx * BRAIN_CHUNK_BYTES
    end = min(start + BRAIN_CHUNK_BYTES, BRAIN_PDA_SIZE - BRAIN_HEADER_SIZE)
    return start, end


def brain_chunks(blob: bytes) -> List[bytes]:
    assert len(blob) == WEIGHTS_BLOB_SIZE
    out = []
    for i in range(BRAIN_CHUNK_COUNT):
        s, e = brain_chunk_range(i)  # type: ignore[misc]
        out.append(bytes(blob[s:e]))
    return out


def synthetic_weights(seed: int) -> bytes:
    """Port of `propamm::synthetic_weights` (xorshift64 ternary brain)."""
    blob = bytearray(WEIGHTS_BLOB_SIZE)
    state = [0xD1B5_4A32_D192_ED03 ^ ((seed * 0x9E37_79B9_7F4A_7C15) & U64_MAX)]

    def nxt() -> int:
        s = state[0]
        s ^= (s << 13) & U64_MAX
        s ^= s >> 7
        s ^= (s << 17) & U64_MAX
        state[0] = s
        return s

    def put(off: int, v: bytes) -> None:
        blob[off:off + len(v)] = v

    def pq() -> Tuple[int, int]:
        p = nxt() & nxt()
        q = nxt() & nxt() & (~p & U64_MAX)
        return p, q

    for n in range(H1_DIM):
        base = L1_WEIGHTS_OFFSET + n * 64
        for w in range(4):
            p, q = pq()
            put(base + w * 8, struct.pack("<Q", p))
            put(base + 32 + w * 8, struct.pack("<Q", q))
        put(L1_THRESH_OFFSET + n * 2, struct.pack("<h", nxt() % 6))
    for n in range(H2_DIM):
        base = L2_WEIGHTS_OFFSET + n * 128
        for w in range(8):
            p, q = pq()
            put(base + w * 8, struct.pack("<Q", p))
            put(base + 64 + w * 8, struct.pack("<Q", q))
        put(L2_THRESH_OFFSET + n * 2, struct.pack("<h", nxt() % 8))
    for k in range(OUT_DIM):
        base = L3_WEIGHTS_OFFSET + k * 64
        for w in range(4):
            p, q = pq()
            put(base + w * 8, struct.pack("<Q", p))
            put(base + 32 + w * 8, struct.pack("<Q", q))
    scales = [24, 24, 40, 40, 30, 30, 8, 8]
    biases = [-1_900, -1_900, -2_300, -2_300, 0, 0, 0, 0]
    for k in range(8):
        put(L3_SCALES_OFFSET + k * 4, struct.pack("<i", scales[k]))
        put(L3_BIASES_OFFSET + k * 4, struct.pack("<i", biases[k]))
    return bytes(blob)


def quote_to_dict(q: SwapQuote) -> dict:
    """Same field set the Rust vector exporter writes under `result.ok` (ints, not strings)."""
    return {
        "out_amount": q.out_amount, "fee_amount": q.fee_amount, "burn_amount": q.burn_amount,
        "retained_fee": q.retained_fee, "fee_bps": q.fee_bps, "neural_fee_bps": q.neural_fee_bps,
        "base_fee_bps": q.terms.base_fee_bps, "surge_bps": q.terms.surge_bps,
        "slope_q32": q.terms.slope_q32, "adverse_oracle_div_bps": q.adverse_oracle_div_bps, "flags": q.flags,
    }
