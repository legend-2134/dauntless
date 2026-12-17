// Feature builder, logit mapping, pricing and state transition (propamm.rs), bit-exact.

import {
  BPS,
  BURN_SHARE_BPS,
  FLAG_FX_SHIELD,
  FLAG_SAME_SLOT,
  FLAG_SLOPE_K_BOUND,
  FLAG_STALE_FLOOR,
  FLAG_SURGE,
  ADVERSE_BREAKER_BPS,
  FX_SHIELD_MARGIN_BPS,
  LOGIT_HALF_RANGE,
  MAX_BASE_FEE_BPS,
  MAX_EFFECTIVE_RESERVE,
  MAX_FEE_BPS,
  MAX_SURGE_BPS,
  MIN_FEE_BPS,
  PropAmmError,
  REFLEX_WEIGHTS_BLOB_SIZE,
  SLOPE_MAX_Q32,
  SLOPE_MIN_Q32,
  STALE_ORACLE_FEE_FLOOR_BPS,
  THERMO,
  U32_MAX,
  U64_MAX,
  I64_MAX,
} from "./constants";
import { evalReflexBitnet, type PreparedBrain } from "./kernel";
import { clonePool, effectiveBase, effectiveQuote, type PoolState } from "./layout";
import {
  bpsFloor,
  clampI32,
  divBps,
  flog,
  minBig,
  mulDivU64,
  satI64,
  satU64,
  skewBps,
  slog,
  spotQ64,
  toI8,
} from "./math";

export interface PreTrade {
  slotDelta: bigint;
  sameSlot: boolean;
  sizeBps: number;
  spotQ64: bigint;
  oracleDivBps: number;
  oracleStale: boolean;
  staleness: bigint;
  twapDivBps: number;
  skewBps: number;
}

export interface NeuralTerms {
  baseFeeBps: number;
  surgeBps: number;
  slopeQ32: bigint;
}

export interface SwapQuote {
  inAmount: bigint;
  quoteToBase: boolean;
  outAmount: bigint;
  feeAmount: bigint;
  burnAmount: bigint;
  retainedFee: bigint;
  feeBps: number;
  neuralFeeBps: number;
  adverseOracleDivBps: number;
  terms: NeuralTerms;
  logits: number[];
  flags: number;
  pre: PreTrade;
  /** The 256 i8 features the brain saw (not part of the Rust struct; for telemetry). */
  features: Int8Array;
}

const satSubU64 = (a: bigint, b: bigint) => (a > b ? a - b : 0n);

export function spotOf(pool: PoolState): bigint {
  return spotQ64(effectiveQuote(pool), effectiveBase(pool));
}

/** v2 gap guard for UIs: the pool-vs-oracle gap and which direction the breaker blocks. */
export interface GapGuard {
  /** `div_bps(spot, oracle)`: negative when the pool is below the oracle. Null with no oracle. */
  gapBps: number | null;
  oracleFresh: boolean;
  buyBlocked: boolean;
  sellBlocked: boolean;
}

export function gapGuard(pool: PoolState, slot: bigint): GapGuard {
  const oracle = pool.oraclePriceQ64;
  if (oracle === 0n) return { gapBps: null, oracleFresh: false, buyBlocked: false, sellBlocked: false };
  const staleness = slot > pool.oracleUpdatedSlot ? slot - pool.oracleUpdatedSlot : 0n;
  const oracleFresh = staleness <= BigInt(pool.maxOracleStalenessSlots);
  const g = divBps(spotOf(pool), oracle);
  return {
    gapBps: g,
    oracleFresh,
    buyBlocked: adverseGapBps(g, !oracleFresh, true) > ADVERSE_BREAKER_BPS,
    sellBlocked: adverseGapBps(g, !oracleFresh, false) > ADVERSE_BREAKER_BPS,
  };
}

/** Adverse oracle gap of a trade in bps (0 when favourable or when the oracle is unset/stale). */
export function adverseGapBps(oracleDivBps: number, oracleStale: boolean, quoteToBase: boolean): number {
  if (oracleStale) return 0;
  const a = quoteToBase ? -oracleDivBps : oracleDivBps;
  return a > 0 ? Math.min(a, 1_000_000) : 0;
}

export function preTrade(pool: PoolState, slot: bigint, inAmount: bigint, quoteToBase: boolean): PreTrade {
  const spot = spotOf(pool);
  const realIn = quoteToBase ? pool.reserveQuote : pool.reserveBase;
  let sizeBps: number;
  if (realIn === 0n) {
    sizeBps = U32_MAX;
  } else {
    // Both Rust branches (checked u64 mul or u128 mul_div) give floor(in * 10_000 / real_in).
    const v = (inAmount * BPS) / realIn;
    sizeBps = v > BigInt(U32_MAX) ? U32_MAX : Number(v);
  }
  const oracle = pool.oraclePriceQ64;
  const staleness = satSubU64(slot, pool.oracleUpdatedSlot);
  const oracleStale = oracle === 0n || staleness > BigInt(pool.maxOracleStalenessSlots);
  const twap = pool.twapQ64;
  const slotDelta = pool.swapCount === 0n ? U64_MAX : satSubU64(slot, pool.lastSwapSlot);
  return {
    slotDelta,
    sameSlot: pool.swapCount !== 0n && slotDelta === 0n,
    sizeBps,
    spotQ64: spot,
    oracleDivBps: divBps(spot, oracle),
    oracleStale,
    staleness: oracle === 0n ? U64_MAX : staleness,
    twapDivBps: twap === 0n ? 0 : divBps(spot, twap),
    skewBps: skewBps(pool.reserveBase, pool.inventoryAnchorBase),
  };
}

function thermo(out: Int8Array, base: number, q: number): void {
  for (let j = 0; j < 8; j++) out[base + j] = q > THERMO[j] ? 127 : -127;
}

/** i64 division truncating toward zero, for values well inside the double range. */
const tdiv = (a: number, b: number) => Math.trunc(a / b);

/** Builds the 256 features strictly from `(PoolState, slot, in_amount, direction)`. */
export function buildFeatures(
  pool: PoolState,
  slot: bigint,
  inAmount: bigint,
  quoteToBase: boolean
): { features: Int8Array; pre: PreTrade } {
  const out = new Int8Array(256);
  const pt = preTrade(pool, slot, inAmount, quoteToBase);
  const dir = quoteToBase ? 1 : -1;
  const effIn = quoteToBase ? pool.reserveQuote : effectiveBase(pool);

  // Block A
  thermo(out, 0, dir * 64);
  thermo(out, 8, clampI32(flog(inAmount) - flog(effIn) + 40, -64, 64));
  const med = BigInt(pool.medianSizeBps);
  thermo(out, 16, clampI32((flog(BigInt(pt.sizeBps) + 1n) - flog(med + 1n)) * 2, -64, 64));
  thermo(out, 24, clampI32(pool.streak * dir * 8, -64, 64));

  // Block B
  const gapQ = pt.sameSlot ? -64 : pt.slotDelta === U64_MAX ? 64 : clampI32(flog(pt.slotDelta) * 2 - 32, -64, 64);
  thermo(out, 32, gapQ);
  const fills = pt.sameSlot ? pool.intraSlotFills : 0;
  thermo(out, 40, clampI32(Math.min(fills, 8) * 16 - 64, -64, 64));
  const flow = pt.sameSlot ? pool.intraSlotSignedFlow : 0n;
  const rq = pool.reserveQuote;
  thermo(out, 48, slog(flow, rq) * dir);
  thermo(out, 56, slog(pool.ema4, rq) * dir);
  thermo(out, 64, slog(pool.ema16, rq) * dir);
  thermo(out, 72, slog(pool.ema64, rq) * dir);
  const reversal = pt.sameSlot && pool.lastDir === -dir;
  const burst = pt.sameSlot && pool.lastDir === dir;
  thermo(out, 80, reversal ? 64 : -64);
  thermo(out, 88, burst ? 64 : -64);

  // Block C
  thermo(out, 96, pool.oraclePriceQ64 === 0n ? 0 : clampI32(tdiv(pt.oracleDivBps, 8), -64, 64) * dir);
  const staleQ = pt.staleness === U64_MAX ? 64 : clampI32(flog(pt.staleness) * 2 - 32, -64, 64);
  thermo(out, 104, staleQ);
  thermo(out, 112, clampI32(tdiv(pt.twapDivBps, 8), -64, 64) * dir);
  thermo(out, 120, clampI32(tdiv(pt.skewBps, 64), -64, 64));

  // Block D: ring buffer, newest first
  for (let k = 0; k < 16; k++) {
    const idx = (pool.ringHead + 15 - k) & 15;
    out.set(pool.ring.subarray(idx * 8, idx * 8 + 8), 128 + k * 8);
  }
  return { features: out, pre: pt };
}

function mapLogit(logit: number, lo: bigint, hi: bigint): bigint {
  const t = BigInt(clampI32(logit + LOGIT_HALF_RANGE, 0, 2 * LOGIT_HALF_RANGE));
  return lo + ((hi - lo) * t) / BigInt(2 * LOGIT_HALF_RANGE);
}

export function mapLogits(logits: ArrayLike<number>, quoteToBase: boolean): NeuralTerms {
  const feeL = quoteToBase ? logits[0] : logits[1];
  const slopeL = quoteToBase ? logits[4] : logits[5];
  const surgeL = Math.max(logits[2], logits[3]);
  return {
    baseFeeBps: Number(mapLogit(feeL, BigInt(MIN_FEE_BPS), BigInt(MAX_BASE_FEE_BPS))),
    surgeBps: Number(mapLogit(surgeL, 0n, BigInt(MAX_SURGE_BPS))),
    slopeQ32: mapLogit(slopeL, SLOPE_MIN_Q32, SLOPE_MAX_Q32),
  };
}

/** Checks that need no brain: pause, amount, reserves, clip cap. */
export function precheck(pool: PoolState, inAmount: bigint, quoteToBase: boolean): void {
  if (pool.paused !== 0) throw new PropAmmError("Paused");
  if (pool.activeGeneration === 0) throw new PropAmmError("BrainNotReady");
  if (inAmount === 0n) throw new PropAmmError("ZeroAmount");
  if (pool.reserveQuote === 0n || pool.reserveBase === 0n) throw new PropAmmError("EmptyReserves");
  const realIn = quoteToBase ? pool.reserveQuote : pool.reserveBase;
  if (inAmount * BPS > realIn * BigInt(pool.maxClipBps)) throw new PropAmmError("ClipExceeded");
}

/** Second half of `quote_swap`: logits -> fees -> curve. */
export function priceWithLogits(
  pool: PoolState,
  logits: number[],
  pre: PreTrade,
  inAmount: bigint,
  quoteToBase: boolean,
  features: Int8Array = new Int8Array(256)
): SwapQuote {
  const terms = mapLogits(logits, quoteToBase);
  const effBase = effectiveBase(pool);
  const effQuote = effectiveQuote(pool);
  const [effIn, effOut] = quoteToBase ? [effQuote, effBase] : [effBase, effQuote];
  if (effIn > MAX_EFFECTIVE_RESERVE || effOut > MAX_EFFECTIVE_RESERVE) throw new PropAmmError("ReserveTooLarge");
  let flags = 0;
  if (pre.sameSlot) flags |= FLAG_SAME_SLOT;
  if (terms.surgeBps > 0) flags |= FLAG_SURGE;
  const neural = clampI32(terms.baseFeeBps + terms.surgeBps, MIN_FEE_BPS, MAX_FEE_BPS);
  let feeBps = neural;
  if (pre.oracleStale && feeBps < STALE_ORACLE_FEE_FLOOR_BPS) {
    feeBps = STALE_ORACLE_FEE_FLOOR_BPS;
    flags |= FLAG_STALE_FLOOR;
  }

  // Oracle-lag shield on the pre-trade gap (see `adverse_gap_bps` in the Rust core).
  const adverse = adverseGapBps(pre.oracleDivBps, pre.oracleStale, quoteToBase);
  if (adverse > ADVERSE_BREAKER_BPS) throw new PropAmmError("AdverseGapBreaker");
  if (adverse > 0) {
    const shield = Math.min(MAX_FEE_BPS, Math.max(neural, Math.min(adverse + FX_SHIELD_MARGIN_BPS, U32_MAX)));
    if (shield > feeBps) {
      feeBps = shield;
      flags |= FLAG_FX_SHIELD;
    }
  }
  feeBps = Math.min(feeBps, MAX_FEE_BPS);

  // ceil(in * fee_bps / 10_000)
  const fb = BigInt(feeBps);
  const feeFloor = bpsFloor(inAmount, fb);
  const feeAmount = ((inAmount % BPS) * fb) % BPS !== 0n ? feeFloor + 1n : feeFloor;
  const burnAmount = bpsFloor(feeAmount, BURN_SHARE_BPS);
  const retainedFee = feeAmount - burnAmount;
  const net = inAmount - feeAmount;

  // Slope-scaled curve, bounded by `k_after >= k_before` with the retained fee counted.
  const scaledIn = (effIn * terms.slopeQ32) >> 32n;
  const outSlope = (effOut * net) / (scaledIn + net);
  const kBefore = effIn * effOut;
  const newIn = effIn + net + retainedFee;
  const minOutReserve = (kBefore + newIn - 1n) / newIn;
  const outKmax = effOut > minOutReserve ? effOut - minOutReserve : 0n;
  let out: bigint;
  if (outSlope > outKmax) {
    flags |= FLAG_SLOPE_K_BOUND;
    out = outKmax;
  } else {
    out = outSlope;
  }
  if (out === 0n) throw new PropAmmError("ZeroOutput");
  if (quoteToBase) {
    if (out > satSubU64(pool.reserveBase, pool.minRealTokenFloor)) throw new PropAmmError("CeilingBreached");
  } else if (out >= satSubU64(pool.reserveQuote, pool.minRealQuoteFloor)) {
    throw new PropAmmError("CeilingBreached");
  }
  if (newIn * (effOut - out) < kBefore) throw new PropAmmError("InvariantViolated");

  return {
    inAmount,
    quoteToBase,
    outAmount: out,
    feeAmount,
    burnAmount,
    retainedFee,
    feeBps,
    neuralFeeBps: neural,
    adverseOracleDivBps: adverse,
    terms,
    logits: logits.slice(),
    flags,
    pre,
    features,
  };
}

/**
 * Full deterministic quote: features -> BitNet logits -> fees -> curve. `brainBlob` is the
 * active brain's 67,648-byte weights blob (account bytes after the 128-byte header), or a
 * `PreparedBrain`. Throws `PropAmmError` with the Rust variant name in `kind`.
 */
export function quoteExactIn(
  pool: PoolState,
  brainBlob: Uint8Array | PreparedBrain,
  slot: bigint,
  inAmount: bigint,
  quoteToBase: boolean
): SwapQuote {
  precheck(pool, inAmount, quoteToBase);
  const { features, pre } = buildFeatures(pool, slot, inAmount, quoteToBase);
  if (brainBlob instanceof Uint8Array && brainBlob.length < REFLEX_WEIGHTS_BLOB_SIZE) {
    throw new PropAmmError("BrainNotReady");
  }
  const logits = evalReflexBitnet(brainBlob, features);
  return priceWithLogits(pool, logits, pre, inAmount, quoteToBase, features);
}

function decay(ema: bigint, gap: bigint, n: bigint): bigint {
  const g = minBig(gap, n);
  return ema - (ema * g) / n;
}

function checkedU64(x: bigint): bigint {
  if (x < 0n || x > U64_MAX) throw new PropAmmError("MathOverflow");
  return x;
}

/** Applies a quoted swap to the pool in place (`apply_swap`). */
export function applySwap(pool: PoolState, slot: bigint, q: SwapQuote): void {
  const dir = q.quoteToBase ? 1 : -1;
  const dirB = BigInt(dir);
  const netPlusRetained = q.inAmount - q.burnAmount;

  if (q.quoteToBase) {
    pool.reserveQuote = checkedU64(pool.reserveQuote + netPlusRetained);
    pool.reserveBase = checkedU64(pool.reserveBase - q.outAmount);
    pool.quoteBurnAccumulator = satU64(pool.quoteBurnAccumulator + q.burnAmount);
    pool.quoteFeesTotal = satU64(pool.quoteFeesTotal + q.feeAmount);
  } else {
    pool.reserveBase = checkedU64(pool.reserveBase + netPlusRetained);
    pool.reserveQuote = checkedU64(pool.reserveQuote - q.outAmount);
    pool.baseBurnedTotal = satU64(pool.baseBurnedTotal + q.burnAmount);
    pool.baseFeesTotal = satU64(pool.baseFeesTotal + q.feeAmount);
  }

  const quoteLeg = q.quoteToBase ? q.inAmount : q.outAmount;
  const signed = minBig(quoteLeg, I64_MAX) * dirB;
  const gap = pool.swapCount === 0n ? U64_MAX : satSubU64(slot, pool.lastSwapSlot);
  if (gap === 0n) {
    pool.intraSlotFills = Math.min(pool.intraSlotFills + 1, U32_MAX);
    pool.intraSlotSignedFlow = satI64(pool.intraSlotSignedFlow + signed);
  } else {
    pool.intraSlotFills = 1;
    pool.intraSlotSignedFlow = signed;
  }
  pool.ema4 = satI64(decay(pool.ema4, gap, 4n) + signed);
  pool.ema16 = satI64(decay(pool.ema16, gap, 16n) + signed);
  pool.ema64 = satI64(decay(pool.ema64, gap, 64n) + signed);

  if (pool.lastDir === dir) {
    pool.streak = clampI32(pool.streak + dir, -32_767, 32_767);
  } else {
    pool.streak = dir;
  }
  const size = Math.min(q.pre.sizeBps, 65_535);
  if (pool.medianSizeBps === 0) {
    pool.medianSizeBps = size;
  } else {
    const step = Math.max(1, Math.floor(pool.medianSizeBps / 8));
    if (size > pool.medianSizeBps) {
      pool.medianSizeBps = Math.min(pool.medianSizeBps + step, size);
    } else if (size < pool.medianSizeBps) {
      pool.medianSizeBps = Math.max(Math.max(pool.medianSizeBps - step, 0), size);
    }
  }

  const spot = q.pre.spotQ64;
  const twap = pool.twapQ64;
  if (twap === 0n || pool.swapCount === 0n) {
    pool.twapQ64 = spot;
  } else {
    const gp1 = gap === U64_MAX ? U64_MAX : gap + 1n;
    const w = minBig(gp1, 32n);
    const step = (d: bigint) => (d >> 5n) * w + (((d & 31n) * w) >> 5n);
    pool.twapQ64 = spot >= twap ? twap + step(spot - twap) : twap - step(twap - spot);
  }

  const postSpot = spotOf(pool);
  const impact = divBps(postSpot, spot);
  const postDiv = divBps(postSpot, pool.oraclePriceQ64);
  const skew = skewBps(pool.reserveBase, pool.inventoryAnchorBase);
  const slotGap = gap === 0n ? -127 : gap === U64_MAX ? 127 : toI8(flog(gap) * 6 - 60);
  const flags = Math.min(q.flags & 0x1f, 127);
  const entry = [
    dir * 127,
    toI8(flog(BigInt(q.pre.sizeBps) + 1n) * 3 - 60),
    slotGap,
    toI8(tdiv(impact, 4)),
    toI8(tdiv(q.feeBps, 8)),
    toI8(tdiv(postDiv, 8)),
    toI8(tdiv(skew, 64)),
    flags * 4,
  ];
  const head = pool.ringHead & 15;
  pool.ring.set(entry, head * 8);
  pool.ringHead = (head + 1) & 15;

  pool.lastDir = dir;
  pool.lastSwapSlot = slot;
  pool.swapCount = satU64(pool.swapCount + 1n);
}

/** Quote then roll a copy of the pool forward (the input pool is not mutated). */
export function simulateExactIn(
  pool: PoolState,
  brainBlob: Uint8Array | PreparedBrain,
  slot: bigint,
  inAmount: bigint,
  quoteToBase: boolean
): { quote: SwapQuote; post: PoolState } {
  const quote = quoteExactIn(pool, brainBlob, slot, inAmount, quoteToBase);
  const post = clonePool(pool);
  applySwap(post, slot, quote);
  return { quote, post };
}
