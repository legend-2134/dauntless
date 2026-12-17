// `PoolState` (704 bytes) and `BrainHeader` (128 bytes): little-endian repr(C) layouts.

import {
  BRAIN_DISCRIMINATOR,
  BRAIN_HEADER_SIZE,
  POOL_DISCRIMINATOR,
  POOL_STATE_SIZE,
  PropAmmError,
} from "./constants";

export interface PoolState {
  discriminator: Uint8Array;
  authority: Uint8Array;
  oracleKeeper: Uint8Array;
  brainSigner: Uint8Array;
  baseMint: Uint8Array;
  quoteMint: Uint8Array;
  baseVault: Uint8Array;
  quoteVault: Uint8Array;
  brains: [Uint8Array, Uint8Array];
  // u64
  reserveBase: bigint;
  reserveQuote: bigint;
  virtualTokenOffset: bigint;
  minRealTokenFloor: bigint;
  inventoryAnchorBase: bigint;
  /** u128 stored as `[u64; 2]` (lo, hi). */
  oraclePriceQ64: bigint;
  oracleUpdatedSlot: bigint;
  /** u128 stored as `[u64; 2]` (lo, hi). */
  twapQ64: bigint;
  lastSwapSlot: bigint;
  // i64
  intraSlotSignedFlow: bigint;
  ema4: bigint;
  ema16: bigint;
  ema64: bigint;
  // u64
  quoteBurnAccumulator: bigint;
  baseBurnedTotal: bigint;
  quoteFeesTotal: bigint;
  baseFeesTotal: bigint;
  swapCount: bigint;
  pendingActivationSlot: bigint;
  rotationNonce: bigint;
  // u32 / u16 / i16
  medianSizeBps: number;
  intraSlotFills: number;
  activeGeneration: number;
  pendingGeneration: number;
  maxOracleStalenessSlots: number;
  maxClipBps: number;
  streak: number;
  // u8 / i8
  version: number;
  poolBump: number;
  activeSlot: number;
  pendingSlot: number;
  paused: number;
  baseDecimals: number;
  quoteDecimals: number;
  ringHead: number;
  lastDir: number;
  brainBumps: [number, number];
  reserved0: Uint8Array;
  /** `[[i8; 8]; 16]` flattened to 128 entries. */
  ring: Int8Array;
  // v2 tail (offset 640; all zero on a v1 account)
  virtualQuoteOffset: bigint;
  minRealQuoteFloor: bigint;
  lastRepegSlot: bigint;
  /** u128 stored as `[u64; 2]` (lo, hi). */
  pegAnchorQ64: bigint;
  repegWindowStartSlot: bigint;
  repegBandBps: number;
  repegStepBps: number;
  repegTriggerBps: number;
  repegCooldownSlots: number;
  repegMaxStalenessSlots: number;
  repegWindowUsedBps: number;
  repegWindowBudgetBps: number;
  reserved2: Uint8Array;
}

/** Byte offsets of every `PoolState` field. */
export const POOL_OFFSETS = {
  discriminator: 0,
  authority: 8,
  oracle_keeper: 40,
  brain_signer: 72,
  base_mint: 104,
  quote_mint: 136,
  base_vault: 168,
  quote_vault: 200,
  brains: 232,
  reserve_base: 296,
  reserve_quote: 304,
  virtual_token_offset: 312,
  min_real_token_floor: 320,
  inventory_anchor_base: 328,
  oracle_price_q64: 336,
  oracle_updated_slot: 352,
  twap_q64: 360,
  last_swap_slot: 376,
  intra_slot_signed_flow: 384,
  ema4: 392,
  ema16: 400,
  ema64: 408,
  quote_burn_accumulator: 416,
  base_burned_total: 424,
  quote_fees_total: 432,
  base_fees_total: 440,
  swap_count: 448,
  pending_activation_slot: 456,
  rotation_nonce: 464,
  median_size_bps: 472,
  intra_slot_fills: 476,
  active_generation: 480,
  pending_generation: 484,
  max_oracle_staleness_slots: 488,
  max_clip_bps: 492,
  streak: 494,
  version: 496,
  pool_bump: 497,
  active_slot: 498,
  pending_slot: 499,
  paused: 500,
  base_decimals: 501,
  quote_decimals: 502,
  ring_head: 503,
  last_dir: 504,
  brain_bumps: 505,
  reserved0: 507,
  ring: 512,
  virtual_quote_offset: 640,
  min_real_quote_floor: 648,
  last_repeg_slot: 656,
  peg_anchor_q64: 664,
  repeg_window_start_slot: 680,
  repeg_band_bps: 688,
  repeg_step_bps: 690,
  repeg_trigger_bps: 692,
  repeg_cooldown_slots: 694,
  repeg_max_staleness_slots: 696,
  repeg_window_used_bps: 698,
  repeg_window_budget_bps: 700,
  reserved2: 702,
} as const;

export const BRAIN_HEADER_OFFSETS = {
  discriminator: 0,
  pool: 8,
  weights_sha256: 40,
  generation: 72,
  chunk_bitmap: 76,
  slot_index: 80,
  sealed: 81,
  bump: 82,
} as const;

function eqBytes(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function view(bytes: Uint8Array): DataView {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

/** Decodes account bytes into a `PoolState` (`PoolState::load`). */
export function decodePool(bytes: Uint8Array): PoolState {
  if (bytes.length < POOL_STATE_SIZE) throw new PropAmmError("BadAccount");
  const b = bytes.slice(0, POOL_STATE_SIZE);
  const v = view(b);
  const O = POOL_OFFSETS;
  const u64 = (o: number) => v.getBigUint64(o, true);
  const i64 = (o: number) => v.getBigInt64(o, true);
  const u128 = (o: number) => u64(o) | (u64(o + 8) << 64n);
  const bytesAt = (o: number, n: number) => b.slice(o, o + n);
  const disc = bytesAt(O.discriminator, 8);
  if (!eqBytes(disc, POOL_DISCRIMINATOR)) throw new PropAmmError("BadAccount");
  return {
    discriminator: disc,
    authority: bytesAt(O.authority, 32),
    oracleKeeper: bytesAt(O.oracle_keeper, 32),
    brainSigner: bytesAt(O.brain_signer, 32),
    baseMint: bytesAt(O.base_mint, 32),
    quoteMint: bytesAt(O.quote_mint, 32),
    baseVault: bytesAt(O.base_vault, 32),
    quoteVault: bytesAt(O.quote_vault, 32),
    brains: [bytesAt(O.brains, 32), bytesAt(O.brains + 32, 32)],
    reserveBase: u64(O.reserve_base),
    reserveQuote: u64(O.reserve_quote),
    virtualTokenOffset: u64(O.virtual_token_offset),
    minRealTokenFloor: u64(O.min_real_token_floor),
    inventoryAnchorBase: u64(O.inventory_anchor_base),
    oraclePriceQ64: u128(O.oracle_price_q64),
    oracleUpdatedSlot: u64(O.oracle_updated_slot),
    twapQ64: u128(O.twap_q64),
    lastSwapSlot: u64(O.last_swap_slot),
    intraSlotSignedFlow: i64(O.intra_slot_signed_flow),
    ema4: i64(O.ema4),
    ema16: i64(O.ema16),
    ema64: i64(O.ema64),
    quoteBurnAccumulator: u64(O.quote_burn_accumulator),
    baseBurnedTotal: u64(O.base_burned_total),
    quoteFeesTotal: u64(O.quote_fees_total),
    baseFeesTotal: u64(O.base_fees_total),
    swapCount: u64(O.swap_count),
    pendingActivationSlot: u64(O.pending_activation_slot),
    rotationNonce: u64(O.rotation_nonce),
    medianSizeBps: v.getUint32(O.median_size_bps, true),
    intraSlotFills: v.getUint32(O.intra_slot_fills, true),
    activeGeneration: v.getUint32(O.active_generation, true),
    pendingGeneration: v.getUint32(O.pending_generation, true),
    maxOracleStalenessSlots: v.getUint32(O.max_oracle_staleness_slots, true),
    maxClipBps: v.getUint16(O.max_clip_bps, true),
    streak: v.getInt16(O.streak, true),
    version: b[O.version],
    poolBump: b[O.pool_bump],
    activeSlot: b[O.active_slot],
    pendingSlot: b[O.pending_slot],
    paused: b[O.paused],
    baseDecimals: b[O.base_decimals],
    quoteDecimals: b[O.quote_decimals],
    ringHead: b[O.ring_head],
    lastDir: v.getInt8(O.last_dir),
    brainBumps: [b[O.brain_bumps], b[O.brain_bumps + 1]],
    reserved0: bytesAt(O.reserved0, 5),
    ring: new Int8Array(b.buffer.slice(b.byteOffset + O.ring, b.byteOffset + O.ring + 128)),
    virtualQuoteOffset: u64(O.virtual_quote_offset),
    minRealQuoteFloor: u64(O.min_real_quote_floor),
    lastRepegSlot: u64(O.last_repeg_slot),
    pegAnchorQ64: u128(O.peg_anchor_q64),
    repegWindowStartSlot: u64(O.repeg_window_start_slot),
    repegBandBps: v.getUint16(O.repeg_band_bps, true),
    repegStepBps: v.getUint16(O.repeg_step_bps, true),
    repegTriggerBps: v.getUint16(O.repeg_trigger_bps, true),
    repegCooldownSlots: v.getUint16(O.repeg_cooldown_slots, true),
    repegMaxStalenessSlots: v.getUint16(O.repeg_max_staleness_slots, true),
    repegWindowUsedBps: v.getUint16(O.repeg_window_used_bps, true),
    repegWindowBudgetBps: v.getUint16(O.repeg_window_budget_bps, true),
    reserved2: bytesAt(O.reserved2, 2),
  };
}

/** Encodes a `PoolState` back into its 704 account bytes (`PoolState::store`). */
export function encodePool(p: PoolState): Uint8Array {
  const b = new Uint8Array(POOL_STATE_SIZE);
  const v = view(b);
  const O = POOL_OFFSETS;
  const mask64 = (1n << 64n) - 1n;
  const u64 = (o: number, x: bigint) => v.setBigUint64(o, x & mask64, true);
  const i64 = (o: number, x: bigint) => v.setBigInt64(o, x, true);
  const u128 = (o: number, x: bigint) => {
    u64(o, x & mask64);
    u64(o + 8, (x >> 64n) & mask64);
  };
  b.set(p.discriminator, O.discriminator);
  b.set(p.authority, O.authority);
  b.set(p.oracleKeeper, O.oracle_keeper);
  b.set(p.brainSigner, O.brain_signer);
  b.set(p.baseMint, O.base_mint);
  b.set(p.quoteMint, O.quote_mint);
  b.set(p.baseVault, O.base_vault);
  b.set(p.quoteVault, O.quote_vault);
  b.set(p.brains[0], O.brains);
  b.set(p.brains[1], O.brains + 32);
  u64(O.reserve_base, p.reserveBase);
  u64(O.reserve_quote, p.reserveQuote);
  u64(O.virtual_token_offset, p.virtualTokenOffset);
  u64(O.min_real_token_floor, p.minRealTokenFloor);
  u64(O.inventory_anchor_base, p.inventoryAnchorBase);
  u128(O.oracle_price_q64, p.oraclePriceQ64);
  u64(O.oracle_updated_slot, p.oracleUpdatedSlot);
  u128(O.twap_q64, p.twapQ64);
  u64(O.last_swap_slot, p.lastSwapSlot);
  i64(O.intra_slot_signed_flow, p.intraSlotSignedFlow);
  i64(O.ema4, p.ema4);
  i64(O.ema16, p.ema16);
  i64(O.ema64, p.ema64);
  u64(O.quote_burn_accumulator, p.quoteBurnAccumulator);
  u64(O.base_burned_total, p.baseBurnedTotal);
  u64(O.quote_fees_total, p.quoteFeesTotal);
  u64(O.base_fees_total, p.baseFeesTotal);
  u64(O.swap_count, p.swapCount);
  u64(O.pending_activation_slot, p.pendingActivationSlot);
  u64(O.rotation_nonce, p.rotationNonce);
  v.setUint32(O.median_size_bps, p.medianSizeBps, true);
  v.setUint32(O.intra_slot_fills, p.intraSlotFills, true);
  v.setUint32(O.active_generation, p.activeGeneration, true);
  v.setUint32(O.pending_generation, p.pendingGeneration, true);
  v.setUint32(O.max_oracle_staleness_slots, p.maxOracleStalenessSlots, true);
  v.setUint16(O.max_clip_bps, p.maxClipBps, true);
  v.setInt16(O.streak, p.streak, true);
  b[O.version] = p.version;
  b[O.pool_bump] = p.poolBump;
  b[O.active_slot] = p.activeSlot;
  b[O.pending_slot] = p.pendingSlot;
  b[O.paused] = p.paused;
  b[O.base_decimals] = p.baseDecimals;
  b[O.quote_decimals] = p.quoteDecimals;
  b[O.ring_head] = p.ringHead;
  v.setInt8(O.last_dir, p.lastDir);
  b[O.brain_bumps] = p.brainBumps[0];
  b[O.brain_bumps + 1] = p.brainBumps[1];
  b.set(p.reserved0, O.reserved0);
  b.set(new Uint8Array(p.ring.buffer, p.ring.byteOffset, 128), O.ring);
  u64(O.virtual_quote_offset, p.virtualQuoteOffset);
  u64(O.min_real_quote_floor, p.minRealQuoteFloor);
  u64(O.last_repeg_slot, p.lastRepegSlot);
  u128(O.peg_anchor_q64, p.pegAnchorQ64);
  u64(O.repeg_window_start_slot, p.repegWindowStartSlot);
  v.setUint16(O.repeg_band_bps, p.repegBandBps, true);
  v.setUint16(O.repeg_step_bps, p.repegStepBps, true);
  v.setUint16(O.repeg_trigger_bps, p.repegTriggerBps, true);
  v.setUint16(O.repeg_cooldown_slots, p.repegCooldownSlots, true);
  v.setUint16(O.repeg_max_staleness_slots, p.repegMaxStalenessSlots, true);
  v.setUint16(O.repeg_window_used_bps, p.repegWindowUsedBps, true);
  v.setUint16(O.repeg_window_budget_bps, p.repegWindowBudgetBps, true);
  b.set(p.reserved2, O.reserved2);
  return b;
}

/** Deep copy (the quoter never mutates its input; `applySwap` mutates a copy). */
export function clonePool(p: PoolState): PoolState {
  return decodePool(encodePool(p));
}

export function effectiveBase(p: PoolState): bigint {
  const v = p.reserveBase + p.virtualTokenOffset;
  if (v > (1n << 64n) - 1n) throw new PropAmmError("MathOverflow");
  return v;
}

/** Curve quote reserve: real quote plus the v2 virtual quote offset. */
export function effectiveQuote(p: PoolState): bigint {
  const v = p.reserveQuote + p.virtualQuoteOffset;
  if (v > (1n << 64n) - 1n) throw new PropAmmError("MathOverflow");
  return v;
}

export function activeBrain(p: PoolState): Uint8Array {
  return p.brains[p.activeSlot & 1];
}

export interface BrainHeader {
  discriminator: Uint8Array;
  pool: Uint8Array;
  weightsSha256: Uint8Array;
  generation: number;
  chunkBitmap: number;
  slotIndex: number;
  sealed: number;
  bump: number;
}

/** Decodes the 128-byte brain PDA header (`BrainHeader::load`). */
export function decodeBrainHeader(bytes: Uint8Array): BrainHeader {
  if (bytes.length < BRAIN_HEADER_SIZE) throw new PropAmmError("BadAccount");
  const v = view(bytes);
  const O = BRAIN_HEADER_OFFSETS;
  const disc = bytes.slice(0, 8);
  if (!eqBytes(disc, BRAIN_DISCRIMINATOR)) throw new PropAmmError("BadAccount");
  return {
    discriminator: disc,
    pool: bytes.slice(O.pool, O.pool + 32),
    weightsSha256: bytes.slice(O.weights_sha256, O.weights_sha256 + 32),
    generation: v.getUint32(O.generation, true),
    chunkBitmap: v.getUint32(O.chunk_bitmap, true),
    slotIndex: bytes[O.slot_index],
    sealed: bytes[O.sealed],
    bump: bytes[O.bump],
  };
}
