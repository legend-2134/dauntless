// Integer helpers from propamm.rs. BigInt division truncates toward zero, as Rust does.

import { BPS, DIV_BPS_BITS, PropAmmError, I64_MAX, I64_MIN } from "./constants";

/** Bit length of a non-negative BigInt (`128 - leading_zeros` for u128). */
export function bitLength(x: bigint): number {
  if (x <= 0n) return 0;
  let n = 0;
  while (x >= 1n << 32n) {
    x >>= 32n;
    n += 32;
  }
  return n + (32 - Math.clz32(Number(x)));
}

/** Quarter-octave log2: `4 * floor(log2 x) + next two mantissa bits` (0 for x = 0). */
export function flog(x: bigint): number {
  if (x === 0n) return 0;
  const l = bitLength(x) - 1;
  const frac = l >= 2 ? Number((x >> BigInt(l - 2)) & 3n) : Number((x << BigInt(2 - l)) & 3n);
  return l * 4 + frac;
}

export function clampI32(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function toI8(v: number): number {
  return clampI32(v, -127, 127);
}

/** Signed log magnitude of `v` relative to `reference`, in `[-64, 64]`. */
export function slog(v: bigint, reference: bigint): number {
  if (v === 0n || reference === 0n) return 0;
  const abs = v < 0n ? -v : v;
  const mag = clampI32(flog(abs) - flog(reference) + 56, 0, 64);
  return v < 0n ? -mag : mag;
}

export function mulDivU64(a: bigint, b: bigint, d: bigint): bigint {
  if (d === 0n) throw new PropAmmError("MathOverflow");
  return (a * b) / d;
}

/** `eff_quote * 2^64 / eff_token`, saturated at `2^126`. */
export function spotQ64(effQuote: bigint, effToken: bigint): bigint {
  if (effToken === 0n) throw new PropAmmError("EmptyReserves");
  // `q64_div_small` (used for eff_token <= 2^62) is exact floor division, same as the wide path.
  const p = (effQuote << 64n) / effToken;
  const cap = 1n << 126n;
  return p < cap ? p : cap;
}

/** Signed divergence of `price` from `reference` in bps, clamped to `+-1,000,000`. */
export function divBps(price: bigint, reference: bigint): number {
  if (reference === 0n) return 0;
  const top = price > reference ? price : reference;
  const bits = BigInt(bitLength(top));
  const shift = bits > DIV_BPS_BITS ? bits - DIV_BPS_BITS : 0n;
  const p = price >> shift;
  const r = reference >> shift;
  if (r === 0n) return price >= reference ? 1_000_000 : -1_000_000;
  const neg = p < r;
  const d = neg ? r - p : p - r;
  let m = (d * BPS) / r;
  if (m > 1_000_000n) m = 1_000_000n;
  return neg ? -Number(m) : Number(m);
}

/** `x * bps / 10_000` (floor), written as in Rust. */
export function bpsFloor(x: bigint, bps: bigint): bigint {
  return (x / BPS) * bps + ((x % BPS) * bps) / BPS;
}

/** Inventory skew `(reserve - anchor) * 10_000 / anchor` clamped to `+-1,000,000`. */
export function skewBps(reserve: bigint, anchor: bigint): number {
  if (anchor === 0n) return 0;
  const v = ((reserve - anchor) * BPS) / anchor;
  return v < -1_000_000n ? -1_000_000 : v > 1_000_000n ? 1_000_000 : Number(v);
}

export function satI64(x: bigint): bigint {
  return x > I64_MAX ? I64_MAX : x < I64_MIN ? I64_MIN : x;
}

export function satU64(x: bigint): bigint {
  const max = (1n << 64n) - 1n;
  return x > max ? max : x;
}

export function minBig(a: bigint, b: bigint): bigint {
  return a < b ? a : b;
}

export function maxBig(a: bigint, b: bigint): bigint {
  return a > b ? a : b;
}
