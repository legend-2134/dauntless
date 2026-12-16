// Ternary BitNet kernel (`eval_reflex_bitnet` in onchain.rs): 256 -> 512 -> 256 -> 8.
//
// Every u64 bitplane word is handled as two u32 halves; popcounts add, so the result is the
// same integer as the 64-bit SWAR reduction in Rust.

import {
  L1_THRESH_OFFSET,
  L1_WEIGHTS_OFFSET,
  L2_THRESH_OFFSET,
  L2_WEIGHTS_OFFSET,
  L3_BIASES_OFFSET,
  L3_SCALES_OFFSET,
  L3_WEIGHTS_OFFSET,
  PropAmmError,
  REFLEX_H1_DIM,
  REFLEX_H2_DIM,
  REFLEX_IN_DIM,
  REFLEX_INPUT_DEADZONE,
  REFLEX_OUT_DIM,
  REFLEX_WEIGHTS_BLOB_SIZE,
} from "./constants";

/** Weights blob unpacked once into u32 words plus the threshold/scale/bias tables. */
export interface PreparedBrain {
  words: Uint32Array;
  l1Thresh: Int16Array;
  l2Thresh: Int16Array;
  l3Scales: Int32Array;
  l3Biases: Int32Array;
}

const cache = new WeakMap<Uint8Array, PreparedBrain>();

export function prepareBrain(blob: Uint8Array): PreparedBrain {
  if (blob.length < REFLEX_WEIGHTS_BLOB_SIZE) throw new PropAmmError("BrainNotReady");
  const hit = cache.get(blob);
  if (hit) return hit;
  const v = new DataView(blob.buffer, blob.byteOffset, REFLEX_WEIGHTS_BLOB_SIZE);
  const words = new Uint32Array(REFLEX_WEIGHTS_BLOB_SIZE / 4);
  for (let i = 0; i < words.length; i++) words[i] = v.getUint32(i * 4, true);
  const l1Thresh = new Int16Array(REFLEX_H1_DIM);
  for (let n = 0; n < REFLEX_H1_DIM; n++) l1Thresh[n] = v.getInt16(L1_THRESH_OFFSET + n * 2, true);
  const l2Thresh = new Int16Array(REFLEX_H2_DIM);
  for (let n = 0; n < REFLEX_H2_DIM; n++) l2Thresh[n] = v.getInt16(L2_THRESH_OFFSET + n * 2, true);
  const l3Scales = new Int32Array(REFLEX_OUT_DIM);
  const l3Biases = new Int32Array(REFLEX_OUT_DIM);
  for (let k = 0; k < REFLEX_OUT_DIM; k++) {
    l3Scales[k] = v.getInt32(L3_SCALES_OFFSET + k * 4, true);
    l3Biases[k] = v.getInt32(L3_BIASES_OFFSET + k * 4, true);
  }
  const p = { words, l1Thresh, l2Thresh, l3Scales, l3Biases };
  cache.set(blob, p);
  return p;
}

function popcount32(x: number): number {
  x = x - ((x >>> 1) & 0x55555555);
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  x = (x + (x >>> 4)) & 0x0f0f0f0f;
  return Math.imul(x, 0x01010101) >>> 24;
}

/**
 * Ternary dot product over `halves` u32 halves (2 per u64 word). Weights at u32 index `w0`:
 * `halves` positive-plane halves, then `halves` negative-plane halves.
 */
function dot(words: Uint32Array, w0: number, halves: number, aPos: Uint32Array, aNeg: Uint32Array): number {
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < halves; i++) {
    const wp = words[w0 + i];
    const wn = words[w0 + halves + i];
    const ap = aPos[i];
    const an = aNeg[i];
    pos += popcount32((wp & ap) | (wn & an));
    neg += popcount32((wp & an) | (wn & ap));
  }
  return pos - neg;
}

const I32_MIN = -2147483648;
const I32_MAX = 2147483647;
const sat32 = (x: number) => (x < I32_MIN ? I32_MIN : x > I32_MAX ? I32_MAX : x);

/** Forward pass; returns the 8 i32 logits. `features` are 256 i8 values. */
export function evalReflexBitnet(brain: PreparedBrain | Uint8Array, features: ArrayLike<number>): number[] {
  const b = brain instanceof Uint8Array ? prepareBrain(brain) : brain;
  const { words } = b;

  const inPos = new Uint32Array(REFLEX_IN_DIM / 32);
  const inNeg = new Uint32Array(REFLEX_IN_DIM / 32);
  for (let i = 0; i < REFLEX_IN_DIM; i++) {
    const v = features[i];
    if (v > REFLEX_INPUT_DEADZONE) inPos[i >>> 5] |= 1 << (i & 31);
    else if (v < -REFLEX_INPUT_DEADZONE) inNeg[i >>> 5] |= 1 << (i & 31);
  }

  const h1Pos = new Uint32Array(REFLEX_H1_DIM / 32);
  const h1Neg = new Uint32Array(REFLEX_H1_DIM / 32);
  for (let n = 0; n < REFLEX_H1_DIM; n++) {
    // 64 bytes per neuron = 16 u32 words: 8 positive halves, 8 negative halves.
    const acc = dot(words, (L1_WEIGHTS_OFFSET + n * 64) / 4, 8, inPos, inNeg);
    const t = b.l1Thresh[n];
    if (acc > t) h1Pos[n >>> 5] |= 1 << (n & 31);
    else if (acc < -t) h1Neg[n >>> 5] |= 1 << (n & 31);
  }

  const h2Pos = new Uint32Array(REFLEX_H2_DIM / 32);
  const h2Neg = new Uint32Array(REFLEX_H2_DIM / 32);
  for (let n = 0; n < REFLEX_H2_DIM; n++) {
    const acc = dot(words, (L2_WEIGHTS_OFFSET + n * 128) / 4, 16, h1Pos, h1Neg);
    const t = b.l2Thresh[n];
    if (acc > t) h2Pos[n >>> 5] |= 1 << (n & 31);
    else if (acc < -t) h2Neg[n >>> 5] |= 1 << (n & 31);
  }

  const logits: number[] = new Array(REFLEX_OUT_DIM);
  for (let k = 0; k < REFLEX_OUT_DIM; k++) {
    const acc = dot(words, (L3_WEIGHTS_OFFSET + k * 64) / 4, 8, h2Pos, h2Neg);
    // |acc| <= 256 and |scale| < 2^31: the product is exact in a double.
    logits[k] = sat32(sat32(acc * b.l3Scales[k]) + b.l3Biases[k]);
  }
  return logits;
}
