// `synthetic_weights(seed)` from propamm.rs: a deterministic test brain (not a trained model).

import {
  L1_THRESH_OFFSET,
  L1_WEIGHTS_OFFSET,
  L2_THRESH_OFFSET,
  L2_WEIGHTS_OFFSET,
  L3_BIASES_OFFSET,
  L3_SCALES_OFFSET,
  L3_WEIGHTS_OFFSET,
  REFLEX_H1_DIM,
  REFLEX_H2_DIM,
  REFLEX_OUT_DIM,
  REFLEX_WEIGHTS_BLOB_SIZE,
} from "./constants";

const M64 = (1n << 64n) - 1n;

export function syntheticWeights(seed: bigint): Uint8Array {
  const blob = new Uint8Array(REFLEX_WEIGHTS_BLOB_SIZE);
  const v = new DataView(blob.buffer);
  let state = 0xd1b5_4a32_d192_ed03n ^ ((seed * 0x9e37_79b9_7f4a_7c15n) & M64);
  const next = () => {
    state ^= (state << 13n) & M64;
    state ^= state >> 7n;
    state ^= (state << 17n) & M64;
    return state;
  };
  const planes = (base: number, words: number) => {
    for (let w = 0; w < words; w++) {
      const p = next() & next();
      const q = next() & next() & (~p & M64);
      v.setBigUint64(base + w * 8, p, true);
      v.setBigUint64(base + words * 8 + w * 8, q, true);
    }
  };
  for (let n = 0; n < REFLEX_H1_DIM; n++) {
    planes(L1_WEIGHTS_OFFSET + n * 64, 4);
    v.setInt16(L1_THRESH_OFFSET + n * 2, Number(next() % 6n), true);
  }
  for (let n = 0; n < REFLEX_H2_DIM; n++) {
    planes(L2_WEIGHTS_OFFSET + n * 128, 8);
    v.setInt16(L2_THRESH_OFFSET + n * 2, Number(next() % 8n), true);
  }
  for (let k = 0; k < REFLEX_OUT_DIM; k++) planes(L3_WEIGHTS_OFFSET + k * 64, 4);
  const scales = [24, 24, 40, 40, 30, 30, 8, 8];
  const biases = [-1_900, -1_900, -2_300, -2_300, 0, 0, 0, 0];
  for (let k = 0; k < 8; k++) {
    v.setInt32(L3_SCALES_OFFSET + k * 4, scales[k], true);
    v.setInt32(L3_BIASES_OFFSET + k * 4, biases[k], true);
  }
  return blob;
}
