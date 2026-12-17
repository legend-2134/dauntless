import { describe, expect, it } from "vitest";
import vectors from "./__fixtures__/propamm_vectors.json";
import {
  BRAIN_DISCRIMINATOR,
  BRAIN_HEADER_OFFSETS,
  BRAIN_HEADER_SIZE,
  BRAIN_PDA_SIZE,
  BURN_SHARE_BPS,
  FX_SHIELD_MARGIN_BPS,
  LOGIT_HALF_RANGE,
  MAX_BASE_FEE_BPS,
  MAX_EFFECTIVE_RESERVE,
  MAX_FEE_BPS,
  MAX_SURGE_BPS,
  MIN_FEE_BPS,
  POOL_DISCRIMINATOR,
  POOL_OFFSETS,
  POOL_STATE_SIZE,
  PropAmmError,
  ROTATION_TIMELOCK_SLOTS,
  SLOPE_MAX_Q32,
  SLOPE_MIN_Q32,
  STALE_ORACLE_FEE_FLOOR_BPS,
  THERMO,
  applySwap,
  buildFeatures,
  clonePool,
  decodeBrainHeader,
  decodePool,
  divBps,
  encodePool,
  evalReflexBitnet,
  flog,
  gapGuard,
  prepareBrain,
  quoteExactIn,
  spotOf,
  spotQ64,
  syntheticWeights,
} from "./index";
import { previewPoolBytes } from "./preview";

interface OkResult {
  out_amount: string;
  fee_amount: string;
  burn_amount: string;
  retained_fee: string;
  fee_bps: number;
  neural_fee_bps: number;
  base_fee_bps: number;
  surge_bps: number;
  slope_q32: string;
  adverse_oracle_div_bps: number;
  flags: number;
}
interface Case {
  pool_hex: string;
  slot: string;
  in_amount: string;
  quote_to_base: boolean;
  features: number[] | null;
  logits: number[];
  result: { ok?: OkResult; err?: string };
  post_pool_hex: string | null;
}

const V = vectors as unknown as {
  constants: Record<string, unknown>;
  layout: {
    offsets: Record<string, number>;
    brain_header_offsets: Record<string, number>;
    pool_state_size: number;
    brain_header_size: number;
    brain_pda_size: number;
  };
  weights_hex: string;
  weights_source: string;
  cases: Case[];
  flog: [string, number][];
  div_bps: [string, string, number][];
  spot_q64: [string, string, string][];
};

const hex = (b: Uint8Array) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
const unhex = (h: string) => Uint8Array.from(h.match(/../g) ?? [], (x) => parseInt(x, 16));

const weights = unhex(V.weights_hex);
const brain = prepareBrain(weights);

describe("propamm constants and layout", () => {
  it("matches the fixture constants", () => {
    const c = V.constants;
    expect(hex(POOL_DISCRIMINATOR)).toBe(c.POOL_DISCRIMINATOR);
    expect(hex(BRAIN_DISCRIMINATOR)).toBe(c.BRAIN_DISCRIMINATOR);
    expect(BURN_SHARE_BPS.toString()).toBe(String(c.BURN_SHARE_BPS));
    expect(FX_SHIELD_MARGIN_BPS).toBe(c.FX_SHIELD_MARGIN_BPS);
    expect(LOGIT_HALF_RANGE).toBe(c.LOGIT_HALF_RANGE);
    expect(MAX_BASE_FEE_BPS).toBe(c.MAX_BASE_FEE_BPS);
    expect(MAX_EFFECTIVE_RESERVE.toString()).toBe(c.MAX_EFFECTIVE_RESERVE);
    expect(MAX_FEE_BPS).toBe(c.MAX_FEE_BPS);
    expect(MAX_SURGE_BPS).toBe(c.MAX_SURGE_BPS);
    expect(MIN_FEE_BPS).toBe(c.MIN_FEE_BPS);
    expect(ROTATION_TIMELOCK_SLOTS.toString()).toBe(String(c.ROTATION_TIMELOCK_SLOTS));
    expect(SLOPE_MAX_Q32.toString()).toBe(c.SLOPE_MAX_Q32);
    expect(SLOPE_MIN_Q32.toString()).toBe(c.SLOPE_MIN_Q32);
    expect(STALE_ORACLE_FEE_FLOOR_BPS).toBe(c.STALE_ORACLE_FEE_FLOOR_BPS);
    expect([...THERMO]).toEqual(c.THERMO);
  });

  it("matches the fixture layout offsets", () => {
    expect(POOL_STATE_SIZE).toBe(V.layout.pool_state_size);
    expect(BRAIN_HEADER_SIZE).toBe(V.layout.brain_header_size);
    expect(BRAIN_PDA_SIZE).toBe(V.layout.brain_pda_size);
    for (const [k, off] of Object.entries(V.layout.offsets)) {
      expect(POOL_OFFSETS[k as keyof typeof POOL_OFFSETS], k).toBe(off);
    }
    for (const [k, off] of Object.entries(V.layout.brain_header_offsets)) {
      expect(BRAIN_HEADER_OFFSETS[k as keyof typeof BRAIN_HEADER_OFFSETS], k).toBe(off);
    }
  });

  it("round-trips every fixture pool byte for byte", () => {
    for (const c of V.cases) {
      expect(hex(encodePool(decodePool(unhex(c.pool_hex))))).toBe(c.pool_hex);
    }
  });

  it("rejects a bad discriminator and decodes a brain header", () => {
    const bad = unhex(V.cases[0].pool_hex);
    bad[0] ^= 1;
    expect(() => decodePool(bad)).toThrow(PropAmmError);
    const h = new Uint8Array(BRAIN_HEADER_SIZE);
    h.set(BRAIN_DISCRIMINATOR, 0);
    new DataView(h.buffer).setUint32(72, 7, true);
    h[81] = 1;
    const d = decodeBrainHeader(h);
    expect(d.generation).toBe(7);
    expect(d.sealed).toBe(1);
  });

  it("ports synthetic_weights(11) exactly", () => {
    expect(V.weights_source).toBe("synthetic_weights(11)");
    expect(hex(syntheticWeights(11n))).toBe(V.weights_hex);
  });

  it("preview pools are the fixture pools", () => {
    expect(hex(previewPoolBytes("SOL"))).toBe(V.cases[0].pool_hex);
    expect(hex(previewPoolBytes("USDC"))).toBe(V.cases[108].pool_hex); // pool 1 starts after pool 0 + its 18 age-sweep cases
  });
});

describe("propamm scalar vectors", () => {
  it(`flog (${V.flog.length})`, () => {
    for (const [x, want] of V.flog) expect(flog(BigInt(x)), x).toBe(want);
  });
  it(`div_bps (${V.div_bps.length})`, () => {
    for (const [p, r, want] of V.div_bps) expect(divBps(BigInt(p), BigInt(r)), `${p}/${r}`).toBe(want);
  });
  it(`spot_q64 (${V.spot_q64.length})`, () => {
    for (const [q, t, want] of V.spot_q64) expect(spotQ64(BigInt(q), BigInt(t)).toString(), `${q}/${t}`).toBe(want);
  });
});

describe(`propamm parity cases (${V.cases.length})`, () => {
  V.cases.forEach((c, i) => {
    it(`case ${i}: ${c.quote_to_base ? "buy" : "sell"} ${c.in_amount} -> ${c.result.ok ? "ok" : c.result.err}`, () => {
      const pool = decodePool(unhex(c.pool_hex));
      const slot = BigInt(c.slot);
      const amount = BigInt(c.in_amount);

      if (c.features) {
        const { features } = buildFeatures(pool, slot, amount, c.quote_to_base);
        expect(Array.from(features)).toEqual(c.features);
        if (c.logits.length) expect(evalReflexBitnet(brain, features)).toEqual(c.logits);
      }

      const before = encodePool(pool);
      let quote;
      try {
        quote = quoteExactIn(pool, weights, slot, amount, c.quote_to_base);
      } catch (e) {
        expect(e).toBeInstanceOf(PropAmmError);
        expect((e as PropAmmError).kind).toBe(c.result.err);
        expect(c.post_pool_hex).toBeNull();
        return;
      }
      // The quoter never mutates its input.
      expect(hex(encodePool(pool))).toBe(hex(before));
      const ok = c.result.ok;
      expect(ok, `expected error ${c.result.err}`).toBeDefined();
      if (!ok) return;
      expect(quote.logits).toEqual(c.logits);
      expect({
        out_amount: quote.outAmount.toString(),
        fee_amount: quote.feeAmount.toString(),
        burn_amount: quote.burnAmount.toString(),
        retained_fee: quote.retainedFee.toString(),
        fee_bps: quote.feeBps,
        neural_fee_bps: quote.neuralFeeBps,
        base_fee_bps: quote.terms.baseFeeBps,
        surge_bps: quote.terms.surgeBps,
        slope_q32: quote.terms.slopeQ32.toString(),
        adverse_oracle_div_bps: quote.adverseOracleDivBps,
        flags: quote.flags,
      }).toEqual(ok);

      const post = clonePool(pool);
      applySwap(post, slot, quote);
      expect(hex(encodePool(post))).toBe(c.post_pool_hex);
    });
  });
});

describe("v2 gap guard", () => {
  it("blocks only the adverse direction past 900 bps with a fresh oracle", () => {
    const pool = decodePool(unhex(V.cases[0].pool_hex));
    const spot = spotOf(pool);
    pool.oracleUpdatedSlot = 1_000n;
    pool.maxOracleStalenessSlots = 150;
    pool.oraclePriceQ64 = spot + (spot * 12n) / 100n; // pool ~10.7% below the oracle
    let g = gapGuard(pool, 1_010n);
    expect(g.oracleFresh).toBe(true);
    expect(g.gapBps! < -900).toBe(true);
    expect([g.buyBlocked, g.sellBlocked]).toEqual([true, false]);
    pool.oraclePriceQ64 = spot - (spot * 12n) / 100n; // pool above the oracle
    g = gapGuard(pool, 1_010n);
    expect([g.buyBlocked, g.sellBlocked]).toEqual([false, true]);
    g = gapGuard(pool, 1_200n); // stale: breaker off
    expect([g.oracleFresh, g.buyBlocked, g.sellBlocked]).toEqual([false, false, false]);
    pool.oraclePriceQ64 = spot + (spot * 5n) / 100n;
    g = gapGuard(pool, 1_010n);
    expect([g.buyBlocked, g.sellBlocked]).toEqual([false, false]);
  });
});
