"use client";

import {
  FLAG_FX_SHIELD,
  FLAG_SAME_SLOT,
  FLAG_SLOPE_K_BOUND,
  FLAG_STALE_FLOOR,
  FLAG_SURGE,
  LOGIT_ROLES,
  MAX_BASE_FEE_BPS,
  MAX_SURGE_BPS,
  NO_PENDING_SLOT,
  ROTATION_TIMELOCK_SLOTS,
} from "@/lib/propamm";
import type { QuoteResult } from "./SwapApp";
import { bpsToPct, formatInt, formatUnits } from "./format";
import type { PropAmmState } from "./usePropAmmState";

const FLAG_NAMES: [number, string][] = [
  [FLAG_SAME_SLOT, "SAME SLOT"],
  [FLAG_SURGE, "SURGE"],
  [FLAG_STALE_FLOOR, "STALE ORACLE FLOOR"],
  [FLAG_FX_SHIELD, "FX SHIELD"],
  [FLAG_SLOPE_K_BOUND, "K BOUND"],
];

function Bar({ frac, color }: { frac: number; color: string }) {
  const pct = Math.max(0, Math.min(1, frac)) * 100;
  return (
    <div className="h-2 w-full overflow-hidden bg-[#1e2630]">
      <div className="h-full" style={{ width: `${pct}%`, background: color }} />
    </div>
  );
}

/** a / b as a double for bar widths only (never used for money math). */
function ratio(a: bigint, b: bigint): number {
  if (b === 0n) return 0;
  return Number((a * 1_000_000n) / b) / 1_000_000;
}

export function BrainTelemetry({ state, result }: { state: PropAmmState; result: QuoteResult }) {
  const { pool, brain, slot } = state;
  const quote = result.kind === "ok" ? result.quote : null;

  if (!pool) {
    return (
      <section className="border border-[#1e2630] bg-[#0b0d10] p-5 text-[#7f8d9c]">
        {state.loading ? "Reading pool and brain accounts..." : "No pool state."}
      </section>
    );
  }

  const usedIdx = quote ? (quote.quoteToBase ? [0, 4] : [1, 5]) : [];
  const surgeIdx = quote ? (quote.logits[2] >= quote.logits[3] ? 2 : 3) : -1;
  const pending = pool.pendingSlot !== NO_PENDING_SLOT;
  const remaining =
    pending && slot !== null ? (pool.pendingActivationSlot > slot ? pool.pendingActivationSlot - slot : 0n) : null;
  const floorFrac = ratio(pool.minRealTokenFloor, pool.reserveBase);
  const available = pool.reserveBase > pool.minRealTokenFloor ? pool.reserveBase - pool.minRealTokenFloor : 0n;

  return (
    <section className="space-y-4 border border-[#1e2630] bg-[#0b0d10] p-5">
      <div className="border-b border-[#1e2630] pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-bold tracking-wider text-[#00ff66]">ON-CHAIN BRAIN TELEMETRY</span>
          <span className="text-[11px] text-[#7f8d9c]">
            {state.preview ? "fixture state" : state.updatedAt ? `refreshed ${new Date(state.updatedAt).toLocaleTimeString()}` : ""}
          </span>
        </div>
        <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-[11px] sm:grid-cols-4">
          <Stat label="Active generation" value={formatInt(pool.activeGeneration)} />
          <Stat label="Brain slot" value={String(pool.activeSlot & 1)} />
          <Stat label="Swaps" value={formatInt(pool.swapCount)} />
          <Stat label="Slot" value={slot !== null ? formatInt(slot) : "-"} />
        </div>
        <div className="mt-2 break-all text-[10px] text-[#7f8d9c]">
          BRAIN: <span className="text-[#e4ebf1]">{brain?.address ?? "-"}</span>
        </div>
        {pool.paused !== 0 && <div className="mt-2 font-bold text-[#ff3b5c]">POOL PAUSED</div>}
      </div>

      {/* Logits */}
      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="mb-2 flex items-center justify-between text-[11px] text-[#7f8d9c]">
          <span>[i32; 8] LOGITS FOR THIS QUOTE</span>
          <span>{quote ? "highlighted: used for this direction" : "enter an amount"}</span>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {LOGIT_ROLES.map((role, i) => {
            const used = usedIdx.includes(i) || i === surgeIdx;
            return (
              <div
                key={role}
                className={`flex items-center justify-between border px-2.5 py-1.5 ${
                  used ? "border-[#00ff66]/50 bg-[#00ff66]/5" : "border-[#1e2630] bg-[#0b0d10]"
                }`}
              >
                <span className="text-[11px] text-[#7f8d9c]">
                  [{i}] {role}
                </span>
                <span className={`font-bold ${used ? "text-[#00ff66]" : "text-[#e4ebf1]"}`}>
                  {quote ? formatInt(quote.logits[i]) : "-"}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Spread vs surge */}
      <div className="space-y-2 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
        <div className="text-[#7f8d9c]">CALM RETAIL SPREAD VS MEV SURGE TAX</div>
        <div className="flex justify-between">
          <span>Base fee (retail spread)</span>
          <span className="text-[#00ff66]">{quote ? bpsToPct(quote.terms.baseFeeBps) : "-"}</span>
        </div>
        <Bar frac={quote ? quote.terms.baseFeeBps / MAX_BASE_FEE_BPS : 0} color="#00ff66" />
        <div className="flex justify-between">
          <span>Surge (burst / sandwich tax)</span>
          <span className="text-[#ffb000]">{quote ? bpsToPct(quote.terms.surgeBps) : "-"}</span>
        </div>
        <Bar frac={quote ? quote.terms.surgeBps / MAX_SURGE_BPS : 0} color="#ffb000" />
        <div className="flex flex-wrap justify-between gap-2 pt-1">
          <span>
            Neural fee {quote ? bpsToPct(quote.neuralFeeBps) : "-"}, charged{" "}
            <span className="text-[#f2f5f9]">{quote ? bpsToPct(quote.feeBps) : "-"}</span>
            {quote && quote.adverseOracleDivBps > 0 ? `, oracle divergence ${quote.adverseOracleDivBps} bps` : ""}
          </span>
          <span className="flex flex-wrap gap-1">
            {quote &&
              FLAG_NAMES.filter(([f]) => quote.flags & f).map(([, n]) => (
                <span key={n} className="border border-[#1e2630] px-1.5 text-[10px] text-[#ffb000]">
                  {n}
                </span>
              ))}
          </span>
        </div>
      </div>

      {/* Asymmetric ceiling */}
      <div className="space-y-2 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
        <div className="text-[#7f8d9c]">ASYMMETRIC CEILING</div>
        <div className="relative h-3 w-full bg-[#00ff66]/25">
          <div className="absolute inset-y-0 left-0 bg-[#ff3b5c]/60" style={{ width: `${Math.min(100, floorFrac * 100)}%` }} />
        </div>
        <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
          <span>
            Real $DAUNTLESS reserve: <span className="text-[#e4ebf1]">{formatUnits(pool.reserveBase, pool.baseDecimals, 0)}</span>
          </span>
          <span>
            Floor (min_real_token_floor):{" "}
            <span className="text-[#ff8fa3]">{formatUnits(pool.minRealTokenFloor, pool.baseDecimals, 0)}</span>
          </span>
          <span>
            Buyable before the ceiling: <span className="text-[#00ff66]">{formatUnits(available, pool.baseDecimals, 0)}</span>
          </span>
          <span>
            Virtual offset: <span className="text-[#e4ebf1]">{formatUnits(pool.virtualTokenOffset, pool.baseDecimals, 0)}</span>
          </span>
        </div>
      </div>

      {/* Timelock */}
      <div className="space-y-2 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
        <div className="text-[#7f8d9c]">BRAIN MUTATION TIMELOCK ({ROTATION_TIMELOCK_SLOTS.toString()} SLOTS)</div>
        {pending ? (
          <>
            <div className="flex justify-between">
              <span>
                Generation {formatInt(pool.pendingGeneration)} staged in slot {pool.pendingSlot & 1}
              </span>
              <span className="text-[#ffb000]">
                {remaining === null ? "-" : remaining > 0n ? `${formatInt(remaining)} slots left` : "ready to activate"}
              </span>
            </div>
            <Bar
              frac={remaining === null ? 0 : 1 - Number(remaining > ROTATION_TIMELOCK_SLOTS ? ROTATION_TIMELOCK_SLOTS : remaining) / 100}
              color="#ffb000"
            />
            <div className="text-[#7f8d9c]">Activates at slot {formatInt(pool.pendingActivationSlot)}.</div>
          </>
        ) : (
          <div className="text-[#e4ebf1]">No rotation pending.</div>
        )}
      </div>

      {/* Burn */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div className="border border-[#1e2630] bg-[#050607] p-3">
          <div className="text-[11px] text-[#7f8d9c]">$DAUNTLESS BURNED (CUMULATIVE)</div>
          <div className="mt-1 text-lg text-[#ff8fa3]">{formatUnits(pool.baseBurnedTotal, pool.baseDecimals, 2)}</div>
        </div>
        <div className="border border-[#1e2630] bg-[#050607] p-3">
          <div className="text-[11px] text-[#7f8d9c]">QUOTE BUYBACK ACCUMULATOR</div>
          <div className="mt-1 text-lg text-[#e4ebf1]">{formatUnits(pool.quoteBurnAccumulator, pool.quoteDecimals, 6)}</div>
        </div>
      </div>
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-[10px] text-[#7f8d9c]">{label}</div>
      <div className="text-[#e4ebf1]">{value}</div>
    </div>
  );
}
