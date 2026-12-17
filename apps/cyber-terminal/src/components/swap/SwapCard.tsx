"use client";

import { useState } from "react";
import { Connection, PublicKey } from "@solana/web3.js";
import { useConnection, useWallet } from "@solana/wallet-adapter-react";
import { WalletMultiButton } from "@solana/wallet-adapter-react-ui";
import { BPS, gapGuard, PropAmmError, type PropErrorName } from "@/lib/propamm";
import type { QuoteResult } from "./SwapApp";
import { IS_PREVIEW, explorerTx, type QuoteAsset } from "./config";
import { bpsToPct, formatUnits } from "./format";
import type { PropAmmState } from "./usePropAmmState";
import { buildSwapTransaction, WSOL_MINT } from "./swapTx";

const ERROR_TEXT: Partial<Record<PropErrorName, string>> = {
  Paused: "The pool is paused.",
  BrainNotReady: "The pool has no active brain yet.",
  ZeroAmount: "Enter an amount.",
  EmptyReserves: "The pool has no reserves.",
  ClipExceeded: "Amount is above the per-swap cap (max_clip_bps of the input reserve).",
  CeilingBreached: "Output would take the real $DAUNTLESS reserve below its floor, or drain the quote reserve.",
  ZeroOutput: "Amount is too small to produce any output.",
  ReserveTooLarge: "Pool reserves are outside the supported range.",
  InvariantViolated: "The curve invariant check failed for this amount.",
  MathOverflow: "Arithmetic overflow for this amount.",
  AdverseGapBreaker:
    "This direction is paused while the pool re-pegs to the market price (gap above 9%). The other direction still trades.",
};

function errorText(e: PropAmmError | Error): string {
  if (e instanceof PropAmmError) return `${ERROR_TEXT[e.kind] ?? "Quote rejected."} (${e.kind})`;
  return e.message;
}

const SLIPPAGE_PRESETS = [50, 100, 200];

/**
 * Polls getSignatureStatuses instead of web3.js confirmTransaction: that one waits on a WebSocket
 * subscription, and the dauntless.rip RPC relay is HTTP-only, so a landed swap would otherwise be
 * reported as expired.
 */
async function waitForConfirmation(connection: Connection, sig: string, timeoutMs = 90_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const { value } = await connection.getSignatureStatuses([sig]);
    const st = value[0];
    if (st?.err) throw new Error(`Transaction failed: ${JSON.stringify(st.err)}`);
    if (st && (st.confirmationStatus === "confirmed" || st.confirmationStatus === "finalized")) return;
    await new Promise((r) => setTimeout(r, 1500));
  }
  throw new Error("Not confirmed within 90 s. Check the transaction on the explorer before retrying.");
}

export function SwapCard(props: {
  state: PropAmmState;
  asset: QuoteAsset;
  setAsset: (a: QuoteAsset) => void;
  quoteToBase: boolean;
  setQuoteToBase: (v: boolean) => void;
  amountText: string;
  setAmountText: (v: string) => void;
  slippageBps: number;
  setSlippageBps: (v: number) => void;
  result: QuoteResult;
}) {
  const { state, asset, quoteToBase, result, slippageBps } = props;
  const { pool } = state;
  const { connection } = useConnection();
  const { publicKey, sendTransaction, connected } = useWallet();
  const [busy, setBusy] = useState(false);
  const [txStatus, setTxStatus] = useState<{ ok: boolean; text: string; sig?: string } | null>(null);
  const [customSlip, setCustomSlip] = useState("");

  const quoteSym = asset;
  const baseSym = "$DAUNTLESS";
  const inSym = quoteToBase ? quoteSym : baseSym;
  const outSym = quoteToBase ? baseSym : quoteSym;
  const inDec = pool ? (quoteToBase ? pool.quoteDecimals : pool.baseDecimals) : 0;
  const outDec = pool ? (quoteToBase ? pool.baseDecimals : pool.quoteDecimals) : 0;

  const quote = result.kind === "ok" ? result.quote : null;
  const guard = pool && state.slot !== null ? gapGuard(pool, state.slot) : null;
  const dirBlocked = guard ? (quoteToBase ? guard.buyBlocked : guard.sellBlocked) : false;
  const minOut = quote ? (quote.outAmount * (BPS - BigInt(slippageBps))) / BPS : null;

  const liveReady = !IS_PREVIEW && !!pool && !!state.brain && !!state.programId && !state.error;
  const canSwap = liveReady && connected && !!publicKey && !!quote && !!minOut && minOut > 0n && !busy && !dirBlocked;

  async function onSwap() {
    if (!quote || !minOut || !publicKey || !pool || !state.programId) return;
    setBusy(true);
    setTxStatus(null);
    try {
      const tx = buildSwapTransaction({
        user: publicKey,
        programId: new PublicKey(state.programId),
        poolAddress: new PublicKey(state.poolAddress),
        pool,
        inAmount: quote.inAmount,
        minOut,
        quoteToBase,
      });
      const latest = await connection.getLatestBlockhash("confirmed");
      tx.recentBlockhash = latest.blockhash;
      const sig = await sendTransaction(tx, connection);
      setTxStatus({ ok: true, text: "Submitted. Waiting for confirmation...", sig });
      await waitForConfirmation(connection, sig);
      setTxStatus({ ok: true, text: "Swap confirmed.", sig });
      state.refresh();
    } catch (e) {
      setTxStatus({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setBusy(false);
    }
  }

  const solWrapNote =
    pool && new PublicKey(pool.quoteMint).equals(WSOL_MINT)
      ? quoteToBase
        ? "SOL is wrapped into your WSOL token account for the swap and that account is closed afterwards (any WSOL already in it is unwrapped too)."
        : "SOL output arrives as WSOL and is unwrapped by closing your WSOL token account in the same transaction."
      : null;

  return (
    <section className="space-y-4 border border-[#1e2630] bg-[#0b0d10] p-5">
      <div className="flex items-center justify-between border-b border-[#1e2630] pb-3">
        <span className="font-bold tracking-wider text-[#00ff66]">SWAP</span>
        <div className="flex border border-[#1e2630]">
          {(["SOL", "USDC"] as QuoteAsset[]).map((a) => (
            <button
              key={a}
              type="button"
              onClick={() => props.setAsset(a)}
              className={`px-3 py-1 text-[11px] font-bold ${
                asset === a ? "bg-[#00ff66] text-black" : "text-[#7f8d9c] hover:text-[#e4ebf1]"
              }`}
            >
              {a}
            </button>
          ))}
        </div>
      </div>

      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="mb-1.5 flex justify-between text-[11px] text-[#7f8d9c]">
          <span>YOU PAY</span>
          <span>{inSym}</span>
        </div>
        <input
          inputMode="decimal"
          autoComplete="off"
          placeholder="0.0"
          value={props.amountText}
          onChange={(e) => props.setAmountText(e.target.value.replace(",", "."))}
          className="w-full bg-transparent text-2xl text-[#f2f5f9] placeholder:text-[#3a4654] focus:outline-none"
          aria-label={`Amount of ${inSym} to pay`}
        />
      </div>

      <div className="flex justify-center">
        <button
          type="button"
          onClick={() => props.setQuoteToBase(!quoteToBase)}
          className="border border-[#1e2630] px-3 py-1 text-[11px] text-[#7f8d9c] hover:border-[#00ff66] hover:text-[#00ff66]"
          aria-label="Switch direction"
        >
          SWITCH DIRECTION
        </button>
      </div>

      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="mb-1.5 flex justify-between text-[11px] text-[#7f8d9c]">
          <span>YOU RECEIVE (EXACT AT QUOTED SLOT)</span>
          <span>{outSym}</span>
        </div>
        <div className="truncate text-2xl text-[#f2f5f9]">
          {quote ? formatUnits(quote.outAmount, outDec) : <span className="text-[#3a4654]">0.0</span>}
        </div>
      </div>

      {dirBlocked && guard && guard.gapBps !== null && (
        <div className="border border-[#ffb000]/60 bg-[#ffb000]/10 p-2.5 text-[#ffd27a]" role="status">
          {quoteToBase ? "Buys" : "Sells"} are paused: the pool price is {bpsToPct(Math.abs(guard.gapBps))}{" "}
          {guard.gapBps < 0 ? "below" : "above"} the market oracle, more than the 9% breaker. The keeper moves the pool
          toward the market in small steps (about 2.5% every 30 s); {quoteToBase ? "selling" : "buying"} still works.
        </div>
      )}
      {result.kind === "invalid" && <div className="text-[#ffb000]">{result.message}</div>}
      {result.kind === "error" && (
        <div className="border border-[#ff3b5c]/60 bg-[#ff3b5c]/10 p-2.5 text-[#ff8fa3]">{errorText(result.error)}</div>
      )}

      <div className="space-y-1.5 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
        <Row label="Fee" value={quote ? `${bpsToPct(quote.feeBps)} (${formatUnits(quote.feeAmount, inDec)} ${inSym})` : "-"} />
        <Row
          label={quoteToBase ? "Set aside for buyback (30% of fee)" : "Burned (30% of fee)"}
          value={quote ? `${formatUnits(quote.burnAmount, inDec)} ${inSym}` : "-"}
        />
        <Row
          label={`Minimum received (${bpsToPct(slippageBps)} slippage)`}
          value={minOut !== null ? `${formatUnits(minOut, outDec)} ${outSym}` : "-"}
        />
        <Row label="Quoted at slot" value={state.slot !== null ? state.slot.toString() : "-"} />
      </div>

      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        <span className="text-[#7f8d9c]">SLIPPAGE</span>
        {SLIPPAGE_PRESETS.map((b) => (
          <button
            key={b}
            type="button"
            onClick={() => {
              props.setSlippageBps(b);
              setCustomSlip("");
            }}
            className={`border px-2 py-0.5 ${
              slippageBps === b && !customSlip
                ? "border-[#00ff66] text-[#00ff66]"
                : "border-[#1e2630] text-[#7f8d9c] hover:text-[#e4ebf1]"
            }`}
          >
            {bpsToPct(b)}
          </button>
        ))}
        <input
          inputMode="decimal"
          placeholder="custom %"
          value={customSlip}
          onChange={(e) => {
            const t = e.target.value.replace(",", ".");
            setCustomSlip(t);
            const pct = Number(t);
            if (t && Number.isFinite(pct) && pct >= 0 && pct <= 50) props.setSlippageBps(Math.round(pct * 100));
          }}
          className="w-24 border border-[#1e2630] bg-[#050607] px-2 py-0.5 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
          aria-label="Custom slippage percent"
        />
      </div>

      <div className="flex flex-col gap-3">
        {!IS_PREVIEW && <WalletMultiButton />}
        <button
          type="button"
          disabled={!canSwap}
          onClick={() => void onSwap()}
          className="w-full bg-[#00ff66] py-3 text-[12px] font-bold tracking-[0.14em] text-black hover:bg-[#33ff88] disabled:cursor-not-allowed disabled:opacity-30"
        >
          {IS_PREVIEW
            ? "SWAPS DISABLED IN PREVIEW"
            : dirBlocked
              ? `${quoteToBase ? "BUYS" : "SELLS"} PAUSED: POOL RE-PEGGING`
              : busy
              ? "SWAPPING..."
              : !connected
                ? "CONNECT A WALLET TO SWAP"
                : `SWAP ${inSym} FOR ${outSym}`}
        </button>
        {solWrapNote && !IS_PREVIEW && <div className="text-[10px] leading-relaxed text-[#7f8d9c]">{solWrapNote}</div>}
      </div>

      {state.error && (
        <div className="border border-[#ff3b5c]/60 bg-[#ff3b5c]/10 p-2.5 text-[#ff8fa3]">{state.error}</div>
      )}
      {txStatus && (
        <div
          className={`break-all border p-2.5 ${
            txStatus.ok ? "border-[#00ff66]/50 text-[#7dffb0]" : "border-[#ff3b5c]/60 bg-[#ff3b5c]/10 text-[#ff8fa3]"
          }`}
        >
          {txStatus.text}{" "}
          {txStatus.sig && (
            <a href={explorerTx(txStatus.sig)} target="_blank" rel="noreferrer" className="underline">
              View transaction
            </a>
          )}
        </div>
      )}
    </section>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-3">
      <span className="text-[#7f8d9c]">{label}</span>
      <span className="text-right text-[#e4ebf1]">{value}</span>
    </div>
  );
}
