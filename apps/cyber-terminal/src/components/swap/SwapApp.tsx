"use client";

// Lazily loaded body of /swap. The wallet adapter providers are mounted here, inside the
// route, so no other page ships them.

import { useMemo, useState } from "react";
import Link from "next/link";
import { ConnectionProvider, WalletProvider } from "@solana/wallet-adapter-react";
import { WalletModalProvider } from "@solana/wallet-adapter-react-ui";
import { PhantomWalletAdapter, SolflareWalletAdapter } from "@solana/wallet-adapter-wallets";
import "@solana/wallet-adapter-react-ui/styles.css";
import { PropAmmError, quoteExactIn, type SwapQuote } from "@/lib/propamm";
import { BrainTelemetry } from "./BrainTelemetry";
import { SwapCard } from "./SwapCard";
import { IS_PREVIEW, RPC_URL, clusterLabel, type QuoteAsset } from "./config";
import { parseUnits } from "./format";
import { usePropAmmState } from "./usePropAmmState";

export type QuoteResult =
  | { kind: "empty" }
  | { kind: "invalid"; message: string }
  | { kind: "error"; error: PropAmmError | Error }
  | { kind: "ok"; quote: SwapQuote };

export default function SwapApp() {
  const wallets = useMemo(() => [new PhantomWalletAdapter(), new SolflareWalletAdapter()], []);
  return (
    <ConnectionProvider endpoint={RPC_URL}>
      <WalletProvider wallets={wallets} autoConnect={false}>
        <WalletModalProvider>
          <SwapScreen />
        </WalletModalProvider>
      </WalletProvider>
    </ConnectionProvider>
  );
}

function SwapScreen() {
  const [asset, setAsset] = useState<QuoteAsset>("SOL");
  const [quoteToBase, setQuoteToBase] = useState(true);
  const [amountText, setAmountText] = useState("");
  const [slippageBps, setSlippageBps] = useState(100);
  const state = usePropAmmState(asset);
  const { pool, brain, slot } = state;

  const inDecimals = pool ? (quoteToBase ? pool.quoteDecimals : pool.baseDecimals) : 9;

  const result: QuoteResult = useMemo(() => {
    if (!pool || !brain || slot === null) return { kind: "empty" };
    if (!amountText.trim()) return { kind: "empty" };
    const raw = parseUnits(amountText, inDecimals);
    if (raw === null) return { kind: "invalid", message: `Enter a number with at most ${inDecimals} decimals.` };
    if (raw === 0n) return { kind: "empty" };
    if (raw >= 1n << 64n) return { kind: "invalid", message: "Amount does not fit in a u64." };
    try {
      return { kind: "ok", quote: quoteExactIn(pool, brain.brain, slot, raw, quoteToBase) };
    } catch (e) {
      return { kind: "error", error: e instanceof Error ? e : new Error(String(e)) };
    }
  }, [pool, brain, slot, amountText, inDecimals, quoteToBase]);

  return (
    <main className="mx-auto min-h-screen max-w-6xl px-4 py-8 font-mono-raw text-xs text-[#e4ebf1] sm:px-6">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-[#1e2630] pb-4">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-bold tracking-widest text-[#00ff66]">DAUNTLESS // PROPAMM SWAP</span>
          {IS_PREVIEW ? (
            <span className="border border-[#ffb000]/50 bg-[#ffb000]/10 px-2 py-0.5 text-[10px] font-bold tracking-wider text-[#ffb000]">
              DEVNET / PREVIEW
            </span>
          ) : (
            <span className="border border-[#00ff66]/40 bg-[#00ff66]/10 px-2 py-0.5 text-[10px] tracking-wider text-[#00ff66]">
              {clusterLabel(RPC_URL).toUpperCase()}
            </span>
          )}
        </div>
        <Link href="/" className="text-[#7f8d9c] hover:text-[#00ff66]">
          HOME
        </Link>
      </div>

      {IS_PREVIEW && (
        <div className="mb-6 border border-[#ffb000]/40 bg-[#ffb000]/5 p-3 leading-relaxed text-[#ffcf66]">
          Preview: no pool address is configured for this deployment. Quotes below run the exact
          on-chain math against a fixture pool and a synthetic test brain (synthetic_weights(11)),
          not live state. Swaps are disabled.
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
        <SwapCard
          state={state}
          asset={asset}
          setAsset={setAsset}
          quoteToBase={quoteToBase}
          setQuoteToBase={setQuoteToBase}
          amountText={amountText}
          setAmountText={setAmountText}
          slippageBps={slippageBps}
          setSlippageBps={setSlippageBps}
          result={result}
        />
        <BrainTelemetry state={state} result={result} />
      </div>

      <p className="mt-8 max-w-3xl leading-relaxed text-[#7f8d9c]">
        The fee and curve slope of every swap come from a 264,192-parameter ternary BitNet that
        runs inside the program, with an oracle staleness floor and an FX shield on top. This page computes the same integer result in your browser from the pool account,
        the active brain account and the current slot. A swap that lands in a later slot can price
        differently; the minimum output protects you.
      </p>
    </main>
  );
}
