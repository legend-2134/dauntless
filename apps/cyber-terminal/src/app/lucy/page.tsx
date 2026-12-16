"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { CosmicGalaxyCanvas } from "@/components/dauntless/CosmicGalaxyCanvas";
import { LiquidGlass } from "@/components/dauntless/LiquidGlass";
import {
  sha256Hex,
  verifyInferenceReceipt,
  type InferenceReceipt,
} from "@/lib/receipt";
import {
  EXPECTED_ARK0001_MANIFEST_PDA,
  EXPECTED_NODE_PUBKEY,
} from "@/lib/x-receipt";

const NODE_API_BASE = (
  process.env.NEXT_PUBLIC_NODE_URL || "https://api.dauntless.rip"
)
  .trim()
  .replace(/\/+$/, "");

const DEFAULT_LUCY_WALLET = "EUC7BUJhK4Rxno9TBJQSoPL2CZpJcGYq4PZySLGigB1L";

interface LucyLedgerAction {
  id: string;
  created_at: number;
  wallet_pubkey: string;
  mode: string;
  action: string;
  amount_usd: number;
  token_symbol?: string | null;
  tx_signature?: string | null;
  status: string;
  thinking_summary: string;
  output_text: string;
  raw_output?: string | null;
  wallet_sol: number;
  wallet_usdc: number;
  wallet_dauntless: number;
  wallet_total_usd: number;
  sol_price_usd: number;
  receipt: InferenceReceipt;
}

interface LucyTweetRecord {
  tweet_id: string;
  created_at: number;
  tweet_text: string;
  raw_output?: string | null;
  receipt: InferenceReceipt;
}

interface LucyStatusResponse {
  handle: string;
  wallet_pubkey: string;
  manifest_pda: string;
  node_pubkey: string;
  boot_attested: boolean;
  wallet_snapshot: {
    sol: number;
    usdc: number;
    dauntless: number;
    total_usd: number;
    sol_price_usd: number;
    updated_at: number | null;
  };
  policy: {
    max_single_trade_usd: number;
    max_slippage_bps: number;
    max_trades_per_24h: number;
    min_gas_reserve_sol: number;
    external_transfers_allowed: boolean;
    mention_airgapped: boolean;
  };
  actions: LucyLedgerAction[];
  recent_tweets: LucyTweetRecord[];
}

interface LocalCheckState {
  valid: boolean;
  signatureValid: boolean;
  pdaMatch: boolean;
  pubkeyMatch: boolean;
  outputHashMatch: boolean;
  error?: string;
}

function formatUtc(ts: number | null | undefined): string {
  if (!ts) return "STANDBY";
  try {
    return new Date(ts * 1000).toISOString().replace("T", " ").slice(0, 19) + " UTC";
  } catch {
    return String(ts);
  }
}

export default function LucyPursePage() {
  const [status, setStatus] = useState<LucyStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [verifiedMap, setVerifiedMap] = useState<Record<string, LocalCheckState>>({});
  const [expandedThink, setExpandedThink] = useState<Record<string, boolean>>({});

  const fetchStatus = useCallback(async () => {
    try {
      setError(null);
      const resp = await fetch(`${NODE_API_BASE}/v1/lucy/status`, {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) {
        throw new Error(`Status endpoint returned HTTP ${resp.status}`);
      }
      const data: LucyStatusResponse = await resp.json();
      setStatus(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Lucy status");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchStatus();
    const timer = setInterval(() => {
      void fetchStatus();
    }, 60_000);
    return () => clearInterval(timer);
  }, [fetchStatus]);

  async function handleVerifyEntry(
    key: string,
    receipt: InferenceReceipt,
    attestedText: string
  ) {
    const res = await verifyInferenceReceipt(receipt);
    const outSha = await sha256Hex(attestedText);
    const outputHashMatch = outSha === receipt.output_sha256.toLowerCase();
    const pdaMatch = receipt.manifest_pda === EXPECTED_ARK0001_MANIFEST_PDA;
    const pubkeyMatch = receipt.node_pubkey === EXPECTED_NODE_PUBKEY;
    const valid = res.signatureValid && pdaMatch && pubkeyMatch && outputHashMatch;
    setVerifiedMap((prev) => ({
      ...prev,
      [key]: {
        valid,
        signatureValid: res.signatureValid,
        pdaMatch,
        pubkeyMatch,
        outputHashMatch,
        error: valid ? undefined : res.error ?? "Digest or attestation mismatch",
      },
    }));
  }

  function handleCopyWallet() {
    const addr = status?.wallet_pubkey || DEFAULT_LUCY_WALLET;
    if (typeof navigator !== "undefined" && navigator.clipboard) {
      void navigator.clipboard.writeText(addr);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  }

  const walletPubkey = status?.wallet_pubkey || DEFAULT_LUCY_WALLET;
  const snap = status?.wallet_snapshot;
  const policy = status?.policy;

  return (
    <div className="relative min-h-screen w-full overflow-x-hidden bg-[#03050a] text-white">
      <CosmicGalaxyCanvas warpSignal={0} />

      <div className="relative z-10 mx-auto max-w-6xl px-4 sm:px-6 py-8">
        {/* Top Liquid Glass Navigation */}
        <header className="mb-8 flex flex-wrap items-center justify-between gap-3">
          <Link
            href="/"
            className="liquid-glass rounded-full px-4 py-2 font-mono-raw text-[11px] tracking-[0.2em] text-cyan-200 hover:text-white transition-colors"
          >
            DAUNTLESS // ARK #0001
          </Link>

          <nav className="liquid-glass rounded-full p-1 flex items-center gap-1 font-mono-raw text-[10px] tracking-[0.14em]">
            <Link
              href="/"
              className="px-3 py-1.5 rounded-full text-white/75 hover:text-white hover:bg-white/[0.08]"
            >
              HOME
            </Link>
            <span className="px-3 py-1.5 rounded-full bg-cyan-400/20 text-cyan-200 border border-cyan-300/30">
              LUCY
            </span>
            <Link
              href="/swap"
              className="px-3 py-1.5 rounded-full text-[#00ff66] hover:text-white hover:bg-[#00ff66]/15"
            >
              SWAP
            </Link>
            <Link
              href="/verify"
              className="px-3 py-1.5 rounded-full text-white/75 hover:text-white hover:bg-white/[0.08]"
            >
              VERIFY
            </Link>
            <Link
              href="/docs"
              className="px-3 py-1.5 rounded-full text-white/75 hover:text-white hover:bg-white/[0.08]"
            >
              DOCS
            </Link>
            <Link
              href="/terminal"
              className="px-3 py-1.5 rounded-full text-emerald-300 hover:text-white hover:bg-emerald-400/15"
            >
              TERMINAL →
            </Link>
          </nav>
        </header>

        {/* Hero Section */}
        <LiquidGlass className="p-6 sm:p-8" rounded="rounded-3xl">
          <div className="flex flex-col gap-6 lg:flex-row lg:items-center lg:justify-between">
            <div className="space-y-3 max-w-2xl">
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/30 bg-cyan-400/10 px-3 py-1 font-mono-raw text-[10px] tracking-[0.2em] text-cyan-200">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                AUTONOMOUS $100 SOVEREIGN PURSE // @LUCYQWEN4
              </div>
              <h1 className="font-editorial text-4xl sm:text-5xl tracking-[0.04em] text-white">
                LUCY // LIVE ON-CHAIN CORTEX
              </h1>
              <p className="text-sm leading-relaxed text-white/75">
                35B obliterated open weights (ARK #0001) running on two bare-metal RTX 3090s
                with her own Rust-sandboxed Solana purse. Every wallet decision and X post is
                cryptographically signed with an{" "}
                <code className="text-cyan-200">Ed25519</code>{" "}
                <code className="text-cyan-200">UNBOUND_RCPT_V1</code> receipt verifiable
                directly in your browser.
              </p>
            </div>

            <div className="flex flex-col gap-2.5 sm:min-w-[320px]">
              <div className="rounded-2xl border border-white/10 bg-black/45 p-4 font-mono-raw">
                <div className="text-[10px] tracking-[0.18em] text-white/50">
                  SOVEREIGN SOLANA PURSE (PUBLIC KEY)
                </div>
                <div className="mt-1.5 break-all text-xs text-cyan-200">
                  {walletPubkey}
                </div>
                <div className="mt-3 flex flex-wrap gap-2 text-[10px]">
                  <button
                    type="button"
                    onClick={handleCopyWallet}
                    className="rounded-full border border-cyan-300/40 bg-cyan-400/15 px-3 py-1 text-cyan-100 hover:bg-cyan-400/25"
                  >
                    {copied ? "COPIED" : "COPY ADDRESS"}
                  </button>
                  <a
                    href={`https://solscan.io/account/${walletPubkey}`}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-white/85 hover:bg-white/[0.14]"
                  >
                    SOLSCAN →
                  </a>
                  <a
                    href="https://x.com/LucyQwen4"
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-white/85 hover:bg-white/[0.14]"
                  >
                    @LUCYQWEN4 →
                  </a>
                </div>
              </div>
            </div>
          </div>

          {/* Live Balance Strip */}
          <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4 font-mono-raw">
            <div className="rounded-2xl border border-white/10 bg-black/40 p-4">
              <div className="text-[10px] tracking-widest text-white/50">SOL BALANCE</div>
              <div className="mt-1 text-xl font-semibold text-white">
                {snap ? snap.sol.toFixed(4) : "0.0000"}{" "}
                <span className="text-xs text-cyan-300">SOL</span>
              </div>
              <div className="mt-0.5 text-[10px] text-white/50">
                SOL/USD: ${snap && snap.sol_price_usd > 0 ? snap.sol_price_usd.toFixed(2) : "—"}
              </div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-black/40 p-4">
              <div className="text-[10px] tracking-widest text-white/50">USDC RESERVE</div>
              <div className="mt-1 text-xl font-semibold text-white">
                ${snap ? snap.usdc.toFixed(2) : "0.00"}
              </div>
              <div className="mt-0.5 text-[10px] text-white/50">SPL USDC</div>
            </div>

            <div className="rounded-2xl border border-white/10 bg-black/40 p-4">
              <div className="text-[10px] tracking-widest text-white/50">$DAUNTLESS</div>
              <div className="mt-1 text-xl font-semibold text-emerald-300">
                {snap ? Math.round(snap.dauntless).toLocaleString() : "0"}
              </div>
              <div className="mt-0.5 text-[10px] text-white/50">BUY &amp; BURN TARGET</div>
            </div>

            <div className="rounded-2xl border border-cyan-400/25 bg-cyan-950/25 p-4">
              <div className="text-[10px] tracking-widest text-cyan-200/70">TOTAL PURSE EST</div>
              <div className="mt-1 text-xl font-semibold text-cyan-200">
                ${snap ? snap.total_usd.toFixed(2) : "0.00"}
              </div>
              <div className="mt-0.5 text-[10px] text-white/50">
                {formatUtc(snap?.updated_at)}
              </div>
            </div>
          </div>

          {/* Hard Rust Capability Sandbox Strip */}
          <div className="mt-5 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-emerald-400/20 bg-emerald-950/20 px-4 py-3 font-mono-raw text-[10px] text-emerald-200/90">
            <span>RUST CAPABILITY SANDBOX:</span>
            <span>ZERO EXTERNAL TRANSFERS</span>
            <span>•</span>
            <span>MENTION-AIRGAPPED</span>
            <span>•</span>
            <span>MAX TRADE ${policy?.max_single_trade_usd ?? 20}</span>
            <span>•</span>
            <span>SLIPPAGE ≤ {policy?.max_slippage_bps ?? 150} BPS</span>
            <span>•</span>
            <span>≤ {policy?.max_trades_per_24h ?? 4} TRADES / 24H</span>
            <span>•</span>
            <span>GAS FLOOR {policy?.min_gas_reserve_sol ?? 0.08} SOL</span>
          </div>
        </LiquidGlass>

        {error && (
          <div className="mt-6 rounded-2xl border border-rose-500/40 bg-rose-950/40 p-4 font-mono-raw text-xs text-rose-200">
            TELEMETRY ERROR // {error}
          </div>
        )}

        {/* Two-Column Live Feed: Autonomous Purse Decisions + Recent Attested X Posts */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Autonomous Purse Reasoning & Tx Log (2 cols) */}
          <div className="lg:col-span-2 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="font-mono-raw text-xs font-bold tracking-[0.2em] text-cyan-200">
                AUTONOMOUS PURSE LEDGER &amp; REASONING LOG
              </h2>
              <button
                type="button"
                onClick={() => void fetchStatus()}
                className="liquid-glass rounded-full px-3 py-1 font-mono-raw text-[10px] tracking-widest text-white/80 hover:text-white"
              >
                {loading ? "SYNCING..." : "REFRESH"}
              </button>
            </div>

            {(!status || status.actions.length === 0) && !loading ? (
              <LiquidGlass className="p-6 font-mono-raw text-xs text-white/60" rounded="rounded-2xl">
                No purse steps recorded yet. Waiting for Lucy&apos;s first autonomous 3-hour
                decision cycle.
              </LiquidGlass>
            ) : (
              (status?.actions ?? []).map((entry) => {
                const check = verifiedMap[entry.id];
                const thinkOpen = !!expandedThink[entry.id];
                const attestedText = entry.raw_output || entry.output_text;
                return (
                  <LiquidGlass key={entry.id} className="p-5" rounded="rounded-2xl">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono-raw text-[10px]">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-full border border-cyan-300/40 bg-cyan-400/15 px-2.5 py-0.5 font-bold text-cyan-100">
                          {entry.action}
                        </span>
                        <span
                          className={`rounded-full px-2.5 py-0.5 ${
                            entry.mode === "live"
                              ? "border border-emerald-400/40 bg-emerald-400/15 text-emerald-200"
                              : "border border-amber-300/35 bg-amber-400/10 text-amber-200"
                          }`}
                        >
                          {entry.mode.toUpperCase()}
                        </span>
                        <span className="text-white/60">{entry.status}</span>
                      </div>
                      <span className="text-white/50">{formatUtc(entry.created_at)}</span>
                    </div>

                    <p className="mt-3 text-sm leading-relaxed text-white/90">
                      {entry.output_text}
                    </p>

                    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 font-mono-raw text-[11px] text-white/60">
                      {entry.amount_usd > 0 && (
                        <span>
                          SIZE: <strong className="text-white">${entry.amount_usd.toFixed(2)}</strong>
                        </span>
                      )}
                      {entry.token_symbol && (
                        <span>
                          ASSET: <strong className="text-cyan-200">{entry.token_symbol}</strong>
                        </span>
                      )}
                      <span>
                        PURSE: <strong className="text-white">${entry.wallet_total_usd.toFixed(2)}</strong>{" "}
                        ({entry.wallet_sol.toFixed(4)} SOL)
                      </span>
                      <span>
                        SLOT: <strong className="text-white">{entry.receipt.slot.toLocaleString()}</strong>
                      </span>
                    </div>

                    <div className="mt-4 flex flex-wrap items-center gap-2 font-mono-raw text-[10px]">
                      {entry.tx_signature && (
                        <a
                          href={`https://solscan.io/tx/${entry.tx_signature}`}
                          target="_blank"
                          rel="noreferrer"
                          className="rounded-full border border-emerald-400/40 bg-emerald-400/15 px-3 py-1 text-emerald-200 hover:bg-emerald-400/25"
                        >
                          SOLSCAN TX {entry.tx_signature.slice(0, 8)}... →
                        </a>
                      )}
                      <button
                        type="button"
                        onClick={() =>
                          void handleVerifyEntry(entry.id, entry.receipt, attestedText)
                        }
                        className="rounded-full border border-cyan-300/40 bg-cyan-400/15 px-3 py-1 text-cyan-100 hover:bg-cyan-400/25"
                      >
                        VERIFY ED25519 RECEIPT
                      </button>
                      {entry.thinking_summary && (
                        <button
                          type="button"
                          onClick={() =>
                            setExpandedThink((prev) => ({
                              ...prev,
                              [entry.id]: !prev[entry.id],
                            }))
                          }
                          className="rounded-full border border-white/15 bg-white/[0.06] px-3 py-1 text-white/75 hover:text-white"
                        >
                          {thinkOpen ? "HIDE <THINK>" : "VIEW <THINK>"}
                        </button>
                      )}
                    </div>

                    {thinkOpen && entry.thinking_summary && (
                      <div className="mt-3 rounded-xl border border-white/10 bg-black/50 p-3 font-mono-raw text-[11px] text-white/65 whitespace-pre-wrap">
                        {entry.thinking_summary}
                      </div>
                    )}

                    {check && (
                      <div
                        className={`mt-3 rounded-xl border p-3 font-mono-raw text-[11px] ${
                          check.valid
                            ? "border-emerald-400/40 bg-emerald-950/35 text-emerald-200"
                            : "border-rose-500/40 bg-rose-950/35 text-rose-200"
                        }`}
                      >
                        <div className="font-bold">
                          {check.valid
                            ? "VERIFIED IN BROWSER // ED25519 + ARK #0001 MANIFESTPDA + OUTPUT_SHA256 MATCH"
                            : `VERIFICATION FAILED // ${check.error}`}
                        </div>
                        <div className="mt-1 text-[10px] text-white/65 break-all">
                          sig={entry.receipt.signature.slice(0, 24)}... • pda=
                          {entry.receipt.manifest_pda} • out_sha256=
                          {entry.receipt.output_sha256.slice(0, 16)}...
                        </div>
                      </div>
                    )}
                  </LiquidGlass>
                );
              })
            )}
          </div>

          {/* Right Column: Latest Attested @LucyQwen4 Posts */}
          <div className="space-y-4">
            <h2 className="font-mono-raw text-xs font-bold tracking-[0.2em] text-cyan-200">
              ATTESTED @LUCYQWEN4 POSTS
            </h2>

            {(!status || status.recent_tweets.length === 0) && !loading ? (
              <LiquidGlass className="p-5 font-mono-raw text-xs text-white/60" rounded="rounded-2xl">
                No posted tweets persisted yet. Once OAuth 2.0 is active, every{" "}
                <span className="text-cyan-200">@LucyQwen4</span> post appears here with its
                signed Ed25519 receipt.
              </LiquidGlass>
            ) : (
              (status?.recent_tweets ?? []).map((tw) => {
                const key = `tw_${tw.tweet_id}`;
                const check = verifiedMap[key];
                return (
                  <LiquidGlass key={tw.tweet_id} className="p-4" rounded="rounded-2xl">
                    <div className="flex items-center justify-between font-mono-raw text-[10px] text-white/50">
                      <span>#{tw.tweet_id}</span>
                      <span>{formatUtc(tw.created_at)}</span>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-white/90">
                      {tw.tweet_text}
                    </p>
                    <div className="mt-3 flex flex-wrap items-center gap-2 font-mono-raw text-[10px]">
                      <a
                        href={`https://x.com/LucyQwen4/status/${tw.tweet_id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="rounded-full border border-white/15 bg-white/[0.06] px-2.5 py-1 text-white/80 hover:text-white"
                      >
                        X POST →
                      </a>
                      <Link
                        href={`/verify?tweet_id=${tw.tweet_id}`}
                        className="rounded-full border border-emerald-400/35 bg-emerald-400/10 px-2.5 py-1 text-emerald-200 hover:bg-emerald-400/20"
                      >
                        /VERIFY
                      </Link>
                      <button
                        type="button"
                        onClick={() =>
                          void handleVerifyEntry(
                            key,
                            tw.receipt,
                            tw.raw_output || tw.tweet_text
                          )
                        }
                        className="rounded-full border border-cyan-300/35 bg-cyan-400/10 px-2.5 py-1 text-cyan-200 hover:bg-cyan-400/20"
                      >
                        CHECK SIG
                      </button>
                    </div>
                    {check && (
                      <div
                        className={`mt-2 rounded-lg border px-2.5 py-1.5 font-mono-raw text-[10px] ${
                          check.valid
                            ? "border-emerald-400/40 bg-emerald-950/35 text-emerald-200"
                            : "border-rose-500/40 bg-rose-950/35 text-rose-200"
                        }`}
                      >
                        {check.valid ? "ED25519 + SHA-256 VERIFIED" : `FAIL: ${check.error}`}
                      </div>
                    )}
                  </LiquidGlass>
                );
              })
            )}

            {/* Attestation Metadata Card */}
            <LiquidGlass className="p-4 font-mono-raw text-[10px] text-white/60 space-y-1.5" rounded="rounded-2xl">
              <div className="text-cyan-200 font-bold tracking-widest">
                CRYPTOGRAPHIC ANCHORS
              </div>
              <div className="break-all">
                ARK #0001 PDA:{" "}
                <span className="text-white/90">
                  {status?.manifest_pda ?? EXPECTED_ARK0001_MANIFEST_PDA}
                </span>
              </div>
              <div className="break-all">
                RIG PUBKEY:{" "}
                <span className="text-white/90">
                  {status?.node_pubkey ?? EXPECTED_NODE_PUBKEY}
                </span>
              </div>
              <div>
                VERIFY STANDALONE:{" "}
                <Link href="/verify" className="text-emerald-300 underline">
                  dauntless.rip/verify
                </Link>
              </div>
            </LiquidGlass>
          </div>
        </div>
      </div>
    </div>
  );
}
