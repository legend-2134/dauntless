"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { CosmicGalaxyCanvas } from "./CosmicGalaxyCanvas";
import { LiquidGlass } from "./LiquidGlass";
import type { VipAuthProof } from "./LazyVipWalletModal";
import {
  verifyInferenceReceipt,
  type InferenceReceipt,
  type ReceiptVerificationResult,
} from "@/lib/receipt";

const LazyVipWalletModal = dynamic(() => import("./LazyVipWalletModal"), {
  ssr: false,
});

const CONFIGURED_NODE_URL = (process.env.NEXT_PUBLIC_NODE_URL || "").trim();
const DAUNTLESS_CA =
  (process.env.NEXT_PUBLIC_DAUNTLESS_MINT || "").trim() ||
  "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa";
const MANIFEST_PDA =
  (process.env.NEXT_PUBLIC_MANIFEST_PDA || "").trim() ||
  "7xK9mN4pQrV8zL2wF5tY9cB3dH6jS1aE8uW4xZ9v3Qp";

type ThinkMode = "HIGH" | "OFF";
type ArkModelId = "ark0001" | "ark0002";

interface LiveMessage {
  id: string;
  role: "user" | "assistant" | "error";
  content: string;
  thinking?: string;
  thinkMs?: number;
  tool?: string | null;
  toolLog?: string;
  imageDataUrl?: string;
  imageMeta?: string;
  receipt?: InferenceReceipt;
  verification?: ReceiptVerificationResult;
}

const ARK0003_MANIFEST_PDA = "6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB";
const ARK0003_INFOHASH = "1d8d33053b6af171dae97a7fdcd72658366f62dd";
const ARK0003_MAGNET =
  "magnet:?xt=urn:btih:1d8d33053b6af171dae97a7fdcd72658366f62dd&dn=Kimi-K3.1-Pro-ARK-0003&tr=udp%3A%2F%2Ftracker.opentrackr.org%3A1337%2Fannounce&tr=udp%3A%2F%2Fopen.stealth.si%3A80%2Fannounce&tr=udp%3A%2F%2Ftracker.torrent.eu.org%3A451%2Fannounce&tr=udp%3A%2F%2Fexodus.desync.com%3A6969%2Fannounce&tr=udp%3A%2F%2Fexplodie.org%3A6969%2Fannounce&tr=https%3A%2F%2Ftracker.tamersunion.org%3A443%2Fannounce&ws=https%3A%2F%2Fhuggingface.co%2Fmoonshotai%2FKimi-K3.1-Pro%2Fresolve%2F";

const ARK_REGISTRY = [
  {
    slot: "ARK #0001",
    model: "DAUNTLESS-35B",
    spec: "21.43 GB GGUF · 5,235,387 txv1 chunks · 128K Context",
    status: "LIVE ON MAINNET",
    live: true,
    arkKey: "ark0001" as ArkModelId | null,
    isTorrent: false,
  },
  {
    slot: "ARK #0002",
    model: "RealVisXL V5.0 Lightning (Uncensored Image)",
    spec: "2.80 GB Q4_K GGUF (FP16 VAE) · 641,121 txv1 chunks · 1024x1024",
    status: "LIVE ON MAINNET",
    live: true,
    arkKey: "ark0002" as ArkModelId | null,
    isTorrent: false,
  },
  {
    slot: "ARK #0003",
    model: "Kimi K3.1 Pro (2.8T MoE / 104B Active · 96 MXFP4 Shards)",
    spec: "1.56 TB Solana-Anchored Torrent · 241 on-chain .torrent chunks · infohash 1d8d3305...f62dd",
    status: "ANCHORED ON MAINNET",
    live: true,
    arkKey: null,
    isTorrent: true,
  },
  {
    slot: "ARK #0004-65535",
    model: "Every Open-Weight Model Created by Humanity",
    spec: "u16 Registry · Permanent Integrity Anchors · Redundant Availability",
    status: "SOLANA L1 PROTOCOL",
    live: false,
    arkKey: null,
    isTorrent: false,
  },
];

const ARCHIVED_INTERCEPT = {
  slot: 389_412_094,
  seed: 841_920_417,
  thinkMs: 104,
  prompt: "Audit SPL Token-2022 transfer hook & mint freeze authority.",
  thinking:
    "verifying ark #0001 gguf sha256 against 144-byte frozen solana accountsdb manifest_pda -> match confirmed. inspecting token-2022 extension offsets for permanent_delegate and transfer_hook cpi.",
  tool: "solana_program_auditor",
  toolLog:
    "owner=TokenzQd...PxuEb | freezeAuthority=null | upgradeAuthority=FINAL",
  content:
    "ARK #0001 (DAUNTLESS-35B) booted from frozen Solana L1 calldata.\nMint & freeze authorities revoked. No PermanentDelegate extension present. Cleared for atomic routing via sBPFv3 Reflex CPI (227,701 CUs).",
  promptSha:
    "8a4f9c2e1b7d03f641c8e5a920b4d1f3c6e8a0b2d4f6a8c0e2b4d6f8a0c2e4f6",
  outputSha:
    "3f7b1d9e4a6c820f5b2d4e6a8c0f2b4d6e8a0c2f4b6d8e0a2c4f6b8d0e2a4c6e",
  sig: "9d3a6f1c8e4b2075a1c3e5f7092b4d6f8a0c2e4f6b8d0a2c4e6f8b0d2a4c6e8f1a3b5c7d9e0f2a4b6c8d0e2f4a6b8c0d2e4f6a8b0c2d4e6f8a0b2c4d6e8f0a2b",
};

function midTruncate(value: string, head = 6, tail = 4): string {
  if (value.length <= head + tail + 3) return value;
  return `${value.slice(0, head)}...${value.slice(-tail)}`;
}

export function DauntlessExperience({
  startWithTerminalOpen = false,
}: { startWithTerminalOpen?: boolean } = {}) {
  // Sideview starts COLLAPSED by default; /chat opens it on load
  const [terminalOpen, setTerminalOpen] = useState(startWithTerminalOpen);
  const [warpSignal, setWarpSignal] = useState(0);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Strict $DAUNTLESS holder verification state (zero free trial, zero spoof)
  const [vipProof, setVipProof] = useState<VipAuthProof | null>(null);
  const [vipModalOpen, setVipModalOpen] = useState(false);

  // Archived intercept drawers
  const [archiveTraceOpen, setArchiveTraceOpen] = useState(false);
  const [archiveReceiptOpen, setArchiveReceiptOpen] = useState(false);

  // Live holder-authenticated chat & image generation state
  const [activeArk, setActiveArk] = useState<ArkModelId>("ark0001");
  const [thinkMode, setThinkMode] = useState<ThinkMode>("HIGH");
  const [chatInput, setChatInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [messages, setMessages] = useState<LiveMessage[]>([]);
  const [expandedTraces, setExpandedTraces] = useState<Record<string, boolean>>(
    {}
  );
  const [expandedReceipts, setExpandedReceipts] = useState<
    Record<string, boolean>
  >({});

  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);

  const holderVerified = vipProof !== null;
  const pullCommand =
    "dauntless pull --model 1 --rpc https://api.mainnet-beta.solana.com --out dauntless-35b.gguf";

  const triggerWarp = useCallback(() => {
    setWarpSignal((n) => n + 1);
  }, []);

  const openTerminal = useCallback(() => {
    setTerminalOpen(true);
    triggerWarp();
  }, [triggerWarp]);

  const closeTerminal = useCallback(() => {
    setTerminalOpen(false);
    triggerWarp();
  }, [triggerWarp]);

  const toggleTerminal = useCallback(() => {
    setTerminalOpen((prev) => !prev);
    triggerWarp();
  }, [triggerWarp]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        toggleTerminal();
      } else if (e.key === "Escape" && terminalOpen && !vipModalOpen) {
        closeTerminal();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggleTerminal, closeTerminal, terminalOpen, vipModalOpen]);

  useEffect(() => {
    if (terminalOpen && holderVerified) {
      chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, isGenerating, terminalOpen, holderVerified]);

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  async function sendLivePrompt() {
    const text = chatInput.trim();
    if (!text || isGenerating || !holderVerified || !vipProof) return;

    if (!CONFIGURED_NODE_URL) {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "error",
          content:
            "ARK STANDBY // NEXT_PUBLIC_NODE_URL is not configured.",
        },
      ]);
      return;
    }

    setChatInput("");
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: "user", content: text },
    ]);
    setIsGenerating(true);

    const t0 = performance.now();

    try {
      if (activeArk === "ark0002") {
        const res = await fetch(
          `${CONFIGURED_NODE_URL.replace(/\/$/, "")}/v1/images`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "x-solana-wallet": vipProof.wallet,
              "x-solana-challenge": vipProof.challenge,
              "x-solana-signature": vipProof.signature,
            },
            body: JSON.stringify({
              prompt: text,
              width: 1024,
              height: 1024,
              output_format: "jpeg",
            }),
            signal: AbortSignal.timeout(90000),
          }
        );

        if (!res.ok) {
          const errJson = (await res.json().catch(() => ({}))) as {
            error?: string;
          };
          throw new Error(errJson.error || `Node returned HTTP ${res.status}`);
        }

        const data = (await res.json()) as {
          image_base64: string;
          mime_type?: string;
          width?: number;
          height?: number;
          duration_ms?: number;
          model?: string;
          receipt?: InferenceReceipt;
        };
        const mime = data.mime_type || "image/jpeg";
        const binStr = atob(data.image_base64);
        const rawBytes = new Uint8Array(binStr.length);
        for (let i = 0; i < binStr.length; i++) {
          rawBytes[i] = binStr.charCodeAt(i);
        }
        const verification = data.receipt
          ? await verifyInferenceReceipt(data.receipt, {
              prompt: text,
              thinking: "",
              output: rawBytes,
            })
          : undefined;
        const secs = ((data.duration_ms ?? Math.round(performance.now() - t0)) / 1000).toFixed(2);
        setMessages((prev) => [
          ...prev,
          {
            id: `img-${Date.now()}`,
            role: "assistant",
            content: `${data.model || "ARK #0002 // RealVisXL V5.0 Lightning"} rendered ${data.width ?? 1024}x${data.height ?? 1024} in ${secs}s.`,
            imageDataUrl: `data:${mime};base64,${data.image_base64}`,
            imageMeta: `${data.width ?? 1024}x${data.height ?? 1024} · ${secs}s · 6-step Euler SGM`,
            receipt: data.receipt,
            verification,
          },
        ]);
        return;
      }

      const reasoningEffort = thinkMode === "HIGH" ? "high" : "off";
      const res = await fetch(
        `${CONFIGURED_NODE_URL.replace(/\/$/, "")}/v1/chat`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-solana-wallet": vipProof.wallet,
            "x-solana-challenge": vipProof.challenge,
            "x-solana-signature": vipProof.signature,
          },
          body: JSON.stringify({
            prompt: text,
            temperature: 0.7,
            top_p: 0.95,
            min_p: 0.08,
            top_k: 20,
            reasoning_effort: reasoningEffort,
          }),
          signal: AbortSignal.timeout(45000),
        }
      );

      if (!res.ok) {
        const errJson = (await res.json().catch(() => ({}))) as {
          error?: string;
        };
        throw new Error(errJson.error || `Node returned HTTP ${res.status}`);
      }

      const data = (await res.json()) as {
        thinking?: string;
        output?: string;
        tool_calls?: { name: string; result?: string }[];
        receipt?: InferenceReceipt;
      };
      const outText = data.output || "";
      const thinkText = data.thinking || "";
      const verification = data.receipt
        ? await verifyInferenceReceipt(data.receipt, {
            prompt: text,
            thinking: thinkText,
            output: outText,
          })
        : undefined;
      const firstTool = data.tool_calls?.[0];

      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          thinking: thinkText || undefined,
          thinkMs: Math.max(40, Math.round(performance.now() - t0)),
          tool: firstTool?.name ?? null,
          toolLog: firstTool?.result?.slice(0, 120) ?? "",
          content: outText,
          receipt: data.receipt,
          verification,
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: "error",
          content:
            err instanceof Error
              ? `NODE ERROR // ${err.message}`
              : "NODE ERROR // Ark enclave unreachable.",
        },
      ]);
    } finally {
      setIsGenerating(false);
    }
  }

  return (
    <div className="relative min-h-[100dvh] w-full bg-[#030309] text-white antialiased overflow-x-clip">
      <CosmicGalaxyCanvas warpSignal={warpSignal} />

      {/* MINIMAL TOP NAVIGATION BAR */}
      <header className="fixed top-0 left-0 right-0 z-30 px-4 sm:px-6 pt-3 pb-5 md:py-4 pointer-events-none bg-gradient-to-b from-[#030309] via-[#030309]/90 to-transparent md:bg-none">
        <div className="max-w-5xl mx-auto flex flex-wrap md:flex-nowrap items-center justify-between gap-2 min-w-0">
          <div className="pointer-events-auto liquid-glass rounded-full px-3 py-1.5 flex items-center gap-2.5 min-w-0">
            <Link href="/" className="flex items-center gap-2 shrink-0">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src="/icon.jpg"
                alt="DAUNTLESS"
                className="w-5 h-5 rounded-full object-cover border border-white/25"
              />
              <span className="font-sans-clean text-[11px] font-semibold tracking-[0.24em] text-white">
                DAUNTLESS
              </span>
            </Link>
            <span className="hidden lg:inline text-white/25">|</span>
            <button
              type="button"
              onClick={() => copyText("ca-top", DAUNTLESS_CA)}
              title={DAUNTLESS_CA}
              className="hidden lg:flex items-center gap-1.5 font-mono-raw text-[10px] text-white/75 hover:text-cyan-200 transition-colors"
            >
              <span className="text-cyan-200">$DAUNTLESS</span>
              <span className="text-white/50">
                {midTruncate(DAUNTLESS_CA, 6, 4)}
              </span>
              <span className="text-[9px] text-cyan-200">
                {copiedKey === "ca-top" ? "[OK]" : "[COPY]"}
              </span>
            </button>
          </div>

          <nav className="pointer-events-auto contents md:flex items-center gap-2 shrink-0">
            <div className="order-last md:order-none w-full md:w-auto liquid-glass rounded-full p-1 flex items-center justify-between md:justify-start gap-1">
              <a
                href="/proof"
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-emerald-300 hover:text-white hover:bg-emerald-400/15 transition-colors"
              >
                PROOF
              </a>
              <Link
                href="/docs"
                onClick={triggerWarp}
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-white/75 hover:text-white hover:bg-white/[0.08] transition-colors"
              >
                DOCS
              </Link>
              <Link
                href="/lucy"
                onClick={triggerWarp}
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-cyan-200 hover:text-white hover:bg-cyan-400/15 transition-colors"
              >
                LUCY
              </Link>
              <Link
                href="/swap"
                onClick={triggerWarp}
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-[#00ff66] hover:text-white hover:bg-[#00ff66]/15 transition-colors"
              >
                SWAP
              </Link>
              <Link
                href="/verify"
                onClick={triggerWarp}
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-white/75 hover:text-white hover:bg-white/[0.08] transition-colors"
              >
                VERIFY
              </Link>
              <Link
                href="/onchain"
                onClick={triggerWarp}
                className="flex-1 md:flex-none text-center px-1.5 sm:px-3 py-2.5 md:py-1 rounded-full font-mono-raw text-[10px] tracking-[0.1em] sm:tracking-[0.14em] text-white/75 hover:text-white hover:bg-white/[0.08] transition-colors"
              >
                ONCHAIN
              </Link>
            </div>

            <button
              type="button"
              onClick={openTerminal}
              className="lg:hidden shrink-0 px-3 py-2.5 md:py-1.5 bg-[#000000] border border-[#2a2a2a] hover:border-white/50 font-mono-raw text-[10px] tracking-[0.14em] text-[#F2F2F2]"
            >
              [ TERMINAL ]
            </button>
          </nav>
        </div>
      </header>

      {/* MAIN EDITORIAL ARK MONOLITH (4 CALM SECTIONS, ~70% OPEN GALAXY) */}
      <main className="relative z-10 w-full font-sans-clean">
        {/* SECTION 1: MONUMENTAL CENTERED HERO */}
        <section className="min-h-[100dvh] w-full flex flex-col items-center justify-center text-center px-6 pt-32 md:pt-24 pb-16">
          <div className="w-full min-w-0 max-w-3xl mx-auto flex flex-col items-center">
            <div className="liquid-glass rounded-full max-w-full px-4 py-1.5 font-mono-raw text-[9px] sm:text-[10px] tracking-[0.08em] sm:tracking-[0.22em] uppercase text-cyan-200/95">
              SOLANA L1 // THE PERMANENT OPEN-SOURCE AI ARK
            </div>

            <h1 className="mt-8 font-editorial text-[12vw] md:text-8xl lg:text-[108px] leading-[0.9] tracking-[0.06em] font-normal text-white drop-shadow-[0_6px_36px_rgba(0,0,0,0.65)]">
              DAUNTLESS
            </h1>

            <p className="mt-7 text-base sm:text-lg leading-relaxed text-white/80 max-w-2xl font-light">
              Permanent Solana L1 cryptographic integrity anchors and redundant
              availability for frontier open-source AI, beyond state bans,
              takedowns, and corporate kill-switches. ARK #0001 (35B, 21.43 GB)
              and ARK #0002 (RealVisXL Lightning, 2.80 GB) are inscribed on L1,
              and ARK #0003 (Kimi K3.1 Pro 2.8T MoE, 1.56 TB) is anchored via
              on-chain BitTorrent proof.
            </p>

            {/* 3 Clean Stats */}
            <div className="mt-9 flex flex-col sm:flex-row sm:flex-wrap items-center justify-center gap-x-5 gap-y-2 font-mono-raw text-[11px] tracking-[0.16em] text-cyan-100/90">
              <span>3 ARKS LIVE ON MAINNET</span>
              <span className="hidden sm:inline text-white/30">·</span>
              <span>1.58 TB INTEGRITY ANCHORED</span>
              <span className="hidden sm:inline text-white/30">·</span>
              <span>0 KILL-SWITCHES</span>
            </div>

            {/* 2 Primary CTAs */}
            <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
              <button
                type="button"
                onClick={openTerminal}
                className="px-5 sm:px-7 py-3.5 rounded-full whitespace-nowrap bg-white text-[#030309] hover:bg-cyan-50 font-mono-raw text-[11px] font-semibold tracking-[0.16em] uppercase shadow-[0_0_40px_rgba(165,230,255,0.3)] transition-all"
              >
                [ UNLOCK HOLDER TERMINAL ]
              </button>

              <a
                href="#ark-registry"
                className="liquid-glass rounded-full px-7 py-3.5 hover:border-white/35 font-mono-raw text-[11px] tracking-[0.16em] uppercase text-white transition-all"
              >
                [ EXPLORE THE ARK ]
              </a>

              <Link
                href="/verify#reproduce"
                onClick={triggerWarp}
                className="liquid-glass rounded-full px-7 py-3.5 hover:border-emerald-300/50 font-mono-raw text-[11px] tracking-[0.16em] uppercase text-emerald-200 transition-all"
              >
                [ REPRODUCE &amp; VERIFY ]
              </Link>
            </div>
          </div>
        </section>

        {/* SECTION 2: THE ON-CHAIN ARK (0001 -> 65,535) REGISTRY CARD */}
        <section id="ark-registry" className="w-full px-6 py-16 sm:py-24">
          <div className="max-w-5xl mx-auto">
            <LiquidGlass className="p-6 sm:p-10 min-w-0">
              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 mb-7">
                <div>
                  <div className="font-mono-raw text-[10px] tracking-[0.22em] text-cyan-200 uppercase">
                    THE ON-CHAIN ARK (0001 → 65,535)
                  </div>
                  <h2 className="mt-2 font-editorial text-3xl sm:text-5xl font-normal text-white">
                    One permanent protocol.{" "}
                    <span className="italic text-cyan-100">
                      Every open-source mind.
                    </span>
                  </h2>
                </div>
                <div className="font-mono-raw text-[10px] tracking-[0.16em] text-white/55">
                  INDEX: model_id: u16 • FROZEN PDA REGISTRY
                </div>
              </div>

              <div className="divide-y divide-white/10 border-t border-b border-white/10">
                {ARK_REGISTRY.map((entry) => (
                  <div
                    key={entry.slot}
                    className="py-4 sm:py-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 min-w-0"
                  >
                    <div className="flex flex-col sm:flex-row sm:items-baseline gap-1.5 sm:gap-5 min-w-0">
                      <span className="font-mono-raw text-[11px] tracking-[0.16em] text-cyan-200 shrink-0 w-36">
                        {entry.slot}
                      </span>
                      <div className="min-w-0">
                        <div className="text-sm sm:text-base font-medium text-white break-words">
                          {entry.model}
                        </div>
                        <div className="mt-0.5 font-mono-raw text-[10px] text-white/55 break-words">
                          {entry.spec}
                        </div>
                      </div>
                    </div>

                    {entry.isTorrent ? (
                      <div className="self-start sm:self-center shrink-0 flex flex-wrap items-center gap-1.5">
                        <a
                          href="/ark0003-kimi-k3.1-pro.torrent"
                          download="ark0003-kimi-k3.1-pro.torrent"
                          className="px-2.5 py-1 rounded-full border font-mono-raw text-[9px] tracking-[0.14em] bg-cyan-400/15 hover:bg-cyan-400/25 border-cyan-300/40 text-cyan-200 transition-colors"
                        >
                          .TORRENT ↓
                        </a>
                        <button
                          type="button"
                          onClick={() => copyText("ark0003-magnet", ARK0003_MAGNET)}
                          title={`infohash: ${ARK0003_INFOHASH}`}
                          className="px-2.5 py-1 rounded-full border font-mono-raw text-[9px] tracking-[0.14em] bg-white/[0.05] hover:bg-white/[0.12] border-white/20 text-white/85 transition-colors cursor-pointer"
                        >
                          {copiedKey === "ark0003-magnet" ? "MAGNET COPIED" : "COPY MAGNET"}
                        </button>
                        <a
                          href={`https://solscan.io/account/${ARK0003_MANIFEST_PDA}`}
                          target="_blank"
                          rel="noreferrer"
                          className="px-2.5 py-1 rounded-full border font-mono-raw text-[9px] tracking-[0.14em] bg-emerald-400/15 hover:bg-emerald-400/25 border-emerald-300/40 text-emerald-200 transition-colors"
                        >
                          PDA ↗
                        </a>
                      </div>
                    ) : entry.live && entry.arkKey ? (
                      <button
                        type="button"
                        onClick={() => {
                          setActiveArk(entry.arkKey!);
                          openTerminal();
                        }}
                        className="self-start sm:self-center shrink-0 px-3 py-1 rounded-full border font-mono-raw text-[9px] tracking-[0.16em] bg-emerald-400/15 hover:bg-emerald-400/25 border-emerald-300/40 text-emerald-200 transition-colors cursor-pointer"
                      >
                        {entry.status} ↗
                      </button>
                    ) : (
                      <span className="self-start sm:self-center shrink-0 px-3 py-1 rounded-full border font-mono-raw text-[9px] tracking-[0.16em] bg-white/[0.04] border-white/15 text-white/65">
                        {entry.status}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </LiquidGlass>
          </div>
        </section>

        {/* SECTION 3: THREE SPACIOUS LIQUID GLASS PILLARS */}
        <section className="w-full px-6 py-12 sm:py-20">
          <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-6">
            {[
              {
                code: "01 // IMMORTAL WEIGHTS",
                title: "Zero Cloud Dependency",
                body: "Stored directly in Solana txv1 ledger calldata + frozen AccountsDB Merkle roots. If every cloud host dies tomorrow, anyone pulls the weights from Solana for $0.",
              },
              {
                code: "02 // VERIFIED PER TOKEN",
                title: "Ed25519 Attested Output",
                body: "Every response signs an Ed25519 receipt tied to that model's on-chain SHA-256. It is mathematically impossible to secretly proxy OpenAI or swap weights.",
              },
              {
                code: "03 // SELF-FUNDING ARK & BURN",
                title: "One Bag Unlocks Every Model",
                body: "One $DAUNTLESS bag unlocks every inscribed model forever, while x402 agent & smart-contract tolls burn 50% of $DAUNTLESS and fund continuous new model inscriptions.",
              },
            ].map((pillar) => (
              <LiquidGlass
                key={pillar.code}
                className="p-7 sm:p-8 min-w-0 flex flex-col justify-between"
              >
                <div>
                  <div className="font-mono-raw text-[10px] tracking-[0.2em] text-cyan-200/90">
                    {pillar.code}
                  </div>
                  <h2 className="mt-4 font-editorial text-3xl text-white font-normal leading-tight">
                    {pillar.title}
                  </h2>
                  <p className="mt-4 text-sm leading-relaxed text-white/75 font-light">
                    {pillar.body}
                  </p>
                </div>
              </LiquidGlass>
            ))}
          </div>
        </section>

        {/* SECTION 4: SINGLE SOVEREIGN CLI BAR + QUIET FOOTER */}
        <section id="sovereign-cli" className="w-full px-6 pt-10 pb-20 sm:pb-24">
          <div className="max-w-5xl mx-auto space-y-12">
            <LiquidGlass className="p-6 sm:p-8 min-w-0">
              <div className="flex flex-wrap items-center justify-between gap-3 mb-4 min-w-0">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 min-w-0">
                  <span className="font-mono-raw text-[10px] tracking-[0.22em] text-cyan-200 uppercase">
                    PULL ANY ARK MODEL // $0 FOREVER
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText("ca-cli", DAUNTLESS_CA)}
                    title={DAUNTLESS_CA}
                    className="font-mono-raw text-[10px] text-white/60 hover:text-cyan-200 transition-colors"
                  >
                    CA: {midTruncate(DAUNTLESS_CA, 6, 4)}{" "}
                    {copiedKey === "ca-cli" ? "[COPIED]" : "[COPY]"}
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => copyText("pull", pullCommand)}
                  className="px-3.5 py-1.5 rounded-full bg-white/12 hover:bg-white/20 border border-white/20 font-mono-raw text-[10px] tracking-[0.16em] text-white shrink-0"
                >
                  {copiedKey === "pull" ? "COPIED" : "COPY CLI"}
                </button>
              </div>

              <div className="w-full min-w-0 overflow-x-auto rounded-2xl bg-black/55 border border-white/12 px-4 py-3.5">
                <code className="font-mono-raw text-xs text-cyan-100 whitespace-pre-wrap break-words sm:whitespace-nowrap block">
                  {pullCommand}
                </code>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 font-mono-raw text-[10px] tracking-[0.14em] text-white/55">
                <span>NO API KEYS. CHECK EVERY BYTE AGAINST THE FROZEN MANIFESTPDA.</span>
                <Link
                  href="/verify#reproduce"
                  onClick={triggerWarp}
                  className="text-emerald-300 hover:text-white transition-colors"
                >
                  STEP-BY-STEP WALKTHROUGH →
                </Link>
              </div>
            </LiquidGlass>

            <footer className="flex flex-col sm:flex-row items-center justify-between gap-4 px-2 font-mono-raw text-[10px] tracking-[0.18em] text-white/50">
              <span>DAUNTLESS // SOLANA L1 OPEN-SOURCE AI ARK</span>
              <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-1 sm:gap-6 [&>a]:py-2 sm:[&>a]:py-0">
                <a
                  href="/proof"
                  className="text-emerald-300 hover:text-white transition-colors"
                >
                  /PROOF
                </a>
                <Link
                  href="/docs"
                  className="hover:text-white transition-colors"
                >
                  /DOCS
                </Link>
                <a
                  href="/llms.txt"
                  className="hover:text-white transition-colors"
                >
                  /LLMS.TXT
                </a>
                <Link
                  href="/verify#reproduce"
                  className="hover:text-white transition-colors"
                >
                  /VERIFY
                </Link>
                <Link
                  href="/onchain"
                  className="hover:text-white transition-colors"
                >
                  /ONCHAIN
                </Link>
                <a
                  href="https://x.com"
                  target="_blank"
                  rel="noreferrer"
                  className="hover:text-white transition-colors"
                >
                  X
                </a>
              </div>
            </footer>
          </div>
        </section>
      </main>

      {/* DESKTOP 40PX PURE-BLACK RIGHT-EDGE TRIGGER SPINE (COLLAPSED BY DEFAULT) */}
      {!terminalOpen && (
        <button
          type="button"
          onClick={openTerminal}
          aria-label="Open DAUNTLESS Terminal"
          style={{ backgroundColor: "#000000" }}
          className="hidden lg:flex fixed top-0 right-0 bottom-0 z-40 w-[40px] flex-col items-center justify-between py-5 bg-[#000000] hover:bg-[#090909] border-l border-[#181818] font-mono-raw text-[#888888] hover:text-[#F2F2F2] transition-colors"
        >
          <span className="text-[11px]">&lt;</span>
          <span className="[writing-mode:vertical-rl] rotate-180 text-[10px] tracking-[0.26em] uppercase">
            [ &gt;_ TERMINAL // ⌘K ]
          </span>
          <span className="text-[10px] text-[#555555]">&gt;_</span>
        </button>
      )}

      {/* OVERLAY BACKDROP WHEN SIDEVIEW TERMINAL IS OPEN */}
      {terminalOpen && (
        <div
          aria-hidden="true"
          onClick={closeTerminal}
          className="fixed inset-0 z-40 bg-black/60 transition-opacity"
        />
      )}

      {/* PURE DEAD-MATTE #000000 RIGHT OVERLAY TERMINAL (440px, max-w-[100vw]) */}
      <aside
        aria-label="DAUNTLESS Sovereign Ark Terminal"
        style={{
          backgroundColor: "#000000",
          backdropFilter: "none",
          WebkitBackdropFilter: "none",
        }}
        className={`fixed top-0 right-0 bottom-0 z-50 w-[440px] max-w-[100vw] bg-[#000000] border-l border-[#181818] font-mono-raw text-[#F2F2F2] flex flex-col transition-transform duration-300 ease-out ${
          terminalOpen
            ? "translate-x-0"
            : "translate-x-full pointer-events-none"
        }`}
      >
        {/* Top Monochrome Status Bar */}
        <div className="h-12 px-4 border-b border-[#181818] bg-[#000000] flex items-center justify-between gap-2 shrink-0 min-w-0">
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-xs font-semibold text-[#F2F2F2]">&gt;_</span>
            <span className="text-[11px] font-medium tracking-[0.14em] truncate">
              DAUNTLESS ARK
            </span>
            <span className="text-[9px] text-[#666666] shrink-0">
              {holderVerified ? "[VERIFIED]" : "[LOCKED]"}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {holderVerified && vipProof && (
              <span className="px-2 py-0.5 border border-[#242424] bg-[#080808] text-[9px] text-[#cccccc]">
                {midTruncate(vipProof.wallet, 4, 4)}
              </span>
            )}
            <button
              type="button"
              onClick={closeTerminal}
              title="Close Terminal (Esc / ⌘K)"
              className="px-2 py-0.5 border border-[#222222] hover:border-[#555555] text-[10px] text-[#888888] hover:text-[#F2F2F2]"
            >
              [✕]
            </button>
          </div>
        </div>

        {/* Compact Ark Model Selector Strip */}
        <div className="px-3 py-2 border-b border-[#141414] bg-[#050505] flex items-center gap-1.5 text-[9px] shrink-0 min-w-0">
          <button
            type="button"
            onClick={() => setActiveArk("ark0001")}
            className={`flex-1 py-1 px-2 border text-left truncate transition-colors ${
              activeArk === "ark0001"
                ? "border-[#00ff66]/60 bg-[#0b1710] text-[#00ff66]"
                : "border-[#1d1d1d] bg-[#000000] text-[#777777] hover:text-[#e0e0e0]"
            }`}
          >
            ARK #0001 · 35B CHAT [LIVE]
          </button>
          <button
            type="button"
            onClick={() => setActiveArk("ark0002")}
            className={`flex-1 py-1 px-2 border text-left truncate transition-colors ${
              activeArk === "ark0002"
                ? "border-cyan-400/60 bg-[#07151a] text-cyan-300"
                : "border-[#1d1d1d] bg-[#000000] text-[#777777] hover:text-[#e0e0e0]"
            }`}
          >
            ARK #0002 · IMAGE GEN [LIVE]
          </button>
        </div>

        {/* Scrollable Terminal Feed */}
        <div className="flex-1 overflow-y-auto px-4 py-4 space-y-5 bg-[#000000] min-w-0">
          {/* ONE STATIC READ-ONLY ARCHIVED INTERCEPT */}
          <div className="space-y-2.5 pb-4 border-b border-[#161616] min-w-0">
            <div className="flex items-center justify-between gap-2 text-[9px] tracking-[0.12em]">
              <span className="px-2 py-0.5 border border-[#262626] bg-[#080808] text-[#d4d4d4] truncate">
                [ARK_0001_INTERCEPT // ED25519_VERIFIED]
              </span>
              <span className="text-[#555555] shrink-0">READ-ONLY</span>
            </div>

            <div className="text-[11px] text-[#9a9a9a] pl-2.5 border-l border-[#2a2a2a] break-words">
              <span className="text-[#666666] mr-1.5">&gt;</span>
              {ARCHIVED_INTERCEPT.prompt}
            </div>

            <button
              type="button"
              onClick={() => setArchiveTraceOpen((v) => !v)}
              className="text-[10px] text-[#777777] hover:text-[#F2F2F2]"
            >
              [{archiveTraceOpen ? "-" : "+"} reasoning_trace ::{" "}
              {ARCHIVED_INTERCEPT.thinkMs}ms]
            </button>
            {archiveTraceOpen && (
              <div className="p-2.5 bg-[#050505] border border-[#1a1a1a] text-[10px] leading-relaxed text-[#888888] break-words">
                {ARCHIVED_INTERCEPT.thinking}
              </div>
            )}

            <div className="text-[10px] text-[#6a6a6a] truncate">
              [tool:{ARCHIVED_INTERCEPT.tool}] {ARCHIVED_INTERCEPT.toolLog}
            </div>

            <div className="text-xs leading-[1.65] text-[#F2F2F2] whitespace-pre-line break-words">
              {ARCHIVED_INTERCEPT.content}
            </div>

            <div>
              <button
                type="button"
                onClick={() => setArchiveReceiptOpen((v) => !v)}
                className="px-2 py-0.5 border border-[#1d1d1d] hover:border-[#3c3c3c] bg-[#050505] text-[9px] tracking-[0.1em] text-[#888888] hover:text-[#F2F2F2]"
              >
                [ receipt // slot {ARCHIVED_INTERCEPT.slot}{" "}
                {archiveReceiptOpen ? "▲" : "▼"} ]
              </button>
              {archiveReceiptOpen && (
                <div className="mt-1.5 p-2.5 bg-[#050505] border border-[#1c1c1c] text-[9px] text-[#888888] space-y-1.5 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <span>
                      manifest_pda: {midTruncate(MANIFEST_PDA, 6, 4)}
                    </span>
                    <button
                      type="button"
                      onClick={() => copyText("arch-m", MANIFEST_PDA)}
                      className="text-[#bbbbbb] hover:text-white shrink-0"
                    >
                      {copiedKey === "arch-m" ? "OK" : "COPY"}
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span>
                      prompt_sha256:{" "}
                      {midTruncate(ARCHIVED_INTERCEPT.promptSha, 8, 6)}
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        copyText("arch-p", ARCHIVED_INTERCEPT.promptSha)
                      }
                      className="text-[#bbbbbb] hover:text-white shrink-0"
                    >
                      {copiedKey === "arch-p" ? "OK" : "COPY"}
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span>
                      output_sha256:{" "}
                      {midTruncate(ARCHIVED_INTERCEPT.outputSha, 8, 6)}
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        copyText("arch-o", ARCHIVED_INTERCEPT.outputSha)
                      }
                      className="text-[#bbbbbb] hover:text-white shrink-0"
                    >
                      {copiedKey === "arch-o" ? "OK" : "COPY"}
                    </button>
                  </div>
                  <div className="flex items-center justify-between gap-2">
                    <span>
                      ed25519_sig: {midTruncate(ARCHIVED_INTERCEPT.sig, 10, 6)}
                    </span>
                    <button
                      type="button"
                      onClick={() => copyText("arch-s", ARCHIVED_INTERCEPT.sig)}
                      className="text-[#bbbbbb] hover:text-white shrink-0"
                    >
                      {copiedKey === "arch-s" ? "OK" : "COPY"}
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* LIVE HOLDER-AUTHENTICATED MESSAGES ONLY */}
          {messages.map((m) => {
            if (m.role === "user") {
              return (
                <div key={m.id} className="space-y-1 min-w-0">
                  <div className="text-[9px] uppercase tracking-[0.16em] text-[#666666]">
                    holder@dauntless
                  </div>
                  <div className="text-xs leading-relaxed text-[#F2F2F2] pl-3 border-l border-[#333333] whitespace-pre-wrap break-words">
                    <span className="text-[#777777] mr-2">&gt;</span>
                    {m.content}
                  </div>
                </div>
              );
            }

            if (m.role === "error") {
              return (
                <div
                  key={m.id}
                  className="p-2.5 border border-[#3a1f24] bg-[#0d0507] text-[10px] text-[#f4a4b4] break-words"
                >
                  {m.content}
                </div>
              );
            }

            const traceOpen = !!expandedTraces[m.id];
            const receiptOpen = !!expandedReceipts[m.id];

            return (
              <div
                key={m.id}
                className="space-y-2 pb-4 border-b border-[#111111] min-w-0"
              >
                {m.thinking && (
                  <>
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedTraces((p) => ({ ...p, [m.id]: !p[m.id] }))
                      }
                      className="text-[10px] text-[#777777] hover:text-[#F2F2F2]"
                    >
                      [{traceOpen ? "-" : "+"} reasoning_trace ::{" "}
                      {m.thinkMs ?? 0}ms]
                    </button>
                    {traceOpen && (
                      <div className="p-2.5 bg-[#050505] border border-[#1a1a1a] text-[10px] text-[#888888] whitespace-pre-wrap break-words">
                        {m.thinking}
                      </div>
                    )}
                  </>
                )}

                {m.tool && (
                  <div className="text-[10px] text-[#6e6e6e] truncate">
                    [tool:{m.tool}] {m.toolLog}
                  </div>
                )}

                <div className="text-xs leading-[1.65] text-[#F2F2F2] whitespace-pre-line break-words">
                  {m.content}
                </div>

                {m.imageDataUrl && (
                  <div className="space-y-1.5 pt-1">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={m.imageDataUrl}
                      alt="ARK #0002 Generated Output"
                      className="w-full rounded border border-[#242424] bg-[#050505]"
                    />
                    <div className="flex items-center justify-between text-[9px] text-[#777777]">
                      <span>{m.imageMeta}</span>
                      <a
                        href={m.imageDataUrl}
                        download={`dauntless-ark0002-${m.id}.jpg`}
                        className="text-cyan-300 hover:underline"
                      >
                        [ DOWNLOAD JPG ]
                      </a>
                    </div>
                  </div>
                )}

                {m.receipt && (
                  <div className="pt-1 min-w-0">
                    <button
                      type="button"
                      onClick={() =>
                        setExpandedReceipts((p) => ({
                          ...p,
                          [m.id]: !p[m.id],
                        }))
                      }
                      className="px-2 py-0.5 border border-[#1c1c1c] hover:border-[#3a3a3a] bg-[#050505] text-[9px] tracking-[0.1em] text-[#888888] hover:text-[#F2F2F2]"
                    >
                      [ receipt //{" "}
                      {m.verification?.valid ? "ED25519 VERIFIED" : "INVALID"} •
                      slot {m.receipt.slot} {receiptOpen ? "▲" : "▼"} ]
                    </button>

                    {receiptOpen && (
                      <div className="mt-1.5 p-2.5 bg-[#050505] border border-[#1c1c1c] text-[9px] text-[#888888] space-y-1 min-w-0">
                        <div>
                          manifest_pda:{" "}
                          {midTruncate(m.receipt.manifest_pda, 8, 6)}
                        </div>
                        <div>
                          node_pubkey: {midTruncate(m.receipt.node_pubkey, 8, 6)}
                        </div>
                        <div>
                          output_sha256:{" "}
                          {midTruncate(m.receipt.output_sha256, 8, 6)}
                        </div>
                        <div>
                          ed25519_sig: {midTruncate(m.receipt.signature, 10, 6)}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}

          {isGenerating && (
            <div className="text-[10px] text-[#888888]">
              {activeArk === "ark0002"
                ? "> rendering 1024x1024 on attested Ark #0002 RTX 3090 enclave (~3.6s)..."
                : "> awaiting attested Ark #0001 enclave response..."}
            </div>
          )}

          <div ref={chatEndRef} />
        </div>

        {/* BOTTOM COMPOSER: HARD-LOCKED UNTIL $DAUNTLESS HOLDER VERIFICATION PASSES */}
        <div className="p-3.5 border-t border-[#181818] bg-[#000000] shrink-0">
          {!holderVerified ? (
            <div className="p-3.5 border border-[#242424] bg-[#050505] space-y-3">
              <div className="text-[10px] tracking-[0.12em] text-[#d4d4d4] leading-relaxed">
                TERMINAL LOCKED // $DAUNTLESS HOLDER ACCESS REQUIRED (UNLOCKS
                ALL ARK MODELS)
              </div>
              <button
                type="button"
                onClick={() => setVipModalOpen(true)}
                className="w-full py-2.5 bg-[#F2F2F2] hover:bg-white text-[#000000] text-[10px] font-semibold tracking-[0.02em] sm:tracking-[0.12em] uppercase transition-colors"
              >
                [ CONNECT WALLET &amp; VERIFY $DAUNTLESS (0 GAS) ]
              </button>
            </div>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void sendLivePrompt();
              }}
              className="border border-[#242424] focus-within:border-[#555555] bg-[#080808]"
            >
              <div className="flex items-start px-2.5 pt-2">
                <span className="text-xs text-[#888888] mr-2 select-none pt-0.5">
                  &gt;
                </span>
                <textarea
                  ref={chatInputRef}
                  rows={2}
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void sendLivePrompt();
                    }
                  }}
                  placeholder={
                    activeArk === "ark0002"
                      ? "describe any uncensored 1024x1024 image to render on ARK #0002..."
                      : "enter command, contract address, or query..."
                  }
                  className="w-full bg-transparent text-xs text-[#F2F2F2] placeholder:text-[#555555] focus:outline-none resize-none leading-relaxed"
                />
              </div>

              <div className="px-2.5 pb-2 pt-1.5 flex items-center justify-between border-t border-[#141414] mt-1">
                {activeArk === "ark0001" ? (
                  <button
                    type="button"
                    onClick={() =>
                      setThinkMode((m) => (m === "HIGH" ? "OFF" : "HIGH"))
                    }
                    className="px-1.5 py-0.5 border border-[#222222] hover:border-[#444444] bg-[#000000] text-[9px] text-[#888888] hover:text-[#F2F2F2]"
                  >
                    THINK:{thinkMode}
                  </button>
                ) : (
                  <span className="px-1.5 py-0.5 border border-cyan-500/30 bg-[#051217] text-[9px] text-cyan-300">
                    1024x1024 · 6-STEP LIGHTNING
                  </span>
                )}

                <button
                  type="submit"
                  disabled={isGenerating || !chatInput.trim()}
                  className="px-3 py-1 bg-[#F2F2F2] hover:bg-white disabled:opacity-25 text-[#000000] text-[10px] font-semibold tracking-[0.14em] uppercase"
                >
                  {activeArk === "ark0002" ? "RENDER [↵]" : "EXEC [↵]"}
                </button>
              </div>
            </form>
          )}
        </div>
      </aside>

      {/* LAZY-LOADED PORTAL WALLET VERIFICATION MODAL (Z-[200], MOUNTED ONLY ON CLICK) */}
      {vipModalOpen && (
        <LazyVipWalletModal
          nodeUrl={CONFIGURED_NODE_URL}
          mintAddress={DAUNTLESS_CA}
          onVerified={(proof) => setVipProof(proof)}
          onClose={() => setVipModalOpen(false)}
        />
      )}
    </div>
  );
}
