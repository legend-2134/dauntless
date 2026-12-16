"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { TelemetryBar } from "@/components/TelemetryBar";
import { AgentConsole } from "@/components/terminal/AgentConsole";
import {
  SovereigntyDrawer,
  type HolderAuthHeaders,
} from "@/components/terminal/SovereigntyDrawer";
import {
  DEFAULT_NODE_URL,
  FALLBACK_TELEMETRY,
  type TelemetryData,
} from "@/lib/types";

export default function TerminalPage() {
  const [nodeUrl, setNodeUrl] = useState(DEFAULT_NODE_URL);
  const [telemetry, setTelemetry] = useState<TelemetryData>(FALLBACK_TELEMETRY);
  const [liveConnected, setLiveConnected] = useState(false);
  const [freeRemaining, setFreeRemaining] = useState(5);
  const [holderAuth, setHolderAuth] = useState<HolderAuthHeaders | null>(null);
  const [x402Signature, setX402Signature] = useState("");
  const [sessionId] = useState(
    () => `web-${Math.random().toString(16).slice(2, 10)}`
  );

  useEffect(() => {
    let active = true;
    fetch(`${nodeUrl.replace(/\/$/, "")}/v1/telemetry`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data: TelemetryData) => {
        if (active) {
          setTelemetry(data);
          setLiveConnected(true);
        }
      })
      .catch(() => {
        if (active) setLiveConnected(false);
      });
    return () => {
      active = false;
    };
  }, [nodeUrl]);

  return (
    <div className="flex min-h-screen flex-col">
      <TelemetryBar telemetry={telemetry} liveConnected={liveConnected} />

      <div className="border-b border-[#1e2630] bg-[#050607] px-4 py-1.5 text-[11px] text-[#7f8d9c]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <Link href="/" className="hover:text-[#00ff66]">
              ← HOME
            </Link>
            <Link href="/onchain" className="hover:text-[#ffb000]">
              ON-CHAIN DUAL-BRAIN
            </Link>
            <Link href="/verify" className="hover:text-[#00ff66]">
              STANDALONE VERIFIER
            </Link>
            <Link href="/swap" className="hover:text-[#00ff66]">
              SWAP
            </Link>
          </div>
          <label className="flex items-center gap-2">
            <span>NODE_URL:</span>
            <input
              type="text"
              value={nodeUrl}
              onChange={(e) => setNodeUrl(e.target.value)}
              className="w-56 border border-[#1e2630] bg-[#0b0d10] px-2 py-0.5 text-[11px] text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
          </label>
        </div>
      </div>

      <div className="mx-auto grid w-full max-w-7xl flex-1 grid-cols-1 lg:grid-cols-[1fr_340px]">
        <AgentConsole
          nodeUrl={nodeUrl}
          sessionId={sessionId}
          holderAuth={holderAuth}
          x402Signature={x402Signature}
          onFreeRemainingChange={setFreeRemaining}
        />
        <SovereigntyDrawer
          nodeUrl={nodeUrl}
          telemetry={telemetry}
          freeRemaining={freeRemaining}
          holderAuth={holderAuth}
          onHolderAuth={setHolderAuth}
          x402Signature={x402Signature}
          onX402SignatureChange={setX402Signature}
        />
      </div>
    </div>
  );
}
