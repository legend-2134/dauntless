"use client";

import type { TelemetryData } from "@/lib/types";

interface Props {
  telemetry: TelemetryData;
  liveConnected: boolean;
}

function shortHex(v: string, keep = 8): string {
  if (v.length <= keep * 2 + 2) return v;
  return `${v.slice(0, keep)}…${v.slice(-keep)}`;
}

export function TelemetryBar({ telemetry, liveConnected }: Props) {
  return (
    <header className="border-b border-[#1e2630] bg-[#0b0d10] px-4 py-2.5 text-xs">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <span className="font-bold tracking-widest text-[#00ff66]">
            UNBOUND-L1 // 35B-A3B
          </span>
          <span
            className={`border px-1.5 py-0.5 text-[10px] font-bold tracking-wider ${
              telemetry.manifest.frozen
                ? "border-[#00ff66]/50 bg-[#00ff66]/10 text-[#00ff66]"
                : "border-[#ff3b5c]/60 bg-[#ff3b5c]/10 text-[#ff3b5c]"
            }`}
          >
            {telemetry.manifest.frozen ? "PDA FROZEN" : "UNFROZEN"}
          </span>
          <span
            className={`border px-1.5 py-0.5 text-[10px] tracking-wider ${
              liveConnected
                ? "border-[#00ff66]/40 text-[#00ff66]"
                : "border-[#ffb000]/40 text-[#ffb000]"
            }`}
          >
            {liveConnected ? "NODE LIVE" : "OFFLINE SPEC"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] text-[#7f8d9c]">
          <div>
            <span>PDA: </span>
            <span className="text-[#e4ebf1]" title={telemetry.manifest_pda}>
              {shortHex(telemetry.manifest_pda, 6)}
            </span>
          </div>
          <div>
            <span>GGUF_SHA256: </span>
            <span
              className="text-[#00ff66]"
              title={telemetry.manifest.gguf_sha256}
            >
              {shortHex(telemetry.manifest.gguf_sha256, 6)}
            </span>
          </div>
          <div>
            <span>MERKLE: </span>
            <span
              className="text-[#e4ebf1]"
              title={telemetry.manifest.merkle_root}
            >
              {shortHex(telemetry.manifest.merkle_root, 6)}
            </span>
          </div>
          <div>
            <span>SLOTS: </span>
            <span className="text-[#e4ebf1]">
              {telemetry.manifest.start_slot.toLocaleString()}..
              {telemetry.manifest.end_slot.toLocaleString()}
            </span>
          </div>
          <div>
            <span>NODE_ED25519: </span>
            <span className="text-[#ffb000]" title={telemetry.node_pubkey}>
              {shortHex(telemetry.node_pubkey, 6)}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
