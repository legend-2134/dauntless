"use client";

import { useEffect, useState } from "react";
import {
  verifyInferenceReceipt,
  type InferenceReceipt,
  type ReceiptVerificationResult,
} from "@/lib/receipt";

interface Props {
  receipt: InferenceReceipt;
  prompt: string;
  thinking: string;
  output: string;
}

export function ReceiptBadge({ receipt, prompt, thinking, output }: Props) {
  const [status, setStatus] = useState<ReceiptVerificationResult | null>(null);
  const [expanded, setExpanded] = useState(false);

  useEffect(() => {
    let active = true;
    verifyInferenceReceipt(receipt, { prompt, thinking, output }).then(
      (res) => {
        if (active) setStatus(res);
      }
    );
    return () => {
      active = false;
    };
  }, [receipt, prompt, thinking, output]);

  const badgeClass =
    status === null
      ? "border-[#1e2630] text-[#7f8d9c]"
      : status.valid
        ? "border-[#00ff66]/50 bg-[#00ff66]/10 text-[#00ff66]"
        : "border-[#ff3b5c]/60 bg-[#ff3b5c]/10 text-[#ff3b5c]";

  const label =
    status === null
      ? "VERIFYING ED25519..."
      : status.valid
        ? `ED25519 ATTESTED · SLOT ${receipt.slot}`
        : `ATTESTATION FAILED · ${status.error ?? "INVALID"}`;

  return (
    <div className="mt-3 border-t border-[#1e2630] pt-2 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1.5 border px-2 py-0.5 font-semibold tracking-wider ${badgeClass}`}>
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              status === null
                ? "bg-[#7f8d9c]"
                : status.valid
                  ? "bg-[#00ff66]"
                  : "bg-[#ff3b5c]"
            }`}
          />
          {label}
        </span>
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="text-[11px] text-[#7f8d9c] underline-offset-2 hover:text-[#00ff66] hover:underline"
        >
          {expanded ? "HIDE RECEIPT JSON" : "INSPECT CRYPTO PROOF"}
        </button>
      </div>

      {expanded && (
        <div className="mt-2 space-y-1 border border-[#1e2630] bg-[#050607] p-2.5 text-[11px] text-[#a6b5c4]">
          <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
            <div>
              <span className="text-[#7f8d9c]">NODE_KEY: </span>
              <span className="break-all text-[#e4ebf1]">{receipt.node_pubkey}</span>
            </div>
            <div>
              <span className="text-[#7f8d9c]">MANIFEST_PDA: </span>
              <span className="break-all text-[#e4ebf1]">{receipt.manifest_pda}</span>
            </div>
            <div>
              <span className="text-[#7f8d9c]">PROMPT_SHA256: </span>
              <span className="break-all">{receipt.prompt_sha256}</span>
            </div>
            <div>
              <span className="text-[#7f8d9c]">OUTPUT_SHA256: </span>
              <span className="break-all">{receipt.output_sha256}</span>
            </div>
            <div>
              <span className="text-[#7f8d9c]">THINKING_SHA256: </span>
              <span className="break-all">{receipt.thinking_sha256}</span>
            </div>
            <div>
              <span className="text-[#7f8d9c]">SEED / TEMP_BITS / MIN_P_BITS: </span>
              <span>
                {receipt.seed} / 0x{receipt.temp_bits.toString(16)} / 0x
                {receipt.min_p_bits.toString(16)}
              </span>
            </div>
          </div>
          <div className="pt-1">
            <span className="text-[#7f8d9c]">ED25519_SIG: </span>
            <span className="break-all text-[#00ff66]">{receipt.signature}</span>
          </div>
        </div>
      )}
    </div>
  );
}
