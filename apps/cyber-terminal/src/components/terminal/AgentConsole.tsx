"use client";

import { useState } from "react";
import { ReceiptBadge } from "@/components/ReceiptBadge";
import {
  VALID_REASONING_EFFORTS,
  type InferenceReceipt,
  type ValidReasoningEffort,
} from "@/lib/receipt";
import type { ChatResponsePayload, ToolExecutionRecord } from "@/lib/types";
import type { HolderAuthHeaders } from "./SovereigntyDrawer";

interface ConsoleEntry {
  id: string;
  prompt: string;
  thinking: string;
  output: string;
  tool_calls: ToolExecutionRecord[];
  receipt: InferenceReceipt;
  effort: ValidReasoningEffort;
}

interface Props {
  nodeUrl: string;
  sessionId: string;
  holderAuth: HolderAuthHeaders | null;
  x402Signature: string;
  onFreeRemainingChange: (remaining: number) => void;
}

export function AgentConsole({
  nodeUrl,
  sessionId,
  holderAuth,
  x402Signature,
  onFreeRemainingChange,
}: Props) {
  const [entries, setEntries] = useState<ConsoleEntry[]>([]);
  const [prompt, setPrompt] = useState("");
  const [effort, setEffort] = useState<ValidReasoningEffort>("high");
  const [loading, setLoading] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [openThinkIds, setOpenThinkIds] = useState<Record<string, boolean>>({});

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setErrorBanner(null);

    try {
      const headers: Record<string, string> = {
        "content-type": "application/json",
        "x-session-id": sessionId,
      };
      if (holderAuth) {
        headers["x-solana-wallet"] = holderAuth.wallet;
        headers["x-solana-challenge"] = holderAuth.challengeB64;
        headers["x-solana-signature"] = holderAuth.signatureHex;
      }
      if (x402Signature.trim()) {
        headers["x-payment"] = x402Signature.trim();
      }

      const resp = await fetch(`${nodeUrl.replace(/\/$/, "")}/v1/chat`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          prompt: trimmed,
          reasoning_effort: effort,
          temperature: 0.7,
          top_p: 0.95,
          min_p: 0.08,
          top_k: 20,
        }),
      });

      const body = await resp.json();
      if (resp.status === 402) {
        onFreeRemainingChange(0);
        setErrorBanner(
          `HTTP 402 PAYMENT REQUIRED: ${body.error ?? "Free quota exhausted."} Sign in as SPL token holder or supply Solana x402 X-PAYMENT signature.`
        );
        return;
      }
      if (!resp.ok) {
        throw new Error(body.error ?? `Node returned HTTP ${resp.status}`);
      }

      const payload = body as ChatResponsePayload;
      if (typeof payload.free_remaining === "number") {
        onFreeRemainingChange(payload.free_remaining);
      }

      const id = `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
      setEntries((prev) => [
        ...prev,
        {
          id,
          prompt: trimmed,
          thinking: payload.thinking,
          output: payload.output,
          tool_calls: payload.tool_calls ?? [],
          receipt: payload.receipt,
          effort,
        },
      ]);
      setPrompt("");
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : "Failed to reach unbound-node daemon"
      );
    } finally {
      setLoading(false);
    }
  }

  function toggleThink(id: string) {
    setOpenThinkIds((prev) => ({ ...prev, [id]: !prev[id] }));
  }

  return (
    <section className="flex min-h-[70vh] flex-1 flex-col bg-[#050607]">
      {/* Console Stream */}
      <div className="flex-1 space-y-5 overflow-y-auto p-5">
        {entries.length === 0 && (
          <div className="border border-dashed border-[#1e2630] bg-[#0b0d10]/60 p-6 text-xs text-[#7f8d9c]">
            <div className="font-bold tracking-widest text-[#00ff66]">
              &gt; UNBOUND-35B SOVEREIGN CONSOLE READY
            </div>
            <p className="mt-2 leading-relaxed">
              Native Qwen4-35B-A3B tools armed:{" "}
              <span className="text-[#e4ebf1]">solana_program_auditor</span>,{" "}
              <span className="text-[#e4ebf1]">airgapped_code_sandbox</span>,{" "}
              <span className="text-[#e4ebf1]">solana_dead_drop</span>,{" "}
              <span className="text-[#e4ebf1]">hydra_archive_seeder</span>.
              Every completion is cryptographically signed by the node and
              verified in your browser via <code>@noble/ed25519</code> +
              WebCrypto SHA-256.
            </p>
          </div>
        )}

        {entries.map((entry) => (
          <article
            key={entry.id}
            className="border border-[#1e2630] bg-[#0b0d10] p-4 text-xs"
          >
            {/* User Prompt */}
            <div className="border-b border-[#1e2630] pb-2">
              <span className="font-bold text-[#ffb000]">USER &gt; </span>
              <span className="whitespace-pre-wrap text-[#e4ebf1]">
                {entry.prompt}
              </span>
            </div>

            {/* Collapsible <think> Reasoning Trace */}
            {entry.thinking && (
              <div className="mt-3 border border-[#1e2630] bg-[#050607]">
                <button
                  type="button"
                  onClick={() => toggleThink(entry.id)}
                  className="flex w-full items-center justify-between px-3 py-1.5 text-left text-[11px] text-[#7f8d9c] hover:text-[#00ff66]"
                >
                  <span>
                    &lt;think&gt; REASONING TRACE ({entry.effort.toUpperCase()} ·{" "}
                    {entry.thinking.length} chars)
                  </span>
                  <span>{openThinkIds[entry.id] ? "[-]" : "[+]"}</span>
                </button>
                {openThinkIds[entry.id] && (
                  <pre className="border-t border-[#1e2630] p-3 whitespace-pre-wrap text-[11px] text-[#95a6b8]">
                    {entry.thinking}
                  </pre>
                )}
              </div>
            )}

            {/* Native Tool Execution Cards */}
            {entry.tool_calls.length > 0 && (
              <div className="mt-3 space-y-2">
                {entry.tool_calls.map((tc) => (
                  <div
                    key={tc.id}
                    className="border border-[#00ff66]/30 bg-[#050607] p-3"
                  >
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-bold text-[#00ff66]">
                        TOOL // {tc.name}
                      </span>
                      <span className="text-[#7f8d9c]">{tc.id}</span>
                    </div>
                    <div className="mt-1.5 grid grid-cols-1 gap-2 sm:grid-cols-2">
                      <pre className="overflow-x-auto border border-[#1e2630] bg-[#0b0d10] p-2 text-[10px] text-[#ffb000]">
                        {JSON.stringify(tc.arguments, null, 2)}
                      </pre>
                      <pre className="overflow-x-auto border border-[#1e2630] bg-[#0b0d10] p-2 text-[10px] text-[#e4ebf1]">
                        {JSON.stringify(tc.result, null, 2)}
                      </pre>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Final Output */}
            <div className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-[#e4ebf1]">
              {entry.output}
            </div>

            {/* Client-Side In-Browser @noble/ed25519 + WebCrypto SHA-256 Badge */}
            <ReceiptBadge
              receipt={entry.receipt}
              prompt={entry.prompt}
              thinking={entry.thinking}
              output={entry.output}
            />
          </article>
        ))}
      </div>

      {/* Error / 402 Banner */}
      {errorBanner && (
        <div className="border-t border-[#ff3b5c] bg-[#ff3b5c]/10 px-5 py-2.5 text-xs text-[#ff3b5c]">
          {errorBanner}
        </div>
      )}

      {/* Command Input Bar */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-[#1e2630] bg-[#0b0d10] p-4"
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7f8d9c]">
          <div className="flex flex-wrap items-center gap-2">
            <span>REASONING_EFFORT:</span>
            {VALID_REASONING_EFFORTS.map((opt) => (
              <button
                key={opt}
                type="button"
                onClick={() => setEffort(opt)}
                className={`border px-2 py-0.5 uppercase ${
                  effort === opt
                    ? "border-[#00ff66] bg-[#00ff66]/15 text-[#00ff66]"
                    : "border-[#1e2630] text-[#7f8d9c] hover:text-[#e4ebf1]"
                }`}
              >
                {opt}
              </button>
            ))}
          </div>
          <span>temp=0.7 · top_p=0.95 · min_p=0.08 · top_k=20</span>
        </div>

        <div className="flex gap-2">
          <input
            type="text"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Issue cypherpunk audit, airgapped sandbox script, or dead-drop directive..."
            className="min-w-0 flex-1 border border-[#1e2630] bg-[#050607] px-3 py-2.5 text-xs text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="shrink-0 border border-[#00ff66] bg-[#00ff66] px-4 sm:px-5 py-2.5 text-xs font-bold tracking-widest text-black hover:bg-[#00ff66]/90 disabled:opacity-50"
          >
            {loading ? "EXECUTING..." : "EXECUTE"}
          </button>
        </div>
      </form>
    </section>
  );
}
