"use client";

import { useState, type ChangeEvent } from "react";
import {
  verifyUniversalPayload,
  type UniversalVerificationResult,
} from "@/lib/binding-receipt";

/**
 * Proof 3 on `/verify`: Universal offline client-side verifier supporting:
 * - Single-signed Binding Receipt (`DAUNTLESS_RCPT_V2`) or Legacy `UNBOUND_RCPT_V1`
 * - Dual-Signed `verify: true` Bundle (2 independent bonded operators)
 * - Hash-Chained Multi-Turn Agent Session Bundle
 *
 * Strictly zero wallet imports and zero RPC calls.
 */
export function UniversalReceiptVerifier() {
  const [payloadJson, setPayloadJson] = useState("");
  const [prompt, setPrompt] = useState("");
  const [thinking, setThinking] = useState("");
  const [output, setOutput] = useState("");
  const [result, setResult] = useState<UniversalVerificationResult | null>(null);

  async function handleVerify() {
    const res = await verifyUniversalPayload(payloadJson, {
      prompt: prompt || undefined,
      thinking: thinking || undefined,
      output: output || undefined,
    });
    setResult(res);
  }

  async function handleFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setPayloadJson(text);
    const res = await verifyUniversalPayload(text, {
      prompt: prompt || undefined,
      thinking: thinking || undefined,
      output: output || undefined,
    });
    setResult(res);
  }

  return (
    <section id="receipt-verifier" className="mt-14 scroll-mt-6 border-t border-[#1e2630] pt-8">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold tracking-widest text-[#00ff66]">
          PROOF 3 // UNIVERSAL CALL RECEIPT VERIFIER (OFFLINE)
        </h2>
        <label className="cursor-pointer border border-[#1e2630] px-3 py-1 text-[10px] font-bold tracking-widest text-[#e4ebf1] hover:border-[#00ff66] hover:text-[#00ff66]">
          UPLOAD JSON FILE
          <input
            type="file"
            accept=".json,application/json"
            onChange={handleFileUpload}
            className="hidden"
          />
        </label>
      </div>
      <p className="mt-2 text-xs text-[#7f8d9c]">
        Paste or upload a single-signed receipt (<code className="text-[#e4ebf1]">DAUNTLESS_RCPT_V2</code>{" "}
        or legacy <code className="text-[#e4ebf1]">UNBOUND_RCPT_V1</code>), a dual-signed{" "}
        <code className="text-[#e4ebf1]">verify: true</code> bundle, or a hash-chained agent
        session. All Ed25519 signatures, <code className="text-[#e4ebf1]">weights_root</code>, and
        hash chains verify 100% locally in your browser with zero RPC calls.
      </p>

      <div className="mt-6 space-y-4 text-xs">
        <div>
          <label className="mb-1 block text-[#7f8d9c]">
            RECEIPT / DUAL BUNDLE / AGENT SESSION JSON
          </label>
          <textarea
            rows={8}
            value={payloadJson}
            onChange={(e) => setPayloadJson(e.target.value)}
            placeholder='{"version":"2","model_id":"unbound-35b-q4_k_m","weights_root":"...","prompt_hash":"...","output_hash":"...","node_pubkey":"...","signature":"..."}'
            className="w-full border border-[#1e2630] bg-[#0b0d10] p-3 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
          />
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <div>
            <label className="mb-1 block text-[#7f8d9c]">
              PROMPT (OPTIONAL HASH CHECK)
            </label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full border border-[#1e2630] bg-[#0b0d10] p-2 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[#7f8d9c]">
              THINKING TRACE (V1 OPTIONAL)
            </label>
            <textarea
              rows={3}
              value={thinking}
              onChange={(e) => setThinking(e.target.value)}
              className="w-full border border-[#1e2630] bg-[#0b0d10] p-2 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-[#7f8d9c]">
              OUTPUT TEXT (OPTIONAL HASH CHECK)
            </label>
            <textarea
              rows={3}
              value={output}
              onChange={(e) => setOutput(e.target.value)}
              className="w-full border border-[#1e2630] bg-[#0b0d10] p-2 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
          </div>
        </div>

        <button
          type="button"
          onClick={handleVerify}
          className="border border-[#00ff66] bg-[#00ff66] px-5 py-2 font-bold tracking-widest text-black hover:bg-[#00ff66]/90"
        >
          VERIFY CRYPTOGRAPHICALLY
        </button>

        {result && (
          <div
            className={`border p-4 min-w-0 overflow-x-auto ${
              result.valid
                ? "border-[#00ff66] bg-[#00ff66]/10 text-[#00ff66]"
                : "border-[#ff3b5c] bg-[#ff3b5c]/10 text-[#ff3b5c]"
            }`}
          >
            <div className="font-bold">{result.summary}</div>
            <ul className="mt-3 space-y-1 text-[11px] text-[#e4ebf1]">
              {result.checks.map((c, idx) => (
                <li key={idx} className="flex flex-wrap gap-2">
                  <span className={c.pass ? "text-[#00ff66]" : "text-[#ff3b5c]"}>
                    [{c.pass ? "PASS" : "FAIL"}]
                  </span>
                  <span>{c.label}</span>
                  {c.detail && (
                    <code className="text-[#7f8d9c] break-all">{c.detail}</code>
                  )}
                </li>
              ))}
            </ul>
            {result.details && (
              <pre className="mt-3 text-[11px] text-[#e4ebf1] overflow-x-auto">
                {JSON.stringify(result.details, null, 2)}
              </pre>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
