"use client";

import Link from "next/link";
import { useState } from "react";
import { ReproduceWalkthrough } from "@/components/verify/ReproduceWalkthrough";
import { XPostReceiptVerifier } from "@/components/verify/XPostReceiptVerifier";
import {
  verifyInferenceReceipt,
  type InferenceReceipt,
  type ReceiptVerificationResult,
} from "@/lib/receipt";

/**
 * `/verify`: Reproduce & Verify walkthrough + standalone offline receipt verifier.
 * STRICTLY ZERO `@solana/wallet-adapter` imports; the only network call is the opt-in,
 * button-triggered keyless `getAccountInfo` in the walkthrough.
 */
const MANIFEST_144_FIELDS = [
  { offset: "0..8", len: "8 B", name: "discriminator", desc: "Opaque SHA-256 tag (zero ASCII in .so)" },
  { offset: "8..10", len: "2 B", name: "model_id", desc: "u16 LE PDA seed model identifier" },
  { offset: "10..11", len: "1 B", name: "frozen", desc: "Permanent lock flag (1 = immutable)" },
  { offset: "11..12", len: "1 B", name: "bump", desc: "Canonical PDA bump seed" },
  { offset: "12..16", len: "4 B", name: "total_chunks", desc: "u32 LE chunk count (5,235,387 txv1)" },
  { offset: "16..24", len: "8 B", name: "archive_bytes", desc: "u64 LE packed zstd-22 payload bytes" },
  { offset: "24..40", len: "16 B", name: "start_slot / end_slot", desc: "2x u64 LE Solana inscription slot range" },
  { offset: "40..72", len: "32 B", name: "merkle_root", desc: "Domain-separated SHA-256 root over cloaked chunks" },
  { offset: "72..104", len: "32 B", name: "gguf_sha256", desc: "Target single-file Q4_K_M GGUF SHA-256" },
  { offset: "104..136", len: "32 B", name: "cloak_key", desc: "RFC 8439 ChaCha20 reveal key" },
  { offset: "136..144", len: "8 B", name: "reserved", desc: "Zero alignment tail (144 bytes total)" },
];

export default function VerifyPage() {
  const [receiptJson, setReceiptJson] = useState("");
  const [prompt, setPrompt] = useState("");
  const [thinking, setThinking] = useState("");
  const [output, setOutput] = useState("");
  const [selectedShard, setSelectedShard] = useState(0);
  const [result, setResult] = useState<ReceiptVerificationResult | null>(null);

  async function handleVerify() {
    try {
      const parsed: InferenceReceipt = JSON.parse(receiptJson);
      const checkContent =
        prompt.length > 0 || thinking.length > 0 || output.length > 0
          ? { prompt, thinking, output }
          : undefined;
      const res = await verifyInferenceReceipt(parsed, checkContent);
      setResult(res);
    } catch (err) {
      setResult({
        valid: false,
        signatureValid: false,
        error: err instanceof Error ? err.message : "Invalid JSON",
      });
    }
  }

  return (
    <main className="mx-auto min-h-screen max-w-5xl px-6 py-10">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-[#1e2630] pb-4 text-xs">
        <span className="font-bold tracking-widest text-[#00ff66]">
          DAUNTLESS // REPRODUCE &amp; VERIFY
        </span>
        <div className="flex flex-wrap gap-3">
          <Link href="/" className="text-[#7f8d9c] hover:text-[#00ff66]">
            HOME
          </Link>
          <Link href="/lucy" className="text-cyan-300 hover:text-[#00ff66]">
            LUCY PURSE
          </Link>
          <Link href="/swap" className="text-[#00ff66] hover:text-white">
            SWAP
          </Link>
          <a href="#x-post-verifier" className="text-[#7f8d9c] hover:text-[#00ff66]">
            X POST RECEIPT
          </a>
          <a href="#receipt-verifier" className="text-[#7f8d9c] hover:text-[#00ff66]">
            RECEIPT VERIFIER
          </a>
          <Link href="/docs" className="text-[#7f8d9c] hover:text-[#00ff66]">
            DOCS
          </Link>
          <Link href="/terminal" className="text-[#00ff66] hover:underline">
            TERMINAL →
          </Link>
        </div>
      </div>

      <ReproduceWalkthrough />

      <XPostReceiptVerifier />

      <h2
        id="receipt-verifier"
        className="mt-14 scroll-mt-6 border-t border-[#1e2630] pt-8 text-sm font-bold tracking-widest text-[#00ff66]"
      >
        BROWSER ED25519 RECEIPT VERIFIER
      </h2>
      <p className="mt-2 text-xs text-[#7f8d9c]">
        Verifies canonical 168-byte <code className="text-[#e4ebf1]">UNBOUND_RCPT_V1</code>{" "}
        Ed25519 signatures and WebCrypto SHA-256 digests directly in your browser. Fully offline:
        no RPC call and no wallet code.
      </p>

      <div className="mt-6 space-y-4 text-xs">
        <div>
          <label className="mb-1 block text-[#7f8d9c]">RECEIPT JSON</label>
          <textarea
            rows={8}
            value={receiptJson}
            onChange={(e) => setReceiptJson(e.target.value)}
            placeholder='{"manifest_pda": "...", "slot": ..., "signature": "..."}'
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
              THINKING TRACE (OPTIONAL)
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
              OUTPUT TEXT (OPTIONAL)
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
          VERIFY ED25519 SIGNATURE
        </button>

        {result && (
          <div
            className={`border p-4 min-w-0 overflow-x-auto ${
              result.valid
                ? "border-[#00ff66] bg-[#00ff66]/10 text-[#00ff66]"
                : "border-[#ff3b5c] bg-[#ff3b5c]/10 text-[#ff3b5c]"
            }`}
          >
            <div className="font-bold">
              {result.valid
                ? "VALID // ED25519 SIGNATURE & SHA-256 DIGESTS MATCH"
                : `INVALID // ${result.error ?? "VERIFICATION FAILED"}`}
            </div>
            <pre className="mt-2 text-[11px] text-[#e4ebf1] overflow-x-auto">
              {JSON.stringify(result, null, 2)}
            </pre>
          </div>
        )}
      </div>

      {/* 36-Shard ChaCha20 Merkle Constellation + 144-Byte ManifestState Layout */}
      <section className="mt-12 space-y-6 border-t border-[#1e2630] pt-8 text-xs font-mono-raw min-w-0">
        <div>
          <h2 className="text-sm font-bold tracking-widest text-[#00ff66]">
            L1 ARCHITECTURE // 36-SHARD CHACHA20 MERKLE CONSTELLATION
          </h2>
          <p className="mt-1 text-[#7f8d9c]">
            5,235,387 Solana txv1 (0x81, 3,904B net) chunks partitioned across 36 verifiable sectors.
          </p>
        </div>

        <div className="grid grid-cols-6 sm:grid-cols-9 lg:grid-cols-12 gap-2">
          {Array.from({ length: 36 }).map((_, idx) => {
            const active = idx === selectedShard;
            return (
              <button
                key={idx}
                type="button"
                onClick={() => setSelectedShard(idx)}
                className={`py-2 border text-center text-[10px] transition-colors ${
                  active
                    ? "border-[#00ff66] bg-[#00ff66]/15 text-[#00ff66]"
                    : "border-[#1e2630] bg-[#0b0d10] text-[#7f8d9c] hover:text-white"
                }`}
              >
                S{String(idx).padStart(2, "0")}
              </button>
            );
          })}
        </div>

        <div className="border border-[#1e2630] bg-[#0b0d10] p-4 flex flex-wrap justify-between gap-3 text-[11px] min-w-0">
          <span>SECTOR #{String(selectedShard).padStart(2, "0")}</span>
          <span className="text-[#00ff66]">
            CHUNKS {(selectedShard * 145_428).toLocaleString()} →{" "}
            {(selectedShard === 35 ? 5_235_386 : (selectedShard + 1) * 145_428 - 1).toLocaleString()}
          </span>
          <span className="text-[#7f8d9c]">31 CU ENTRY • CHACHA20 RFC 8439</span>
        </div>

        <div>
          <h3 className="mb-3 text-xs font-bold tracking-widest text-[#e4ebf1]">
            144-BYTE PACKED MANIFESTSTATE PDA LAYOUT
          </h3>
          <div className="overflow-x-auto border border-[#1e2630] bg-[#0b0d10]">
            <table className="w-full text-left border-collapse text-[11px] min-w-[520px]">
              <thead>
                <tr className="border-b border-[#1e2630] text-[#7f8d9c]">
                  <th className="p-2.5">OFFSET</th>
                  <th className="p-2.5">SIZE</th>
                  <th className="p-2.5">FIELD</th>
                  <th className="p-2.5">DESCRIPTION</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#151c24]">
                {MANIFEST_144_FIELDS.map((f) => (
                  <tr key={f.name}>
                    <td className="p-2.5 text-[#00ff66]">{f.offset}</td>
                    <td className="p-2.5 text-[#7f8d9c]">{f.len}</td>
                    <td className="p-2.5 text-[#e4ebf1]">{f.name}</td>
                    <td className="p-2.5 text-[#7f8d9c]">{f.desc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </main>
  );
}
