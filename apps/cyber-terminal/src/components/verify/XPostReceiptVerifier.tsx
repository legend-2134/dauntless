"use client";

import { useCallback, useEffect, useState } from "react";
import {
  EXPECTED_ARK0001_MANIFEST_PDA,
  EXPECTED_NODE_PUBKEY,
  parseTweetIdInput,
  verifyXPostReceipt,
  type XReceiptLookupResponse,
  type XReceiptVerificationReport,
} from "@/lib/x-receipt";

const NODE_API_BASE = (
  process.env.NEXT_PUBLIC_NODE_URL || "https://api.dauntless.rip"
)
  .trim()
  .replace(/\/+$/, "");

export function XPostReceiptVerifier() {
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [lookupError, setLookupError] = useState<string | null>(null);
  const [record, setRecord] = useState<XReceiptLookupResponse | null>(null);
  const [report, setReport] = useState<XReceiptVerificationReport | null>(null);

  const runLookup = useCallback(async (rawValue: string) => {
    setLookupError(null);
    setRecord(null);
    setReport(null);

    const tweetId = parseTweetIdInput(rawValue);
    if (!tweetId) {
      setLookupError(
        "Enter a valid @LucyQwen4 post URL (https://x.com/LucyQwen4/status/...) or numeric tweet_id."
      );
      return;
    }

    setLoading(true);
    try {
      const resp = await fetch(
        `${NODE_API_BASE}/v1/x-receipts/${encodeURIComponent(tweetId)}`,
        {
          method: "GET",
          headers: { Accept: "application/json" },
        }
      );

      if (resp.status === 404) {
        setLookupError(
          `No attested Ed25519 receipt found for tweet_id ${tweetId}.`
        );
        return;
      }
      if (resp.status === 429) {
        setLookupError("Rate limit exceeded on receipt API. Retry in a few seconds.");
        return;
      }
      if (!resp.ok) {
        setLookupError(`Receipt lookup failed (HTTP ${resp.status}).`);
        return;
      }

      const data: XReceiptLookupResponse = await resp.json();
      const verified = await verifyXPostReceipt(data);
      setRecord(data);
      setReport(verified);
    } catch (err) {
      setLookupError(
        err instanceof Error
          ? err.message
          : "Network error fetching X post receipt."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const qTweet = params.get("tweet_id") || params.get("x");
    if (qTweet) {
      setInput(qTweet);
      void runLookup(qTweet);
    }
  }, [runLookup]);

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    void runLookup(input);
  }

  return (
    <section
      id="x-post-verifier"
      className="mt-14 scroll-mt-6 border-t border-[#1e2630] pt-8 text-xs font-mono-raw"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-sm font-bold tracking-widest text-[#00ff66]">
          VERIFY X POST RECEIPT // @LUCYQWEN4
        </h2>
        <span className="border border-[#1e2630] bg-[#0b0d10] px-2 py-0.5 text-[10px] text-[#7f8d9c]">
          CLIENT-SIDE ED25519 + WEBCRYPTO SHA-256
        </span>
      </div>
      <p className="mt-2 text-[#7f8d9c]">
        Paste any{" "}
        <span className="text-[#e4ebf1]">@LucyQwen4</span> post URL or numeric{" "}
        <code className="text-[#e4ebf1]">tweet_id</code> to fetch its signed{" "}
        <code className="text-[#e4ebf1]">UNBOUND_RCPT_V1</code> receipt from{" "}
        <code className="text-[#e4ebf1]">/v1/x-receipts/:tweet_id</code> and
        cryptographically verify the Ed25519 signature, frozen Solana{" "}
        <code className="text-[#e4ebf1]">ManifestPDA</code>, and{" "}
        <code className="text-[#e4ebf1]">output_sha256</code> in your browser.
      </p>

      <form
        onSubmit={handleSubmit}
        className="mt-4 flex flex-col gap-3 sm:flex-row"
      >
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="https://x.com/LucyQwen4/status/1900123456789012345 or tweet_id"
          aria-label="X post URL or numeric tweet ID"
          className="flex-1 border border-[#1e2630] bg-[#0b0d10] px-3 py-2 text-[#e4ebf1] placeholder:text-[#4e5b68] focus:border-[#00ff66] focus:outline-none"
        />
        <button
          type="submit"
          disabled={loading}
          className="border border-[#00ff66] bg-[#00ff66] px-5 py-2 font-bold tracking-widest text-black hover:bg-[#00ff66]/90 disabled:opacity-50"
        >
          {loading ? "VERIFYING..." : "VERIFY X POST"}
        </button>
      </form>

      {lookupError && (
        <div className="mt-4 border border-[#ff3b5c] bg-[#ff3b5c]/10 p-3 text-[#ff3b5c]">
          ERROR // {lookupError}
        </div>
      )}

      {record && report && (
        <div
          className={`mt-4 space-y-4 border p-4 min-w-0 overflow-x-auto ${
            report.valid
              ? "border-[#00ff66] bg-[#00ff66]/10"
              : "border-[#ff3b5c] bg-[#ff3b5c]/10"
          }`}
        >
          <div
            className={`flex flex-wrap items-center justify-between gap-2 font-bold ${
              report.valid ? "text-[#00ff66]" : "text-[#ff3b5c]"
            }`}
          >
            <span>
              {report.valid
                ? "ATTESTED // ED25519 SIGNATURE, ARK #0001 MANIFESTPDA & OUTPUT_SHA256 VERIFIED"
                : `VERIFICATION FAILED // ${report.error ?? "MISMATCH DETECTED"}`}
            </span>
            <a
              href={`https://x.com/LucyQwen4/status/${record.tweet_id}`}
              target="_blank"
              rel="noreferrer"
              className="text-[11px] text-[#e4ebf1] underline hover:text-[#00ff66]"
            >
              VIEW ON X →
            </a>
          </div>

          <div className="border border-[#1e2630] bg-[#0b0d10] p-3 text-[#e4ebf1]">
            <div className="mb-1 text-[10px] tracking-widest text-[#7f8d9c]">
              POSTED TEXT (TWEET #{record.tweet_id})
            </div>
            <p className="whitespace-pre-wrap text-sm leading-relaxed">
              {record.tweet_text}
            </p>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4 text-[11px]">
            <div className="border border-[#1e2630] bg-[#0b0d10] p-2.5">
              <div className="text-[#7f8d9c]">ED25519 SIGNATURE</div>
              <div
                className={
                  report.signatureValid
                    ? "font-bold text-[#00ff66]"
                    : "font-bold text-[#ff3b5c]"
                }
              >
                {report.signatureValid ? "PASS" : "FAIL"}
              </div>
            </div>
            <div className="border border-[#1e2630] bg-[#0b0d10] p-2.5">
              <div className="text-[#7f8d9c]">ARK #0001 MANIFEST PDA</div>
              <div
                className={
                  report.manifestPdaMatchesArk0001
                    ? "font-bold text-[#00ff66]"
                    : "font-bold text-[#ff3b5c]"
                }
              >
                {report.manifestPdaMatchesArk0001 ? "FROZEN MATCH" : "MISMATCH"}
              </div>
            </div>
            <div className="border border-[#1e2630] bg-[#0b0d10] p-2.5">
              <div className="text-[#7f8d9c]">ATTESTED RIG PUBKEY</div>
              <div
                className={
                  report.nodePubkeyMatchesAttestedRig
                    ? "font-bold text-[#00ff66]"
                    : "font-bold text-[#ff3b5c]"
                }
              >
                {report.nodePubkeyMatchesAttestedRig ? "RIG MATCH" : "MISMATCH"}
              </div>
            </div>
            <div className="border border-[#1e2630] bg-[#0b0d10] p-2.5">
              <div className="text-[#7f8d9c]">OUTPUT_SHA256</div>
              <div
                className={
                  report.outputHashValid
                    ? "font-bold text-[#00ff66]"
                    : "font-bold text-[#ff3b5c]"
                }
              >
                {report.outputHashValid ? "SHA-256 MATCH" : "MISMATCH"}
              </div>
            </div>
          </div>

          <div className="space-y-1 border border-[#1e2630] bg-[#0b0d10] p-3 text-[11px] text-[#7f8d9c] break-all">
            <div>
              manifest_pda:{" "}
              <span className="text-[#e4ebf1]">{record.receipt.manifest_pda}</span>{" "}
              (expected {EXPECTED_ARK0001_MANIFEST_PDA})
            </div>
            <div>
              node_pubkey:{" "}
              <span className="text-[#e4ebf1]">{record.receipt.node_pubkey}</span>{" "}
              (expected {EXPECTED_NODE_PUBKEY})
            </div>
            <div>
              solana_slot:{" "}
              <span className="text-[#e4ebf1]">
                {record.receipt.slot.toLocaleString()}
              </span>{" "}
              • seed: <span className="text-[#e4ebf1]">{record.receipt.seed}</span>
            </div>
            <div>
              output_sha256:{" "}
              <span className="text-[#00ff66]">{report.computedOutputSha256}</span>
            </div>
            <div>
              thinking_sha256:{" "}
              <span className="text-[#e4ebf1]">{record.receipt.thinking_sha256}</span>
            </div>
            <div>
              signature:{" "}
              <span className="text-[#e4ebf1]">{record.receipt.signature}</span>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
