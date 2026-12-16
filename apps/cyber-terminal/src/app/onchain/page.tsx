"use client";

import Link from "next/link";
import { useState } from "react";
import {
  base64ToBytes,
  decodeEnclaveRecord,
  decodeReflexHeader,
  REFLEX_LOGIT_LABELS,
  verifyOracleCallbackReceipt,
  type EnclaveRecordDecoded,
  type OracleCallbackReceipt,
  type ReflexHeaderDecoded,
} from "@/lib/onchain";

const DEFAULT_RPC =
  process.env.NEXT_PUBLIC_SOLANA_RPC_URL || "https://api.mainnet-beta.solana.com";

const DEMO_LOGITS = [-7, 1, 72, -22, -19, 23, -44, -8];

export default function OnChainPage() {
  const [rpcUrl, setRpcUrl] = useState(DEFAULT_RPC);
  const [reflexPda, setReflexPda] = useState(
    "22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG"
  );
  const [reflexHeader, setReflexHeader] = useState<ReflexHeaderDecoded | null>(
    null
  );
  const [reflexErr, setReflexErr] = useState<string | null>(null);
  const [logits] = useState<number[]>(DEMO_LOGITS);

  const [oracleProg, setOracleProg] = useState(
    "B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj"
  );
  const [enclavePda, setEnclavePda] = useState(
    "E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A"
  );
  const [enclaveRec, setEnclaveRec] = useState<EnclaveRecordDecoded | null>(
    null
  );
  const [burnVault, setBurnVault] = useState(
    "1nc1nerator11111111111111111111111111111111"
  );
  const [burnBalanceSol, setBurnBalanceSol] = useState<number | null>(null);
  const [oracleErr, setOracleErr] = useState<string | null>(null);

  // PromptRequestPDA composer state
  const [promptText, setPromptText] = useState(
    "Audit Token-2022 transfer hook for hidden drainers."
  );
  const [feeLamports, setFeeLamports] = useState("2000000");
  const [seed, setSeed] = useState("1337");
  const [callbackProg, setCallbackProg] = useState("");
  const [copiedAsk, setCopiedAsk] = useState(false);

  // Callback receipt verifier state
  const [cbJson, setCbJson] = useState("");
  const [cbValid, setCbValid] = useState<boolean | null>(null);

  async function rpcFetch(method: string, params: unknown[]) {
    const resp = await fetch(rpcUrl, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    });
    const body = await resp.json();
    if (body.error) throw new Error(JSON.stringify(body.error));
    return body.result;
  }

  async function fetchReflexTelemetry() {
    setReflexErr(null);
    try {
      const res = await rpcFetch("getAccountInfo", [
        reflexPda.trim(),
        { encoding: "base64", commitment: "confirmed" },
      ]);
      if (!res?.value?.data?.[0]) {
        throw new Error("ReflexWeightsPDA not found on RPC");
      }
      const raw = base64ToBytes(res.value.data[0]);
      setReflexHeader(decodeReflexHeader(raw));
    } catch (e) {
      setReflexErr(e instanceof Error ? e.message : String(e));
      setReflexHeader(null);
    }
  }

  async function fetchOracleTelemetry() {
    setOracleErr(null);
    try {
      if (enclavePda.trim()) {
        const res = await rpcFetch("getAccountInfo", [
          enclavePda.trim(),
          { encoding: "base64", commitment: "confirmed" },
        ]);
        if (!res?.value?.data?.[0]) {
          throw new Error("EnclaveRecordPDA not found on RPC");
        }
        setEnclaveRec(decodeEnclaveRecord(base64ToBytes(res.value.data[0])));
      }
      if (burnVault.trim()) {
        const bal = await rpcFetch("getBalance", [
          burnVault.trim(),
          { commitment: "confirmed" },
        ]);
        if (typeof bal?.value === "number") {
          setBurnBalanceSol(bal.value / 1e9);
        }
      }
    } catch (e) {
      setOracleErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function checkCallbackReceipt() {
    try {
      const parsed: OracleCallbackReceipt = JSON.parse(cbJson);
      setCbValid(await verifyOracleCallbackReceipt(parsed));
    } catch {
      setCbValid(false);
    }
  }

  const askCmd = `dauntless oracle-ask --program-id ${oracleProg} --prompt ${JSON.stringify(
    promptText
  )} --fee-lamports ${feeLamports} --seed ${seed}${
    callbackProg.trim() ? ` --callback-program ${callbackProg.trim()}` : ""
  } --payer-keypair ~/.config/solana/id.json --rpc ${rpcUrl}`;

  return (
    <main className="mx-auto min-h-screen max-w-6xl px-6 py-8 text-xs break-words">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 border-b border-[#1e2630] pb-4">
        <div className="flex items-center gap-3">
          <span className="font-bold tracking-widest text-[#00ff66]">
            DAUNTLESS // NATIVE ON-CHAIN DUAL-BRAIN CONSOLE
          </span>
          <span className="border border-[#00ff66]/40 bg-[#00ff66]/10 px-2 py-0.5 text-[10px] text-[#00ff66]">
            sBPFv3 (FLAGS 0x3)
          </span>
        </div>
        <nav className="flex items-center gap-4">
          <Link href="/" className="text-[#7f8d9c] hover:text-[#00ff66]">
            HOME
          </Link>
          <Link href="/terminal" className="text-[#7f8d9c] hover:text-[#00ff66]">
            TERMINAL
          </Link>
          <Link href="/verify" className="text-[#7f8d9c] hover:text-[#00ff66]">
            VERIFIER
          </Link>
          <Link href="/swap" className="text-[#00ff66] hover:text-white">
            SWAP
          </Link>
        </nav>
      </div>

      {/* RPC Selector */}
      <div className="mb-6 flex flex-wrap items-center gap-3 border border-[#1e2630] bg-[#0b0d10] p-3">
        <span className="text-[#7f8d9c]">SOLANA_RPC:</span>
        <input
          type="text"
          value={rpcUrl}
          onChange={(e) => setRpcUrl(e.target.value)}
          className="min-w-0 min-w-[280px] flex-1 border border-[#1e2630] bg-[#050607] px-2.5 py-1.5 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* BRAIN 1: Synchronous sBPFv3 Reflex Cortex */}
        <section className="space-y-4 border border-[#1e2630] bg-[#0b0d10] p-5">
          <div className="flex items-center justify-between border-b border-[#1e2630] pb-3">
            <div>
              <div className="font-bold tracking-wider text-[#00ff66]">
                BRAIN 01 // IN-VM sBPFv3 TERNARY REFLEX CORTEX
              </div>
              <div className="mt-0.5 text-[11px] text-[#7f8d9c]">
                264,192 params (256→512→256→8) · 67,776B PDA · 227,883 CUs direct / 229,493 CUs CPI
              </div>
            </div>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={reflexPda}
              onChange={(e) => setReflexPda(e.target.value)}
              placeholder="ReflexWeightsPDA base58 address..."
              className="min-w-0 flex-1 border border-[#1e2630] bg-[#050607] px-2.5 py-1.5 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
            <button
              type="button"
              onClick={fetchReflexTelemetry}
              className="shrink-0 border border-[#00ff66] bg-[#00ff66]/10 px-3 py-1.5 font-bold text-[#00ff66] hover:bg-[#00ff66] hover:text-black"
            >
              QUERY PDA
            </button>
          </div>

          {reflexErr && (
            <div className="border border-[#ff3b5c] bg-[#ff3b5c]/10 p-2.5 text-[#ff3b5c]">
              {reflexErr}
            </div>
          )}

          {reflexHeader && (
            <div className="grid grid-cols-2 gap-2 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
              <div>
                STATUS:{" "}
                <span className={reflexHeader.frozen ? "text-[#00ff66]" : "text-[#ffb000]"}>
                  {reflexHeader.frozen ? "FROZEN" : "UPLOADING"}
                </span>
              </div>
              <div>
                WEIGHTS: <span className="text-[#e4ebf1]">{reflexHeader.uploadedBytes} / 67648 B</span>
              </div>
              <div className="col-span-2 break-all text-[#7f8d9c]">
                PARENT_MANIFEST: <span className="text-[#e4ebf1]">{reflexHeader.parentManifestPda}</span>
              </div>
              <div className="col-span-2 break-all text-[#7f8d9c]">
                DISTILL_SHA256: <span className="text-[#00ff66]">{reflexHeader.distillSha256}</span>
              </div>
            </div>
          )}

          {/* 8-Logit Rug/Drainer Scanner Readout */}
          <div className="border border-[#1e2630] bg-[#050607] p-3">
            <div className="mb-2 flex items-center justify-between text-[11px] text-[#7f8d9c]">
              <span>SYNCHRONOUS [i32; 8] LOGIT READOUT</span>
              <span className="text-[#00ff66]">ZERO FLOATS · SWAR BITNET</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {REFLEX_LOGIT_LABELS.map((label, idx) => {
                const val = logits[idx];
                const isRisk = label.includes("risk");
                const color = isRisk
                  ? val > 0
                    ? "text-[#ff3b5c]"
                    : "text-[#00ff66]"
                  : val >= 0
                    ? "text-[#00ff66]"
                    : "text-[#ffb000]";
                return (
                  <div
                    key={label}
                    className="flex items-center justify-between border border-[#1e2630] bg-[#0b0d10] px-2.5 py-1.5"
                  >
                    <span className="text-[11px] text-[#7f8d9c]">{label}</span>
                    <span className={`font-bold ${color}`}>{val}</span>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* BRAIN 2: Async Attested 35B CPI Oracle */}
        <section className="space-y-4 border border-[#1e2630] bg-[#0b0d10] p-5">
          <div className="border-b border-[#1e2630] pb-3">
            <div className="font-bold tracking-wider text-[#ffb000]">
              BRAIN 02 // ATTESTED 35B SMART-CONTRACT CPI ORACLE
            </div>
            <div className="mt-0.5 text-[11px] text-[#7f8d9c]">
              Native Ed25519 Precompile Introspection · 4,637 CUs · 50% BurnVault / 50% Operator · 100% Rent Refund
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <input
              type="text"
              value={enclavePda}
              onChange={(e) => setEnclavePda(e.target.value)}
              placeholder="EnclaveRecordPDA address..."
              className="border border-[#1e2630] bg-[#050607] px-2.5 py-1.5 text-[#e4ebf1] focus:border-[#ffb000] focus:outline-none"
            />
            <input
              type="text"
              value={burnVault}
              onChange={(e) => setBurnVault(e.target.value)}
              placeholder="BurnVaultPDA address..."
              className="border border-[#1e2630] bg-[#050607] px-2.5 py-1.5 text-[#e4ebf1] focus:border-[#ffb000] focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-between">
            <button
              type="button"
              onClick={fetchOracleTelemetry}
              className="border border-[#ffb000] bg-[#ffb000]/10 px-3 py-1.5 font-bold text-[#ffb000] hover:bg-[#ffb000] hover:text-black"
            >
              FETCH ENCLAVE &amp; BURN VAULT
            </button>
            {burnBalanceSol !== null && (
              <span className="text-[#00ff66]">
                BURN_VAULT: {burnBalanceSol.toFixed(6)} SOL
              </span>
            )}
          </div>

          {oracleErr && (
            <div className="border border-[#ff3b5c] bg-[#ff3b5c]/10 p-2.5 text-[#ff3b5c]">
              {oracleErr}
            </div>
          )}

          {enclaveRec && (
            <div className="space-y-1 border border-[#1e2630] bg-[#050607] p-3 text-[11px]">
              <div>
                ACTIVE:{" "}
                <span className={enclaveRec.active ? "text-[#00ff66]" : "text-[#ff3b5c]"}>
                  {enclaveRec.active ? "YES" : "NO"}
                </span>{" "}
                · HW: <span className="text-[#e4ebf1]">{enclaveRec.hwType}</span> · EXPIRES SLOT:{" "}
                <span className="text-[#e4ebf1]">{enclaveRec.expiresAtSlot}</span>
              </div>
              <div className="break-all text-[#7f8d9c]">
                SIGNING_KEY: <span className="text-[#ffb000]">{enclaveRec.signingKey}</span>
              </div>
              <div className="break-all text-[#7f8d9c]">
                GGUF_SHA256: <span className="text-[#00ff66]">{enclaveRec.ggufSha256}</span>
              </div>
            </div>
          )}

          {/* Interactive PromptRequestPDA Submission Builder */}
          <div className="space-y-2 border border-[#1e2630] bg-[#050607] p-3">
            <div className="text-[11px] font-bold text-[#e4ebf1]">
              COMPOSE PROMPT_REQUEST_PDA (`0x01 RequestInference`)
            </div>
            <textarea
              rows={2}
              value={promptText}
              onChange={(e) => setPromptText(e.target.value)}
              className="w-full border border-[#1e2630] bg-[#0b0d10] p-2 text-[#e4ebf1] focus:border-[#00ff66] focus:outline-none"
            />
            <div className="grid grid-cols-3 gap-2">
              <input
                type="text"
                value={oracleProg}
                onChange={(e) => setOracleProg(e.target.value)}
                placeholder="Oracle Program ID"
                className="border border-[#1e2630] bg-[#0b0d10] px-2 py-1 text-[11px]"
              />
              <input
                type="text"
                value={feeLamports}
                onChange={(e) => setFeeLamports(e.target.value)}
                placeholder="Fee lamports (>=2M)"
                className="border border-[#1e2630] bg-[#0b0d10] px-2 py-1 text-[11px]"
              />
              <input
                type="text"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
                placeholder="Seed"
                className="border border-[#1e2630] bg-[#0b0d10] px-2 py-1 text-[11px]"
              />
            </div>
            <input
              type="text"
              value={callbackProg}
              onChange={(e) => setCallbackProg(e.target.value)}
              placeholder="Optional Consumer Callback Program ID..."
              className="w-full border border-[#1e2630] bg-[#0b0d10] px-2 py-1 text-[11px]"
            />
            <div className="flex items-center justify-between pt-1">
              <span className="text-[10px] text-[#7f8d9c]">TXV1 CLI COMMAND</span>
              <button
                type="button"
                onClick={async () => {
                  await navigator.clipboard.writeText(askCmd);
                  setCopiedAsk(true);
                  setTimeout(() => setCopiedAsk(false), 1500);
                }}
                className="border border-[#00ff66]/50 px-2 py-0.5 text-[10px] text-[#00ff66]"
              >
                {copiedAsk ? "COPIED" : "COPY CLI"}
              </button>
            </div>
            <pre className="overflow-x-auto whitespace-pre-wrap break-all bg-[#0b0d10] p-2 text-[10px] text-[#00ff66]">
              {askCmd}
            </pre>
          </div>

          {/* 184-byte OracleFulfillMessage Callback Receipt Inspector */}
          <div className="space-y-2 border border-[#1e2630] bg-[#050607] p-3">
            <div className="text-[11px] font-bold text-[#e4ebf1]">
              ORACLE CALLBACK RECEIPT INSPECTOR (184B `UNB_ORACLE_V1` ED25519)
            </div>
            <textarea
              rows={3}
              value={cbJson}
              onChange={(e) => setCbJson(e.target.value)}
              placeholder='{"request_pda":"...","manifest_pda":"...","prompt_sha256":"...","thinking_sha256":"...","output_sha256":"...","seed":1337,"enclave_signing_key":"...","signature_hex":"..."}'
              className="w-full border border-[#1e2630] bg-[#0b0d10] p-2 text-[10px] text-[#e4ebf1]"
            />
            <div className="flex items-center justify-between">
              <button
                type="button"
                onClick={checkCallbackReceipt}
                className="border border-[#00ff66] px-3 py-1 text-[11px] font-bold text-[#00ff66] hover:bg-[#00ff66] hover:text-black"
              >
                VERIFY CALLBACK ED25519
              </button>
              {cbValid !== null && (
                <span className={cbValid ? "font-bold text-[#00ff66]" : "font-bold text-[#ff3b5c]"}>
                  {cbValid ? "VALID UNB_ORACLE_V1 SIGNATURE" : "INVALID SIGNATURE"}
                </span>
              )}
            </div>
          </div>
        </section>
      </div>
    </main>
  );
}
