"use client";

import { useState } from "react";
import { useWallet } from "@solana/wallet-adapter-react";
import { WalletMultiButton } from "@solana/wallet-adapter-react-ui";
import { bytesToHex } from "@/lib/receipt";
import type { TelemetryData } from "@/lib/types";

export interface HolderAuthHeaders {
  wallet: string;
  challengeB64: string;
  signatureHex: string;
}

interface Props {
  nodeUrl: string;
  telemetry: TelemetryData;
  freeRemaining: number;
  holderAuth: HolderAuthHeaders | null;
  onHolderAuth: (auth: HolderAuthHeaders | null) => void;
  x402Signature: string;
  onX402SignatureChange: (sig: string) => void;
}

export function SovereigntyDrawer({
  nodeUrl,
  telemetry,
  freeRemaining,
  holderAuth,
  onHolderAuth,
  x402Signature,
  onX402SignatureChange,
}: Props) {
  const { publicKey, signMessage, connected } = useWallet();
  const [copied, setCopied] = useState(false);
  const [authStatus, setAuthStatus] = useState<string | null>(null);
  const [signing, setSigning] = useState(false);

  const pullCommand = `dauntless pull --manifest ${telemetry.manifest_pda} --rpc https://api.mainnet-beta.solana.com --out dauntless-35b.gguf`;

  async function copyPullCmd() {
    await navigator.clipboard.writeText(pullCommand);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  /**
   * Non-custodial Sign-In With Solana (`signMessage` ONLY: zero gas, never requests a transaction!).
   */
  async function handleNonCustodialSignIn() {
    if (!publicKey || !signMessage) {
      setAuthStatus("Connect a wallet supporting signMessage first.");
      return;
    }
    setSigning(true);
    setAuthStatus(null);
    try {
      const walletB58 = publicKey.toBase58();
      const resp = await fetch(
        `${nodeUrl.replace(/\/$/, "")}/v1/auth/challenge?wallet=${encodeURIComponent(walletB58)}`
      );
      if (!resp.ok) {
        throw new Error(`Node returned HTTP ${resp.status}`);
      }
      const data = (await resp.json()) as { challenge: string };
      const msgBytes = new TextEncoder().encode(data.challenge);
      const sigBytes = await signMessage(msgBytes);
      const challengeB64 = btoa(
        String.fromCharCode(...Array.from(msgBytes))
      );
      onHolderAuth({
        wallet: walletB58,
        challengeB64,
        signatureHex: bytesToHex(sigBytes),
      });
      setAuthStatus("HOLDER CHALLENGE SIGNED (ZERO GAS · NO TX APPROVAL)");
    } catch (err) {
      setAuthStatus(
        err instanceof Error ? err.message : "Wallet sign-in failed"
      );
    } finally {
      setSigning(false);
    }
  }

  return (
    <aside className="flex flex-col gap-4 border-l border-[#1e2630] bg-[#0b0d10] p-4 text-xs">
      <div>
        <div className="text-[11px] font-bold tracking-widest text-[#00ff66]">
          SOVEREIGNTY DRAWER
        </div>
        <p className="mt-1 text-[11px] text-[#7f8d9c]">
          Pull the exact weights directly from Solana L1 or unlock unlimited
          holder access without blind transaction approvals.
        </p>
      </div>

      {/* 1-Click Pull Command */}
      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="flex items-center justify-between text-[10px] text-[#7f8d9c]">
          <span>L1 WEIGHT RECONSTRUCTION</span>
          <button
            type="button"
            onClick={copyPullCmd}
            className="border border-[#00ff66]/50 px-2 py-0.5 text-[#00ff66] hover:bg-[#00ff66] hover:text-black"
          >
            {copied ? "COPIED" : "1-CLICK COPY"}
          </button>
        </div>
        <pre className="mt-2 overflow-x-auto whitespace-pre-wrap break-all text-[11px] text-[#00ff66]">
          {pullCommand}
        </pre>
      </div>

      {/* Free Prompt Trial Counter */}
      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="flex items-center justify-between">
          <span className="text-[10px] text-[#7f8d9c]">FREE TRIAL QUOTA</span>
          <span
            className={`font-bold ${
              freeRemaining > 0 ? "text-[#00ff66]" : "text-[#ffb000]"
            }`}
          >
            {freeRemaining} / 5 LEFT
          </span>
        </div>
        <div className="mt-2 h-1.5 w-full bg-[#1e2630]">
          <div
            className="h-full bg-[#00ff66] transition-all"
            style={{ width: `${(Math.max(0, freeRemaining) / 5) * 100}%` }}
          />
        </div>
      </div>

      {/* Non-Custodial Wallet Holder Mode */}
      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="text-[10px] font-bold tracking-wider text-[#e4ebf1]">
          SPL HOLDER UNLOCK (SIGN-IN ONLY · ZERO GAS)
        </div>
        <p className="mt-1 text-[11px] text-[#7f8d9c]">
          Min hold: {telemetry.x402.min_hold_amount.toLocaleString()} raw units
          (checked via RPC, 60s cache). Never requests a transaction signature.
        </p>
        <div className="mt-3">
          <WalletMultiButton />
        </div>
        {connected && (
          <div className="mt-2 flex gap-2">
            <button
              type="button"
              disabled={signing}
              onClick={handleNonCustodialSignIn}
              className="flex-1 border border-[#00ff66] bg-[#00ff66]/10 px-3 py-1.5 font-bold text-[#00ff66] hover:bg-[#00ff66] hover:text-black disabled:opacity-50"
            >
              {signing ? "SIGNING CHALLENGE..." : "SIGN HOLDER CHALLENGE"}
            </button>
            {holderAuth && (
              <button
                type="button"
                onClick={() => {
                  onHolderAuth(null);
                  setAuthStatus("Signed out of holder session.");
                }}
                className="border border-[#1e2630] px-2 py-1.5 text-[#7f8d9c] hover:text-[#ff3b5c]"
              >
                CLEAR
              </button>
            )}
          </div>
        )}
        {authStatus && (
          <div className="mt-2 text-[11px] text-[#00ff66]">{authStatus}</div>
        )}
      </div>

      {/* Machine-to-Machine x402 Payment Header */}
      <div className="border border-[#1e2630] bg-[#050607] p-3">
        <div className="text-[10px] font-bold tracking-wider text-[#ffb000]">
          SOLANA x402 PAYMENT HEADER (OPTIONAL)
        </div>
        <p className="mt-1 text-[11px] text-[#7f8d9c]">
          Price: {telemetry.x402.amount_lamports.toLocaleString()} lamports
          (50% burn-vault / 50% operator split).
        </p>
        <input
          type="text"
          value={x402Signature}
          onChange={(e) => onX402SignatureChange(e.target.value)}
          placeholder="Settled Solana tx signature for X-PAYMENT..."
          className="mt-2 w-full border border-[#1e2630] bg-[#0b0d10] px-2 py-1.5 text-[11px] text-[#e4ebf1] focus:border-[#ffb000] focus:outline-none"
        />
      </div>

      {/* Sandbox & Sampling Specs */}
      <div className="border border-[#1e2630] bg-[#050607] p-3 text-[11px] text-[#7f8d9c]">
        <div className="text-[10px] font-bold text-[#e4ebf1]">
          NODE CAPABILITIES
        </div>
        <div className="mt-1.5 space-y-1">
          <div>
            SANDBOX:{" "}
            <span className="text-[#00ff66]">
              {telemetry.sandbox_capabilities.backend}
            </span>
          </div>
          <div>
            NET ISOLATED:{" "}
            <span className="text-[#e4ebf1]">
              {telemetry.sandbox_capabilities.network_isolated ? "YES" : "NO"}
            </span>
          </div>
          <div>
            DEFAULTS: temp={telemetry.sampling_defaults.temperature} top_p=
            {telemetry.sampling_defaults.top_p} min_p=
            {telemetry.sampling_defaults.min_p} top_k=
            {telemetry.sampling_defaults.top_k}
          </div>
        </div>
      </div>
    </aside>
  );
}
