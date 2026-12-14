"use client";

import { useEffect, useMemo, useState } from "react";
import { createPortal } from "react-dom";
import {
  ConnectionProvider,
  WalletProvider,
  useWallet,
} from "@solana/wallet-adapter-react";
import {
  WalletModalProvider,
  WalletMultiButton,
} from "@solana/wallet-adapter-react-ui";
import {
  PhantomWalletAdapter,
  SolflareWalletAdapter,
} from "@solana/wallet-adapter-wallets";
import "@solana/wallet-adapter-react-ui/styles.css";
import { bytesToHex } from "@/lib/receipt";

export interface VipAuthProof {
  wallet: string;
  challenge: string;
  signature: string;
  balance: number;
}

const STANDBY_MSG =
  "ARK STANDBY // AWAITING $DAUNTLESS MAINNET MINT & NODE HANDSHAKE";

function VipInner({
  nodeUrl,
  mintAddress,
  onVerified,
  onClose,
}: {
  nodeUrl: string;
  mintAddress: string;
  onVerified: (proof: VipAuthProof) => void;
  onClose: () => void;
}) {
  const { publicKey, signMessage, connected } = useWallet();
  const [busy, setBusy] = useState(false);
  const [copiedCa, setCopiedCa] = useState(false);
  const enclaveOnline = Boolean(nodeUrl) && Boolean(mintAddress);
  const [status, setStatus] = useState<string>(
    enclaveOnline
      ? "Connect a Solana wallet and sign a zero-gas SIWS challenge to verify live $DAUNTLESS SPL ownership and unlock all Ark models."
      : STANDBY_MSG
  );
  const [isError, setIsError] = useState(!enclaveOnline);

  useEffect(() => {
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [onClose]);

  async function handleVerify() {
    if (!enclaveOnline) {
      setIsError(true);
      setStatus(STANDBY_MSG);
      return;
    }
    if (!publicKey || !signMessage) {
      setIsError(true);
      setStatus("Connect a wallet supporting off-chain signMessage() first.");
      return;
    }

    setBusy(true);
    setIsError(false);
    try {
      const walletStr = publicKey.toBase58();
      const base = nodeUrl.replace(/\/$/, "");

      const chRes = await fetch(
        `${base}/v1/auth/challenge?wallet=${encodeURIComponent(walletStr)}`,
        { signal: AbortSignal.timeout(8000) }
      );
      if (!chRes.ok) {
        throw new Error(STANDBY_MSG);
      }
      const chJson = (await chRes.json()) as { challenge?: string };
      if (!chJson.challenge) {
        throw new Error("Node returned malformed SIWS challenge.");
      }

      const msgBytes = new TextEncoder().encode(chJson.challenge);
      const sigBytes = await signMessage(msgBytes);
      const challengeB64 = btoa(
        String.fromCharCode(...Array.from(msgBytes))
      );
      const signatureHex = bytesToHex(sigBytes);

      const verifyRes = await fetch(`${base}/v1/auth/siws`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          wallet: walletStr,
          challenge: challengeB64,
          signature: signatureHex,
        }),
        signal: AbortSignal.timeout(10000),
      });

      const verifyJson = (await verifyRes.json().catch(() => ({}))) as {
        verified?: boolean;
        balance?: number;
        error?: string;
      };

      if (!verifyRes.ok || !verifyJson.verified) {
        throw new Error(
          verifyJson.error ||
            "Insufficient $DAUNTLESS SPL balance or invalid SIWS signature."
        );
      }

      onVerified({
        wallet: walletStr,
        challenge: challengeB64,
        signature: signatureHex,
        balance: verifyJson.balance ?? 0,
      });
      onClose();
    } catch (err) {
      const msg =
        err instanceof Error &&
        err.name !== "AbortError" &&
        err.message !== "Failed to fetch"
          ? err.message
          : STANDBY_MSG;
      setIsError(true);
      setStatus(msg);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="$DAUNTLESS Ark Holder Verification"
      onClick={onClose}
      className="fixed inset-0 z-[200] bg-black/85 flex items-center justify-center p-4 font-mono-raw"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-md min-w-0 bg-[#000000] border border-[#262626] p-5 space-y-4 text-[#F2F2F2] shadow-2xl"
      >
        <div className="flex items-center justify-between gap-3 border-b border-[#181818] pb-3">
          <span className="text-[11px] tracking-[0.16em] uppercase truncate">
            $DAUNTLESS // ARK HOLDER VERIFICATION
          </span>
          <button
            type="button"
            onClick={onClose}
            className="px-2 py-0.5 border border-[#262626] text-[10px] text-[#888888] hover:text-white shrink-0"
          >
            [ESC]
          </button>
        </div>

        <div className="flex items-center justify-between gap-2 px-3 py-2 border border-[#1a1a1a] bg-[#060606] text-[10px] min-w-0">
          <span className="text-[#888888] truncate">
            CA: {mintAddress.slice(0, 6)}...{mintAddress.slice(-4)}
          </span>
          <button
            type="button"
            onClick={() => {
              void navigator.clipboard?.writeText(mintAddress);
              setCopiedCa(true);
              setTimeout(() => setCopiedCa(false), 1500);
            }}
            className="text-[#d4d4d4] hover:text-white shrink-0"
          >
            {copiedCa ? "[COPIED]" : "[COPY CA]"}
          </button>
        </div>

        <div
          className={`p-3 border text-[11px] leading-relaxed break-words ${
            isError
              ? "border-[#3a1f24] bg-[#0d0507] text-[#f4a4b4]"
              : "border-[#1d1d1d] bg-[#060606] text-[#b8b8b8]"
          }`}
        >
          {status}
        </div>

        <div className="flex flex-col gap-3">
          <WalletMultiButton />
          <button
            type="button"
            disabled={busy || (!connected && enclaveOnline)}
            onClick={() => void handleVerify()}
            className="w-full py-2.5 bg-[#F2F2F2] hover:bg-white disabled:opacity-35 text-[#000000] text-[11px] font-semibold tracking-[0.14em] uppercase"
          >
            {busy
              ? "VERIFYING_SPL_BALANCE..."
              : "VERIFY $DAUNTLESS OWNERSHIP (0 GAS)"}
          </button>
        </div>

        <div className="text-[10px] text-[#666666] border-t border-[#141414] pt-2.5 leading-relaxed">
          SECURITY INVARIANT: Uses off-chain <code>signMessage()</code> only.
          Never requests on-chain transfers or blind transaction approvals.
        </div>
      </div>
    </div>
  );
}

export default function LazyVipWalletModal({
  nodeUrl,
  mintAddress,
  onVerified,
  onClose,
}: {
  nodeUrl: string;
  mintAddress: string;
  onVerified: (proof: VipAuthProof) => void;
  onClose: () => void;
}) {
  const [mounted, setMounted] = useState(false);
  const endpoint =
    process.env.NEXT_PUBLIC_SOLANA_RPC || "https://api.mainnet-beta.solana.com";
  const wallets = useMemo(
    () => [new PhantomWalletAdapter(), new SolflareWalletAdapter()],
    []
  );

  useEffect(() => {
    setMounted(true);
  }, []);

  if (!mounted) return null;

  return createPortal(
    <ConnectionProvider endpoint={endpoint}>
      <WalletProvider wallets={wallets} autoConnect={false}>
        <WalletModalProvider>
          <VipInner
            nodeUrl={nodeUrl}
            mintAddress={mintAddress}
            onVerified={onVerified}
            onClose={onClose}
          />
        </WalletModalProvider>
      </WalletProvider>
    </ConnectionProvider>,
    document.body
  );
}
