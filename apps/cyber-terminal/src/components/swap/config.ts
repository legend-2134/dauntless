// Route configuration from public env vars (inlined at build time).

export const RPC_URL = process.env.NEXT_PUBLIC_SOLANA_RPC || "https://api.devnet.solana.com";
export const POOL_SOL = process.env.NEXT_PUBLIC_PROPAMM_POOL || "";
export const POOL_USDC = process.env.NEXT_PUBLIC_PROPAMM_POOL_USDC || "";
/** Deployed Solana Mainnet PROPAMM program (2026-12-16); override with NEXT_PUBLIC_PROPAMM_PROGRAM. */
export const MAINNET_PROGRAM_ID = "9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy";
export const PROGRAM_ID = process.env.NEXT_PUBLIC_PROPAMM_PROGRAM || MAINNET_PROGRAM_ID;

/** Preview mode: no live pool configured, the card runs on fixture state. */
export const IS_PREVIEW = !POOL_SOL;

export type QuoteAsset = "SOL" | "USDC";

export function poolAddressFor(asset: QuoteAsset): string {
  return asset === "SOL" ? POOL_SOL : POOL_USDC;
}

export function clusterLabel(rpc: string): string {
  if (rpc.includes("devnet")) return "devnet";
  if (rpc.includes("testnet")) return "testnet";
  // The dauntless.rip relay (/api/rpc) forwards to Solana mainnet-beta.
  if (rpc.includes("mainnet") || rpc.includes("dauntless.rip/api/rpc")) return "mainnet-beta";
  return "custom";
}

export function explorerTx(sig: string): string {
  const c = clusterLabel(RPC_URL);
  const q = c === "mainnet-beta" ? "" : c === "custom" ? `?cluster=custom&customUrl=${encodeURIComponent(RPC_URL)}` : `?cluster=${c}`;
  return `https://explorer.solana.com/tx/${sig}${q}`;
}
