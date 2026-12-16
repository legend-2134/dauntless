import type { Metadata } from "next";
import { SwapLoader } from "@/components/swap/SwapLoader";

export const metadata: Metadata = {
  title: "DAUNTLESS // PROPAMM Swap",
  description: "Swap SOL or USDC for $DAUNTLESS against the DAUNTLESS-PROPAMM neural market maker.",
  robots: { index: false, follow: false },
};

export default function SwapPage() {
  return <SwapLoader />;
}
