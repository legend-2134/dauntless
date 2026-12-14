import type { ReactNode } from "react";
import { WalletProviderShell } from "@/components/terminal/WalletProviderShell";

/**
 * `/terminal` route layout: the ONLY route segment mounting `@solana/wallet-adapter`.
 */
export default function TerminalLayout({ children }: { children: ReactNode }) {
  return <WalletProviderShell>{children}</WalletProviderShell>;
}
