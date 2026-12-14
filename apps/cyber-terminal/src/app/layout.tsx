import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL || "https://dauntless.rip"
  ),
  title: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
  description:
    "Permanent Solana L1 cryptographic integrity anchor and redundant ledger-history availability for frontier open-weight AI models (65,535 slots). Genesis Ark #0001: DAUNTLESS-35B (21.43 GB GGUF / 20.44 GB UNB1 across 5,235,387 txv1 chunks).",
  icons: {
    icon: "/icon.jpg",
    shortcut: "/icon.jpg",
    apple: "/icon.jpg",
  },
  openGraph: {
    title: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
    description:
      "Permanent Solana L1 integrity anchor with redundant ledger-history availability. Genesis Ark #0001: DAUNTLESS-35B (21.43 GB GGUF across 5,235,387 txv1 chunks). Zero kill-switches.",
    images: [
      {
        url: "/banner.jpg",
        width: 1600,
        height: 900,
        alt: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
      },
    ],
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
    description:
      "Permanent Solana L1 integrity anchors and redundant ledger-history availability for open-weight AI. Genesis Ark #0001 (DAUNTLESS-35B, 21.43 GB across 5,235,387 txv1 chunks) is live.",
    images: ["/banner.jpg"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-[#030309] text-white antialiased selection:bg-cyan-300/30 selection:text-cyan-100">
        {children}
      </body>
    </html>
  );
}
