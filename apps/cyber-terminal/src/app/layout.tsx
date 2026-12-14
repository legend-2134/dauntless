import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL || "https://dauntless.rip"
  ),
  title: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
  description:
    "Putting every frontier open-source AI model permanently on-chain (65,535 sovereign L1 slots), beyond state bans, Hugging Face takedowns, and corporate kill-switches. Genesis Ark #0001: Qwen4-35B-A3B Obliterated (18.2 GB).",
  icons: {
    icon: "/icon.jpg",
    shortcut: "/icon.jpg",
    apple: "/icon.jpg",
  },
  openGraph: {
    title: "DAUNTLESS // The Permanent Solana L1 Open-Source AI Ark",
    description:
      "Putting every frontier open-source AI model permanently on-chain (65,535 L1 slots). Genesis Ark #0001: 35B Obliterated (18.2 GB across 4.66M txv1 chunks). Zero kill-switches.",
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
      "65,535 permanent Solana L1 slots for all open-source AI weights. Genesis Ark #0001 (35B Obliterated, 18.2 GB) is just the beginning.",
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
