"use client";

import { useEffect, useState } from "react";
import SwapApp from "./SwapApp";

// Client-only mount of the swap UI and its wallet providers. The route's own chunks carry
// them, so they load on /swap only and are never server-rendered.
export function SwapLoader() {
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  if (!mounted) {
    return (
      <main className="mx-auto min-h-screen max-w-6xl px-6 py-8 font-mono-raw text-xs text-[#7f8d9c]">
        Loading swap...
      </main>
    );
  }
  return <SwapApp />;
}
