"use client";

import { useRef, type MouseEvent, type ReactNode } from "react";

export function LiquidGlass({
  children,
  className = "",
  rounded = "rounded-3xl",
  interactive = true,
}: {
  children: ReactNode;
  className?: string;
  rounded?: string;
  interactive?: boolean;
}) {
  const boxRef = useRef<HTMLDivElement | null>(null);

  const handlePointerMove = (e: MouseEvent<HTMLDivElement>) => {
    if (!interactive || !boxRef.current) return;
    const rect = boxRef.current.getBoundingClientRect();
    boxRef.current.style.setProperty("--mx", `${e.clientX - rect.left}px`);
    boxRef.current.style.setProperty("--my", `${e.clientY - rect.top}px`);
  };

  return (
    <div
      ref={boxRef}
      onMouseMove={handlePointerMove}
      className={`liquid-glass relative overflow-hidden ${rounded} ${className}`}
    >
      {interactive && (
        <div aria-hidden="true" className="liquid-sheen pointer-events-none" />
      )}
      <div className="relative z-10">{children}</div>
    </div>
  );
}
