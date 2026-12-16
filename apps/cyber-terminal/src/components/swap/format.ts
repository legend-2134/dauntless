// Raw-unit <-> decimal string helpers for the swap route (BigInt only, no floats).

export function parseUnits(text: string, decimals: number): bigint | null {
  const s = text.trim();
  if (!s) return null;
  if (!/^\d*\.?\d*$/.test(s) || s === ".") return null;
  const [whole, frac = ""] = s.split(".");
  if (frac.length > decimals) return null;
  const raw = BigInt((whole || "0") + frac.padEnd(decimals, "0"));
  return raw;
}

export function formatUnits(raw: bigint, decimals: number, maxFrac = decimals): string {
  const neg = raw < 0n;
  const v = neg ? -raw : raw;
  const base = 10n ** BigInt(decimals);
  const whole = (v / base).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  let frac = decimals > 0 ? (v % base).toString().padStart(decimals, "0").slice(0, maxFrac) : "";
  frac = frac.replace(/0+$/, "");
  return (neg ? "-" : "") + whole + (frac ? "." + frac : "");
}

export function formatInt(v: bigint | number): string {
  return v.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

export function bpsToPct(bps: number): string {
  return (bps / 100).toFixed(2) + "%";
}

export function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
