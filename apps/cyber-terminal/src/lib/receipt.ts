import * as ed from "@noble/ed25519";

export const RECEIPT_DOMAIN = new Uint8Array([
  0x55, 0x4e, 0x42, 0x4f, 0x55, 0x4e, 0x44, 0x5f, // UNBOUND_
  0x52, 0x43, 0x50, 0x54, 0x5f, 0x56, 0x31, 0x00, // RCPT_V1\0
]);

export const RECEIPT_PREIMAGE_LEN = 168;

export type ValidReasoningEffort = "off" | "low" | "high" | "xhigh";

export const VALID_REASONING_EFFORTS: readonly ValidReasoningEffort[] = [
  "off",
  "low",
  "high",
  "xhigh",
] as const;

export function assertValidReasoningEffort(v: string): ValidReasoningEffort {
  if (v === "off" || v === "low" || v === "high" || v === "xhigh") {
    return v;
  }
  throw new Error(
    `Invalid DAUNTLESS-35B reasoning_effort '${v}'. Allowed values: off, low, high, xhigh.`
  );
}

export interface InferenceReceipt {
  manifest_pda: string;
  slot: number;
  prompt_sha256: string;
  thinking_sha256: string;
  output_sha256: string;
  seed: number;
  temp_bits: number;
  min_p_bits: number;
  node_pubkey: string;
  signature: string;
}

export interface ReceiptVerificationResult {
  valid: boolean;
  signatureValid: boolean;
  promptHashValid?: boolean;
  thinkingHashValid?: boolean;
  outputHashValid?: boolean;
  error?: string;
}

const BASE58_ALPHABET =
  "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BASE58_MAP = new Map<string, number>();
for (let i = 0; i < BASE58_ALPHABET.length; i++) {
  BASE58_MAP.set(BASE58_ALPHABET[i], i);
}

/** Zero-dependency canonical Base58 decoder (keeps `/` and `/verify` zero-bloat). */
export function decodeBase58(input: string): Uint8Array {
  if (input.length === 0) return new Uint8Array(0);
  const bytes: number[] = [0];
  for (let i = 0; i < input.length; i++) {
    const val = BASE58_MAP.get(input[i]);
    if (val === undefined) {
      throw new Error(`Invalid base58 character '${input[i]}'`);
    }
    let carry = val;
    for (let j = 0; j < bytes.length; j++) {
      carry += bytes[j] * 58;
      bytes[j] = carry & 0xff;
      carry >>= 8;
    }
    while (carry > 0) {
      bytes.push(carry & 0xff);
      carry >>= 8;
    }
  }
  let leadingZeros = 0;
  for (let i = 0; i < input.length && input[i] === "1"; i++) {
    leadingZeros++;
  }
  const out = new Uint8Array(leadingZeros + bytes.length);
  for (let i = 0; i < bytes.length; i++) {
    out[leadingZeros + i] = bytes[bytes.length - 1 - i];
  }
  return out;
}

export function encodeBase58(bytes: Uint8Array): string {
  if (bytes.length === 0) return "";
  const digits: number[] = [0];
  for (let i = 0; i < bytes.length; i++) {
    let carry = bytes[i];
    for (let j = 0; j < digits.length; j++) {
      carry += digits[j] << 8;
      digits[j] = carry % 58;
      carry = Math.floor(carry / 58);
    }
    while (carry > 0) {
      digits.push(carry % 58);
      carry = Math.floor(carry / 58);
    }
  }
  let out = "";
  for (let i = 0; i < bytes.length && bytes[i] === 0; i++) {
    out += "1";
  }
  for (let i = digits.length - 1; i >= 0; i--) {
    out += BASE58_ALPHABET[digits[i]];
  }
  return out;
}

export function hexToBytes(hex: string): Uint8Array {
  const clean = hex.trim().toLowerCase();
  if (clean.length % 2 !== 0) {
    throw new Error("Hex string must have even length");
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    const byte = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
    if (Number.isNaN(byte)) throw new Error("Invalid hex byte");
    out[i] = byte;
  }
  return out;
}

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

/** Browser & Node WebCrypto SHA-256 returning lowercase hex. */
export async function sha256Hex(input: string | Uint8Array): Promise<string> {
  const encoded =
    typeof input === "string" ? new TextEncoder().encode(input) : input;
  const copy = new Uint8Array(encoded.byteLength);
  copy.set(encoded);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", copy);
  return bytesToHex(new Uint8Array(digest));
}

export function float32ToBits(val: number): number {
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);
  view.setFloat32(0, val, true);
  return view.getUint32(0, true);
}

/**
 * Reconstructs the exact 168-byte canonical signing preimage matching Rust
 * `unbound_common::receipt::build_canonical_preimage`.
 */
export function buildCanonicalPreimage(receipt: InferenceReceipt): Uint8Array {
  const pda = decodeBase58(receipt.manifest_pda);
  if (pda.length !== 32) {
    throw new Error(`manifest_pda must decode to 32 bytes, got ${pda.length}`);
  }
  const promptSha = hexToBytes(receipt.prompt_sha256);
  const thinkingSha = hexToBytes(receipt.thinking_sha256);
  const outputSha = hexToBytes(receipt.output_sha256);
  if (promptSha.length !== 32 || thinkingSha.length !== 32 || outputSha.length !== 32) {
    throw new Error("SHA-256 fields must be 32 bytes each");
  }

  const buf = new Uint8Array(RECEIPT_PREIMAGE_LEN);
  const view = new DataView(buf.buffer);

  buf.set(RECEIPT_DOMAIN, 0);
  buf.set(pda, 16);
  view.setBigUint64(48, BigInt(receipt.slot), true);
  buf.set(promptSha, 56);
  buf.set(thinkingSha, 88);
  buf.set(outputSha, 120);
  view.setBigUint64(152, BigInt(receipt.seed), true);
  view.setUint32(160, receipt.temp_bits >>> 0, true);
  view.setUint32(164, receipt.min_p_bits >>> 0, true);
  return buf;
}

/**
 * Verifies an `InferenceReceipt` purely in-browser using `@noble/ed25519` + WebCrypto SHA-256.
 */
export async function verifyInferenceReceipt(
  receipt: InferenceReceipt,
  content?: { prompt: string; thinking: string; output: string | Uint8Array }
): Promise<ReceiptVerificationResult> {
  try {
    const pubkey = decodeBase58(receipt.node_pubkey);
    const sig = hexToBytes(receipt.signature);
    if (pubkey.length !== 32 || sig.length !== 64) {
      return {
        valid: false,
        signatureValid: false,
        error: "Malformed pubkey or Ed25519 signature length",
      };
    }

    const preimage = buildCanonicalPreimage(receipt);
    const signatureValid = await ed.verifyAsync(sig, preimage, pubkey);
    if (!signatureValid) {
      return {
        valid: false,
        signatureValid: false,
        error: "Ed25519 signature verification failed",
      };
    }

    if (!content) {
      return { valid: true, signatureValid: true };
    }

    const [pHash, tHash, oHash] = await Promise.all([
      sha256Hex(content.prompt),
      sha256Hex(content.thinking),
      sha256Hex(content.output),
    ]);
    const promptHashValid = pHash === receipt.prompt_sha256.toLowerCase();
    const thinkingHashValid = tHash === receipt.thinking_sha256.toLowerCase();
    const outputHashValid = oHash === receipt.output_sha256.toLowerCase();
    const valid =
      signatureValid && promptHashValid && thinkingHashValid && outputHashValid;

    return {
      valid,
      signatureValid,
      promptHashValid,
      thinkingHashValid,
      outputHashValid,
      error: valid ? undefined : "Content SHA-256 digest mismatch",
    };
  } catch (err) {
    return {
      valid: false,
      signatureValid: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
