import * as ed from "@noble/ed25519";
import type {
  BindingReceipt,
  DualBundleVerificationResult,
  DualSignedVerifiedBundle,
  HashChainedSessionBundle,
  ReceiptVerificationResult,
  SessionChainVerificationResult,
} from "./types.js";

/** Exact 16-byte domain prefix matching Rust `BINDING_RECEIPT_DOMAIN = *b"DAUNTLESS_RCPT2\0"`. */
export const BINDING_RECEIPT_DOMAIN = new Uint8Array([
  0x44, 0x41, 0x55, 0x4e, 0x54, 0x4c, 0x45, 0x53, // DAUNTLES
  0x53, 0x5f, 0x52, 0x43, 0x50, 0x54, 0x32, 0x00, // S_RCPT2\0
]);

export const ZERO_HASH_HEX =
  "0000000000000000000000000000000000000000000000000000000000000000";

const BASE58_ALPHABET =
  "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BASE58_MAP = new Map<string, number>();
for (let i = 0; i < BASE58_ALPHABET.length; i++) {
  BASE58_MAP.set(BASE58_ALPHABET[i], i);
}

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
    const b = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
    if (Number.isNaN(b)) throw new Error("Invalid hex byte");
    out[i] = b;
  }
  return out;
}

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function sha256Bytes(input: string | Uint8Array): Promise<Uint8Array> {
  const raw =
    typeof input === "string" ? new TextEncoder().encode(input) : input;
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  const digest = await globalThis.crypto.subtle.digest("SHA-256", copy);
  return new Uint8Array(digest);
}

export async function sha256Hex(input: string | Uint8Array): Promise<string> {
  return bytesToHex(await sha256Bytes(input));
}

/**
 * Reconstructs the exact canonical signing preimage matching Rust
 * `unbound_compute_node::binding_receipt::build_binding_preimage`.
 */
export function buildBindingReceiptPreimage(receipt: Omit<BindingReceipt, "signature">): Uint8Array {
  const enc = new TextEncoder();
  const vBytes = enc.encode(receipt.version);
  const mBytes = enc.encode(receipt.model_id);
  const weightsRoot = hexToBytes(receipt.weights_root);
  const promptHash = hexToBytes(receipt.prompt_hash);
  const outputHash = hexToBytes(receipt.output_hash);
  const kvHash = hexToBytes(receipt.kv_checkpoint_hash);
  const prevHash = hexToBytes(receipt.prev_receipt_hash);
  const nodePubkey = decodeBase58(receipt.node_pubkey);

  if (
    weightsRoot.length !== 32 ||
    promptHash.length !== 32 ||
    outputHash.length !== 32 ||
    kvHash.length !== 32 ||
    prevHash.length !== 32
  ) {
    throw new Error("All hash fields in BindingReceipt must be 32-byte hex strings");
  }
  if (nodePubkey.length !== 32) {
    throw new Error(`node_pubkey must decode to 32 bytes, got ${nodePubkey.length}`);
  }

  const totalLen = 16 + 2 + vBytes.length + 2 + mBytes.length + 32 * 6 + 8;
  const buf = new Uint8Array(totalLen);
  const view = new DataView(buf.buffer);
  let off = 0;

  buf.set(BINDING_RECEIPT_DOMAIN, off);
  off += 16;

  view.setUint16(off, vBytes.length, true);
  off += 2;
  buf.set(vBytes, off);
  off += vBytes.length;

  view.setUint16(off, mBytes.length, true);
  off += 2;
  buf.set(mBytes, off);
  off += mBytes.length;

  buf.set(weightsRoot, off);
  off += 32;
  buf.set(promptHash, off);
  off += 32;
  buf.set(outputHash, off);
  off += 32;
  buf.set(kvHash, off);
  off += 32;
  buf.set(prevHash, off);
  off += 32;

  view.setBigUint64(off, BigInt(receipt.timestamp), true);
  off += 8;

  buf.set(nodePubkey, off);
  return buf;
}

/** Signs a canonical `BindingReceipt` using an Ed25519 private key (32 bytes). */
export async function signBindingReceipt(
  privateKey32: Uint8Array,
  fields: Omit<BindingReceipt, "node_pubkey" | "signature">
): Promise<BindingReceipt> {
  const pubkey = await ed.getPublicKeyAsync(privateKey32);
  const node_pubkey = encodeBase58(pubkey);
  const unsigned = { ...fields, node_pubkey };
  const preimage = buildBindingReceiptPreimage(unsigned);
  const sig = await ed.signAsync(preimage, privateKey32);
  return {
    ...unsigned,
    signature: bytesToHex(sig),
  };
}

/** Computes canonical 32-byte receipt digest `SHA-256(preimage || sig)`. */
export async function computeReceiptHash(receipt: BindingReceipt): Promise<string> {
  const preimage = buildBindingReceiptPreimage(receipt);
  const sig = hexToBytes(receipt.signature);
  if (sig.length !== 64) {
    throw new Error("signature must be 64 bytes");
  }
  const combined = new Uint8Array(preimage.length + sig.length);
  combined.set(preimage, 0);
  combined.set(sig, preimage.length);
  return sha256Hex(combined);
}

/**
 * Computes canonical hash-chained agent session digest:
 * `receipt_hash_n = SHA-256(prev_receipt_hash || tool_output_hash || output_hash)`.
 */
export async function computeChainedSessionHash(
  prevReceiptHashHex: string,
  toolOutputHashHex: string,
  outputHashHex: string
): Promise<string> {
  const prev = hexToBytes(prevReceiptHashHex);
  const tool = hexToBytes(toolOutputHashHex);
  const out = hexToBytes(outputHashHex);
  if (prev.length !== 32 || tool.length !== 32 || out.length !== 32) {
    throw new Error("All chained session hash inputs must be 32-byte hex strings");
  }
  const combined = new Uint8Array(96);
  combined.set(prev, 0);
  combined.set(tool, 32);
  combined.set(out, 64);
  return sha256Hex(combined);
}

/** Verifies a single `BindingReceipt` cryptographically client-side. */
export async function verifyBindingReceipt(
  receipt: BindingReceipt,
  expected?: {
    promptBytes?: string | Uint8Array;
    outputBytes?: string | Uint8Array;
    expectedWeightsRoot?: string;
    expectedNodePubkey?: string;
  }
): Promise<ReceiptVerificationResult> {
  try {
    if (expected?.expectedNodePubkey && receipt.node_pubkey !== expected.expectedNodePubkey) {
      return {
        valid: false,
        signatureValid: false,
        error: `node_pubkey mismatch: expected ${expected.expectedNodePubkey}, got ${receipt.node_pubkey}`,
      };
    }

    const pubkey = decodeBase58(receipt.node_pubkey);
    const sig = hexToBytes(receipt.signature);
    if (pubkey.length !== 32 || sig.length !== 64) {
      return {
        valid: false,
        signatureValid: false,
        error: "Malformed Ed25519 node_pubkey or signature length",
      };
    }

    const preimage = buildBindingReceiptPreimage(receipt);
    const signatureValid = await ed.verifyAsync(sig, preimage, pubkey);
    if (!signatureValid) {
      return {
        valid: false,
        signatureValid: false,
        error: "Ed25519 signature verification failed",
      };
    }

    let promptHashValid: boolean | undefined;
    if (expected?.promptBytes !== undefined) {
      const h = await sha256Hex(expected.promptBytes);
      promptHashValid = h === receipt.prompt_hash.toLowerCase();
    }

    let outputHashValid: boolean | undefined;
    if (expected?.outputBytes !== undefined) {
      const h = await sha256Hex(expected.outputBytes);
      outputHashValid = h === receipt.output_hash.toLowerCase();
    }

    let weightsRootValid: boolean | undefined;
    if (expected?.expectedWeightsRoot !== undefined) {
      weightsRootValid =
        receipt.weights_root.toLowerCase() === expected.expectedWeightsRoot.toLowerCase();
    }

    const valid =
      signatureValid &&
      (promptHashValid ?? true) &&
      (outputHashValid ?? true) &&
      (weightsRootValid ?? true);

    const receiptHash = await computeReceiptHash(receipt);
    return {
      valid,
      signatureValid,
      promptHashValid,
      outputHashValid,
      weightsRootValid,
      receiptHash,
      error: valid ? undefined : "Receipt digest or weights_root mismatch",
    };
  } catch (err) {
    return {
      valid: false,
      signatureValid: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

/** Verifies a Dual-Signed `verify: true` Bundle client-side. */
export async function verifyDualSignedBundle(
  bundle: DualSignedVerifiedBundle
): Promise<DualBundleVerificationResult> {
  const [resA, resB] = await Promise.all([
    verifyBindingReceipt(bundle.receiptA),
    verifyBindingReceipt(bundle.receiptB),
  ]);

  const distinctNodes =
    bundle.receiptA.node_pubkey !== bundle.receiptB.node_pubkey &&
    bundle.operatorA !== bundle.operatorB;
  const weightsRootMatch =
    bundle.receiptA.weights_root.toLowerCase() === bundle.receiptB.weights_root.toLowerCase() &&
    bundle.receiptA.weights_root.toLowerCase() === bundle.weights_root.toLowerCase();
  const promptHashMatch =
    bundle.receiptA.prompt_hash.toLowerCase() === bundle.receiptB.prompt_hash.toLowerCase() &&
    bundle.receiptA.prompt_hash.toLowerCase() === bundle.prompt_hash.toLowerCase();
  const outputHashMatch =
    bundle.receiptA.output_hash.toLowerCase() === bundle.receiptB.output_hash.toLowerCase() &&
    bundle.receiptA.output_hash.toLowerCase() === bundle.output_hash.toLowerCase();

  const valid =
    resA.valid &&
    resB.valid &&
    distinctNodes &&
    weightsRootMatch &&
    promptHashMatch &&
    outputHashMatch;

  let error: string | undefined;
  if (!resA.valid) error = `Receipt A invalid: ${resA.error}`;
  else if (!resB.valid) error = `Receipt B invalid: ${resB.error}`;
  else if (!distinctNodes) error = "Dual bundle must come from two distinct nodes and operators";
  else if (!weightsRootMatch) error = "weights_root mismatch across dual receipts";
  else if (!promptHashMatch) error = "prompt_hash mismatch across dual receipts";
  else if (!outputHashMatch) error = "output_hash mismatch across dual receipts";

  return {
    valid,
    receiptAValid: resA.valid,
    receiptBValid: resB.valid,
    distinctNodes,
    weightsRootMatch,
    promptHashMatch,
    outputHashMatch,
    error,
  };
}

/** Verifies a multi-turn hash-chained agent session bundle client-side. */
export async function verifyHashChainedSession(
  bundle: HashChainedSessionBundle
): Promise<SessionChainVerificationResult> {
  let prevHash = bundle.initialReceiptHash.toLowerCase();
  for (let i = 0; i < bundle.turns.length; i++) {
    const turn = bundle.turns[i];
    const rcptCheck = await verifyBindingReceipt(turn.receipt);
    if (!rcptCheck.valid) {
      return {
        valid: false,
        turnsVerified: i,
        brokenAtTurn: i,
        error: `Turn ${i} receipt signature invalid: ${rcptCheck.error}`,
      };
    }
    if (turn.receipt.prev_receipt_hash.toLowerCase() !== prevHash) {
      return {
        valid: false,
        turnsVerified: i,
        brokenAtTurn: i,
        error: `Turn ${i} prev_receipt_hash mismatch (expected ${prevHash}, got ${turn.receipt.prev_receipt_hash})`,
      };
    }
    if (turn.dualBundle) {
      const dualCheck = await verifyDualSignedBundle(turn.dualBundle);
      if (!dualCheck.valid) {
        return {
          valid: false,
          turnsVerified: i,
          brokenAtTurn: i,
          error: `Turn ${i} dual bundle invalid: ${dualCheck.error}`,
        };
      }
    }
    const expectedChainHash = await computeChainedSessionHash(
      prevHash,
      turn.toolOutputHash,
      turn.receipt.output_hash
    );
    if (expectedChainHash !== turn.receiptHash.toLowerCase()) {
      return {
        valid: false,
        turnsVerified: i,
        brokenAtTurn: i,
        error: `Turn ${i} chained hash mismatch (expected ${expectedChainHash}, got ${turn.receiptHash})`,
      };
    }
    prevHash = expectedChainHash;
  }

  return {
    valid: true,
    turnsVerified: bundle.turns.length,
  };
}
