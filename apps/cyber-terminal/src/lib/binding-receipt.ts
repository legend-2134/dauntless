import * as ed from "@noble/ed25519";
import {
  bytesToHex,
  decodeBase58,
  hexToBytes,
  sha256Hex,
  verifyInferenceReceipt,
  type InferenceReceipt,
} from "./receipt";

/** Exact 16-byte domain prefix matching Rust `BINDING_RECEIPT_DOMAIN = *b"DAUNTLESS_RCPT2\0"`. */
export const BINDING_RECEIPT_DOMAIN = new Uint8Array([
  0x44, 0x41, 0x55, 0x4e, 0x54, 0x4c, 0x45, 0x53,
  0x53, 0x5f, 0x52, 0x43, 0x50, 0x54, 0x32, 0x00,
]);

export interface BindingReceipt {
  version: string;
  model_id: string;
  weights_root: string;
  prompt_hash: string;
  output_hash: string;
  kv_checkpoint_hash: string;
  prev_receipt_hash: string;
  timestamp: number;
  node_pubkey: string;
  signature: string;
}

export interface DualSignedVerifiedBundle {
  type: "dual_signed_bundle";
  version: string;
  model_id: string;
  weights_root: string;
  prompt_hash: string;
  output_hash: string;
  operatorA: string;
  operatorB: string;
  receiptA: BindingReceipt;
  receiptB: BindingReceipt;
  verifiedAt?: number;
}

export interface SessionTurnRecord {
  turnIndex: number;
  verified: boolean;
  toolOutputHash: string;
  receiptHash: string;
  receipt: BindingReceipt;
  dualBundle?: DualSignedVerifiedBundle;
}

export interface HashChainedSessionBundle {
  type: "hash_chained_session";
  version: string;
  sessionId: string;
  initialReceiptHash: string;
  turns: SessionTurnRecord[];
}

export interface UniversalVerificationResult {
  kind:
    | "legacy_v1_receipt"
    | "binding_v2_receipt"
    | "dual_signed_bundle"
    | "hash_chained_session"
    | "unknown";
  valid: boolean;
  summary: string;
  checks: Array<{ label: string; pass: boolean; detail?: string }>;
  details?: Record<string, unknown>;
  error?: string;
}

export function buildBindingReceiptPreimage(
  receipt: Omit<BindingReceipt, "signature">
): Uint8Array {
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

export async function computeChainedSessionHash(
  prevReceiptHashHex: string,
  toolOutputHashHex: string,
  outputHashHex: string
): Promise<string> {
  const prev = hexToBytes(prevReceiptHashHex);
  const tool = hexToBytes(toolOutputHashHex);
  const out = hexToBytes(outputHashHex);
  if (prev.length !== 32 || tool.length !== 32 || out.length !== 32) {
    throw new Error("Session chain hash inputs must be 32-byte hex strings");
  }
  const combined = new Uint8Array(96);
  combined.set(prev, 0);
  combined.set(tool, 32);
  combined.set(out, 64);
  return sha256Hex(combined);
}

export async function verifyBindingReceiptV2(
  receipt: BindingReceipt,
  content?: { prompt?: string; output?: string }
): Promise<UniversalVerificationResult> {
  try {
    const pubkey = decodeBase58(receipt.node_pubkey);
    const sig = hexToBytes(receipt.signature);
    if (pubkey.length !== 32 || sig.length !== 64) {
      return {
        kind: "binding_v2_receipt",
        valid: false,
        summary: "Malformed node_pubkey or Ed25519 signature length",
        checks: [{ label: "Key & signature length", pass: false }],
        error: "Malformed node_pubkey or Ed25519 signature length",
      };
    }

    const preimage = buildBindingReceiptPreimage(receipt);
    const sigOk = await ed.verifyAsync(sig, preimage, pubkey);

    const checks: Array<{ label: string; pass: boolean; detail?: string }> = [
      {
        label: "Ed25519 signature (DAUNTLESS_RCPT2)",
        pass: sigOk,
        detail: receipt.node_pubkey,
      },
      {
        label: "Canonical weights_root (32B)",
        pass: receipt.weights_root.length === 64,
        detail: receipt.weights_root,
      },
    ];

    let allOk = sigOk;
    if (content?.prompt && content.prompt.length > 0) {
      const h = await sha256Hex(content.prompt);
      const match = h === receipt.prompt_hash.toLowerCase();
      checks.push({ label: "Prompt SHA-256 match", pass: match, detail: h });
      allOk = allOk && match;
    }
    if (content?.output && content.output.length > 0) {
      const h = await sha256Hex(content.output);
      const match = h === receipt.output_hash.toLowerCase();
      checks.push({ label: "Output SHA-256 match", pass: match, detail: h });
      allOk = allOk && match;
    }

    return {
      kind: "binding_v2_receipt",
      valid: allOk,
      summary: allOk
        ? `VALID // Binding Receipt v${receipt.version} signed by ${receipt.node_pubkey}`
        : "INVALID // Binding Receipt verification failed",
      checks,
      details: {
        model_id: receipt.model_id,
        weights_root: receipt.weights_root,
        prompt_hash: receipt.prompt_hash,
        output_hash: receipt.output_hash,
        kv_checkpoint_hash: receipt.kv_checkpoint_hash,
        prev_receipt_hash: receipt.prev_receipt_hash,
        timestamp: receipt.timestamp,
      },
      error: allOk ? undefined : "Signature or digest mismatch",
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      kind: "binding_v2_receipt",
      valid: false,
      summary: `INVALID // ${msg}`,
      checks: [{ label: "Receipt parse", pass: false, detail: msg }],
      error: msg,
    };
  }
}

export async function verifyDualBundleV2(
  bundle: DualSignedVerifiedBundle
): Promise<UniversalVerificationResult> {
  const [resA, resB] = await Promise.all([
    verifyBindingReceiptV2(bundle.receiptA),
    verifyBindingReceiptV2(bundle.receiptB),
  ]);

  const distinctPubkeys = bundle.receiptA.node_pubkey !== bundle.receiptB.node_pubkey;
  const distinctOperators = bundle.operatorA !== bundle.operatorB;
  const weightsMatch =
    bundle.receiptA.weights_root.toLowerCase() === bundle.receiptB.weights_root.toLowerCase() &&
    bundle.receiptA.weights_root.toLowerCase() === bundle.weights_root.toLowerCase();
  const promptMatch =
    bundle.receiptA.prompt_hash.toLowerCase() === bundle.receiptB.prompt_hash.toLowerCase() &&
    bundle.receiptA.prompt_hash.toLowerCase() === bundle.prompt_hash.toLowerCase();
  const outputMatch =
    bundle.receiptA.output_hash.toLowerCase() === bundle.receiptB.output_hash.toLowerCase() &&
    bundle.receiptA.output_hash.toLowerCase() === bundle.output_hash.toLowerCase();

  const valid =
    resA.valid &&
    resB.valid &&
    distinctPubkeys &&
    distinctOperators &&
    weightsMatch &&
    promptMatch &&
    outputMatch;

  return {
    kind: "dual_signed_bundle",
    valid,
    summary: valid
      ? `VALID // Dual-Signed verify: true Bundle (${bundle.operatorA} + ${bundle.operatorB})`
      : "INVALID // Dual-Signed Bundle failed cryptographic checks",
    checks: [
      { label: `Operator A signature (${bundle.operatorA})`, pass: resA.valid, detail: bundle.receiptA.node_pubkey },
      { label: `Operator B signature (${bundle.operatorB})`, pass: resB.valid, detail: bundle.receiptB.node_pubkey },
      { label: "Distinct bonded nodes & operators", pass: distinctPubkeys && distinctOperators },
      { label: "Identical weights_root", pass: weightsMatch, detail: bundle.weights_root },
      { label: "Identical prompt_hash", pass: promptMatch, detail: bundle.prompt_hash },
      { label: "Bit-identical output_hash", pass: outputMatch, detail: bundle.output_hash },
    ],
    error: valid ? undefined : "One or more dual-bundle invariants failed",
  };
}

export async function verifySessionBundleV2(
  bundle: HashChainedSessionBundle
): Promise<UniversalVerificationResult> {
  const checks: Array<{ label: string; pass: boolean; detail?: string }> = [];
  let prevHash = bundle.initialReceiptHash.toLowerCase();
  let allOk = true;

  for (let i = 0; i < bundle.turns.length; i++) {
    const turn = bundle.turns[i];
    const rcptRes = await verifyBindingReceiptV2(turn.receipt);
    const prevLinkOk = turn.receipt.prev_receipt_hash.toLowerCase() === prevHash;
    const expectedChainHash = await computeChainedSessionHash(
      prevHash,
      turn.toolOutputHash,
      turn.receipt.output_hash
    );
    const chainOk = expectedChainHash === turn.receiptHash.toLowerCase();
    let dualOk = true;
    if (turn.dualBundle) {
      dualOk = (await verifyDualBundleV2(turn.dualBundle)).valid;
    }

    const turnOk = rcptRes.valid && prevLinkOk && chainOk && dualOk;
    checks.push({
      label: `Turn #${turn.turnIndex} (${turn.verified ? "verify: true dual-signed" : "verify: false signed"})`,
      pass: turnOk,
      detail: `chain=${turn.receiptHash.slice(0, 16)}...`,
    });
    if (!turnOk) {
      allOk = false;
      break;
    }
    prevHash = expectedChainHash;
  }

  return {
    kind: "hash_chained_session",
    valid: allOk && bundle.turns.length > 0,
    summary:
      allOk && bundle.turns.length > 0
        ? `VALID // Hash-Chained Agent Session (${bundle.turns.length} turns verified)`
        : "INVALID // Hash-Chained Session integrity failure",
    checks,
    details: { sessionId: bundle.sessionId, turns: bundle.turns.length },
    error: allOk ? undefined : "Hash chain or turn signature verification failed",
  };
}

/** Auto-detects and verifies V1 receipt, V2 binding receipt, dual-signed bundle, or session chain. */
export async function verifyUniversalPayload(
  rawJson: string,
  content?: { prompt?: string; thinking?: string; output?: string }
): Promise<UniversalVerificationResult> {
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(rawJson) as Record<string, unknown>;
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Invalid JSON";
    return {
      kind: "unknown",
      valid: false,
      summary: `INVALID JSON // ${msg}`,
      checks: [{ label: "JSON parse", pass: false, detail: msg }],
      error: msg,
    };
  }

  // Unwrap OpenAI completion wrapper if user pasted an entire `/v1/chat/completions` JSON response
  if (
    parsed.binding_receipt &&
    typeof parsed.binding_receipt === "object" &&
    !("type" in parsed)
  ) {
    parsed = parsed.binding_receipt as Record<string, unknown>;
  }

  if (parsed.type === "dual_signed_bundle") {
    return verifyDualBundleV2(parsed as unknown as DualSignedVerifiedBundle);
  }
  if (parsed.type === "hash_chained_session") {
    return verifySessionBundleV2(parsed as unknown as HashChainedSessionBundle);
  }
  if (
    typeof parsed.weights_root === "string" &&
    typeof parsed.output_hash === "string" &&
    typeof parsed.node_pubkey === "string" &&
    typeof parsed.signature === "string"
  ) {
    return verifyBindingReceiptV2(parsed as unknown as BindingReceipt, content);
  }
  if (
    typeof parsed.manifest_pda === "string" &&
    typeof parsed.output_sha256 === "string" &&
    typeof parsed.signature === "string"
  ) {
    const checkContent =
      content &&
      ((content.prompt && content.prompt.length > 0) ||
        (content.thinking && content.thinking.length > 0) ||
        (content.output && content.output.length > 0))
        ? {
            prompt: content.prompt ?? "",
            thinking: content.thinking ?? "",
            output: content.output ?? "",
          }
        : undefined;
    const res = await verifyInferenceReceipt(
      parsed as unknown as InferenceReceipt,
      checkContent
    );
    return {
      kind: "legacy_v1_receipt",
      valid: res.valid,
      summary: res.valid
        ? "VALID // Legacy 168-byte UNBOUND_RCPT_V1 Ed25519 Receipt"
        : `INVALID // ${res.error ?? "Legacy V1 receipt verification failed"}`,
      checks: [
        { label: "Ed25519 signature (UNBOUND_RCPT_V1)", pass: res.signatureValid },
        ...(res.promptHashValid !== undefined
          ? [{ label: "Prompt SHA-256", pass: res.promptHashValid }]
          : []),
        ...(res.thinkingHashValid !== undefined
          ? [{ label: "Thinking SHA-256", pass: res.thinkingHashValid }]
          : []),
        ...(res.outputHashValid !== undefined
          ? [{ label: "Output SHA-256", pass: res.outputHashValid }]
          : []),
      ],
      error: res.error,
    };
  }

  return {
    kind: "unknown",
    valid: false,
    summary: "UNRECOGNIZED PAYLOAD // Expected V1/V2 receipt, dual-signed bundle, or hash-chained session",
    checks: [{ label: "Schema recognition", pass: false }],
    error: "Unrecognized receipt or bundle schema",
  };
}

export { bytesToHex };
