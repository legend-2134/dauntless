import {
  sha256Hex,
  verifyInferenceReceipt,
  type InferenceReceipt,
} from "./receipt";

export const EXPECTED_ARK0001_MANIFEST_PDA =
  "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66";

export const EXPECTED_NODE_PUBKEY =
  "E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d";

export interface XReceiptLookupResponse {
  tweet_id: string;
  created_at: number;
  tweet_text: string;
  raw_output?: string | null;
  receipt: InferenceReceipt;
}

export interface XReceiptVerificationReport {
  valid: boolean;
  tweetId: string;
  signatureValid: boolean;
  manifestPdaMatchesArk0001: boolean;
  nodePubkeyMatchesAttestedRig: boolean;
  outputHashValid: boolean;
  computedOutputSha256: string;
  expectedOutputSha256: string;
  attestedTextSource: "tweet_text" | "raw_output";
  error?: string;
}

/**
 * Extracts a numeric X/Twitter tweet_id from either a raw ID or an X/Twitter status URL
 * (e.g., `https://x.com/LucyQwen4/status/1900123456789012345?s=20`).
 */
export function parseTweetIdInput(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (/^\d{1,32}$/.test(trimmed)) {
    return trimmed;
  }
  const urlMatch = trimmed.match(
    /(?:https?:\/\/)?(?:www\.|mobile\.)?(?:x\.com|twitter\.com)\/(?:[A-Za-z0-9_]+\/status|i\/web\/status)\/(\d{1,32})(?:[/?#]|$)/i
  );
  return urlMatch ? urlMatch[1] : null;
}

/**
 * Verifies an X post receipt purely client-side in-browser:
 * - Ed25519 signature over canonical 168-byte `UNBOUND_RCPT_V1` preimage
 * - Frozen Solana mainnet `ARK #0001` ManifestPDA
 * - Boot-attested bare-metal node pubkey
 * - WebCrypto SHA-256 digest matching `receipt.output_sha256`
 */
export async function verifyXPostReceipt(
  record: XReceiptLookupResponse
): Promise<XReceiptVerificationReport> {
  const sigRes = await verifyInferenceReceipt(record.receipt);
  const attestedTextSource =
    record.raw_output && record.raw_output.length > 0
      ? "raw_output"
      : "tweet_text";
  const attestedText =
    attestedTextSource === "raw_output"
      ? (record.raw_output as string)
      : record.tweet_text;

  const computedOutputSha256 = await sha256Hex(attestedText);
  const expectedOutputSha256 = record.receipt.output_sha256.toLowerCase();
  const outputHashValid = computedOutputSha256 === expectedOutputSha256;
  const manifestPdaMatchesArk0001 =
    record.receipt.manifest_pda === EXPECTED_ARK0001_MANIFEST_PDA;
  const nodePubkeyMatchesAttestedRig =
    record.receipt.node_pubkey === EXPECTED_NODE_PUBKEY;

  const valid =
    sigRes.valid &&
    manifestPdaMatchesArk0001 &&
    nodePubkeyMatchesAttestedRig &&
    outputHashValid;

  let error = sigRes.error;
  if (!error && !manifestPdaMatchesArk0001) {
    error = "ManifestPDA does not match frozen ARK #0001 PDA";
  } else if (!error && !nodePubkeyMatchesAttestedRig) {
    error = "node_pubkey does not match boot-attested bare-metal rig";
  } else if (!error && !outputHashValid) {
    error = "output_sha256 does not match attested post text";
  }

  return {
    valid,
    tweetId: record.tweet_id,
    signatureValid: sigRes.signatureValid,
    manifestPdaMatchesArk0001,
    nodePubkeyMatchesAttestedRig,
    outputHashValid,
    computedOutputSha256,
    expectedOutputSha256,
    attestedTextSource,
    error,
  };
}
