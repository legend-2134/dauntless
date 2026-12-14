import * as ed from "@noble/ed25519";
import { bytesToHex, decodeBase58, encodeBase58, hexToBytes } from "./receipt";

export const REFLEX_LOGIT_LABELS = [
  "safe_score",
  "rug_risk",
  "honeypot_risk",
  "drainer_hook_risk",
  "lp_pull_risk",
  "wash_volume_risk",
  "alpha_signal",
  "confidence",
] as const;

// Opaque SHA-256 derived discriminators & domain prefix matching Rust `onchain.rs`
export const REFLEX_DISCRIMINATOR = new Uint8Array([
  0x4a, 0x80, 0x4b, 0x6b, 0x24, 0xa8, 0xab, 0xec,
]);

export const ENCLAVE_DISCRIMINATOR = new Uint8Array([
  0xa2, 0xd6, 0x6d, 0x66, 0xf0, 0xcf, 0xfd, 0xe6,
]);

export const ORACLE_FULFILL_DOMAIN = new Uint8Array([
  0xa2, 0xba, 0x8a, 0x8b, 0xbf, 0xd0, 0x7e, 0xf7,
  0xc9, 0x44, 0x70, 0x41, 0x90, 0xde, 0x20, 0xbd,
]);

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export const ORACLE_FULFILL_MSG_LEN = 184;

export interface ReflexHeaderDecoded {
  modelId: number;
  frozen: boolean;
  bump: number;
  parentManifestPda: string;
  distillSha256: string;
  uploadedBytes: number;
  authority: string;
  tollLamports: number;
}

export interface EnclaveRecordDecoded {
  signingKey: string;
  payoutAuthority: string;
  manifestPda: string;
  ggufSha256: string;
  enclaveMeasurement: string;
  expiresAtSlot: number;
  hwType: "DeterministicOptimistic" | "AmdSevSnp" | "IntelTdx";
  active: boolean;
  bump: number;
}

export interface OracleCallbackReceipt {
  request_pda: string;
  manifest_pda: string;
  prompt_sha256: string;
  thinking_sha256: string;
  output_sha256: string;
  seed: number;
  enclave_signing_key: string;
  signature_hex: string;
}

export function decodeReflexHeader(raw: Uint8Array): ReflexHeaderDecoded {
  if (raw.length < 128) throw new Error("ReflexWeightsPDA account < 128 bytes");
  if (!bytesEqual(raw.slice(0, 8), REFLEX_DISCRIMINATOR)) {
    throw new Error("Invalid opaque reflex discriminator");
  }
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  return {
    modelId: view.getUint16(8, true),
    frozen: raw[10] === 1,
    bump: raw[11],
    parentManifestPda: encodeBase58(raw.slice(12, 44)),
    distillSha256: bytesToHex(raw.slice(44, 76)),
    uploadedBytes: view.getUint32(76, true),
    authority: encodeBase58(raw.slice(80, 112)),
    tollLamports: Number(view.getBigUint64(112, true)),
  };
}

export function decodeEnclaveRecord(raw: Uint8Array): EnclaveRecordDecoded {
  if (raw.length < 168) throw new Error("EnclaveRecordPDA account < 168 bytes");
  if (!bytesEqual(raw.slice(0, 8), ENCLAVE_DISCRIMINATOR)) {
    throw new Error("Invalid opaque enclave discriminator");
  }
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const hwMap = ["DeterministicOptimistic", "AmdSevSnp", "IntelTdx"] as const;
  return {
    signingKey: encodeBase58(raw.slice(8, 40)),
    payoutAuthority: encodeBase58(raw.slice(40, 72)),
    manifestPda: encodeBase58(raw.slice(72, 104)),
    ggufSha256: bytesToHex(raw.slice(104, 136)),
    enclaveMeasurement: bytesToHex(raw.slice(136, 152)),
    expiresAtSlot: Number(view.getBigUint64(152, true)),
    hwType: hwMap[raw[160]] ?? "DeterministicOptimistic",
    active: raw[161] === 1,
    bump: raw[162],
  };
}

/** Builds the canonical 184-byte `OracleFulfillMessage` matching Rust `onchain.rs`. */
export function buildOracleFulfillMessage(rcpt: OracleCallbackReceipt): Uint8Array {
  const reqPda = decodeBase58(rcpt.request_pda);
  const manifestPda = decodeBase58(rcpt.manifest_pda);
  const pSha = hexToBytes(rcpt.prompt_sha256);
  const tSha = hexToBytes(rcpt.thinking_sha256);
  const oSha = hexToBytes(rcpt.output_sha256);
  if (
    reqPda.length !== 32 ||
    manifestPda.length !== 32 ||
    pSha.length !== 32 ||
    tSha.length !== 32 ||
    oSha.length !== 32
  ) {
    throw new Error("Invalid 32-byte field length in OracleCallbackReceipt");
  }
  const buf = new Uint8Array(ORACLE_FULFILL_MSG_LEN);
  const view = new DataView(buf.buffer);
  buf.set(ORACLE_FULFILL_DOMAIN, 0);
  buf.set(reqPda, 16);
  buf.set(manifestPda, 48);
  buf.set(pSha, 80);
  buf.set(tSha, 112);
  buf.set(oSha, 144);
  view.setBigUint64(176, BigInt(rcpt.seed), true);
  return buf;
}

export async function verifyOracleCallbackReceipt(
  rcpt: OracleCallbackReceipt
): Promise<boolean> {
  try {
    const pk = decodeBase58(rcpt.enclave_signing_key);
    const sig = hexToBytes(rcpt.signature_hex);
    if (pk.length !== 32 || sig.length !== 64) return false;
    const msg = buildOracleFulfillMessage(rcpt);
    return await ed.verifyAsync(sig, msg, pk);
  } catch {
    return false;
  }
}

export function base64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}
