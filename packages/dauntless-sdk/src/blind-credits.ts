import { bytesToHex, hexToBytes, sha256Bytes, sha256Hex } from "./receipt.js";

export const BLIND_FDH_DOMAIN = new TextEncoder().encode("DAUNTLESS_BLIND_FDH_V1");
export const BLIND_NULLIFIER_DOMAIN = new TextEncoder().encode("DAUNTLESS_NULLIFIER_V1");

export interface BlindMintPublicKey {
  n_hex: string;
  e_hex: string;
  denomination_tokens: number;
  modulus_bytes: number;
}

export interface BlindedTokenRequest {
  tokenIdHex: string;
  blindingFactorHex: string;
  blindedMessageHex: string;
  denominationTokens: number;
}

export interface UnblindedCreditToken {
  token_id_hex: string;
  signature_hex: string;
  denomination_tokens: number;
}

function bytesToBigInt(bytes: Uint8Array): bigint {
  let v = 0n;
  for (const b of bytes) {
    v = (v << 8n) | BigInt(b);
  }
  return v;
}

function hexToBigInt(hex: string): bigint {
  const clean = hex.trim().replace(/^0x/i, "");
  return BigInt(`0x${clean.length === 0 ? "0" : clean}`);
}

function bigIntToHex(v: bigint): string {
  const raw = v.toString(16);
  return raw.length % 2 === 0 ? raw : `0${raw}`;
}

export function modPow(base: bigint, exp: bigint, mod: bigint): bigint {
  if (mod === 1n) return 0n;
  let result = 1n;
  let b = ((base % mod) + mod) % mod;
  let e = exp;
  while (e > 0n) {
    if ((e & 1n) === 1n) {
      result = (result * b) % mod;
    }
    e >>= 1n;
    b = (b * b) % mod;
  }
  return result;
}

export function gcd(a: bigint, b: bigint): bigint {
  let x = a < 0n ? -a : a;
  let y = b < 0n ? -b : b;
  while (y !== 0n) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

export function modInverse(a: bigint, m: bigint): bigint {
  let r0 = m;
  let r1 = ((a % m) + m) % m;
  let t0 = 0n;
  let t1 = 1n;
  while (r1 !== 0n) {
    const q = r0 / r1;
    const r2 = r0 - q * r1;
    const t2 = t0 - q * t1;
    r0 = r1;
    r1 = r2;
    t0 = t1;
    t1 = t2;
  }
  if (r0 !== 1n) {
    throw new Error("Blinding factor is not invertible modulo n");
  }
  return ((t0 % m) + m) % m;
}

/**
 * Full-Domain Hash matching Rust `unbound_compute_node::blind_credits::fdh_hash_token` byte-for-byte.
 */
export async function fdhHashToken(
  tokenIdBytes: Uint8Array,
  denominationTokens: number,
  n: bigint,
  modulusBytes: number
): Promise<bigint> {
  const targetLen = Math.max(32, modulusBytes - 1);
  const out = new Uint8Array(targetLen);
  const denomBuf = new ArrayBuffer(8);
  new DataView(denomBuf).setBigUint64(0, BigInt(denominationTokens), true);
  const denomLe = new Uint8Array(denomBuf);

  let written = 0;
  let counter = 0;
  while (written < targetLen) {
    const ctrBuf = new ArrayBuffer(4);
    new DataView(ctrBuf).setUint32(0, counter, true);
    const ctrLe = new Uint8Array(ctrBuf);

    const input = new Uint8Array(
      BLIND_FDH_DOMAIN.length + tokenIdBytes.length + denomLe.length + ctrLe.length
    );
    let off = 0;
    input.set(BLIND_FDH_DOMAIN, off);
    off += BLIND_FDH_DOMAIN.length;
    input.set(tokenIdBytes, off);
    off += tokenIdBytes.length;
    input.set(denomLe, off);
    off += denomLe.length;
    input.set(ctrLe, off);

    const digest = await sha256Bytes(input);
    const take = Math.min(targetLen - written, 32);
    out.set(digest.subarray(0, take), written);
    written += take;
    counter += 1;
  }

  const val = bytesToBigInt(out) % n;
  return val === 0n ? 1n : val;
}

/** Computes canonical 32-byte nullifier `SHA-256("DAUNTLESS_NULLIFIER_V1" || token_id)`. */
export async function computeBlindNullifier(tokenIdHex: string): Promise<string> {
  const tokenId = hexToBytes(tokenIdHex);
  const buf = new Uint8Array(BLIND_NULLIFIER_DOMAIN.length + tokenId.length);
  buf.set(BLIND_NULLIFIER_DOMAIN, 0);
  buf.set(tokenId, BLIND_NULLIFIER_DOMAIN.length);
  return sha256Hex(buf);
}

/**
 * Generates a fresh random 32-byte token secret + random blinding factor `r` coprime to `n`,
 * and returns the blinded message `m' = (H_fdh(token_id) * r^e) mod n` to send to the mint.
 */
export async function blindCreditToken(
  pubKey: BlindMintPublicKey,
  overrideTokenId?: Uint8Array
): Promise<BlindedTokenRequest> {
  const n = hexToBigInt(pubKey.n_hex);
  const e = hexToBigInt(pubKey.e_hex);

  const tokenId = overrideTokenId ?? globalThis.crypto.getRandomValues(new Uint8Array(32));
  if (tokenId.length !== 32) {
    throw new Error("tokenId must be exactly 32 bytes");
  }

  const m = await fdhHashToken(tokenId, pubKey.denomination_tokens, n, pubKey.modulus_bytes);

  // Sample random r in [2, n - 1] with gcd(r, n) == 1
  let r = 0n;
  for (let attempt = 0; attempt < 64; attempt++) {
    const rBytes = globalThis.crypto.getRandomValues(
      new Uint8Array(Math.max(32, pubKey.modulus_bytes - 1))
    );
    const candidate = (bytesToBigInt(rBytes) % (n - 2n)) + 2n;
    if (gcd(candidate, n) === 1n) {
      r = candidate;
      break;
    }
  }
  if (r === 0n) {
    throw new Error("Failed to sample coprime blinding factor");
  }

  const rPowE = modPow(r, e, n);
  const blinded = (m * rPowE) % n;

  return {
    tokenIdHex: bytesToHex(tokenId),
    blindingFactorHex: bigIntToHex(r),
    blindedMessageHex: bigIntToHex(blinded),
    denominationTokens: pubKey.denomination_tokens,
  };
}

/** Unblinds a mint's blind signature `s'` locally: `s = (s' * r^{-1}) mod n`. */
export function unblindCreditSignature(
  pubKey: BlindMintPublicKey,
  blindedReq: BlindedTokenRequest,
  blindSignatureHex: string
): UnblindedCreditToken {
  const n = hexToBigInt(pubKey.n_hex);
  const r = hexToBigInt(blindedReq.blindingFactorHex);
  const sPrime = hexToBigInt(blindSignatureHex);
  const rInv = modInverse(r, n);
  const s = (sPrime * rInv) % n;
  return {
    token_id_hex: blindedReq.tokenIdHex,
    signature_hex: bigIntToHex(s),
    denomination_tokens: blindedReq.denominationTokens,
  };
}

/** Verifies an unblinded credit token offline against the mint's public key `(n, e)`. */
export async function verifyUnblindedCreditToken(
  pubKey: BlindMintPublicKey,
  token: UnblindedCreditToken
): Promise<boolean> {
  if (token.denomination_tokens !== pubKey.denomination_tokens) {
    return false;
  }
  const n = hexToBigInt(pubKey.n_hex);
  const e = hexToBigInt(pubKey.e_hex);
  const s = hexToBigInt(token.signature_hex);
  if (s <= 0n || s >= n) return false;

  const tokenId = hexToBytes(token.token_id_hex);
  if (tokenId.length !== 32) return false;

  const expected = await fdhHashToken(
    tokenId,
    token.denomination_tokens,
    n,
    pubKey.modulus_bytes
  );
  const recovered = modPow(s, e, n);
  return recovered === expected;
}

/** Encodes an unblinded credit token into the base64 `X-Dauntless-Blind-Credit` HTTP header value. */
export function encodeBlindCreditHeader(token: UnblindedCreditToken): string {
  const json = JSON.stringify(token);
  if (typeof Buffer !== "undefined") {
    return Buffer.from(json, "utf8").toString("base64");
  }
  return btoa(json);
}
