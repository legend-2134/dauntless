import * as ed from "@noble/ed25519";
import { describe, expect, it } from "vitest";
import {
  buildBindingReceiptPreimage,
  bytesToHex,
  computeChainedSessionHash,
  verifyUniversalPayload,
  type BindingReceipt,
  type DualSignedVerifiedBundle,
  type HashChainedSessionBundle,
} from "./binding-receipt";
import { encodeBase58, sha256Hex } from "./receipt";

const WEIGHTS_ROOT = "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0";
const ZERO = "00".repeat(32);

async function makeSignedV2(
  seedByte: number,
  prompt: string,
  output: string,
  prevReceiptHash = ZERO
): Promise<BindingReceipt> {
  const priv = new Uint8Array(32).fill(seedByte);
  const pub = await ed.getPublicKeyAsync(priv);
  const unsigned = {
    version: "2",
    model_id: "unbound-35b-q4_k_m",
    weights_root: WEIGHTS_ROOT,
    prompt_hash: await sha256Hex(prompt),
    output_hash: await sha256Hex(output),
    kv_checkpoint_hash: ZERO,
    prev_receipt_hash: prevReceiptHash,
    timestamp: 1_797_950_000,
    node_pubkey: encodeBase58(pub),
  };
  const preimage = buildBindingReceiptPreimage(unsigned);
  const sig = await ed.signAsync(preimage, priv);
  return { ...unsigned, signature: bytesToHex(sig) };
}

describe("Universal /verify Receipt Verifier (V1, V2, Dual-Signed, Hash-Chained Session)", () => {
  it("verifies a single DAUNTLESS_RCPT_V2 binding receipt and detects tampered output", async () => {
    const r = await makeSignedV2(0x11, "Hello Dauntless", "Deterministic answer");
    const ok = await verifyUniversalPayload(JSON.stringify(r), {
      prompt: "Hello Dauntless",
      output: "Deterministic answer",
    });
    expect(ok.kind).toBe("binding_v2_receipt");
    expect(ok.valid).toBe(true);

    const bad = await verifyUniversalPayload(JSON.stringify(r), {
      output: "Tampered answer",
    });
    expect(bad.valid).toBe(false);
  });

  it("verifies a dual-signed verify: true bundle and rejects identical operators", async () => {
    const rA = await makeSignedV2(0x11, "Swap 1 SOL", "QUOTE_OK");
    const rB = await makeSignedV2(0x22, "Swap 1 SOL", "QUOTE_OK");
    const bundle: DualSignedVerifiedBundle = {
      type: "dual_signed_bundle",
      version: "2",
      model_id: rA.model_id,
      weights_root: WEIGHTS_ROOT,
      prompt_hash: rA.prompt_hash,
      output_hash: rA.output_hash,
      operatorA: "op-alpha",
      operatorB: "op-beta",
      receiptA: rA,
      receiptB: rB,
    };
    const ok = await verifyUniversalPayload(JSON.stringify(bundle));
    expect(ok.kind).toBe("dual_signed_bundle");
    expect(ok.valid).toBe(true);

    // Same operator must fail!
    const badOp = await verifyUniversalPayload(
      JSON.stringify({ ...bundle, operatorB: "op-alpha" })
    );
    expect(badOp.valid).toBe(false);
  });

  it("verifies a hash-chained multi-turn agent session and catches mid-chain tampering", async () => {
    const toolHash0 = await sha256Hex("tool:balance=5.0SOL");
    const r0 = await makeSignedV2(0x11, "Turn 0", "Plan 0", ZERO);
    const h0 = await computeChainedSessionHash(ZERO, toolHash0, r0.output_hash);

    const r1A = await makeSignedV2(0x11, "Turn 1", "Action 1", h0);
    const r1B = await makeSignedV2(0x22, "Turn 1", "Action 1", h0);
    const h1 = await computeChainedSessionHash(h0, ZERO, r1A.output_hash);

    const session: HashChainedSessionBundle = {
      type: "hash_chained_session",
      version: "2",
      sessionId: "sess-demo-1",
      initialReceiptHash: ZERO,
      turns: [
        {
          turnIndex: 0,
          verified: false,
          toolOutputHash: toolHash0,
          receiptHash: h0,
          receipt: r0,
        },
        {
          turnIndex: 1,
          verified: true,
          toolOutputHash: ZERO,
          receiptHash: h1,
          receipt: r1A,
          dualBundle: {
            type: "dual_signed_bundle",
            version: "2",
            model_id: r1A.model_id,
            weights_root: WEIGHTS_ROOT,
            prompt_hash: r1A.prompt_hash,
            output_hash: r1A.output_hash,
            operatorA: "op-alpha",
            operatorB: "op-beta",
            receiptA: r1A,
            receiptB: r1B,
          },
        },
      ],
    };

    const ok = await verifyUniversalPayload(JSON.stringify(session));
    expect(ok.kind).toBe("hash_chained_session");
    expect(ok.valid).toBe(true);

    // Tamper with turn 0 chain link -> fails!
    const tampered = structuredClone(session);
    tampered.turns[0].toolOutputHash = "ee".repeat(32);
    const bad = await verifyUniversalPayload(JSON.stringify(tampered));
    expect(bad.valid).toBe(false);
  });
});
