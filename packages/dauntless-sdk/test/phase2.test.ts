import { describe, expect, it } from "vitest";
import * as ed from "@noble/ed25519";
import {
  AgentSession,
  DauntlessClient,
  blindCreditToken,
  computeBlindNullifier,
  encodeBase58,
  encodeBlindCreditHeader,
  modInverse,
  modPow,
  sha256Hex,
  signBindingReceipt,
  unblindCreditSignature,
  verifyDualSignedBundle,
  verifyHashChainedSession,
  verifyUnblindedCreditToken,
  ZERO_HASH_HEX,
  type BlindMintPublicKey,
  type BondedNodeEndpoint,
} from "../src/index.js";

const MODEL_ID = "unbound-35b-q4_k_m";
const WEIGHTS_ROOT = "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0";

interface MockNode {
  endpoint: BondedNodeEndpoint;
  privateKey: Uint8Array;
  shouldFail?: boolean;
  receivedBodies: Array<Record<string, unknown>>;
  receivedHeaders: Array<Record<string, string>>;
}

async function makeNode(id: string, operatorId: string, seedByte: number): Promise<MockNode> {
  const privateKey = new Uint8Array(32).fill(seedByte);
  const pubkey = await ed.getPublicKeyAsync(privateKey);
  return {
    endpoint: {
      id,
      operatorId,
      endpointUrl: `https://${id}.dauntless.test`,
      nodePubkey: encodeBase58(pubkey),
      expectedWeightsRoot: WEIGHTS_ROOT,
    },
    privateKey,
    receivedBodies: [],
    receivedHeaders: [],
  };
}

function makeMockFetch(
  nodes: MockNode[],
  blindMint?: { pubKey: BlindMintPublicKey; spentNullifiers: Set<string> }
): typeof fetch {
  const byUrl = new Map<string, MockNode>();
  for (const n of nodes) {
    byUrl.set(`${n.endpoint.endpointUrl}/v1/chat/completions`, n);
  }

  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    const node = byUrl.get(url);
    if (!node) return new Response("not found", { status: 404 });

    const body = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    node.receivedBodies.push(body);
    const hdrs: Record<string, string> = {};
    if (init?.headers && typeof init.headers === "object") {
      for (const [k, v] of Object.entries(init.headers as Record<string, string>)) {
        hdrs[k.toLowerCase()] = String(v);
      }
    }
    node.receivedHeaders.push(hdrs);

    if ("verify" in body) {
      return new Response(JSON.stringify({ error: "verify forbidden" }), { status: 400 });
    }
    if (node.shouldFail) {
      return new Response(JSON.stringify({ error: "node down" }), { status: 503 });
    }

    // Optional unlinkable blind credit verification on the node
    if (blindMint && hdrs["x-dauntless-blind-credit"]) {
      const decoded = JSON.parse(
        Buffer.from(hdrs["x-dauntless-blind-credit"], "base64").toString("utf8")
      );
      const validSig = await verifyUnblindedCreditToken(blindMint.pubKey, decoded);
      if (!validSig) {
        return new Response(JSON.stringify({ error: "invalid blind credit" }), { status: 402 });
      }
      const nf = await computeBlindNullifier(decoded.token_id_hex);
      if (blindMint.spentNullifiers.has(nf)) {
        return new Response(JSON.stringify({ error: "double-spend rejected" }), { status: 402 });
      }
      blindMint.spentNullifiers.add(nf);
    }

    const messages = body.messages as Array<{ role: string; content: string }>;
    const promptHash = await sha256Hex(JSON.stringify(messages));
    const content = `Turn(${messages.length}): ${messages[messages.length - 1]?.content ?? ""}`;
    const outputHash = await sha256Hex(content);

    const receipt = await signBindingReceipt(node.privateKey, {
      version: "2",
      model_id: MODEL_ID,
      weights_root: WEIGHTS_ROOT,
      prompt_hash: promptHash,
      output_hash: outputHash,
      kv_checkpoint_hash:
        typeof body.kv_checkpoint_hash === "string" ? body.kv_checkpoint_hash : ZERO_HASH_HEX,
      prev_receipt_hash:
        typeof body.prev_receipt_hash === "string" ? body.prev_receipt_hash : ZERO_HASH_HEX,
      timestamp: Math.floor(Date.now() / 1000),
    });

    return new Response(
      JSON.stringify({
        id: `chatcmpl-${node.endpoint.id}`,
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: MODEL_ID,
        choices: [{ index: 0, message: { role: "assistant", content } }],
        binding_receipt: receipt,
      }),
      { status: 200, headers: { "Content-Type": "application/json" } }
    );
  }) as typeof fetch;
}

/** Deterministic 256-bit RSA keypair helper for fast pure-TS Chaumian blind-signature tests. */
function makeTestRsaMint(): { pubKey: BlindMintPublicKey; d: bigint; n: bigint } {
  // Two verified 128-bit primes with gcd(65537, (p-1)(q-1)) = 1
  const p = 340282366920938463463374607431768211297n;
  const q = 340282366920938463463374607431768211283n;
  const e = 65537n;
  const n = p * q;
  const phi = (p - 1n) * (q - 1n);
  const d = modInverse(e, phi);
  const nHex = n.toString(16).length % 2 === 0 ? n.toString(16) : `0${n.toString(16)}`;
  return {
    pubKey: {
      n_hex: nHex,
      e_hex: "010001",
      denomination_tokens: 1000,
      modulus_bytes: nHex.length / 2,
    },
    d,
    n,
  };
}

describe("Phase 2: Long Agentic Sessions & Unlinkable Blind Credits", () => {
  it("pins blind sticky operator pairs, supports checkpoint action-only mode, and fails over cleanly with full context re-prefill", async () => {
    const nodeA = await makeNode("node-a", "op-alpha", 0x11);
    const nodeB = await makeNode("node-b", "op-beta", 0x22);
    const nodeC = await makeNode("node-c", "op-gamma", 0x33);

    const client = new DauntlessClient({
      nodes: [nodeA.endpoint, nodeB.endpoint, nodeC.endpoint],
      backgroundAuditRate: 0,
      fetchImpl: makeMockFetch([nodeA, nodeB, nodeC]),
    });

    const session = new AgentSession(client, {
      sessionId: "long-agent-run-42",
      model: MODEL_ID,
      systemPrompt: "You are a deterministic trading agent.",
    });

    // Turn 0 & Turn 1: exploration turns at 1x cost (verify: false) reuse sticky nodeA
    const t0 = await session.turn("Inspect market depth");
    expect(t0.verificationStatus).toBe("unverified_signed");
    const pair0 = session.getStickyPair()!;
    expect(pair0.nodeA.operatorId).not.toBe(pair0.nodeB.operatorId);
    expect(t0.operatorId).toBe(pair0.nodeA.operatorId);

    // Inject external tool output -> bound into Turn 1 hash chain!
    session.addToolOutput("jupiter_quote", '{"outAmount":"142500000"}');
    const t1 = await session.turn("Evaluate slippage");
    expect(t1.verificationStatus).toBe("unverified_signed");
    expect(t1.operatorId).toBe(pair0.nodeA.operatorId);
    expect(t1.receipt.prev_receipt_hash).toBe(t0.receiptHash);

    // Neither node ever receives peer identity headers or verify flags
    for (const body of nodeA.receivedBodies) {
      expect("verify" in body).toBe(false);
      expect("peer" in body).toBe(false);
    }

    // Turn 2: critical action turn (actionTurn -> verify: true) hits BOTH sticky operators in parallel
    const t2 = await session.actionTurn("Execute swap now");
    expect(t2.verificationStatus).toBe("dual_verified");
    expect(t2.dualBundle).toBeDefined();
    expect((await verifyDualSignedBundle(t2.dualBundle!)).valid).toBe(true);
    expect(t2.receipt.prev_receipt_hash).toBe(t1.receiptHash);

    // Simulate sticky primary node dropping mid-session -> automatic failover + full history re-prefill!
    nodeA.shouldFail = true;
    const t3 = await session.turn("Confirm post-trade state");
    expect(t3.verificationStatus).toBe("unverified_signed");
    expect(t3.operatorId).not.toBe(nodeA.endpoint.operatorId);
    // Replacement node received the FULL prior conversation history for transparent KV re-prefill
    const lastReqToB = nodeB.receivedBodies[nodeB.receivedBodies.length - 1];
    expect((lastReqToB.messages as unknown[]).length).toBeGreaterThanOrEqual(8);

    // Verify complete 4-turn hash-chained session bundle offline!
    const bundle = session.exportBundle()!;
    expect(bundle.turns.length).toBe(4);
    const verified = await verifyHashChainedSession(bundle);
    expect(verified.valid).toBe(true);
    expect(verified.turnsVerified).toBe(4);

    client.dispose();
  });

  it("mints, unblinds, redeems unlinkable Chaumian blind credits and rejects double-spend nullifiers", async () => {
    const mint = makeTestRsaMint();
    const spentNullifiers = new Set<string>();

    // 1. User blinds a random secret token locally
    const blinded = await blindCreditToken(mint.pubKey);
    // Blinded message hides tokenId completely
    expect(blinded.blindedMessageHex).not.toContain(blinded.tokenIdHex.slice(0, 16));

    // 2. Mint signs blinded message WITHOUT seeing tokenId
    const mPrime = BigInt(`0x${blinded.blindedMessageHex}`);
    const sPrime = modPow(mPrime, mint.d, mint.n);
    const sPrimeHex =
      sPrime.toString(16).length % 2 === 0 ? sPrime.toString(16) : `0${sPrime.toString(16)}`;

    // 3. User unblinds locally and verifies signature
    const unblinded = unblindCreditSignature(mint.pubKey, blinded, sPrimeHex);
    expect(await verifyUnblindedCreditToken(mint.pubKey, unblinded)).toBe(true);

    // 4. Redeem unlinkable token on a bonded node via X-Dauntless-Blind-Credit (NO Authorization header!)
    const nodeA = await makeNode("node-a", "op-alpha", 0x11);
    const client = new DauntlessClient({
      nodes: [nodeA.endpoint],
      backgroundAuditRate: 0,
      fetchImpl: makeMockFetch([nodeA], { pubKey: mint.pubKey, spentNullifiers }),
    });

    const headerToken = encodeBlindCreditHeader(unblinded);
    const okRes = await client.chat.completions.create(
      { model: MODEL_ID, messages: [{ role: "user", content: "Anonymous audited call" }] },
      { verify: false, blindCreditToken: headerToken }
    );
    expect(okRes.verificationStatus).toBe("unverified_signed");
    expect(nodeA.receivedHeaders[0]["authorization"]).toBeUndefined();
    expect(nodeA.receivedHeaders[0]["x-dauntless-blind-credit"]).toBe(headerToken);

    // 5. Replaying the same blind credit token MUST be rejected with HTTP 402 (nullifier double-spend!)
    await expect(
      client.chat.completions.create(
        { model: MODEL_ID, messages: [{ role: "user", content: "Double spend attempt" }] },
        { verify: false, blindCreditToken: headerToken }
      )
    ).rejects.toThrow(/402|double-spend/i);

    client.dispose();
  });
});
