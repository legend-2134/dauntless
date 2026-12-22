import { describe, expect, it } from "vitest";
import * as ed from "@noble/ed25519";
import {
  DauntlessClient,
  computeChainedSessionHash,
  encodeBase58,
  sha256Hex,
  signBindingReceipt,
  verifyBindingReceipt,
  verifyDualSignedBundle,
  verifyHashChainedSession,
  ZERO_HASH_HEX,
  type AuditResult,
  type BondedNodeEndpoint,
  type SolanaDisputePayload,
} from "../src/index.js";

const MODEL_ID = "unbound-35b-q4_k_m";
const WEIGHTS_ROOT = "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0";

interface MockNode {
  endpoint: BondedNodeEndpoint;
  privateKey: Uint8Array;
  replyOverride?: string;
  shouldFail?: boolean;
  receivedBodies: Array<Record<string, unknown>>;
  receivedHeaders: Array<Record<string, string>>;
  callTimestamps: number[];
}

async function createMockNode(
  id: string,
  operatorId: string,
  seedByte: number,
  replyOverride?: string
): Promise<MockNode> {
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
    replyOverride,
    receivedBodies: [],
    receivedHeaders: [],
    callTimestamps: [],
  };
}

function createMockFetch(nodes: MockNode[]): typeof fetch {
  const byUrl = new Map<string, MockNode>();
  for (const n of nodes) {
    byUrl.set(`${n.endpoint.endpointUrl}/v1/chat/completions`, n);
  }

  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    const node = byUrl.get(url);
    if (!node) {
      return new Response(JSON.stringify({ error: "unknown mock node" }), { status: 404 });
    }
    node.callTimestamps.push(Date.now());
    const rawBody = typeof init?.body === "string" ? init.body : "{}";
    const parsedBody = JSON.parse(rawBody) as Record<string, unknown>;
    node.receivedBodies.push(parsedBody);

    const hdrObj: Record<string, string> = {};
    if (init?.headers && typeof init.headers === "object") {
      for (const [k, v] of Object.entries(init.headers as Record<string, string>)) {
        hdrObj[k.toLowerCase()] = String(v);
      }
    }
    node.receivedHeaders.push(hdrObj);

    // Core Principle #1: simulate real node rejecting any server-side `verify` field
    if ("verify" in parsedBody) {
      return new Response(
        JSON.stringify({ error: "server-side verify flag is forbidden" }),
        { status: 400 }
      );
    }

    if (node.shouldFail) {
      return new Response(JSON.stringify({ error: "node offline" }), { status: 503 });
    }

    const messages = parsedBody.messages as Array<{ role: string; content: string }>;
    const promptBytes = JSON.stringify(messages);
    const promptHash = await sha256Hex(promptBytes);
    const content =
      node.replyOverride ??
      `Deterministic reply to: ${messages[messages.length - 1]?.content ?? ""}`;
    const outputHash = await sha256Hex(content);
    const kvHash =
      typeof parsedBody.kv_checkpoint_hash === "string"
        ? parsedBody.kv_checkpoint_hash
        : ZERO_HASH_HEX;
    const prevHash =
      typeof parsedBody.prev_receipt_hash === "string"
        ? parsedBody.prev_receipt_hash
        : ZERO_HASH_HEX;

    const receipt = await signBindingReceipt(node.privateKey, {
      version: "2",
      model_id: MODEL_ID,
      weights_root: WEIGHTS_ROOT,
      prompt_hash: promptHash,
      output_hash: outputHash,
      kv_checkpoint_hash: kvHash,
      prev_receipt_hash: prevHash,
      timestamp: Math.floor(Date.now() / 1000),
    });

    const respBody = {
      id: `chatcmpl-${node.endpoint.id}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model: MODEL_ID,
      choices: [
        {
          index: 0,
          message: { role: "assistant", content },
          finish_reason: "stop",
        },
      ],
      usage: { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 },
      binding_receipt: receipt,
    };

    return new Response(JSON.stringify(respBody), {
      status: 200,
      headers: {
        "Content-Type": "application/json",
        "X-Dauntless-Receipt-Sig": receipt.signature,
        "X-Dauntless-Output-Hash": receipt.output_hash,
      },
    });
  }) as typeof fetch;
}

describe("@dauntless/sdk client-side verification protocol", () => {
  it("verify: false calls exactly 1 bonded node, validates Ed25519 receipt, and NEVER sends verify on the wire", async () => {
    const nodeA = await createMockNode("node-a", "op-alpha", 0x11);
    const nodeB = await createMockNode("node-b", "op-beta", 0x22);

    const client = new DauntlessClient({
      nodes: [nodeA.endpoint, nodeB.endpoint],
      backgroundAuditRate: 0,
      fetchImpl: createMockFetch([nodeA, nodeB]),
    });

    const res = await client.chat.completions.create(
      {
        model: MODEL_ID,
        messages: [{ role: "user", content: "Hello deterministic world" }],
      },
      { verify: false }
    );

    expect(res.verificationStatus).toBe("unverified_signed");
    expect(res.content).toBe("Deterministic reply to: Hello deterministic world");
    expect(nodeA.receivedBodies.length + nodeB.receivedBodies.length).toBe(1);
    // Principle #1: NO `verify` field ever sent over HTTP
    expect("verify" in nodeA.receivedBodies[0]).toBe(false);
    expect(client.getStoredReceipts().length).toBe(1);

    const check = await verifyBindingReceipt(res.receipt, {
      outputBytes: res.content,
      expectedWeightsRoot: WEIGHTS_ROOT,
    });
    expect(check.valid).toBe(true);
    expect(check.signatureValid).toBe(true);
    expect(check.outputHashValid).toBe(true);
    client.dispose();
  });

  it("verify: true dispatches in parallel to 2 distinct operators and returns a verifiable DualSignedVerifiedBundle", async () => {
    const nodeA = await createMockNode("node-a", "op-alpha", 0x11);
    const nodeA2 = await createMockNode("node-a2", "op-alpha", 0x12); // same operator as A!
    const nodeB = await createMockNode("node-b", "op-beta", 0x22);

    const client = new DauntlessClient({
      nodes: [nodeA.endpoint, nodeA2.endpoint, nodeB.endpoint],
      fetchImpl: createMockFetch([nodeA, nodeA2, nodeB]),
    });

    const res = await client.chat.completions.create(
      {
        model: MODEL_ID,
        messages: [{ role: "user", content: "Verify me in parallel" }],
      },
      { verify: true }
    );

    expect(res.verificationStatus).toBe("dual_verified");
    expect(res.dualBundle).toBeDefined();
    expect(res.dualBundle!.operatorA).not.toBe(res.dualBundle!.operatorB);
    expect(res.dualBundle!.receiptA.node_pubkey).not.toBe(res.dualBundle!.receiptB.node_pubkey);

    const bundleCheck = await verifyDualSignedBundle(res.dualBundle!);
    expect(bundleCheck.valid).toBe(true);
    expect(bundleCheck.distinctNodes).toBe(true);
    expect(bundleCheck.outputHashMatch).toBe(true);

    // Neither node saw a `verify` parameter
    for (const body of [...nodeA.receivedBodies, ...nodeB.receivedBodies]) {
      expect("verify" in body).toBe(false);
    }
    client.dispose();
  });

  it("verify: true refuses to pair two nodes belonging to the same operatorId", async () => {
    const nodeA1 = await createMockNode("node-a1", "same-op", 0x11);
    const nodeA2 = await createMockNode("node-a2", "same-op", 0x12);

    const client = new DauntlessClient({
      nodes: [nodeA1.endpoint, nodeA2.endpoint],
      fetchImpl: createMockFetch([nodeA1, nodeA2]),
    });

    await expect(
      client.chat.completions.create(
        { model: MODEL_ID, messages: [{ role: "user", content: "Sybil check" }] },
        { verify: true }
      )
    ).rejects.toThrow(/distinct operatorId/i);
    client.dispose();
  });

  it("verify: true clash dispatches 3rd independent operator in real time and emits SolanaDisputePayload", async () => {
    const honestA = await createMockNode("node-a", "op-alpha", 0x11);
    const cheaterB = await createMockNode(
      "node-b",
      "op-beta",
      0x22,
      "TAMPERED_MALICIOUS_OUTPUT"
    );
    const honestC = await createMockNode("node-c", "op-gamma", 0x33);

    const disputes: SolanaDisputePayload[] = [];
    const client = new DauntlessClient({
      nodes: [honestA.endpoint, cheaterB.endpoint, honestC.endpoint],
      fetchImpl: createMockFetch([honestA, cheaterB, honestC]),
      onDisputeDetected: (d) => disputes.push(d),
    });

    const res = await client.chat.completions.create(
      {
        model: MODEL_ID,
        messages: [{ role: "user", content: "Transfer 500 USDC" }],
      },
      { verify: true }
    );

    // Wait one microtask for async onDisputeDetected callback
    await Promise.resolve();

    expect(res.verificationStatus).toBe("clash_resolved_via_third_node");
    expect(res.operatorId).toBe("op-gamma");
    expect(res.content).toBe("Deterministic reply to: Transfer 500 USDC");
    expect(res.disputePayload).toBeDefined();
    expect(res.disputePayload!.conflictingOutputHashes[0]).not.toBe(
      res.disputePayload!.conflictingOutputHashes[1]
    );
    expect(disputes.length).toBe(1);
    // Node C matched Honest Node A -> tie-broken dual verified bundle produced!
    expect(res.dualBundle).toBeDefined();
    expect((await verifyDualSignedBundle(res.dualBundle!)).valid).toBe(true);
    client.dispose();
  });

  it("audit(receipt) catches a cheating node post-hoc and verifies an honest node post-hoc", async () => {
    const cheaterA = await createMockNode("node-a", "op-alpha", 0x11, "CHEATED_OUTPUT");
    const honestB = await createMockNode("node-b", "op-beta", 0x22);

    const client = new DauntlessClient({
      nodes: [cheaterA.endpoint, honestB.endpoint],
      backgroundAuditRate: 0,
      fetchImpl: createMockFetch([cheaterA, honestB]),
    });

    const req = {
      model: MODEL_ID,
      messages: [{ role: "user" as const, content: "Audit target prompt" }],
    };

    const initial = await client.chat.completions.create(req, { verify: false });
    expect(initial.operatorId).toBe("op-alpha");
    expect(initial.content).toBe("CHEATED_OUTPUT");

    const auditRes = await client.audit(initial.receipt, req, {
      originalOperatorId: initial.operatorId,
    });
    expect(auditRes.matched).toBe(false);
    expect(auditRes.auditorOperatorId).toBe("op-beta");
    expect(auditRes.disputePayload).toBeDefined();
    expect(auditRes.disputePayload!.receiptA.signature).toBe(initial.receipt.signature);
    client.dispose();
  });

  it("silent delayed background auditing fires strictly AFTER Node A returns & signs", async () => {
    const nodeA = await createMockNode("node-a", "op-alpha", 0x11);
    const nodeB = await createMockNode("node-b", "op-beta", 0x22);

    const audits: AuditResult[] = [];
    const auditDone = new Promise<AuditResult>((resolve) => {
      const client = new DauntlessClient({
        nodes: [nodeA.endpoint, nodeB.endpoint],
        backgroundAuditRate: 1.0,
        auditDelayMs: [35, 55],
        fetchImpl: createMockFetch([nodeA, nodeB]),
        onBackgroundAudit: (r) => {
          audits.push(r);
          resolve(r);
        },
      });

      void client.chat.completions
        .create(
          {
            model: MODEL_ID,
            messages: [{ role: "user", content: "Delayed audit anti-Sybil check" }],
          },
          { verify: false }
        )
        .then((res) => {
          expect(res.backgroundAuditScheduled).toBe(true);
          // Immediately upon return, Node B MUST NOT have been contacted yet!
          expect(nodeA.callTimestamps.length).toBe(1);
          expect(nodeB.callTimestamps.length).toBe(0);
        });
    });

    const bgRes = await auditDone;
    expect(bgRes.matched).toBe(true);
    expect(nodeB.callTimestamps.length).toBe(1);
    expect(nodeB.callTimestamps[0] - nodeA.callTimestamps[0]).toBeGreaterThanOrEqual(25);
    expect(audits.length).toBe(1);
  });

  it("hash-chained multi-turn session verifies end-to-end and detects tampering", async () => {
    const nodeA = await createMockNode("node-a", "op-alpha", 0x11);
    const nodeB = await createMockNode("node-b", "op-beta", 0x22);

    const client = new DauntlessClient({
      nodes: [nodeA.endpoint, nodeB.endpoint],
      backgroundAuditRate: 0,
      fetchImpl: createMockFetch([nodeA, nodeB]),
    });

    const sid = "agent-session-001";
    const toolHash1 = await sha256Hex("tool:price=57.31");

    // Turn 0: verify: false (1x cost)
    const t0 = await client.chat.completions.create(
      { model: MODEL_ID, messages: [{ role: "user", content: "Fetch SOL price" }] },
      { verify: false, sessionId: sid, toolOutputHash: toolHash1 }
    );
    expect(t0.verificationStatus).toBe("unverified_signed");

    // Turn 1: critical action with verify: true (2x cost, checkpoint action-only mode!)
    const t1 = await client.chat.completions.create(
      {
        model: MODEL_ID,
        messages: [
          { role: "user", content: "Fetch SOL price" },
          { role: "assistant", content: t0.content },
          { role: "user", content: "Execute swap" },
        ],
      },
      { verify: true, sessionId: sid }
    );
    expect(t1.verificationStatus).toBe("dual_verified");
    expect(t1.receipt.prev_receipt_hash).toBe(t0.receiptHash);

    const expectedT0Hash = await computeChainedSessionHash(
      ZERO_HASH_HEX,
      toolHash1,
      t0.receipt.output_hash
    );
    expect(t0.receiptHash).toBe(expectedT0Hash);

    const sessionBundle = client.getSessionBundle(sid)!;
    const verified = await verifyHashChainedSession(sessionBundle);
    expect(verified.valid).toBe(true);
    expect(verified.turnsVerified).toBe(2);

    // Tamper with tool output hash on turn 0 -> chain check MUST fail at turn 0
    const tampered = structuredClone(sessionBundle);
    tampered.turns[0].toolOutputHash = "ff".repeat(32);
    const badCheck = await verifyHashChainedSession(tampered);
    expect(badCheck.valid).toBe(false);
    expect(badCheck.brokenAtTurn).toBe(0);
    client.dispose();
  });
});
