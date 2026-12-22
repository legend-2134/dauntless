import {
  computeChainedSessionHash,
  computeReceiptHash,
  sha256Hex,
  verifyBindingReceipt,
  ZERO_HASH_HEX,
} from "./receipt.js";
import type {
  AuditResult,
  BindingReceipt,
  BondedNodeEndpoint,
  ClientVerifyOptions,
  DauntlessClientConfig,
  DualSignedVerifiedBundle,
  HashChainedSessionBundle,
  OpenAIChatCompletionResponse,
  OpenAIChatRequest,
  SessionTurnRecord,
  SolanaDisputePayload,
  VerifiedChatCompletionResult,
} from "./types.js";

export const DEFAULT_COMPUTE_COURT_PROGRAM_ID =
  "7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL";

interface NodeCallOutcome {
  node: BondedNodeEndpoint;
  completion: OpenAIChatCompletionResponse;
  content: string;
  receipt: BindingReceipt;
  receiptHash: string;
}

interface StoredReceiptRecord {
  receipt: BindingReceipt;
  receiptHash: string;
  nodeId: string;
  operatorId: string;
  request: OpenAIChatRequest;
  storedAt: number;
}

interface StickyPairState {
  nodeA: BondedNodeEndpoint;
  nodeB: BondedNodeEndpoint;
  turns: SessionTurnRecord[];
  lastReceiptHash: string;
  lastKvCheckpointHash: string;
}

/**
 * Dauntless OpenAI-compatible Client SDK with strictly client-side verification.
 *
 * Core invariants:
 * - NEVER transmits a `verify` parameter to any inference node.
 * - `verify: false` (default): 1 bonded node (1x cost, 1x latency) + optional silent delayed random audit.
 * - `verify: true`: 2 independent operators in parallel (2x cost, 1x latency) -> Dual-Signed Verified Bundle
 *   on match, or 3rd-node real-time tie-breaker + async Solana dispute payload on clash.
 * - `audit(receipt)`: Post-hoc verification against an independent operator.
 */
export class DauntlessClient {
  private readonly nodes: BondedNodeEndpoint[];
  private readonly programId: string;
  private readonly backgroundAuditRate: number;
  private readonly auditDelayMs: [number, number];
  private readonly fetchImpl: typeof fetch;
  private readonly rng: () => number;
  private readonly onBackgroundAudit?: (result: AuditResult) => void;
  private readonly onDisputeDetected?: (payload: SolanaDisputePayload) => void;

  private readonly receiptStore = new Map<string, StoredReceiptRecord>();
  private readonly sessions = new Map<string, StickyPairState>();
  private readonly pendingTimers = new Set<ReturnType<typeof setTimeout>>();
  private rrCursor = 0;

  public readonly chat: {
    completions: {
      create: (
        request: OpenAIChatRequest,
        options?: ClientVerifyOptions
      ) => Promise<VerifiedChatCompletionResult>;
    };
  };

  constructor(config: DauntlessClientConfig) {
    if (!config.nodes || config.nodes.length === 0) {
      throw new Error("DauntlessClient requires at least one BondedNodeEndpoint");
    }
    this.nodes = [...config.nodes];
    this.programId = config.programId ?? DEFAULT_COMPUTE_COURT_PROGRAM_ID;
    this.backgroundAuditRate = Math.min(1, Math.max(0, config.backgroundAuditRate ?? 0.01));
    this.auditDelayMs = config.auditDelayMs ?? [3_000, 15_000];
    this.fetchImpl = config.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.rng = config.rng ?? Math.random;
    this.onBackgroundAudit = config.onBackgroundAudit;
    this.onDisputeDetected = config.onDisputeDetected;

    this.chat = {
      completions: {
        create: (request, options) => this.createChatCompletion(request, options),
      },
    };
  }

  /** Cancels any pending background audit timers (useful in tests and clean shutdown). */
  public dispose(): void {
    for (const t of this.pendingTimers) {
      clearTimeout(t);
    }
    this.pendingTimers.clear();
  }

  /** Returns all receipts stored locally by this client instance. */
  public getStoredReceipts(): StoredReceiptRecord[] {
    return Array.from(this.receiptStore.values());
  }

  /** Looks up a previously stored receipt by its canonical receipt hash. */
  public getStoredReceipt(receiptHash: string): StoredReceiptRecord | undefined {
    return this.receiptStore.get(receiptHash);
  }

  /** Exports a hash-chained agent session bundle for client-side verification on `/verify`. */
  public getSessionBundle(sessionId: string): HashChainedSessionBundle | undefined {
    const s = this.sessions.get(sessionId);
    if (!s) return undefined;
    return {
      type: "hash_chained_session",
      version: "2",
      sessionId,
      initialReceiptHash: ZERO_HASH_HEX,
      turns: [...s.turns],
    };
  }

  /** Returns the blind sticky operator pair pinned to `sessionId`, if any. */
  public getSessionStickyPair(
    sessionId: string
  ): { nodeA: BondedNodeEndpoint; nodeB: BondedNodeEndpoint } | undefined {
    const s = this.sessions.get(sessionId);
    if (!s) return undefined;
    return { nodeA: s.nodeA, nodeB: s.nodeB };
  }

  /**
   * Builds a strictly sanitized OpenAI-compatible wire payload with NO `verify` key ever included.
   */
  private sanitizeWireRequest(
    request: OpenAIChatRequest,
    kvCheckpointHash?: string,
    prevReceiptHash?: string
  ): OpenAIChatRequest {
    const clean: OpenAIChatRequest = {
      model: request.model,
      messages: request.messages.map((m) => ({
        role: m.role,
        content: m.content,
        ...(m.name ? { name: m.name } : {}),
      })),
      ...(request.max_tokens !== undefined ? { max_tokens: request.max_tokens } : {}),
      temperature: request.temperature ?? 0,
      ...(request.top_p !== undefined ? { top_p: request.top_p } : {}),
      seed: request.seed ?? 0,
      ...(kvCheckpointHash ? { kv_checkpoint_hash: kvCheckpointHash } : {}),
      ...(prevReceiptHash ? { prev_receipt_hash: prevReceiptHash } : {}),
    };
    return clean;
  }

  private pickSingleNode(excludeOperatorIds: Set<string> = new Set()): BondedNodeEndpoint {
    const candidates = this.nodes.filter((n) => !excludeOperatorIds.has(n.operatorId));
    if (candidates.length === 0) {
      throw new Error(
        `No eligible bonded node available (excluded operators: ${Array.from(excludeOperatorIds).join(", ")})`
      );
    }
    const chosen = candidates[this.rrCursor % candidates.length];
    this.rrCursor = (this.rrCursor + 1) % 0x7fffffff;
    return chosen;
  }

  private pickDistinctOperatorPair(
    excludeOperatorIds: Set<string> = new Set()
  ): [BondedNodeEndpoint, BondedNodeEndpoint] {
    const eligible = this.nodes.filter((n) => !excludeOperatorIds.has(n.operatorId));
    const distinctByOp = new Map<string, BondedNodeEndpoint>();
    for (const node of eligible) {
      if (!distinctByOp.has(node.operatorId)) {
        distinctByOp.set(node.operatorId, node);
      }
    }
    const pool = Array.from(distinctByOp.values());
    if (pool.length < 2) {
      throw new Error(
        `verify: true requires at least 2 bonded nodes with distinct operatorId values (found ${pool.length})`
      );
    }
    const idxA = this.rrCursor % pool.length;
    const idxB = (idxA + 1) % pool.length;
    this.rrCursor = (this.rrCursor + 1) % 0x7fffffff;
    return [pool[idxA], pool[idxB]];
  }

  private getOrCreateSession(sessionId: string): StickyPairState {
    const existing = this.sessions.get(sessionId);
    if (existing) return existing;

    let nodeA: BondedNodeEndpoint;
    let nodeB: BondedNodeEndpoint;
    const distinctOps = new Set(this.nodes.map((n) => n.operatorId));
    if (distinctOps.size >= 2) {
      [nodeA, nodeB] = this.pickDistinctOperatorPair();
    } else {
      nodeA = this.pickSingleNode();
      nodeB = nodeA;
    }

    const created: StickyPairState = {
      nodeA,
      nodeB,
      turns: [],
      lastReceiptHash: ZERO_HASH_HEX,
      lastKvCheckpointHash: ZERO_HASH_HEX,
    };
    this.sessions.set(sessionId, created);
    return created;
  }

  private async dispatchToNode(
    node: BondedNodeEndpoint,
    wireRequest: OpenAIChatRequest,
    blindCreditToken?: string
  ): Promise<NodeCallOutcome> {
    const url = `${node.endpointUrl.replace(/\/+$/, "")}/v1/chat/completions`;
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (blindCreditToken) {
      headers["X-Dauntless-Blind-Credit"] = blindCreditToken;
    } else if (node.apiKey) {
      headers["Authorization"] = `Bearer ${node.apiKey}`;
    }

    const resp = await this.fetchImpl(url, {
      method: "POST",
      headers,
      body: JSON.stringify(wireRequest),
    });

    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`Node ${node.id} (${node.operatorId}) returned HTTP ${resp.status}: ${txt}`);
    }

    const completion = (await resp.json()) as OpenAIChatCompletionResponse;
    const content = completion.choices?.[0]?.message?.content ?? "";

    const receipt = extractBindingReceipt(completion, resp.headers);
    if (!receipt) {
      throw new Error(`Node ${node.id} response missing canonical binding_receipt`);
    }

    const verifyRes = await verifyBindingReceipt(receipt, {
      outputBytes: content,
      expectedNodePubkey: node.nodePubkey,
      expectedWeightsRoot: node.expectedWeightsRoot,
    });
    if (!verifyRes.valid || !verifyRes.receiptHash) {
      throw new Error(
        `Node ${node.id} binding receipt failed local cryptographic verification: ${verifyRes.error}`
      );
    }

    return {
      node,
      completion,
      content,
      receipt,
      receiptHash: verifyRes.receiptHash,
    };
  }

  private buildDualBundle(a: NodeCallOutcome, b: NodeCallOutcome): DualSignedVerifiedBundle {
    return {
      type: "dual_signed_bundle",
      version: "2",
      model_id: a.receipt.model_id,
      weights_root: a.receipt.weights_root,
      prompt_hash: a.receipt.prompt_hash,
      output_hash: a.receipt.output_hash,
      operatorA: a.node.operatorId,
      operatorB: b.node.operatorId,
      receiptA: a.receipt,
      receiptB: b.receipt,
      verifiedAt: Math.floor(Date.now() / 1000),
    };
  }

  private buildDisputePayload(
    receiptA: BindingReceipt,
    operatorA: string,
    receiptB: BindingReceipt,
    operatorB: string
  ): SolanaDisputePayload {
    return {
      type: "solana_dispute_payload",
      programId: this.programId,
      model_id: receiptA.model_id,
      weights_root: receiptA.weights_root,
      prompt_hash: receiptA.prompt_hash,
      conflictingOutputHashes: [receiptA.output_hash, receiptB.output_hash],
      operatorA,
      operatorB,
      receiptA,
      receiptB,
      detectedAt: Math.floor(Date.now() / 1000),
      suggestedInstruction: "OpenDispute",
    };
  }

  private async recordSessionTurn(
    session: StickyPairState | undefined,
    verified: boolean,
    outcome: NodeCallOutcome,
    toolOutputHashHex: string,
    dualBundle?: DualSignedVerifiedBundle
  ): Promise<string> {
    if (!session) return outcome.receiptHash;
    const chainedHash = await computeChainedSessionHash(
      session.lastReceiptHash,
      toolOutputHashHex,
      outcome.receipt.output_hash
    );
    session.turns.push({
      turnIndex: session.turns.length,
      verified,
      toolOutputHash: toolOutputHashHex,
      receiptHash: chainedHash,
      receipt: outcome.receipt,
      ...(dualBundle ? { dualBundle } : {}),
    });
    session.lastReceiptHash = chainedHash;
    session.lastKvCheckpointHash = outcome.receipt.kv_checkpoint_hash;
    return chainedHash;
  }

  private scheduleDelayedBackgroundAudit(
    outcome: NodeCallOutcome,
    wireRequest: OpenAIChatRequest
  ): boolean {
    if (this.backgroundAuditRate <= 0) return false;
    const distinctOps = new Set(this.nodes.map((n) => n.operatorId));
    if (distinctOps.size < 2) return false;
    if (this.rng() >= this.backgroundAuditRate) return false;

    const [minMs, maxMs] = this.auditDelayMs;
    const span = Math.max(0, maxMs - minMs);
    const delayMs = minMs + Math.floor(this.rng() * (span + 1));

    const timer = setTimeout(() => {
      this.pendingTimers.delete(timer);
      void this.audit(outcome.receipt, wireRequest, {
        originalOperatorId: outcome.node.operatorId,
      })
        .then((res) => {
          this.onBackgroundAudit?.(res);
        })
        .catch(() => {
          // Background audit failures never disrupt the already-completed caller flow.
        });
    }, delayMs);
    this.pendingTimers.add(timer);
    return true;
  }

  /**
   * Executes an OpenAI-compatible chat completion with strictly client-side verification.
   */
  public async createChatCompletion(
    request: OpenAIChatRequest,
    options: ClientVerifyOptions = {}
  ): Promise<VerifiedChatCompletionResult> {
    const verify = options.verify ?? false;
    const session = options.sessionId ? this.getOrCreateSession(options.sessionId) : undefined;
    const prevReceiptHash = options.prevReceiptHash ?? session?.lastReceiptHash;
    const kvCheckpointHash = options.kvCheckpointHash ?? session?.lastKvCheckpointHash;
    const toolOutputHash = options.toolOutputHash ?? ZERO_HASH_HEX;

    const wireRequest = this.sanitizeWireRequest(request, kvCheckpointHash, prevReceiptHash);

    if (!verify) {
      // verify: false -> 1 bonded node (1x cost, 1x latency), with automatic failover if sticky primary drops
      let primaryNode = session ? session.nodeA : this.pickSingleNode();
      let outcome: NodeCallOutcome;
      try {
        outcome = await this.dispatchToNode(primaryNode, wireRequest, options.blindCreditToken);
      } catch (err) {
        if (session && session.nodeB.operatorId !== primaryNode.operatorId) {
          // Sticky primary dropped: seamlessly re-prefill on standby peer & re-pin replacement
          outcome = await this.dispatchToNode(session.nodeB, wireRequest, options.blindCreditToken);
          primaryNode = session.nodeB;
          session.nodeA = session.nodeB;
          try {
            session.nodeB = this.pickSingleNode(new Set([session.nodeA.operatorId]));
          } catch {
            // Keep single surviving peer if no 3rd operator exists
          }
        } else {
          throw err;
        }
      }

      const finalReceiptHash = await this.recordSessionTurn(
        session,
        false,
        outcome,
        toolOutputHash
      );

      this.receiptStore.set(finalReceiptHash, {
        receipt: outcome.receipt,
        receiptHash: finalReceiptHash,
        nodeId: primaryNode.id,
        operatorId: primaryNode.operatorId,
        request: wireRequest,
        storedAt: Date.now(),
      });

      const backgroundAuditScheduled = this.scheduleDelayedBackgroundAudit(outcome, wireRequest);

      return {
        completion: outcome.completion,
        content: outcome.content,
        receipt: outcome.receipt,
        receiptHash: finalReceiptHash,
        nodeId: primaryNode.id,
        operatorId: primaryNode.operatorId,
        verificationStatus: "unverified_signed",
        backgroundAuditScheduled,
      };
    }

    // verify: true -> 2 independent bonded operators in parallel (2x cost, 1x latency)
    let nodeA: BondedNodeEndpoint;
    let nodeB: BondedNodeEndpoint;
    if (session && session.nodeA.operatorId !== session.nodeB.operatorId) {
      nodeA = session.nodeA;
      nodeB = session.nodeB;
    } else {
      [nodeA, nodeB] = this.pickDistinctOperatorPair();
      if (session) {
        session.nodeA = nodeA;
        session.nodeB = nodeB;
      }
    }

    // Dispatch identically in parallel with zero disclosure to either node of its peer
    const [resA, resB] = await Promise.allSettled([
      this.dispatchToNode(nodeA, wireRequest, options.blindCreditToken),
      this.dispatchToNode(nodeB, wireRequest, options.blindCreditToken),
    ]);

    let outcomeA: NodeCallOutcome;
    let outcomeB: NodeCallOutcome;

    if (resA.status === "fulfilled" && resB.status === "fulfilled") {
      outcomeA = resA.value;
      outcomeB = resB.value;
    } else if (resA.status === "fulfilled" && resB.status === "rejected") {
      // Automatic failover / re-prefill if peer B drops
      const replacementB = this.pickSingleNode(new Set([nodeA.operatorId, nodeB.operatorId]));
      outcomeA = resA.value;
      outcomeB = await this.dispatchToNode(replacementB, wireRequest, options.blindCreditToken);
      if (session) session.nodeB = replacementB;
    } else if (resA.status === "rejected" && resB.status === "fulfilled") {
      // Automatic failover / re-prefill if peer A drops
      const replacementA = this.pickSingleNode(new Set([nodeA.operatorId, nodeB.operatorId]));
      outcomeA = await this.dispatchToNode(replacementA, wireRequest, options.blindCreditToken);
      outcomeB = resB.value;
      if (session) session.nodeA = replacementA;
    } else {
      throw new Error(
        `Both bonded operators (${nodeA.operatorId}, ${nodeB.operatorId}) failed during verify: true call`
      );
    }

    const hashesMatch =
      outcomeA.receipt.output_hash.toLowerCase() === outcomeB.receipt.output_hash.toLowerCase() &&
      outcomeA.receipt.weights_root.toLowerCase() === outcomeB.receipt.weights_root.toLowerCase();

    if (hashesMatch) {
      const dualBundle = this.buildDualBundle(outcomeA, outcomeB);
      const finalReceiptHash = await this.recordSessionTurn(
        session,
        true,
        outcomeA,
        toolOutputHash,
        dualBundle
      );
      this.receiptStore.set(finalReceiptHash, {
        receipt: outcomeA.receipt,
        receiptHash: finalReceiptHash,
        nodeId: outcomeA.node.id,
        operatorId: outcomeA.node.operatorId,
        request: wireRequest,
        storedAt: Date.now(),
      });
      return {
        completion: outcomeA.completion,
        content: outcomeA.content,
        receipt: outcomeA.receipt,
        receiptHash: finalReceiptHash,
        nodeId: outcomeA.node.id,
        operatorId: outcomeA.node.operatorId,
        verificationStatus: "dual_verified",
        dualBundle,
      };
    }

    // Hash clash detected: package conflicting signed receipts into Solana bisection dispute payload
    // AND immediately dispatch a 3rd independent operator for the real-time caller answer!
    const disputePayload = this.buildDisputePayload(
      outcomeA.receipt,
      outcomeA.node.operatorId,
      outcomeB.receipt,
      outcomeB.node.operatorId
    );
    queueMicrotask(() => {
      this.onDisputeDetected?.(disputePayload);
    });

    const nodeC = this.pickSingleNode(
      new Set([outcomeA.node.operatorId, outcomeB.node.operatorId])
    );
    const outcomeC = await this.dispatchToNode(nodeC, wireRequest, options.blindCreditToken);

    // If Node C matches either A or B, we even have a verified dual bundle for the tie-broken answer!
    let tieBreakerBundle: DualSignedVerifiedBundle | undefined;
    if (outcomeC.receipt.output_hash.toLowerCase() === outcomeA.receipt.output_hash.toLowerCase()) {
      tieBreakerBundle = this.buildDualBundle(outcomeA, outcomeC);
    } else if (
      outcomeC.receipt.output_hash.toLowerCase() === outcomeB.receipt.output_hash.toLowerCase()
    ) {
      tieBreakerBundle = this.buildDualBundle(outcomeB, outcomeC);
    }

    const finalReceiptHash = await this.recordSessionTurn(
      session,
      true,
      outcomeC,
      toolOutputHash,
      tieBreakerBundle
    );

    return {
      completion: outcomeC.completion,
      content: outcomeC.content,
      receipt: outcomeC.receipt,
      receiptHash: finalReceiptHash,
      nodeId: outcomeC.node.id,
      operatorId: outcomeC.node.operatorId,
      verificationStatus: "clash_resolved_via_third_node",
      dualBundle: tieBreakerBundle,
      disputePayload,
    };
  }

  /**
   * Post-hoc audit of any previously issued `verify: false` receipt against an independent bonded
   * operator (distinct `operatorId` and `node_pubkey`). Produces a `DualSignedVerifiedBundle` on
   * match or a ready-to-submit `SolanaDisputePayload` on mismatch.
   */
  public async audit(
    receipt: BindingReceipt,
    request: OpenAIChatRequest,
    opts?: { originalOperatorId?: string; blindCreditToken?: string }
  ): Promise<AuditResult> {
    const origCheck = await verifyBindingReceipt(receipt);
    if (!origCheck.valid) {
      throw new Error(`Original receipt failed cryptographic verification: ${origCheck.error}`);
    }

    const excludedOps = new Set<string>();
    if (opts?.originalOperatorId) {
      excludedOps.add(opts.originalOperatorId);
    } else {
      const matchedNode = this.nodes.find((n) => n.nodePubkey === receipt.node_pubkey);
      if (matchedNode) excludedOps.add(matchedNode.operatorId);
    }

    const candidates = this.nodes.filter(
      (n) => !excludedOps.has(n.operatorId) && n.nodePubkey !== receipt.node_pubkey
    );
    if (candidates.length === 0) {
      throw new Error("No independent auditor operator available for post-hoc audit");
    }
    const auditorNode = candidates[this.rrCursor % candidates.length];
    this.rrCursor = (this.rrCursor + 1) % 0x7fffffff;

    const wireRequest = this.sanitizeWireRequest(
      request,
      receipt.kv_checkpoint_hash !== ZERO_HASH_HEX ? receipt.kv_checkpoint_hash : undefined,
      receipt.prev_receipt_hash !== ZERO_HASH_HEX ? receipt.prev_receipt_hash : undefined
    );

    const auditorOutcome = await this.dispatchToNode(
      auditorNode,
      wireRequest,
      opts?.blindCreditToken
    );

    const origOp =
      opts?.originalOperatorId ??
      this.nodes.find((n) => n.nodePubkey === receipt.node_pubkey)?.operatorId ??
      "unknown_operator";

    const matched =
      auditorOutcome.receipt.output_hash.toLowerCase() === receipt.output_hash.toLowerCase() &&
      auditorOutcome.receipt.weights_root.toLowerCase() === receipt.weights_root.toLowerCase();

    if (matched) {
      const dualBundle: DualSignedVerifiedBundle = {
        type: "dual_signed_bundle",
        version: "2",
        model_id: receipt.model_id,
        weights_root: receipt.weights_root,
        prompt_hash: receipt.prompt_hash,
        output_hash: receipt.output_hash,
        operatorA: origOp,
        operatorB: auditorNode.operatorId,
        receiptA: receipt,
        receiptB: auditorOutcome.receipt,
        verifiedAt: Math.floor(Date.now() / 1000),
      };
      return {
        matched: true,
        originalReceipt: receipt,
        auditorReceipt: auditorOutcome.receipt,
        auditorNodeId: auditorNode.id,
        auditorOperatorId: auditorNode.operatorId,
        dualBundle,
      };
    }

    const disputePayload = this.buildDisputePayload(
      receipt,
      origOp,
      auditorOutcome.receipt,
      auditorNode.operatorId
    );
    this.onDisputeDetected?.(disputePayload);

    return {
      matched: false,
      originalReceipt: receipt,
      auditorReceipt: auditorOutcome.receipt,
      auditorNodeId: auditorNode.id,
      auditorOperatorId: auditorNode.operatorId,
      disputePayload,
    };
  }
}

function extractBindingReceipt(
  body: OpenAIChatCompletionResponse,
  headers: Headers
): BindingReceipt | null {
  if (body.binding_receipt && typeof body.binding_receipt.signature === "string") {
    return body.binding_receipt;
  }
  const hdr = headers.get("x-dauntless-binding-receipt");
  if (hdr) {
    try {
      const jsonStr =
        typeof Buffer !== "undefined"
          ? Buffer.from(hdr, "base64").toString("utf8")
          : atob(hdr);
      return JSON.parse(jsonStr) as BindingReceipt;
    } catch {
      return null;
    }
  }
  return null;
}

export async function hashToolOutput(output: string | Uint8Array): Promise<string> {
  return sha256Hex(output);
}

export { computeReceiptHash };
