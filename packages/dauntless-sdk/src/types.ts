export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  name?: string;
}

/**
 * OpenAI-compatible wire request sent to bonded inference nodes.
 * NOTE: Strictly contains NO `verify` flag — inference nodes never know whether a call is
 * being verified in real time or audited later.
 */
export interface OpenAIChatRequest {
  model: string;
  messages: ChatMessage[];
  max_tokens?: number;
  temperature?: number;
  top_p?: number;
  seed?: number;
  kv_checkpoint_hash?: string;
  prev_receipt_hash?: string;
}

/**
 * Canonical Ed25519-signed Binding Receipt (`DAUNTLESS_RCPT_V2`) returned by bonded nodes.
 * Matches Rust `unbound_compute_node::binding_receipt::BindingReceipt` byte-for-byte.
 */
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

export interface BondedNodeEndpoint {
  id: string;
  /** Independent operator identifier; `verify: true` enforces distinct `operatorId`s. */
  operatorId: string;
  endpointUrl: string;
  /** Expected Base58 Solana bond / Ed25519 signing pubkey for this node. */
  nodePubkey: string;
  apiKey?: string;
  expectedWeightsRoot?: string;
}

export interface DualSignedVerifiedBundle {
  type: "dual_signed_bundle";
  version: "2";
  model_id: string;
  weights_root: string;
  prompt_hash: string;
  output_hash: string;
  operatorA: string;
  operatorB: string;
  receiptA: BindingReceipt;
  receiptB: BindingReceipt;
  verifiedAt: number;
}

export interface SolanaDisputePayload {
  type: "solana_dispute_payload";
  programId: string;
  model_id: string;
  weights_root: string;
  prompt_hash: string;
  conflictingOutputHashes: [string, string];
  operatorA: string;
  operatorB: string;
  receiptA: BindingReceipt;
  receiptB: BindingReceipt;
  detectedAt: number;
  suggestedInstruction: "OpenDispute";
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
  version: "2";
  sessionId: string;
  initialReceiptHash: string;
  turns: SessionTurnRecord[];
}

export interface ReceiptVerificationResult {
  valid: boolean;
  signatureValid: boolean;
  promptHashValid?: boolean;
  outputHashValid?: boolean;
  weightsRootValid?: boolean;
  receiptHash?: string;
  error?: string;
}

export interface DualBundleVerificationResult {
  valid: boolean;
  receiptAValid: boolean;
  receiptBValid: boolean;
  distinctNodes: boolean;
  weightsRootMatch: boolean;
  promptHashMatch: boolean;
  outputHashMatch: boolean;
  error?: string;
}

export interface SessionChainVerificationResult {
  valid: boolean;
  turnsVerified: number;
  brokenAtTurn?: number;
  error?: string;
}

export interface ClientVerifyOptions {
  /** Strictly client-side verification mode (`false` = 1 node, `true` = 2 independent operators). */
  verify?: boolean;
  sessionId?: string;
  kvCheckpointHash?: string;
  prevReceiptHash?: string;
  toolOutputHash?: string;
  /** Optional unlinkable blind credit token header (`X-Dauntless-Blind-Credit`). */
  blindCreditToken?: string;
}

export interface AuditResult {
  matched: boolean;
  originalReceipt: BindingReceipt;
  auditorReceipt: BindingReceipt;
  auditorNodeId: string;
  auditorOperatorId: string;
  dualBundle?: DualSignedVerifiedBundle;
  disputePayload?: SolanaDisputePayload;
}

export interface OpenAIChatCompletionResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: { role: string; content: string };
    finish_reason?: string;
  }>;
  usage?: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  binding_receipt?: BindingReceipt;
  dauntless_receipt?: Record<string, unknown>;
}

export interface VerifiedChatCompletionResult {
  completion: OpenAIChatCompletionResponse;
  content: string;
  receipt: BindingReceipt;
  receiptHash: string;
  nodeId: string;
  operatorId: string;
  verificationStatus:
    | "unverified_signed"
    | "dual_verified"
    | "clash_resolved_via_third_node";
  dualBundle?: DualSignedVerifiedBundle;
  disputePayload?: SolanaDisputePayload;
  backgroundAuditScheduled?: boolean;
}

export interface DauntlessClientConfig {
  nodes: BondedNodeEndpoint[];
  programId?: string;
  /** Probability in [0, 1] of silently auditing a `verify: false` receipt after return (default 0.01). */
  backgroundAuditRate?: number;
  /** Random delay window `[minMs, maxMs]` before running a background audit (default `[3000, 15000]`). */
  auditDelayMs?: [number, number];
  /** Custom `fetch` implementation for testing or custom runtimes. */
  fetchImpl?: typeof fetch;
  /** Custom RNG in `[0, 1)` for deterministic tests. */
  rng?: () => number;
  /** Callback invoked when a silent delayed background audit completes. */
  onBackgroundAudit?: (result: AuditResult) => void;
  /** Callback invoked whenever conflicting signed receipts produce a Solana dispute payload. */
  onDisputeDetected?: (payload: SolanaDisputePayload) => void;
}
