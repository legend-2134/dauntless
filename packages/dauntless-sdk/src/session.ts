import { DauntlessClient } from "./client.js";
import { sha256Hex, ZERO_HASH_HEX } from "./receipt.js";
import type {
  BondedNodeEndpoint,
  ChatMessage,
  HashChainedSessionBundle,
  VerifiedChatCompletionResult,
} from "./types.js";

export interface AgentSessionOptions {
  sessionId: string;
  model: string;
  systemPrompt?: string;
  maxTokens?: number;
  temperature?: number;
  seed?: number;
}

/**
 * Long Agentic Session helper supporting:
 * 1. **Blind Sticky Pairs:** Pins 2 independent operators per `sessionId` to keep prefix KV caches
 *    warm without disclosing peer identity to either node (with automatic failover/re-prefill).
 * 2. **Hash-Chained Session Receipts:** Chains every turn + external tool output via
 *    `receipt_hash_n = SHA-256(receipt_hash_{n-1} || tool_output_hash || output_hash)`.
 * 3. **Checkpoint / Action-Only Mode:** Run exploration turns `1..N-1` with `verify: false` (1x cost)
 *    and toggle `verify: true` (`actionTurn`) on critical action/transaction turns with full context.
 */
export class AgentSession {
  public readonly sessionId: string;
  public readonly model: string;
  private readonly client: DauntlessClient;
  private readonly messages: ChatMessage[] = [];
  private readonly defaultMaxTokens?: number;
  private readonly defaultTemperature: number;
  private readonly defaultSeed: number;
  private pendingToolOutputs: string[] = [];

  constructor(client: DauntlessClient, opts: AgentSessionOptions) {
    this.client = client;
    this.sessionId = opts.sessionId;
    this.model = opts.model;
    this.defaultMaxTokens = opts.maxTokens;
    this.defaultTemperature = opts.temperature ?? 0;
    this.defaultSeed = opts.seed ?? 0;
    if (opts.systemPrompt) {
      this.messages.push({ role: "system", content: opts.systemPrompt });
    }
  }

  /** Appends an external tool output to the conversation context and binds it into the next turn's hash chain. */
  public addToolOutput(toolName: string, output: string): void {
    this.messages.push({ role: "tool", name: toolName, content: output });
    this.pendingToolOutputs.push(`${toolName}:${output}`);
  }

  /** Returns the currently pinned blind sticky operator pair for this session. */
  public getStickyPair():
    | { nodeA: BondedNodeEndpoint; nodeB: BondedNodeEndpoint }
    | undefined {
    return this.client.getSessionStickyPair(this.sessionId);
  }

  /** Returns the accumulated conversation history sent on each turn (enabling automatic re-prefill on failover). */
  public getMessages(): ChatMessage[] {
    return [...this.messages];
  }

  /** Exports the full hash-chained session bundle verifiable offline on `/verify`. */
  public exportBundle(): HashChainedSessionBundle | undefined {
    return this.client.getSessionBundle(this.sessionId);
  }

  /** Executes a conversation turn (defaults to `verify: false` 1x cost unless `verify: true` is passed). */
  public async turn(
    userPrompt: string,
    opts?: {
      verify?: boolean;
      maxTokens?: number;
      kvCheckpointHash?: string;
      blindCreditToken?: string;
    }
  ): Promise<VerifiedChatCompletionResult> {
    this.messages.push({ role: "user", content: userPrompt });

    let toolOutputHash = ZERO_HASH_HEX;
    if (this.pendingToolOutputs.length > 0) {
      toolOutputHash = await sha256Hex(this.pendingToolOutputs.join("\n"));
      this.pendingToolOutputs = [];
    }

    const res = await this.client.chat.completions.create(
      {
        model: this.model,
        messages: this.messages,
        max_tokens: opts?.maxTokens ?? this.defaultMaxTokens,
        temperature: this.defaultTemperature,
        seed: this.defaultSeed,
      },
      {
        verify: opts?.verify ?? false,
        sessionId: this.sessionId,
        toolOutputHash,
        kvCheckpointHash: opts?.kvCheckpointHash,
        blindCreditToken: opts?.blindCreditToken,
      }
    );

    this.messages.push({ role: "assistant", content: res.content });
    return res;
  }

  /**
   * Checkpoint / Action-Only Mode helper: executes a critical action/transaction turn with
   * `verify: true` (2 independent operators in parallel -> Dual-Signed Verified Bundle)
   * with the entire prior conversation, tool outputs, and `prev_receipt_hash` attached.
   */
  public async actionTurn(
    actionPrompt: string,
    opts?: {
      maxTokens?: number;
      kvCheckpointHash?: string;
      blindCreditToken?: string;
    }
  ): Promise<VerifiedChatCompletionResult> {
    return this.turn(actionPrompt, {
      ...opts,
      verify: true,
    });
  }
}
