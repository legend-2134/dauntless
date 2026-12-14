import type { InferenceReceipt, ValidReasoningEffort } from "./receipt";

export interface TelemetryData {
  manifest_pda: string;
  program_id: string;
  manifest: {
    model_id: number;
    frozen: boolean;
    bump: number;
    total_chunks: number;
    archive_bytes: number;
    start_slot: number;
    end_slot: number;
    merkle_root: string;
    gguf_sha256: string;
  };
  node_pubkey: string;
  gguf_size_bytes: number;
  sampling_defaults: {
    temperature: number;
    top_p: number;
    min_p: number;
    top_k: number;
    reasoning_effort: ValidReasoningEffort;
  };
  sandbox_capabilities: {
    os: string;
    backend: string;
    network_isolated: boolean;
    memory_capped_mb: number;
    timeout_secs: number;
  };
  seeder_chunks: number;
  x402: {
    scheme: string;
    network: string;
    amount_lamports: number;
    burn_vault: string;
    operator_vault: string;
    burn_bps: number;
    operator_bps: number;
    token_mint_for_free_holder_access: string;
    min_hold_amount: number;
  };
}

export interface ToolExecutionRecord {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  result: Record<string, unknown>;
}

export interface ChatResponsePayload {
  thinking: string;
  output: string;
  tool_calls: ToolExecutionRecord[];
  receipt: InferenceReceipt;
  access_tier: Record<string, unknown>;
  free_remaining: number | null;
}

export const DEFAULT_NODE_URL =
  process.env.NEXT_PUBLIC_UNBOUND_NODE_URL || "http://127.0.0.1:8402";

export const FALLBACK_TELEMETRY: TelemetryData = {
  manifest_pda: "UNB4ManifestPDA1111111111111111111111111111",
  program_id: "UNB4Program11111111111111111111111111111111",
  manifest: {
    model_id: 1,
    frozen: true,
    bump: 254,
    total_chunks: 4_812_400,
    archive_bytes: 18_787_609_600,
    start_slot: 310_000_000,
    end_slot: 310_004_200,
    merkle_root: "0000000000000000000000000000000000000000000000000000000000000000",
    gguf_sha256: "0000000000000000000000000000000000000000000000000000000000000000",
  },
  node_pubkey: "NodeAttestationKeyPendingLiveConnection11111",
  gguf_size_bytes: 19_542_100_000,
  sampling_defaults: {
    temperature: 0.7,
    top_p: 0.95,
    min_p: 0.08,
    top_k: 20,
    reasoning_effort: "high",
  },
  sandbox_capabilities: {
    os: "linux",
    backend: "linux-bwrap-unshare-net",
    network_isolated: true,
    memory_capped_mb: 256,
    timeout_secs: 8,
  },
  seeder_chunks: 0,
  x402: {
    scheme: "solana-x402-v1",
    network: "solana-mainnet",
    amount_lamports: 100_000,
    burn_vault: "1nc1nerator11111111111111111111111111111111",
    operator_vault: "11111111111111111111111111111111",
    burn_bps: 5000,
    operator_bps: 5000,
    token_mint_for_free_holder_access:
      "So11111111111111111111111111111111111111112",
    min_hold_amount: 1_000_000,
  },
};
