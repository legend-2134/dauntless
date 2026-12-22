# Dauntless Verification Architecture Status

**Branch / Release:** `main` (merged from `feat/verifiable-client-protocol`; pre-ship rollback tag `backup/pre-verifiable-ship` @ `8ffd179`)  
**Updated:** `2026-12-22`

This document separates what is **Live & Verified in Production Today**, what is **Shipped SDK / Formal Proofs**, and what remains on the **Production Roadmap**, so external technical claims match the deployed codebase 100%.

---

## 1. Live & Verified Today (Solana Mainnet & Production Endpoints)

- **Canonical Weights Proof (`ARK #0001` & `ARK #0002`):**
  - `ARK #0001` (`DAUNTLESS-35B`, `21,428,825,280` B GGUF, `5,235,387` `txv1` chunks, Epoch `1114`): permanently frozen (`frozen = 1`) at `ManifestPDA` `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66` (`gguf_sha256: 9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0`, `merkle_root: 22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8`). Reconstructed 100% bit-for-bit from Mainnet ledger history (`MAINNET_RECONSTRUCTION_PROOF.md`).
  - `ARK #0002` (`RealVisXL V5.0 Lightning`, `2,798,492,912` B GGUF, `641,121` chunks): permanently frozen at `pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk`. Reconstructed 100% bit-for-bit.
  - `ARK #0003` (`Kimi-K3.1-Pro` `.torrent` integrity anchor, `938,519` B, `241` chunks): anchored at `6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB`.
- **Mainnet `sBPFv3` VM Inference Proof (`unbound-vminfer-prog`):**
  - Program: `wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J` (`161,456` B `sBPFv3` ELF, `Flags: 0x3, CPU Version: 3`).
  - On-chain Receipt PDA: `E99jHcH1YAcfjiSpB8S1X4Y276bAheBDmYDScUnV6VKp` (`804,118` Q4_K tiles verified in slots `482,858,427..482,906,623`, `"Daunt"` -> `"less"`, `logits_sha256: 1412be6bd0915d1bc3ff5c0e987260af8e09ae318e0ec6ff0fa900125d8627bf`).
- **Live Mainnet Parameterized `ComputeCourt` v2 (`7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL`):**
  - Upgraded in-place at slot **`484,672,048`** (tx `53crxFwFurmxWJQCkskGQhcoaKJMwRTGvEv2T8A3qbhX53HBUGSvYhF3Cbi4FfMt7KTcYtn6Xi5Ry2r9hBZwpLvi`, `56,880` B `sBPFv3` ELF, on-chain SHA-256 `6bcc4516b84b147e4d277196affc97224368fa9ebc99881b5ec1271657767576`).
  - Parameterized `total_steps: u64` with `max_rounds = ceil_log2_u64(total_steps)` (`1..=48` rounds: 6-round / 64-step legacy, 20-round / 660K-step single-token, 30-round / 660M-step 1,000-token, 32-48-round frontier external-blob models), canonical 32-byte `weights_root` + `weight_tile_count: u64`, optional multi-turn `kv_checkpoint_root` + `prev_receipt_hash`, single-step `sBPFv3` leaf execution (`0x07 ResolveSingleTile`), and `0x0D CloseDispute` 100% temporary rent refund.
  - Full 20-round (`660,000`-step) live RPC smoke test proved end-to-end on Devnet (`1wn48q7SdKAdkhVbCQT2BYHfLS57uq6iqZP1hX8TKmm`, `ResolveSingleTile` tx `5v5kwvi9FSy9kw7jLt4v14eoLfyrQDpbKEB3ktNo3dodJM6LmnQscLmuQrPcBt6yFmZDVyddQXFVUWbdteEi14hX`, `CloseDispute` rent refund tx `3Chj1THC6LRLhxcf51YYgWq7TsQnGTrcYw6uRBobDZ8iJMmY81GXTcTpfBXqXbMcPxGhfMYJp17gjWxubcDH511d`).
- **Live Genesis Node #1 (`https://compute.dauntless.rip` & `https://api.dauntless.rip`):**
  - Bonded pubkey `3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3` at intact `NodeBondAccount` `CNzELakStHiqF8kRBdoLztJeS9ViaytmFmxwYZkP6G9` (`0.10 SOL` recoverable bond).
  - **No Server-Side `verify` Flag:** `/v1/chat/completions`, `/v1/chat/completions/batch`, and `/v1/infer` strictly reject any `verify` parameter with HTTP `400 Bad Request`.
  - **Binding Ed25519 Receipts & Zero Happy-Path Trace Overhead:** `/v1/chat/completions` forwards to local `llama-server` (`unbound-35b-q4_k_m`) with deterministic defaults (`seed: 0`, `temperature: 0.0`) and returns a canonical `DAUNTLESS_RCPT_V2` Ed25519 `BindingReceipt` in both response JSON and HTTP headers (`X-Dauntless-Binding-Receipt`, `X-Dauntless-Receipt-Sig`, `X-Dauntless-Output-Hash`, `X-Dauntless-Weights-Root`, `X-Dauntless-Node-Pubkey`) with zero happy-path Merkle/Solana overhead (`lazy_traces_generated == 0`). The bit-exact 20-bit integer Q4_K_M `vminfer` tile kernel (`cuda-sm86` / `cpu-ref` parity) executes on `/v1/infer` and lazily inside `/v1/dispute/*` (`POST /v1/dispute/commitment`, `/v1/dispute/midpoint`, `/v1/dispute/tile-proof`) over the 64-tile court commitment trace seeded from `sha256(prompt_hash || output_hash)`.
  - **Unlinkable Chaumian Blind Credits (Single-Node Persistent Pool):** `GET /v1/credits/blind-pubkey`, `POST /v1/credits/blind-mint`, and `X-Dauntless-Blind-Credit` redemption with strict SHA-256 nullifier double-spend rejection (`402 Payment Required`) and atomic JSON disk persistence (`~/.config/solana/dauntless-compute/blind_credits.json`). Cryptographically hides *user identity* between mint and redemption; does **not** claim to hide routing from a centralized router.
- **Live Truthful `/verify` Page (`https://dauntless.rip/verify`):**
  - Displays all three distinct proofs accurately: (1) Canonical Weights Proof (`ARK #0001` & `ARK #0002` `100% RECONSTRUCTED & VERIFIED`, `ARK #0003` torrent anchor), (2) Mainnet `sBPFv3` VM Execution Receipt & Live Upgraded `ComputeCourt` v2 status with governance disclosure, and (3) Offline Universal Call Receipt Verifier (`UNBOUND_RCPT_V1`, `DAUNTLESS_RCPT_V2`, Dual-Signed `verify: true` bundles, Hash-Chained Agent Sessions, plus `@LucyQwen4` X-post receipt lookup).
- **Governance Disclosure:**
  - All `ManifestPDA` data accounts are permanently immutable (`frozen = 1`).
  - Deployed `sBPFv3` programs (`wfpDbkSXH...`, `AuCnWStC...`, `BZnidpUZ...`, `B5WisQjm...`, `9hdUfAVf...`, `7FTuSaLc...`) currently retain active deployer upgrade authority pending `--final` burn.

---

## 2. Shipped Client SDK & Formal Proofs (Merged on `main`, Automated-Tested)

### A. TypeScript Client-Side Verification SDK (`packages/dauntless-sdk`, `@dauntless/sdk`)
- **`DauntlessClient` (OpenAI-compatible):**
  - `verify: false` (default): 1 bonded node (1x cost, 1x latency), local Ed25519 + `output_hash` verification, local receipt store.
  - `verify: true`: parallel dispatch to 2 independent operators (enforcing distinct `operatorId`s); returns `DualSignedVerifiedBundle` on match, or dispatches a 3rd independent operator in real time + emits `SolanaDisputePayload` on hash clash.
  - `audit(receipt)`: post-hoc audit against an independent operator.
  - Silent delayed background auditing (`backgroundAuditRate`, `auditDelayMs`) firing strictly *after* Node A has signed and returned.
- **Long Agentic Sessions (`AgentSession`):** Blind sticky operator pairs per `sessionId` (zero peer disclosure, automatic failover & full-history re-prefill), hash-chained session receipts `H(prev_receipt_hash || tool_output_hash || output_hash)`, and checkpoint/action-only mode (`turn` at 1x cost, `actionTurn` with `verify: true`).
- **Chaumian Blind Credits Client (`packages/dauntless-sdk/src/blind-credits.ts`):** Pure WebCrypto/BigInt client blinding, unblinding, and `X-Dauntless-Blind-Credit` header presentation matching `DAUNTLESS_BLIND_FDH_V1`.

### B. Lean 4 Formal Proofs (`formal/DauntlessProofs/`)
- `Bisection.lean`: `bisection_terminates_in_ceil_log2` & `bisection_isolates_first_divergence` for arbitrary `totalSteps > 0`.
- `Slashing.lean`: `honest_prover_never_slashed`, `divergent_step_slashes_dishonest_prover`, & `conflicting_receipts_guarantee_slashable_signer`.
- `BlindCredits.lean`: `no_double_spend_nullifiers` & `operator_settlement_conservation`.
- Verified via `lake build` (Lean 4.36.0): **0 errors, 0 warnings, 0 `sorry`s**.

---

## 3. Production Roadmap

1. **Multi-Operator Bonded Network:** Onboard >= 3 independent bonded GPU operators (`operatorId`-distinct) running the batch-invariant deterministic integer kernel so `verify: true` and 3rd-node clash resolution operate across geographically distinct hosts in production (today Genesis Node #1 is the sole live bonded operator).
2. **Full Multi-Token Deterministic Integer Runtime:** Wire the real 35B `ARK #0001` multi-token forward pass directly into the lazy `generate_bisection_commitment` generator (replacing the current 64-tile court trace fixture used on `/v1/dispute/*` for chat sessions).
3. **Solana On-Chain Blind-Credit Settlement Vault & HSM Mint Key:** Replace the single-node local RSA blind-mint keypair (`BlindCreditPool::dev_default`) with a threshold/HSM 2048-bit+ RSA mint and on-chain Solana escrow vault settling verified operator batch redemptions.
4. **Immutable Program Finalization (`--final`):** Burn upgrade authority on `ComputeCourt`, `vminfer`, and `ManifestProg` after external security audit.
