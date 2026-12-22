# Dauntless Verification Architecture Status

**Branch:** `feat/verifiable-client-protocol` (worktree `/home/qwen/builds/dauntless-verifiable-client`, branched off `origin/main` @ `8ffd179`)  
**Updated:** `2026-12-22`

This document separates what is **Live & Verified on Solana Mainnet Today**, what is **Implemented & Automated-Tested on This Branch**, and what remains on the **Production Roadmap**, so external technical claims match the codebase 100%.

---

## 1. Live & Verified Today (Solana Mainnet)

- **Canonical Weights Proof (`ARK #0001` & `ARK #0002`):**
  - `ARK #0001` (`DAUNTLESS-35B`, `21,428,825,280` B GGUF, `5,235,387` `txv1` chunks, Epoch `1114`): permanently frozen (`frozen = 1`) at `ManifestPDA` `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66` (`gguf_sha256: 9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0`, `merkle_root: 22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8`). Reconstructed 100% bit-for-bit from Mainnet ledger history (`MAINNET_RECONSTRUCTION_PROOF.md`).
  - `ARK #0002` (`RealVisXL V5.0 Lightning`, `2,798,492,912` B GGUF, `641,121` chunks): permanently frozen at `pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk`. Reconstructed 100% bit-for-bit.
  - `ARK #0003` (`Kimi-K3.1-Pro` `.torrent` integrity anchor, `938,519` B, `241` chunks): anchored at `6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB`.
- **Mainnet `sBPFv3` VM Inference Proof (`unbound-vminfer-prog`):**
  - Program: `wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J` (`161,456` B `sBPFv3` ELF, `Flags: 0x3, CPU Version: 3`).
  - On-chain Receipt PDA: `E99jHcH1YAcfjiSpB8S1X4Y276bAheBDmYDScUnV6VKp` (`804,118` Q4_K tiles verified in slots `482,858,427..482,906,623`, `"Daunt"` -> `"less"`, `logits_sha256: 1412be6bd0915d1bc3ff5c0e987260af8e09ae318e0ec6ff0fa900125d8627bf`).
- **Live Mainnet `ComputeCourt` v1 & Genesis Node #1:**
  - `ComputeCourt` v1 Program: `7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL` (6-round / 64-step v1 currently deployed on Mainnet).
  - Genesis Node #1 (`3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3`) bonded at `NodeBondAccount` `CNzELakStHiqF8kRBdoLztJeS9ViaytmFmxwYZkP6G9` (`0.10 SOL` recoverable bond), serving `https://compute.dauntless.rip` and `https://api.dauntless.rip`.
- **Governance Disclosure:**
  - All `ManifestPDA` data accounts are permanently immutable (`frozen = 1`).
  - Deployed `sBPFv3` programs (`wfpDbkSXH...`, `AuCnWStC...`, `BZnidpUZ...`, `B5WisQjm...`, `9hdUfAVf...`, `7FTuSaLc...`) currently retain active deployer upgrade authority pending `--final` burn.

---

## 2. Implemented & Tested on Branch (`feat/verifiable-client-protocol`)

All modules below are built, wired, and verified with passing automated tests on this branch (not yet deployed over live Mainnet binaries):

### A. Parameterized Solana `ComputeCourt` `sBPFv3` Program (`crates/unbound-compute-court-prog`)
- **Arbitrary Step Parameterization:** Replaced hard-coded 6-round / 64-step limit with `total_steps: u64` and `max_rounds = ceil_log2_u64(total_steps)` (supports 6 rounds / 64 steps, 20 rounds / 660K steps, 30 rounds / 660M steps, and up to 48 rounds for frontier models).
- **Canonical `weights_root` & Multi-Turn Context:** Generalized weight commitment to canonical 32-byte `weights_root: [u8; 32]` + `weight_tile_count: u64` (supporting both on-chain `ARK #0001` weights and multi-TB external blob models via `u64` Merkle proofs), plus optional `kv_checkpoint_root: [u8; 32]` and `prev_receipt_hash: [u8; 32]` in `0x04 OpenDispute`.
- **Single-Step `sBPFv3` Leaf Verifier & Rent Refund:** Preserved single atomic Q4_K_M tile execution (`tile_dot` + `acc_round`) at the leaf (`0x07 ResolveSingleTile`) and added `0x0D CloseDispute` to zero resolved `DisputeAccount` PDAs and refund 100% of temporary rent lamports.
- **Compiled & Tested:** `56 KB` `sBPFv3` ELF (`Flags: 0x3, CPU Version: 3`); `11/11` Rust & LiteSVM tests pass (including 6-round, 20-round 660K-step, 30-round 660M-step with KV context, honest defense, dishonest slashing, CUDA C-ref parity, and rent refund).

### B. Binding Signed Receipts, Zero Happy-Path Trace Overhead & Lazy Commitments (`crates/unbound-compute-node`)
- **No Server-Side `verify` Flag:** `/v1/chat/completions`, `/v1/chat/completions/batch`, and `/v1/infer` explicitly reject any `verify` parameter with HTTP `400 Bad Request`.
- **Zero Happy-Path Trace / Solana Overhead & Honest Execution Path:**
  - `/v1/chat/completions` forwards to local `llama-server` (`unbound-35b-q4_k_m`) with deterministic defaults (`seed: 0`, `temperature: 0.0`) and immediately signs a canonical `DAUNTLESS_RCPT_V2` Ed25519 `BindingReceipt` (`{ version, model_id, weights_root, prompt_hash, output_hash, kv_checkpoint_hash, prev_receipt_hash, timestamp, node_pubkey, signature }`) returned in body (`binding_receipt` & `dauntless_receipt`) and HTTP headers (`X-Dauntless-Binding-Receipt`, `X-Dauntless-Receipt-Sig`, `X-Dauntless-Output-Hash`, `X-Dauntless-Weights-Root`, `X-Dauntless-Node-Pubkey`). Zero traces are built and zero Solana calls occur on the happy path (`lazy_traces_generated() == 0`).
  - The bit-exact 20-bit integer Q4_K_M `vminfer` tile kernel (`cuda-sm86` / `cpu-ref` parity) executes on `/v1/infer` and lazily inside `/v1/dispute/*` (`ComputeEngine::generate_bisection_commitment`, `POST /v1/dispute/commitment`, `/v1/dispute/midpoint`, `/v1/dispute/tile-proof`) over the 64-tile court commitment trace seeded from `sha256(prompt_hash || output_hash)`. Full 35B multi-token integer runtime wiring into lazy bisection is tracked on the Production Roadmap below.

### C. TypeScript Client-Side Verification SDK (`packages/dauntless-sdk`)
- **`DauntlessClient` (OpenAI-compatible):**
  - `verify: false` (default): 1 bonded node (1x cost, 1x latency), local Ed25519 + `output_hash` verification, local receipt store.
  - `verify: true`: parallel dispatch to 2 independent operators (enforcing distinct `operatorId`s); returns `DualSignedVerifiedBundle` on match, or dispatches a 3rd independent operator in real time + emits `SolanaDisputePayload` on hash clash.
  - `audit(receipt)`: post-hoc audit against an independent operator.
  - Silent delayed background auditing (`backgroundAuditRate`, `auditDelayMs`) firing strictly *after* Node A has signed and returned.
- **Long Agentic Sessions (`AgentSession`):** Blind sticky operator pairs per `sessionId` (zero peer disclosure, automatic failover & full-history re-prefill), hash-chained session receipts `H(prev_receipt_hash || tool_output_hash || output_hash)`, and checkpoint/action-only mode (`turn` at 1x cost, `actionTurn` with `verify: true`).

### D. Unlinkable Blind-Signed Credits (Anti-Profiling)
- **Protocol Implementation (`crates/unbound-compute-node/src/blind_credits.rs` & `packages/dauntless-sdk/src/blind-credits.ts`):** Chaumian RSA blind signatures with matching Full-Domain Hash (`DAUNTLESS_BLIND_FDH_V1`), `X-Dauntless-Blind-Credit` redemption header, strict SHA-256 nullifier double-spend rejection (`402 Payment Required`), **atomic JSON disk persistence (`--blind-credits-file` / `COMPUTE_BLIND_CREDITS_FILE`, defaulting to `~/.config/solana/dauntless-compute/blind_credits.json`) so spent nullifiers survive restarts**, and operator batch settlement accounting.
- **Honest Scope:** Cryptographically hides *user identity* between credit minting and node redemption (preventing operator profiling of auditors). Implemented and tested against local/gateway mint pool; does **not** claim to hide routing from a centralized router.

### E. Truthful `/verify` Frontend (`apps/cyber-terminal/src/app/verify`)
- Displays all three distinct proofs without overstating Mainnet state: (1) Canonical Weights Proof (with `ARK #0001` accurately updated to `100% RECONSTRUCTED & VERIFIED`), (2) Mainnet `sBPFv3` VM Proof & `ComputeCourt` live-vs-branch status + upgrade-authority disclosure, and (3) Universal Offline Call Receipt Verifier supporting `UNBOUND_RCPT_V1`, `DAUNTLESS_RCPT_V2`, Dual-Signed `verify: true` bundles, and Hash-Chained Agent Sessions (paste or `.json` upload, zero wallet bloat).

### F. Lean 4 Formal Proofs (`formal/DauntlessProofs/`)
- `Bisection.lean`: `bisection_terminates_in_ceil_log2` & `bisection_isolates_first_divergence` for arbitrary `totalSteps > 0`.
- `Slashing.lean`: `honest_prover_never_slashed`, `divergent_step_slashes_dishonest_prover`, & `conflicting_receipts_guarantee_slashable_signer`.
- `BlindCredits.lean`: `no_double_spend_nullifiers` & `operator_settlement_conservation`.
- Verified via `lake build`: **0 errors, 0 warnings, 0 `sorry`s**.

---

## 3. Production Roadmap

1. **Upgrade Mainnet `ComputeCourt` (`7FTuSaLc...`):** Deploy the parameterized `ceil(log2(total_steps))` `sBPFv3` ELF (`DISPUTE_DISC = "CCDISP02"`, `0x0D CloseDispute` rent refund) to Devnet -> Mainnet once multi-operator soak testing completes.
2. **Multi-Operator Bonded Network:** Onboard >= 3 independent bonded GPU operators (`operatorId`-distinct) running the batch-invariant deterministic integer kernel so `verify: true` and 3rd-node clash resolution operate across geographically distinct hosts in production.
3. **Full Multi-Token Deterministic Integer Runtime:** Wire the real 35B `ARK #0001` multi-token forward pass directly into the lazy `generate_bisection_commitment` generator (replacing the current 64-tile court trace fixture used on `/v1/dispute/*` for chat sessions).
4. **Solana On-Chain Blind-Credit Settlement Vault & HSM Mint Key:** Replace the local dev RSA blind-mint keypair (`BlindCreditPool::dev_default`) with a threshold/HSM 2048-bit+ RSA mint and on-chain Solana escrow vault settling verified operator batch redemptions.
5. **Immutable Program Finalization (`--final`):** Burn upgrade authority on `ComputeCourt`, `vminfer`, and `ManifestProg` after external security audit.
6. **Live Website Sync (`dauntless.rip`):** Deploy updated `/verify` (including `ARK #0001` verified status, `VmProofCard`, and `UniversalReceiptVerifier`) and remove any remaining wallet-wall friction on `/chat` demo access.
