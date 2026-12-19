# Track A State — Permissionless Third-Party Compute + `vminfer` Fraud-Proof Court (Phase 1A + 1B)

Branch: `feat/compute-court` (off `vminfer-mainnet` @ `d534727`)  
Status: **LIVE on Solana Mainnet + Genesis Node #1 Running on RTX 3090 (Local Commit Only; Not Pushed)**

---

## Architecture Summary

### 1. Solana `ComputeCourt` Pinocchio sBPFv3 Program (`crates/unbound-compute-court-prog`)
- **Zero-alloc `#![no_std]` sBPFv3 binary** (`target/deploy/unbound_compute_court_prog.so`, 55,352 bytes / 54.1 KB via fat-LTO `cdylib`-only wrapper `crates/unbound-compute-court-prog/sbf/`, `ELF Flags: 0x3, CPU Version: 3`), zero floating-point instructions, bounded stack frames (< 4 KB), dust-safe PDA creation, and rent-preserving PDA transfers.
- **Bonded GPU Node Registry (`src/state.rs`, `src/processor.rs`):**
  - `NodeBondAccount` PDA (`[b"cc_node", node_pubkey]`, 120 bytes) with minimum bond (`MIN_NODE_BOND_LAMPORTS = 0.10 SOL` / `100_000_000` lamports) and unbonding cooldown (`UNBOND_COOLDOWN_SLOTS = 1_500` slots).
  - Instructions: `0x00 RegisterNode`, `0x01 TopUpBond`, `0x02 RequestUnbond`, `0x03 WithdrawBond`.
  - Red-team hardening: nodes cannot request unbond or withdraw while `active_disputes > 0` or `locked_bond_lamports > 0`, while watchtowers can still open disputes during the unbonding cooldown window.
- **Off-Chain Signed Commitment Receipt & Payment Voucher (`src/receipt.rs`):**
  - `CommitmentReceipt` canonical preimage (`DAUNTLESS_CC_R01`): `(session_id, model_id, prompt_hash, output_tokens, layer_merkle_root, logits_sha256, node_pubkey, ed25519_sig)`.
  - `ChunkVoucherView` canonical preimage (`DAUNTLESS_CC_V01`, 164 bytes): binds `(session_id, user_pubkey, node_pubkey, chunk_index, chunk_tokens, cumulative_tokens, cumulative_lamports, chunk_receipt_hash)`.
  - Hardened native `Ed25519SigVerify` precompile sysvar introspection enforcing `accounts.is_empty()`, single signature, `u16::MAX` self-instruction offsets, and exact pubkey/message matching.
- **Interactive 6-Round Bisection Court (`src/processor.rs`, `src/tile.rs`):**
  - `DisputeAccount` PDA (`[b"cc_disp", session_id]`, 344 bytes) narrowing `layer -> phase -> tile` over 6 exact binary-halving rounds (`log2(layer_count) + log2(phase_count) + log2(tile_count) == 6`) with strict `BISECTION_TIMEOUT_SLOTS = 150` per-move response deadline.
  - `0x04 OpenDispute`: verifies node's Ed25519 Commitment Receipt, locks symmetric `slash_stake` on `NodeBondAccount`, escrows symmetric challenger counter-bond into `DisputeAccount`, and deterministically derives `H[0]` on-chain from `(session_id, model_id, prompt_hash)` so neither party can forge an unprovable initial state.
  - `0x05 BisectStep`: enforces alternating `TURN_DEFENDER` (midpoint hash commitment) and `TURN_CHALLENGER` (left/right selection), resetting the 150-slot deadline per move.
  - `0x06 TimeoutSlash`: permissionlessly slashes whichever party (`TURN_DEFENDER` or `TURN_CHALLENGER`) stalled past `deadline_slot` (covers DA withholding and mid-bisection stalling).
  - `0x07 ResolveSingleTile`: verifies agreed pre-state commitment `left_hash` (including rolling 32-byte tile commitment chain `chain_in` that absorbs every single bit of `acc_out` and `y_q24`), verifies Q4_K weight block Merkle inclusion (`unbound_common::vminfer::engine::{tile_leaf, climb}`), and re-executes the single isolated 20-bit integer Q4_K_M tile using `unbound_common::vminfer::kernels::{tile_dot, acc_round}`.
  - **Slashing Economics:**
    - Proven cheater / stalling defender: forfeits `slash_stake` (50% to watchtower challenger + 100% counter-bond refund; 50% to `CANONICAL_BURN_VAULT`).
    - False challenger / stalling challenger: forfeits 100% of counter-bond straight into the honest node's bond PDA.
- **Per-Chunk Payment Voucher Escrow & Watchtower Lottery Pool (`src/processor.rs`):**
  - `SessionEscrowAccount` PDA (`[b"cc_escr", session_id]`, 144 bytes) + singleton `WatchtowerLotteryPool` PDA (`[b"cc_lotr"]`, 112 bytes).
  - Instructions: `0x08 OpenSessionEscrow`, `0x09 SettleChunkVoucher`, `0x0A CloseSessionEscrow`, `0x0B LotteryCommitSpotCheck`, `0x0C LotteryRevealSpotCheck`.
  - Enforces 16-32 token chunk granularity, strictly monotonic `chunk_index` / `cumulative_tokens` / `cumulative_lamports`, 5-10% protocol take-rate (`500..=1000` bps to `CANONICAL_TREASURY`), and 1% (`100` bps) routed to the watchtower commit-reveal spot-check lottery pool.

### 2. Deterministic Integer `vminfer` Tile Kernel + Watchtower Harness
- **Shared Tile Core (`crates/unbound-compute-court-prog/src/tile.rs`):** directly imports `unbound_common::vminfer::kernels::{tile_dot, acc_round, Acc, Q4_K}` and `unbound_common::vminfer::fx::{norm_shift, shift}` — zero duplicated math and zero floating point across CPU, CUDA, and sBPFv3.
- **Portable CUDA Kernel (`crates/unbound-compute-court-prog/kernels/vminfer_int_tile.cu`):** implements the exact associative 128-bit two's-complement Q4_K_M tile dot-product (`vminfer_block_q4_k`, `vminfer_f16_parts`, `vminfer_acc_add_shl`, `vminfer_acc_round`), warp-shuffle + shared-memory associative reduction kernels, portable C host reference (`vminfer_q4k_tile_dot_host_ref`), and full `extern "C"` Host FFI specification.
- **Rust Watchtower & Bisection Simulator (`crates/unbound-compute-court-prog/src/watchtower.rs`):** full 64-tile deterministic trace runner with 1-bit fault injection, Merkle weight tree builder, interactive 6-round watchtower/defender simulator, Ed25519 receipt/voucher signing, and Solana instruction builders.

---

## Exact Verification Results

All builds and tests were executed with `CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=6 nice -n 15`:

1. **sBPFv3 Program Build & ELF Verification:**
   - Command: `cargo build-sbf --manifest-path crates/unbound-compute-court-prog/sbf/Cargo.toml --sbf-out-dir target/deploy --arch v3 --lto`
   - Result: PASS — `target/deploy/unbound_compute_court_prog.so` (55,352 bytes, down 39.8% from 91,968 bytes via `[profile.release]` `opt-level="z"`, `lto="fat"`, `codegen-units=1`, `strip=true`, `overflow-checks=true`, `mul_bps` eliminating 5.2 KB `u128_div_rem`, and deduplicated `check_pda`), `readelf -h`: `Flags: 0x3, CPU Version: 3`.
2. **Unit & LiteSVM Integration Tests (`cargo test -p unbound-compute-court-prog`):**
   - **Library unit tests:** `2 passed; 0 failed`
     - `watchtower::tests::commitment_receipt_and_voucher_roundtrip_strict_ed25519`
     - `watchtower::tests::exhaustive_64_tile_1bit_corruption_isolated_in_6_rounds` (proves 1-bit LSB corruption on EVERY tile `0..64` propagates to `layer_merkle_root` and isolates to exact `(layer, phase, tile)` in 6 rounds)
   - **LiteSVM sBPFv3 integration tests (`tests/litesvm_tests.rs`):** `6 passed; 0 failed`
     - `proof_1_honest_receipt_voucher_settlement_exact_fee_split_and_bond_lifecycle`
     - `proof_2_cheating_node_1bit_corrupted_tile_isolated_and_slashed` (both mid-phase tile 45 and phase-boundary tile 63 + tampered weight/pre-state rejection)
     - `proof_3_false_challenge_against_honest_tile_forfeits_counter_bond_to_node`
     - `proof_4_stalling_and_da_withholding_triggers_timeout_slash_after_150_slots` (both defender stalling during unbond cooldown and challenger stalling)
     - `proof_5_bit_identical_tile_parity_host_cuda_kernel_and_sbpfv3` (compiles `kernels/vminfer_int_tile.cu` via `gcc -O2 -Wall -Wextra -Werror` and verifies 16/16 edge-case Q4_K blocks bit-for-bit across `unbound_common::vminfer`, `ComputeCourt`, CUDA C-reference, and on-chain sBPFv3 `ResolveSingleTile`)
     - `redteam_security_invariants_ed25519_turns_geometry_and_bounds`
   - **Total:** `8 passed; 0 failed`
3. **Linter & Workspace Crate Checks:**
   - `cargo clippy -p unbound-compute-court-prog --no-deps --all-targets -- -D warnings`: PASS (0 warnings)
   - `cargo check -p unbound-compute-court-prog -p unbound-vminfer-prog -p unbound-common`: PASS

---

## Remaining Work / Follow-On Phases
- **Ship-Prep Complete (Genesis Node #1 + RTX 3090 CUDA FFI + Deploy Tooling):**
  - **RTX 3090 CUDA Integer Tile Library (`target/cuda/libvminfer_int_tile.so`):**
    - Compiled with `/home/qwen/miniforge3/envs/trellis2/bin/nvcc -ccbin /home/qwen/miniforge3/envs/trellis2/bin/g++ -O3 -arch=sm_86 --shared` via `scripts/build-cuda-kernel.sh` (1,060,232 bytes).
    - Added host-managed single-tile CUDA context FFI (`vminfer_cuda_device_info`, `vminfer_cuda_ctx_create`, `vminfer_cuda_ctx_eval_tile`, `vminfer_cuda_ctx_destroy`) inside `#ifdef __CUDACC__` while preserving 100% of existing device kernels and `gcc -O2 -Wall -Wextra -Werror` host parity checks.
  - **Genesis Node #1 Verifiable Inference HTTP Server & CLI (`crates/unbound-compute-node`, binary `dauntless-compute-node`):**
    - `GET /health` — node pubkey, program ID, `NodeBondAccount` PDA, RTX 3090 GPU status (`cuda-sm86` / `cpu-ref` fallback), active cached sessions, live on-chain bond status.
    - `GET /v1/node-info` — Genesis Node #1 metadata, supported deterministic Q4_K_M models + weight Merkle roots, pricing (`lamports_per_token`), and `ComputeCourt` protocol parameters.
    - `POST /v1/infer` — executes 64-tile integer `vminfer` Q4_K_M trace on RTX 3090 via `libvminfer_int_tile.so` FFI (with automatic bit-identical CPU fallback), verifies optional `DAUNTLESS_CC_V01` `ChunkVoucher` Ed25519 signatures, signs canonical `DAUNTLESS_CC_R01` `CommitmentReceipt`, and caches the execution trace for bisection defense.
    - `POST /v1/dispute/midpoint` & `POST /v1/dispute/tile-proof` — automatic bisection defender returning exact midpoint hashes and self-verified Q4_K Merkle proofs + raw `0x07 ResolveSingleTile` instruction payloads.
    - CLI subcommands: `serve`, `register-node` (`0x00 RegisterNode`, 0.10 SOL minimum bond, Mainnet `--confirm-mainnet` safety gate), and `node-status`.
  - **Operations & Deploy Tooling:**
    - `scripts/deploy-compute-court.sh` (`--cluster devnet|mainnet`, explicit `--confirm-mainnet` safety gate, 1x `--max-len` minimum rent check, on-chain ELF verification, local manifest output).
    - `scripts/register-genesis-node.sh` (wrapper around `dauntless-compute-node register-node` with manifest auto-discovery).
    - `deploy/dauntless-compute-node.service` (hardened user systemd unit template; not enabled/started on Mainnet).
- **Live Verification Results (Phase 2 Ship-Prep):**
  - `CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=6 nice -n 15 cargo test -p unbound-compute-court-prog -p unbound-compute-node -p unbound-common`: **47 passed, 0 failed** (including `http_genesis_node_defends_live_litesvm_compute_court_dispute`, proving HTTP `/v1/infer` -> 6x `/v1/dispute/midpoint` -> `/v1/dispute/tile-proof` defends a live LiteSVM `RegisterNode` + `OpenDispute` + 6-round `BisectStep` + `ResolveSingleTile` challenge and slashes the false challenger's counter-bond into the node's bond PDA).
  - `cargo clippy -p unbound-compute-court-prog -p unbound-compute-node --no-deps --all-targets -- -D warnings`: **PASS (0 warnings)**.
  - **Live RTX 3090 (`cuda-sm86`) vs CPU (`cpu-ref`) HTTP Smoke Test:**
    - Verified `GET /health` (`NVIDIA GeForce RTX 3090`, CC `8.6`, `libvminfer_int_tile.so` loaded), `GET /v1/node-info`, `POST /v1/infer`, `POST /v1/dispute/midpoint`, `POST /v1/dispute/tile-proof` on ephemeral ports with ephemeral keypairs.
    - Verified **100% bit-for-bit parity** between `cuda-sm86` and `cpu-ref` (`layer_merkle_root`, `logits_sha256`, `output_tokens`, `acc_out`, `y_q24`, and `IX_RESOLVE_SINGLE_TILE` payload) plus strict Ed25519 verification of `DAUNTLESS_CC_R01` receipts.
  - **LIVE Solana Mainnet Deployment & Genesis Node #1 (2026-12-19 UTC):**
    - **ComputeCourt Program ID:** `7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL`
      - Upgrade authority / deployer: `FvZBNgDGAHvVDdBvfKPD6Sfyx68J247xqqWVBk3i2SK9`
      - On-chain ELF: `55,352` bytes (`sha256: 3724d6dba68059526510ec2369fefdb3dc08866c51de611414a2f13b5c382d19`, `Flags: 0x3, CPU Version: 3`), verified byte-for-byte via `solana program dump`
      - Deploy signature: `4zGyEC5mwZE2P7GxqsHU7hryHkrJCSsdBY1xt2hw1Te5ukrhbUzoADP3ayKorTRh4QM6yabLgSRHHcAW6PcMNCmM`
      - Manifest: `deploy/compute-court-manifest.json`
    - **Genesis Node #1 (`0x00 RegisterNode`):**
      - Node & operator pubkey: `3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3`
      - `NodeBondAccount` PDA: `CNzELakStHiqF8kRBdoLztJeS9ViaytmFmxwYZkP6G9` (bump `255`, status `active`, `100_000_000` lamports = `0.10 SOL` recoverable bond)
      - Funding tx (`0.11 SOL`): `4sTXPagTwYSd9jBtpdMt1STwtWKPNCTL7N4HyYd7D7ogZhaZYsoqrNG9GwrkVTy81XLJnj1X1mA7Td3dCQ9ExDHD`
      - `RegisterNode` tx: `26woK2JY5h1s9pmUYLJmQcQ6GPPSTHomq6GJhJkYAuksbxjZ5YvZGtnYWvg56GmkSd1MrZzeDFDyGwyMK8gQZk7G`
    - **Exact SOL Spent (80.3% reduction vs pre-optimization `1.2388 SOL`, strictly `< 0.25 SOL`):**
      - Deployer before: `9.532889372 SOL` → after deploy: `9.389180197 SOL` (`0.143709175 SOL` program rent + fees) → after `0.11 SOL` node funding: `9.279175197 SOL` (`0.253714175 SOL` gross delta, with `0.009356400 SOL` liquid gas reserve remaining on `genesis-node-1`).
      - **Net permanent Mainnet outlay:** **`0.244357775 SOL`** (`0.144357775 SOL` non-recoverable program/PDA rent + tx fees + `0.100000000 SOL` recoverable node bond).
    - **Live Service (`dauntless-compute-node.service`):**
      - Active & enabled user systemd unit listening on `0.0.0.0:8420`, backed by `NVIDIA GeForce RTX 3090` (`cuda-sm86`, CC `8.6`, `target/cuda/libvminfer_int_tile.so` loaded).
      - Verified live `GET /health` (`status: "ok"`, `bond_status.source: "onchain"`, `bond_status.status: "active"`), `GET /v1/node-info`, and `POST /v1/infer` (`2.63 ms` on `cuda-sm86`, cryptographically verified Ed25519 `DAUNTLESS_CC_R01` receipt).
  - **Public OpenAI-Compatible Verifiable GPU API (`https://compute.dauntless.rip`, 2026-12-19 UTC):**
    - Upgraded `crates/unbound-compute-node` with:
      - `GET /v1/models` (OpenAI `object: "list"` advertising `unbound-35b-q4_k_m`, `dauntless-q4km-64t-v1`, `dauntless-q4km-64t-court-test`) plus `llama_upstream_configured` and `payment_gate_enabled` in `/health` and `/v1/node-info`.
      - `POST /v1/chat/completions` (OpenAI Chat Completions compatible, non-streaming JSON; rejects `stream: true` with HTTP `400`), protected by a `tokio::sync::Semaphore` (`--max-concurrent-chat 2` -> HTTP `429` when busy, preserving 2 of 4 `llama-server` slots for `api.dauntless.rip`), `--max-chat-tokens 1024`, 90s upstream timeout to local `llama-server` (`http://127.0.0.1:8081`), canonical `prompt_hash`/`completion_sha256` + 64-tile RTX 3090 `cuda-sm86` `vminfer` commitment seeded from `sha256(prompt_hash || completion_sha256)`, signed `DAUNTLESS_CC_R01` `dauntless_receipt` body + `X-Dauntless-Receipt-Sig`/`X-Dauntless-Session-Id`/`X-Dauntless-Program-Id` response headers, and session trace caching for `/v1/dispute/midpoint` & `/v1/dispute/tile-proof`.
      - Constant-time (`subtle::ConstantTimeEq`) Bearer API key + signed `DAUNTLESS_CC_V01` `ChunkVoucher` (`chunk_voucher` body or base64 `X-Dauntless-Voucher` header) payment gate (`--require-payment` / `COMPUTE_REQUIRE_PAYMENT=1`) returning HTTP `402 Payment Required` on unauthenticated or underpaid requests.
      - Configured `tower_http::cors::CorsLayer` (`--cors-origins`) permitting `Authorization`, `Content-Type`, `X-Dauntless-Voucher` and exposing `X-Dauntless-Receipt-Sig`, `X-Dauntless-Session-Id`, `X-Dauntless-Program-Id`.
    - **Verification:**
      - `CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=6 nice -n 15 cargo test -p unbound-compute-court-prog -p unbound-compute-node -p unbound-common`: **52 passed, 0 failed** (`28 + 9` `unbound-common`, `2 + 6` `unbound-compute-court-prog`, `1 + 6` `unbound-compute-node`).
      - `cargo clippy -p unbound-compute-court-prog -p unbound-compute-node --no-deps --all-targets -- -D warnings`: **PASS (0 warnings)**.
      - Live Cloudflare Tunnel ingress (`compute.dauntless.rip -> http://127.0.0.1:8420`, with `api.dauntless.rip -> http://127.0.0.1:8080` untouched and `~/.cloudflared/config.yml.bak-20261219` backup preserved): verified `https://api.dauntless.rip/v1/health` (`200 OK`), `https://compute.dauntless.rip/health` (`200 OK`, `cuda-sm86`, active `0.10 SOL` bond, `payment_gate_enabled: true`), `https://compute.dauntless.rip/v1/models` (`200 OK`), unauthenticated `POST /v1/chat/completions` (`402 Payment Required`), authenticated `POST /v1/chat/completions` (`200 OK`, `1373 ms`, real `unbound-35b-q4_k_m` completion + strictly verified Ed25519 `DAUNTLESS_CC_R01` receipt on `cuda-sm86`), and `POST /v1/dispute/tile-proof` (`200 OK`, `169 ms`, tile `45`, depth `6`).
