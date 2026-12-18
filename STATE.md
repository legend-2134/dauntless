# Track A State — Permissionless Third-Party Compute + `vminfer` Fraud-Proof Court (Phase 1A + 1B)

Branch: `feat/compute-court` (off `vminfer-mainnet` @ `d534727`)  
Status: **Complete & Verified (Local Commit Only; Not Pushed)**

---

## Architecture Summary

### 1. Solana `ComputeCourt` Pinocchio sBPFv3 Program (`crates/unbound-compute-court-prog`)
- **Zero-alloc `#![no_std]` sBPFv3 binary** (`target/deploy/unbound_compute_court_prog.so`, 90 KB, `ELF Flags: 0x3, CPU Version: 3`), zero floating-point instructions, bounded stack frames (< 4 KB), dust-safe PDA creation, and rent-preserving PDA transfers.
- **Bonded GPU Node Registry (`src/state.rs`, `src/processor.rs`):**
  - `NodeBondAccount` PDA (`[b"cc_node", node_pubkey]`, 120 bytes) with minimum bond (`MIN_NODE_BOND_LAMPORTS = 1 SOL`) and unbonding cooldown (`UNBOND_COOLDOWN_SLOTS = 1_500` slots).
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
   - Command: `cargo build-sbf --manifest-path crates/unbound-compute-court-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3`
   - Result: PASS — `target/deploy/unbound_compute_court_prog.so` (90 KB), `readelf -h`: `Flags: 0x3, CPU Version: 3`.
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
- `nvcc` was not present on this host (CPU-only verification enforced via `CUDA_VISIBLE_DEVICES=""`); `kernels/vminfer_int_tile.cu` was compile- and bit-parity-verified via its shared `VMINFER_HD` functions under `gcc -O2 -Wall -Wextra -Werror`, and should also be compiled with `nvcc --ptx` / run on a dedicated test GPU in Phase 2 when integrating into the third-party GPU node daemon.
- No live mainnet deployment or systemd service wiring was performed (per Track A constraints).
