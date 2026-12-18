# UNBOUND-L1 Build Progress & Verification Ledger

**Target:** Sovereign `Qwen4-35B-A3B` (`TableFree` × `OBLITERATUS`) on Solana L1 via 4,096-byte `txv1` (SIMD-0385) calldata + frozen Pinocchio 0.12.0 `AccountsDB` PDA + attested agent node + Next.js Cyber-Terminal.

## Environment Snapshot
- `rustc`: 1.100.0
- `cargo`: 1.100.0
- `solana-cli`: 4.4.2 (Agave)
- `cargo-build-sbf`: 4.5.0 (platform-tools v1.57, Rust 1.95.0)
- `python3`: 3.14.4 + `uv`
- `node`: v22.22.1 / `npm`: 9.2.0
- `bwrap`: `/usr/bin/bwrap`

---

## Milestone Status

| Milestone | Scope | Status | Gate Result |
| :--- | :--- | :--- | :--- |
| **M0** | Workspace Scaffold & `unbound-common` Cryptographic Core | DONE | `cargo test -p unbound-common`: 7/7 passed |
| **M1** | `unbound-manifest-prog` (`pinocchio 0.12.0` + `LiteSVM 0.18.3`) | DONE | SBPF v3 `.so` (9.0 KB); `0x00` = 28 CUs; LiteSVM 3/3 passed |
| **M2** | Python Forge (`TableFree` × `OBLITERATUS` + Reversible `Q4_K` Packer) | DONE | `pytest python/forge/test_roundtrip.py`: 2/2 passed |
| **M3** | `unbound-blaster` (`txv1` `wincode` 256-Wallet Parallel Inscriber) | DONE | LiteSVM E2E (72 chunks, 16 wallets, 5 dropped + bitmap resume, 0 dust sweep) |
| **M4** | `unbound-cli` (Trustless L1 Weight Puller, `.car` Reader & Dead-Drop) | DONE | RPC `v1` integer pull + CAR v1 stream + X25519 dead-drop E2E passed |
| **M5** | `unbound-node` (Boot-Attested Agent Daemon, 4 Cypherpunk Tools & `x402`) | DONE | Boot gate, Ed25519 receipts, 3-tier access/x402, Hydra seeder & `bwrap` isolation passed |
| **M6** | `apps/cyber-terminal` (Next.js Sovereign Launch Terminal) | DONE | `tsc --noEmit` + `vitest run` (3/3) + `next build` passed |
| **M7** | Live Pre-Flight Hardening & Devnet Wire Drill | DONE | All 4 M7 upgrades + full workspace (16 Rust + 3 Py + 3 Vitest) passed |
| **M8** | Native On-Chain Dual-Brain (`sBPFv3` Ternary Reflex + Attested 35B CPI Oracle) | DONE | 22 Rust + 4 Py + 4 Vitest + 7 Next.js routes passed; 0 warnings |
| **M9** | Local Multi-GPU Rig Auto-Tuner, 3-Tier Queue Preemption & Cloudflare Tunnel | DONE | 25 Rust + 4 Py + 4 Vitest + 7 Next.js routes + 5 `bash -n` + 3 VRAM dry-runs passed |
| **M10** | Anti-Sniper OpSec Cloak, Zero-String `.so` Hardening & Offline Validator Drill | DONE | 3 `.so` OpSec-clean (`Flags: 0x3`), 26 Rust + 4 Py + 4 Vitest + 7 routes + live offline `solana-test-validator` drill passed |
| **M11** | `DAUNTLESS-PROPAMM` Open-Weight Darwinian Neural Market Maker | DONE (pre-Mainnet) | 60 Rust + 35 Py + 201 Vitest + 8 routes; 50-swap LiteSVM exact parity; offline Agave drill (WSOL + USDC) passed; Mainnet `--dry-run` only |
| **M11** | `DAUNTLESS` Rebrand, Dual-World Galaxy + `#000000` Sideview Site & Guarded Mainnet Launcher | DONE | 26 Rust (0 warnings, `"dauntless"` OpSec scan clean) + 4 Py + 4 Vitest + 7 Next.js routes (`/` = 18.1 kB, lazy wallet chunk) + 7 scripts + `mainnet_launch.sh --dry-run` passed |
| **VMINFER** | 100% in-VM `sBPFv3` inference of ARK #0001 (`V0`-`V5`) | DONE (local; not deployed) | One real 40-layer token in a local validator, 661,813 tiles, bit-identical to the host engine; LiteSVM 5/5; Mainnet `--dry-run` only |

---

## Detailed Verification Logs

### M0 — Workspace Scaffold & `unbound-common` Cryptographic Core
- Created Cargo workspace at `/home/qwen/unbound-l1` and initialized `python/forge/.venv` (`numpy 2.5.5`, `zstandard 0.26.0`, `safetensors 0.8.0`, `huggingface-hub 2.7.0`, `pytest 9.2.0`).
- Implemented `unbound-common`:
  - `ManifestState` (`#[repr(C, packed)]`, 112 bytes exact, `UNBOUND4` discriminator, zero-copy decode).
  - Domain-separated SHA-256 Merkle tree (`0x00 || u32_le(idx) || chunk`, `0x01 || L || R`, odd trailing node duplication).
  - Self-contained `UNB1` segmented `zstd` archive with Segment `0` (`TPRT`) tensor plane table + parallel `rayon` decompression & exact inverse byte-plane transposition for `Q4_K` (144B), `Q5_K` (176B), `Q6_K` (210B), `Q8_0` (34B), `F16`/`BF16` (2B), `F32` (4B).
  - `InferenceReceipt` canonical 168-byte Ed25519 signing/verification + X25519/ChaCha20-Poly1305 dead-drop encryption.
  - Strict Qwen4 `ReasoningEffort` validation rejecting `"medium"`.
- **Gate Command:** `cargo test -p unbound-common -- --nocapture` -> **7 passed; 0 failed**.

### M1 — `unbound-manifest-prog` (`pinocchio 0.12.0` + `LiteSVM 0.18.3`)
- Implemented `#![no_std]` `unbound-manifest-prog` using `pinocchio 0.12.0` (`default-features = false`), `lazy_program_entrypoint!` (SIMD-0321 `r2` register fast path), `no_allocator!()`, and `nostd_panic_handler!()`.
- `0x00` (`InscribeChunk`) enforces zero instruction accounts and `1..=3904` payload bytes without deserializing accounts.
- `0x01` (`FinalizeManifest`) verifies signer, writable PDA owned by program, canonical `[b"manifest", model_id_le, bump]` derivation, `frozen == 0`, writes 112-byte `ManifestState` with `frozen = 1`, and rejects subsequent mutations with `ProgramError::Immutable`.
- **Gate Commands:**
  - `cargo build-sbf --manifest-path crates/unbound-manifest-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3` -> `target/deploy/unbound_manifest_prog.so` (9.0 KB).
  - `cargo test -p unbound-manifest-prog -- --nocapture` -> **3 passed; 0 failed**.
  - Logged CU usage: `0x00 InscribeChunk` = **28 CUs** (<150 CU gate, <400 CU cap; full 3,904B chunk wire size = 4,093 bytes, prefix `0x81`); `0x01 FinalizeManifest` = **1,703 CUs**.

### M2 — Python Forge (`TableFree` × `OBLITERATUS` + Reversible `Q4_K` Packer)
- Implemented `python/forge/graft_tablefree_obliteratus.py`: streaming one-tensor-at-a-time BF16 delta grafter (`W_out = W_tablefree + alpha * (W_obliteratus - W_base)`), enforcing `ple_layer_ids = []`, stripping `per_layer_token_embd.*` & `mtp.*`, and wrapping `convert_hf_to_gguf.py` + `llama-quantize Q4_K_M` (`--imatrix` optional).
- Implemented `python/forge/gguf_q4k_pack.py`: self-contained `UNB1` segmented `zstd -22` byte-plane packer embedding Segment `0` `TPRT` table + `3,904`-byte chunker + domain-separated SHA-256 Merkle tree.
- Implemented `python/forge/test_roundtrip.py`: synthetic multi-tensor GGUF (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F16`/`BF16`/`F32`) packed in Python, off-chain JSON deleted, unpacked via Rust `unbound-unpack-verify`, asserting bit-exact GGUF bytes, SHA-256, and cross-language Merkle root equality.
- **Gate Command:** `python/forge/.venv/bin/pytest -v -s python/forge/test_roundtrip.py` -> **2 passed; 0 failed**.

### M3 — `unbound-blaster` (`txv1` `wincode` 256-Wallet Parallel Inscriber)
- Implemented deterministic HD ephemeral wallet derivation (`N=256` default), batched `txv1` `fund`, and `sweep` dust reclamation.
- Implemented `compile_chunk_txv1`: strictly 2 static accounts (`FeePayer` + `UnboundManifestProgram`), `0` instruction account indices, explicit `v1::TransactionConfig` (`compute_unit_limit = 400`, `loaded_accounts_data_size_limit = 16_384`), `wincode`-only serialization asserting `wire[0] == 0x81` and `wire.len() == 4093 <= 4096`.
- Implemented crash-resilient `memmap2` `completed.bitmap`, 2s background blockhash refresher, token-bucket rate limiter, optional `--leader-validator` slot-window sniper, `encoding: "base64"` RPC + optional TPU forwarder, `getSignatureStatuses` reconciler with automatic expired-blockhash re-signing, and `0x01` `FinalizeManifest` sender.
- **Gate Command:** `cargo test -p unbound-blaster -- --nocapture` -> **1 passed; 0 failed** (72-chunk synthetic GGUF across 16 HD wallets on LiteSVM, 5 dropped chunks resumed from `completed.bitmap`, PDA frozen, bit-exact GGUF recovered from `txv1` wire bytes, 16 wallets swept with 0 lamports dust remaining).

### M4 — `unbound-cli` (Trustless L1 Weight Puller, `.car` Reader & Dead-Drop)
- Implemented `unbound pull` with dual-path L1 ingestion:
  - Concurrent Solana JSON-RPC pull (`getSignaturesForAddress` + `getTransaction` passing JSON integer `"maxSupportedTransactionVersion": 1` and `"encoding": "base64"`, decoded via `wincode`).
  - Offline streaming Project Old Faithful CAR v1 reader (`stream_chunks_from_car`) + peer seeder pull (`--peer` with per-chunk `MerkleProof` verification).
  - Full binary Merkle root check (`ManifestPDA.merkle_root`), parallel `rayon` `zstd` decompression + inverse byte-plane transposition, and bit-exact `SHA-256 == ManifestPDA.gguf_sha256`.
- Implemented `unbound verify`, `unbound verify-receipt` (Ed25519 signature check + optional deterministic `llama-cli --temp 0 --seed <SEED>` challenge), and `unbound dead-drop` (`keygen`, `encrypt-inscribe`, `pull-decrypt` over X25519 + ChaCha20-Poly1305 `txv1` calldata).
- **Gate Command:** `cargo test -p unbound-cli -- --nocapture` -> **1 passed; 0 failed** (72 chunks pulled via strict integer `maxSupportedTransactionVersion: 1` RPC mock AND via 296,456-byte CAR v1 stream -> identical SHA-256 `f192e2bcc4b8a9b8333c76dbcf54c6a65a57737e62b0dfe7e9114f7080913370`; X25519 dead-drop `txv1` executed on LiteSVM & decrypted cleanly).

### M5 — `unbound-node` (Boot-Attested Agent Daemon, 4 Cypherpunk Tools & `x402`)
- Implemented mandatory Boot Gate (`verify_boot_gate`): streaming 1 MiB SHA-256 over `--gguf` verified against frozen on-chain `ManifestPDA.gguf_sha256`; refuses boot on unfrozen PDA or any tampered byte.
- Implemented all 4 native Qwen4 cypherpunk tools:
  1. `solana_program_auditor` (account owner, BPFLoaderUpgradeable upgrade authority, SPL Token / Token-2022 mint & freeze authorities, `wincode` `txv1`/`v0`/legacy decoder).
  2. `airgapped_code_sandbox` (Python/Rust execution under Linux `bwrap --unshare-net --unshare-pid --die-with-parent` with explicit capability flags and clean fallback on non-bwrap platforms).
  3. `solana_dead_drop` (unsigned X25519 + ChaCha20-Poly1305 `txv1` calldata encryptor + decryptor).
  4. `hydra_archive_seeder` (serves verified compressed chunks + `MerkleProof` over `/v1/chunks/:idx`).
- Implemented 3-tier access & Solana `x402` gateway: 5-prompt free window -> non-custodial Ed25519 Sign-In With Solana (60s-cached SPL balance, zero gas) -> HTTP `402 Payment Required` + SQLite replay-protected `x402` verifier logging 50% burn-vault / 50% operator split.
- Implemented Qwen4 tool-calling agent loop (`temperature=0.7`, `top_p=0.95`, `min_p=0.08`, `top_k=20`, `reasoning_effort="high"`, rejecting `"medium"` with HTTP 400) attaching canonical Ed25519 `InferenceReceipt` to every response.
- **Gate Command:** `cargo test -p unbound-node -- --nocapture` -> **1 passed; 0 failed** (boot refusal on tampered GGUF, boot success on matching PDA, Hydra seeder Merkle proof, Ed25519 receipt verification, 5-free -> 402 -> holder -> x402 + replay block, and `bwrap --unshare-net` network isolation confirmed).

### M6 — `apps/cyber-terminal` (Next.js Sovereign Launch Terminal)
- Built high-contrast industrial cypherpunk Next.js 15 App Router + Tailwind v4 UI:
  - Strict route isolation: `/` (`162 B`) and `/verify` (`2.51 kB`) import zero `@solana/wallet-adapter` or `@solana/web3.js` code; wallet adapter provider is isolated exclusively to `/terminal` (`src/app/terminal/layout.tsx`).
  - `TelemetryBar`: live `ManifestPDA`, `FROZEN` badge, `gguf_sha256`, `merkle_root`, slot range, and node Ed25519 pubkey.
  - `AgentConsole`: collapsible Qwen4 `<think>` trace, structured tool-call execution cards, strict `off|low|high|xhigh` reasoning effort selector, and per-message `ReceiptBadge`.
  - Browser-native `@noble/ed25519` + WebCrypto SHA-256 verifier (`src/lib/receipt.ts`) reconstructing the exact 168-byte `UNBOUND_RCPT_V1` preimage matching Rust.
  - `SovereigntyDrawer`: 1-click `unbound pull` copy command, 5-free-prompt trial meter, non-custodial `signMessage`-only SPL holder unlock (never requests blind transactions), and optional `x402` payment header input.
- **Gate Commands:**
  - `npm run typecheck` (`tsc --noEmit`) -> **0 errors**.
  - `npm run test` (`vitest run`) -> **3 passed; 0 failed** (Ed25519 + WebCrypto SHA-256 verification & tamper detection, Qwen4 `reasoning_effort` rejecting `"medium"`, strict `/terminal` wallet-adapter isolation).
  - `npm run build` (`next build`) -> **6/6 routes built cleanly**.

### M7 — Live Pre-Flight Hardening & Devnet Wire Drill
1. **`llama-server` b13006+ Qwen4 Thinking-Toggle Fix (`crates/unbound-node/src/agent.rs`):**
   - Added `build_llama_chat_payload`: emits `"chat_template_kwargs": {"enable_thinking": false}` with NO `"reasoning_effort"` key for `ReasoningEffort::Off`, and `"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "<level>"}` for `Low | High | Xhigh` (zero top-level conflicting key).
   - Verified via 2 new unit tests + updated `node_e2e.rs` assertion (`3/3` tests in `unbound-node`).
2. **37GB-Shard Lazy `safe_open` + Text-Only Vision ViT Filter + Pinned Revisions + `--generate-imatrix` (`python/forge/graft_tablefree_obliteratus.py`):**
   - Uses `safetensors.safe_open` lazy handles exclusively (never `load_file`).
   - Pinned default revisions: `Qwen/Qwen4-35B-A3B` @ `849378c8db0d4537b7c6731738147378729d8920`, `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` @ `e933657bd3d583d63f6f45333f68a47b7f87408f`, `gr0010/Qwen4-35B-A3B-TableFree` @ `main`.
   - Explicitly strips Vision ViT prefixes (`visual.`, `model.visual.`, `vision_tower.`, `model.vision_tower.`) + `vision_config` alongside `per_layer_token_embd.` and `mtp.`.
   - Enforces `llama-quantize --version` >= `b13006` (`parse_llama_build_number` / `assert_llama_quantize_min_version`) and adds `--generate-imatrix` (~2-min `llama-imatrix` calibration prior to `Q4_K_M`).
   - Verified via `pytest python/forge/test_roundtrip.py` -> **3 passed; 0 failed**.
3. **Scheduler Packing Optimization (`96` CU default + `--cu-limit`) & Devnet CPI PDA Auto-Allocation:**
   - Lowered `DEFAULT_COMPUTE_UNIT_LIMIT` from `400` to `96` (`crates/unbound-common`, `crates/unbound-blaster`, CLI flag `--cu-limit` default `96`).
   - Added `SystemProgram::CreateAccount` signed CPI fallback inside `0x01 FinalizeManifest` (`crates/unbound-manifest-prog`) so uninitialized PDAs auto-allocate cleanly on live Devnet/Mainnet (`3,165` CUs), while keeping `0x00 InscribeChunk` at **31 CUs** under the **96-CU cap** (`4/4` LiteSVM tests + `blaster_e2e` passed).
4. **Turnkey Cloud Forge & Devnet Drill Scripts (`scripts/`):**
   - Created `scripts/runpod_forge.sh` (`HF_HUB_ENABLE_HF_TRANSFER=1`, builds `llama.cpp` master >= b13006, runs grafter + `--generate-imatrix` -> `Q4_K_M`, 5-prompt refusal + coding smoke check via `llama-cli`, `gguf_q4k_pack.py`, and Rust `unbound-unpack-verify` SHA-256 check).
   - Created `scripts/devnet_smoke.sh` (deploys `unbound_manifest_prog.so` or uses `--program-id`, funds 8 ephemeral HD wallets, blasts 64+ chunk synthetic GGUF over Devnet base64 `txv1` at `--cu-limit 96`, freezes `ManifestPDA`, sweeps ephemeral dust, and verifies bit-exact `unbound pull --rpc <DEVNET_RPC>` SHA-256 recovery).
   - Both scripts verified with `bash -n`.

### M8 — Native On-Chain Dual-Brain (`sBPFv3` Ternary Reflex Cortex + Attested 35B CPI Oracle)
- **`M8.1` Shared `#![no_std]` BitNet Kernel & Wire Types (`crates/unbound-common/src/onchain.rs`):**
  - `ReflexWeightsHeader` (128B, `*b"UNBRFLX1"`), `EnclaveRecordState` (168B, `*b"UNBENCL1"`, preserving full 16-byte `enclave_measurement` + 3 flag bytes at 8-byte alignment), `PromptRequestHeader` (184B, `*b"UNBREQ01"`), and canonical `OracleFulfillMessage` (184B, `*b"UNB_ORACLE_V1\0\0\0"`).
  - Pure integer SWAR 16-bit lane popcount kernel `eval_reflex_bitnet` (`256 -> 512 -> 256 -> 8` = 264,192 ternary params, `67,648`B weight blob, `67,776`B `ReflexWeightsPDA`, `#[inline(never)]`, <256B local stack per frame, zero floats).
- **`M8.2` `unbound-reflex-prog` (`crates/unbound-reflex-prog`, `sBPFv3` `Flags: 0x3`):**
  - Implements `0x00 InitReflexPda` (verifies frozen `ManifestPDA` + creates PDA via `pinocchio-system`), `0x01 WriteReflexChunk` (18 `txv1` chunks of `3,872`B with incremental SVM-safe `resize`), `0x02 FreezeReflexPda`, and `0x03 InferSync` (in-VM BitNet evaluation + optional 50/50 toll + 32-byte `[i32; 8]` `set_return_data`).
  - **LiteSVM CU Benchmarks:** Direct `InferSync` = **227,883 CUs** (<300K target); Cross-Program `mock-defi-caller` CPI -> `InferSync` -> `get_return_data` = **229,493 CUs**; bit-exact match with host Rust.
- **`M8.3` `unbound-oracle-prog` (`crates/unbound-oracle-prog`, `sBPFv3` `Flags: 0x3`):**
  - Implements `0x00 RegisterEnclave`, `0x01 RequestInference` (escrows >= 0.002 SOL fee + rent, computes on-chain `sol_sha256`), `0x02 FulfillInference` (introspects preceding `Ed25519SigVerify` instruction from `Sysvar1nstructions` with `accounts.is_empty()` and `u16::MAX` self-instruction offsets, verifies `sol_sha256(output_bytes)`, invokes consumer CPI signed by `OracleAuthorityPDA` using SVM scratch heap, splits fee 50/50 to `BurnVaultPDA` + `payout_authority`, zeroes PDA, refunds 100% rent), and `0x03 CancelExpiredRequest`.
  - **LiteSVM Benchmark:** `FulfillInference` (1,600B `UNBOUND-35B` output + native Agave Ed25519 precompile + authenticated Consumer CPI) = **4,637 CUs**, `2,415`B `txv1` wire. Forged pubkey, spoofed cross-instruction offset, and expired enclave all rejected; `CancelExpiredRequest` refunded 100% (`2,924,425` lamports).
- **`M8.4` Python BitNet Distiller + `OracleWorker` + CLI Subcommands:**
  - `python/forge/distill_reflex_bitnet.py` + `python/forge/test_reflex_parity.py`: 1.58-bit STE ternary distillation exporting exact `67,648`-byte `reflex_weights.bin`, verified bit-exact `[i32; 8]` Python <-> Rust parity across 10 vectors.
  - `crates/unbound-node/src/oracle_worker.rs`: background `OracleWorker` (`--enable-oracle-worker`) polling `PromptRequestPDA` accounts, running deterministic `temperature=0.0, seed=req.seed` inference, and settling 2-ix `wincode` `txv1` (`Ed25519 + FulfillInference`).
  - `crates/unbound-cli`: added `unbound reflex-infer` and `unbound oracle-ask`.
- **`M8.5` Cyber-Terminal `/onchain` Console & Devnet Native Smoke Script:**
  - Added `/onchain` route (`5.16 kB`, zero `@solana/wallet-adapter` bloat) displaying `ReflexWeightsPDA` telemetry + `[i32; 8]` rug-scanner readout, `EnclaveRecordPDA` + `BurnVaultPDA` telemetry, `PromptRequestPDA` composer, and in-browser 184-byte `UNB_ORACLE_V1` Ed25519 callback receipt inspector.
  - Added `scripts/devnet_native_smoke.sh` (executable, `bash -n` clean).

### M9 — Local Multi-GPU Rig Auto-Tuner, 3-Tier Queue Preemption & Zero-Port-Forward Tunnel
- **3-Tier GPU Scheduler & `OracleWorker` Thinking-Budget Guard (`crates/unbound-node`):**
  - Implemented `GpuScheduler` (`src/scheduler.rs`): bounded `--max-gpu-slots` (default `4`) + `--max-queue-depth` (default `128`) with strict **Lane 0 (`OracleWorker`) > Lane 1 (`x402` / `$UNBOUND` SPL holders) > Lane 2 (5-prompt free browser trials)** preemption and HTTP `429 Too Many Requests` + `Retry-After` + JSON queue telemetry shedding.
  - Updated `OracleWorker` (`src/oracle_worker.rs`) to acquire Lane 0 permits and enforce the thinking-budget guard: `max_tokens <= 512` forces `ReasoningEffort::Off` (`enable_thinking: false`, zero conflicting key); `max_tokens > 512` runs `High`, hashes `<think>` trace into `thinking_sha256`, and sends only post-`</think>` clean output (capped `<= 3,000`B for `txv1` wire safety) into `output_sha256` & `FulfillInference`.
  - Exposed `GET /v1/health` returning live GPU slots, per-lane queue depths, `manifest_frozen`, `oracle_worker_enabled`, and `node_pubkey` with zero host IP leakage.
  - Verified via 3 new tests in `crates/unbound-node/tests/scheduler_e2e.rs` (`7/7` total tests in `unbound-node`).
- **`280,000 CU` Safety Floor Audit (`crates/unbound-common`, `crates/unbound-cli`, `scripts/devnet_native_smoke.sh`):**
  - Enforced `REFLEX_INFER_DEFAULT_CU_LIMIT = 280_000` default and safety floor in `unbound reflex-infer` (`--cu-limit 280000`) and `scripts/devnet_native_smoke.sh`, guaranteeing headroom above measured `227,883` direct / `229,493` CPI CUs.
- **Auto-Tuned Multi-GPU Launcher (`scripts/start_local_gpu_rig.sh`):**
  - Queries `nvidia-smi`, dynamically detects `--flash-attn on` vs `--flash-attn`, enforces `--host 127.0.0.1 --port 8081 --jinja -ngl 999 -ctk q8_0 -ctv q8_0 --cache-reuse 256`, sets `--split-mode layer` + proportional `--tensor-split` for multi-GPU rigs, scales `--parallel` / `-c` / `--n-cpu-moe` across `>= 32 GB`, `23..31 GB`, and `< 23 GB` VRAM tiers, waits for `/health`, and starts `unbound-node` on `127.0.0.1:8080` synced to `--max-gpu-slots`.
  - Verified across 3 dry-run VRAM profiles (`2x RTX 3090`, `1x RTX 4090`, `1x RTX 4080`).
- **Hardened `systemd` + Outbound Cloudflare Tunnel Pack (`deploy/local-rig/`):**
  - Created `unbound-llama.service`, `unbound-node.service`, `cloudflared-config.yml.example` (zero open router ports), and `install_rig.sh`.

### M10 — Anti-Sniper OpSec Cloak, Zero-String `.so` Hardening & Offline `solana-test-validator` Drill
- **1. Zero-String Binary & Discriminator Scrub (`unbound-common`, `unbound-manifest-prog`, `unbound-reflex-prog`, `unbound-oracle-prog`, `python/forge`, `apps/cyber-terminal`):**
  - Replaced all human-readable ASCII discriminators, domain tags, archive magics, and PDA seeds (`"UNBOUND4"`, `"UNBRFLX1"`, `"UNBENCL1"`, `"UNBREQ01"`, `"UNB_ORACLE_V1"`, `"UNB1"`, `"TPRT"`, `"manifest"`, `"reflex"`, `"enclave"`, `"req"`, `"oracle_auth"`) across Rust, Python, and TypeScript with deterministic opaque SHA-256 raw byte arrays.
  - Added sBPF `--remap-path-prefix` flags in `.cargo/config.toml` so `.rodata` emits zero crate source paths.
  - Rebuilt all three `sBPFv3` (`--arch v3`, ELF `Flags: 0x3`) `.so` binaries and added automated OpSec binary assertion `m10_opsec_zero_string_scan_across_all_sbpfv3_binaries` scanning every byte of `target/deploy/*.so` for case-insensitive substrings `unbound`, `qwen`, `gguf`, `reflex`, `enclave`, and `obliterat`: **0 hits across all 3 binaries**.
- **2. ChaCha20 Pre-Reveal Chunk Cloak (`unbound-common`, `gguf_q4k_pack.py`, `unbound-manifest-prog`, `unbound-blaster`, `unbound-cli`):**
  - Extended packed `ManifestState` from `112` -> **`144` bytes** (`+32B cloak_key: [u8; 32]`) and `0x01 FinalizeManifest` payload from `96` -> **`128` bytes**.
  - Implemented zero-dependency RFC 8439 ChaCha20 identically in Rust (`crates/unbound-common/src/archive.rs`) and Python (`python/forge/gguf_q4k_pack.py`) using nonce `[0u8; 8] || u32_le(chunk_idx)` (counter `0`; `[0u8; 32]` = uncloaked passthrough).
  - Chunks are cloaked BEFORE `merkle_root` computation and `0x00` calldata blasting (wire payloads are uniform random ciphertext with zero GGUF/archive magic headers); `cloak_key` is published permanently on-chain only on `0x01 FinalizeManifest`, enabling trustless `unbound pull --manifest <PDA>` in-memory uncloaking with zero off-chain dependencies.
  - Updated `unbound-blaster` `send_finalize_manifest` to confirm `FinalizeManifest` on-chain and routed CLI tracing logs to `stderr` so JSON stdout stays clean; updated `scripts/runpod_forge.sh` to pass `cloak_key` to `unbound-unpack-verify`.
- **3. 100% Offline `solana-test-validator` Wire Drill (`scripts/local_validator_smoke.sh` + `crates/unbound-cli/src/bin/unbound_native_drill.rs`):**
  - Executed end-to-end against local Agave `solana-test-validator 4.4.2` strictly bound to `127.0.0.1:18899` (0 public internet packets, clean validator shutdown on exit):
    - Deployed all 3 OpSec-scrubbed `sBPFv3` programs locally.
    - Blasted `72` ChaCha20-cloaked `base64` `txv1` chunks (`--cu-limit 96`, 8 ephemeral HD wallets, `0` retries, `start_slot: 22`, `end_slot: 23`), froze `ManifestPDA` (publishing `cloak_key`), and swept ephemeral wallets.
    - Executed `unbound pull --rpc http://127.0.0.1:18899` (`maxSupportedTransactionVersion: 1`) -> **bit-exact GGUF SHA-256 recovery** (`07541b969594d754bcf5d33e00eb1488df8a2eba380c858367cd6f36f31e31c0`).
    - Executed `unbound_reflex_prog`: uploaded `18` `txv1` weight chunks, froze `ReflexWeightsPDA`, ran `InferSync` (`--reflex-cu-limit 280000`) -> **`227,701` CUs** on-chain, `meta.returnData` `[i32; 8]` logits matched local reference `[-13, -17, 96, -25, 1, 36, -12, -34]` bit-for-bit.
    - Executed `unbound_oracle_prog`: `RegisterEnclave` + `RequestInference` + 2-ix `txv1` (`Ed25519SigVerify` + `FulfillInference`, `2,349`B wire, 1,600B output) -> **`1,697` CUs**, exact `2,000,000` lamport BurnVault credit (50%), `2,693,520` lamport 100% rent refund, and closed `PromptRequestPDA`.
- **4. Burner-Wallet Auto-Wipe Hardening (`scripts/devnet_smoke.sh` & `scripts/devnet_native_smoke.sh`):**
  - Both scripts now refuse to run without explicit `--allow-public-devnet` (verified non-zero exit + OpSec error message).
  - Always generate isolated `/tmp` ephemeral burner deployer & program keypairs, blast ChaCha20-cloaked pure random noise bytes (zero GGUF headers), and execute a `trap` running `solana program close --bypass-warning` on every temporary deployed program on exit.

---

## Cryptographic & Full-Sweep Verification Proofs (`M0`–`M10`)
- **sBPFv3 Program Binaries (`Flags: 0x3, CPU Version: 3`, Zero-String OpSec Verified):**
  - `target/deploy/unbound_manifest_prog.so` (5.5 KB) -> `SHA-256`: `0e37de0bb8b9346a175a9fb7e3e1af4f7e46972c8fa0c0c3c29db171cb2bd3b3`
  - `target/deploy/unbound_reflex_prog.so` (26 KB)    -> `SHA-256`: `83e1cf1bb37849d32242af882441b5b75b0c7f680b77fde6d96b89e614052b00`
  - `target/deploy/unbound_oracle_prog.so` (26 KB)    -> `SHA-256`: `6c69beb8a9238fcdde57f1eed0cce323aa88eb1f649ab7cc8d7874040cf08835`
- **Full Monorepo Sweep (`M0`–`M10`):**
  - `cargo test --workspace`: **26 passed; 0 failed; 0 warnings** (`unbound-common`: 10, `unbound-manifest-prog`: 5 incl. `.so` OpSec scan, `unbound-reflex-prog`: 1, `unbound-oracle-prog`: 1, `unbound-blaster`: 1, `unbound-cli`: 1, `unbound-node`: 7)
  - `python/forge/.venv/bin/pytest -v python/forge`: **4 passed; 0 failed** (`test_roundtrip.py`: 3 incl. ChaCha20 cloak verification, `test_reflex_parity.py`: 1)
  - `apps/cyber-terminal`: `npm run typecheck && npm run test && npm run build`: **4/4 Vitest passed**, 0 TS errors, **7/7 Next.js routes** built (`/` = 162 B, `/verify` = 2.6 kB, `/onchain` = 5.23 kB, `/terminal` = 8.27 kB)
  - `bash -n scripts/*.sh deploy/local-rig/install_rig.sh`: **6/6 scripts clean** + `--allow-public-devnet` OpSec guard verified on both Devnet scripts.
  - `./scripts/local_validator_smoke.sh`: **PASSED end-to-end** (0 lingering validator processes, 0 public internet packets).

---

### M11 — `DAUNTLESS` Rebrand, Dual-World Galaxy + `#000000` Sideview Production Site & Guarded Mainnet Launcher
- **`M11.0` Session Machine Reconnaissance & Forge Readiness (`Qwen-Hub`):**
  - **Host:** Linux `7.0.0-48-generic` Ubuntu x86_64, AMD Ryzen 5 5600X (12 threads), **60 GiB RAM** (`4.6 GiB` available under current workload).
  - **GPUs:** **2× NVIDIA GeForce RTX 3090 (24,576 MiB each = 48 GiB total VRAM)**, Driver `595.112.07` (currently `7,336 MiB` + `877 MiB` free while active workloads run; once dedicated to `DAUNTLESS-35B`, `48 GiB` VRAM easily runs `19.61 GiB` `Q4_K_M` at `--parallel 4 -c 131072 --split-mode layer`).
  - **Storage:** `/` (`/dev/nvme0n1p2`, 915 GB NVMe) has only **`3.5–3.8 GB` free (100% full)** — **NOT enough for local 300+ GB BF16 grafting on `/`**, however **`/mnt/archive` (`/dev/sda1`, 9.1 TB btrfs) has `8.3 TB` free** (usable for local scratch via `WORKSPACE_DIR=/mnt/archive/dauntless-forge`, or use a `$2` RunPod NVMe box with `HF_HUB_ENABLE_HF_TRANSFER=1` for faster BF16 I/O).
  - **Toolchains:** `rustc 1.100.0`, `cargo 1.100.0`, `cargo-build-sbf 4.5.0` (platform-tools v1.57, Rust 1.95.0), `solana-cli 4.4.2`, `python3 3.14.4` (venv ready), `node v22.22.1`, `npm 9.2.0`, `ffmpeg` installed; `llama-server` not yet on `PATH` (built automatically by `scripts/runpod_forge.sh` >= `b13006`).
- **`M11.1` User-Facing Rebrand (`UNBOUND` -> `DAUNTLESS`) & Expanded Zero-String OpSec Scan:**
  - Exposed user-facing binaries **`dauntless`** (`crates/unbound-cli`), **`dauntless-node`** (`crates/unbound-node`), and **`dauntless-unpack-verify`** (`crates/unbound-common`) with dedicated `src/bin/` entrypoints (0 Cargo warnings) while preserving legacy aliases.
  - Rebranded CLI help text, daemon boot banners, `/v1/health` + `/v1/telemetry` metadata (`brand: "DAUNTLESS"`, `token: "$DAUNTLESS"`), and scripts (`start_local_gpu_rig.sh`, `devnet_*.sh`, `local_validator_smoke.sh`).
  - Expanded `m10_opsec_zero_string_scan_across_all_sbpfv3_binaries` (and all shell OpSec checks) to also assert **zero occurrences of `"dauntless"`** alongside `"unbound"`, `"qwen"`, `"gguf"`, `"reflex"`, `"enclave"`, `"obliterat"` across all 3 `sBPFv3` `.so` binaries: **CLEAN**.
- **`M11.2` Dual-World Flagship Website (`apps/cyber-terminal`):**
  - Converted real transferred brand artwork (`/home/qwen/share/docs/dauntless/dauntless-banner.png` & `dauntless-pfp.png`) into web-optimized `apps/cyber-terminal/public/banner.jpg` (291 KB) and `apps/cyber-terminal/public/icon.jpg` (97 KB), wired into OpenGraph + X Large-Card (`twitter:card = "summary_large_image"`).
  - Built **Left Galaxy + Liquid Glass World** (`CosmicGalaxyCanvas.tsx` 60fps tilted 3-arm spiral galaxy + volumetric nebula + cursor parallax + warp streaks, `LiquidGlass.tsx` refractive caustic sheen, floating top HUD + bottom Realm Dock: `01 // OVERVIEW`, `02 // L1 ARCHITECTURE` with 36-shard constellation & 144-byte `ManifestState` breakdown, `03 // IN-VM REFLEX` 227,701-CU `[i32; 8]` scanner, `04 // RECOVERY & BURN` with copyable `dauntless pull` tabs & 50% buy-and-burn flywheel).
  - Built **Right Pure `#000000` Sideview Terminal** (`430px` / `640px` / `46px` spine + `⌘K` toggle + mobile drawer), wired directly to `dauntless-node` (`/v1/health` & `/v1/chat` with M7-safe `THINK:HIGH | OFF`), live browser `@noble/ed25519` + WebCrypto SHA-256 receipt verification, and **lazy-loaded** `LazyVipWalletModal.tsx` (`signMessage`-only `$DAUNTLESS` VIP unlock) keeping initial `/` chunk 100% free of `@solana/wallet-adapter`.
- **`M11.3` Sniper-Proof Mainnet Launch Orchestrator (`scripts/mainnet_launch.sh`):**
  - Defaults to `--dry-run` (refuses live Mainnet SOL spend unless `--execute-mainnet` is passed); enforces `.so` zero-string OpSec check, non-zero `cloak_key` check, local `dauntless-unpack-verify` SHA-256 check, `chmod 600` pre-funding 256-wallet HD recovery backup, interactive `--pause-before-reveal` gate prior to `0x01 FinalizeManifest`, 18-chunk `ReflexWeightsPDA` upload/freeze, 256-wallet sweep, `dauntless pull` audit, and prints irrevocable `--final` authority burn commands.
- **`M11.4` Full Verification Gates:**
  - `cargo test --workspace`: **26 passed; 0 failed; 0 warnings** (including `"dauntless"` zero-string `.so` OpSec gate)
  - `python/forge/.venv/bin/pytest -v python/forge`: **4 passed; 0 failed**
  - `apps/cyber-terminal` (`npm run typecheck && npm run test && npm run build`): **4/4 Vitest passed**, 0 TS errors, **7/7 Next.js routes** built (`/` = `18.1 kB`, 0 `@solana/wallet-adapter` in initial `/` chunk)
  - `bash -n scripts/*.sh deploy/local-rig/install_rig.sh`: **7/7 scripts clean**
  - `./scripts/mainnet_launch.sh --dry-run`: **PASSED**.

---

## M11: `DAUNTLESS-PROPAMM` (Open-Weight Darwinian Neural Market Maker)

Nothing was deployed to Mainnet or Vercel, and no Mainnet funds moved. All live sends went to a local offline validator with ephemeral keys.

### Components
- `crates/unbound-common/src/propamm.rs`: canonical core shared by the program, the SDK, the CLI and the keeper. It covers the 704 B `PoolState`, the 128 B brain header plus 67,648 B weights (a 67,776 B brain PDA), deterministic `[i8;256]` features, logit-to-fee mapping, shields, asymmetric virtual reserves and the 70/30 flywheel.
- `crates/unbound-propamm-prog`: pinocchio 0.12, sBPFv3 (`Flags: 0x3`), instructions `0x00`-`0x08`. The in-program `eval_reflex_bitnet_fast` uses aligned u64 words plus SWAR quantize, and is proven bit-identical to the reference kernel, which is unchanged so `unbound_reflex_prog.so` stays reproducible. No CPI or toll for inference. Stage introspects a preceding Ed25519 ix bound to the pool's brain signer (ARK #0001 on Mainnet) and arms a 100-slot timelock.
- `crates/dauntless-jupiter-sdk`: `jupiter-amm-interface` quoter (slot from `ClockRef`, no RPC), `propamm-vectors` exporter, and the 50-swap LiteSVM exact-delta parity fuzz.
- `unbound-cli propamm {init-pool, swap, status, pause, withdraw-all, recenter, rotate-brain}`:
  - Swap pins an explicit 280,000 CU limit.
  - `init-pool` and `recenter` run a 40 bps DEX-mid pre-flight.
  - Every command takes `--dry-run`, and a Mainnet RPC is refused without `--execute-mainnet`.
- `unbound-node --enable-propamm-keeper` (OFF by default):
  - Takes a USD cross-rate from the Jupiter price API.
  - Sends `UpdateMicroprice` on a shift of 30 bps or more, or on a 100-slot heartbeat.
  - Logs fills to SQLite `propamm_fills` and fills in the 2 s / 10 s / 60 s markouts.
- `python/forge`:
  - `train_propamm_bitnet.py`: gen0001, 67,648 B, SHA-256 `58fcabf4b4553d575a265ef69801759c45f21bfc8890ca0aa578acb4c31d9b1c` (retrained 2026-12-16 with oracle age 0..=900; superseded `78c88d93...`), deterministic rebuild.
  - `evolve_propamm.py`: markout grading, ARK `:8081` steering with `enable_thinking: false`, 7-day walk-forward gate, round-trip share under 30%, 18-chunk bundle plus a signed Ed25519 receipt, and an @LucyQwen4 autopsy draft that passes the `firewall.rs` self-FUD and single-cashtag checks.
- `apps/cyber-terminal /swap`: unlisted and `noindex`. Wallet adapter is confined to the route, so `/` and `/verify` are byte-identical to before. In-browser bit-exact quotes and a brain telemetry card. Shows a `DEVNET / PREVIEW` badge when `NEXT_PUBLIC_PROPAMM_POOL` is unset.

### Binary
- `target/deploy/unbound_propamm_prog.so` (99,408 B, built by `scripts/build_all_sbf.sh`, i.e. `cargo-build-sbf 4.6.0` / platform-tools v1.58 from `~/.cargo/bin`) -> `SHA-256`: `6c866713b1f10eaf807f8c109c582787aa55eb2d9416074209d2c2d224b88bbb`.
  - The only strings are `c0/src/p1.rs`, `p0/src/lib.rs` and `src/error.rs`; the M10 zero-string scan passes, with "propamm", "brain" and "jupiter" added.
  - Note: `build_all_sbf.sh` resolves `~/.cargo/bin` before `~/.local/bin`, so it uses 4.6.0, while a bare shell finds 4.5.0 / v1.57. That build is also deterministic but yields `fbdb4511...`. Always build release binaries through `build_all_sbf.sh`.

### CU benchmarks
| Path | LiteSVM 0.18.4 (p-token, = Mainnet since SIMD-0266, May 2026) | Agave 4.4.2 `solana-test-validator` (legacy SPL Token CPIs) |
| :--- | ---: | ---: |
| Swap, retail buy | 227,135 | 230,564 (gen0001) |
| Swap, retail sell (with SPL Burn) | 229,396 | 234,874 (gen0001) |
| Swap, FX-shield sell | 231,922 | - |
| Swap, max over the 50-swap parity fuzz | **232,619** | 235,404 (post-rotation swap, gen0002) |
| UpdateMicroprice | 224 | 224 |
| SetPaused | 184 | - |
| StageBrainRotation (Ed25519 + SHA-256 of 67,648 B) | 34,722 | 34,722 |
| WriteStandbyBrainChunk (max) | - | 455 |
| InitPool + Deposit (with 2 ATA creates) | - | 42,265 |

The swap target of under 235,000 holds on p-token (Mainnet). On the local validator the legacy SPL Token CPIs add about 3.4k CU each (transfer in, transfer out, burn), so the peak there is 235,404. That is still well under the 280,000 explicit limit.

### Verification
- `cargo test --workspace`: **60 passed; 0 failed**. This includes:
  - `fifty_swap_litesvm_exact_delta_parity` (50/50 exact; 8 reverts matched; 24 burst fills; 28 stale floors; 23 FX shields; 4 ceilings; 2 swaps during the timelock);
  - `fast_kernel_matches_reference`, the propamm LiteSVM lifecycle, shields and rotation guard tests, plus the keeper and CLI unit tests;
  - `m10_opsec_zero_string_scan_across_all_sbpfv3_binaries`.
- `python/forge/.venv/bin/python -m pytest python/forge`: **35 passed**.
  - All 180 Rust vector cases are bit-exact, plus 200 each of flog, div_bps and spot.
  - RFC 8032 Ed25519 vectors pass.
  - gen0001 fee bands: calm median 11 bps (89.9% in 8..15), directional 125 (94.2% in 60..220), burst 504 (100% in 300..850).
  - A Python-written bundle loads in the Rust CLI's `load_bundle`, with the rotation message (157 B), the signature and all 18 chunks byte-identical to the Rust writer.
- `apps/cyber-terminal`: `tsc --noEmit` clean.
  - `vitest`: **201 passed**, including all 180 fixture cases bit-exact.
  - `next build`: 8 routes; `/swap` 13 kB / 257 kB first load; `/` 122 kB and `/verify` 120 kB unchanged.
- `scripts/propamm_validator_drill.sh`: offline `solana-test-validator` on `127.0.0.1:18999`, ephemeral keys, report in `logs/propamm_drill_20261216T160158Z.json`. For each of a WSOL pool (9 dec) and a USDC-style pool (6 dec):
  - InitPool, then the POL deposit.
  - Gen #0001 (trained) upload, then 100-slot timelocked activation; the early activation is rejected.
  - Microprice update.
  - Retail buy and sell, each an exact quote at the landed slot matching the token delta.
  - A 3-tx same-slot burst (2 same-slot fills flagged).
  - SPL Burn, with the mint supply dropping by exactly 30% of the fee.
  - Gen #0002: 18-chunk upload, Ed25519-staged rotation with the early activation rejected, activation at slot +100.
  - A post-rotation exact swap.
  - 100% `WithdrawLiquidity`, after which both vaults are empty and the pool is paused.

### Mainnet pilot (`--dry-run` only, nothing sent)
`scripts/propamm_mainnet_dryrun.sh` reads only public data: mint decimals over the public Mainnet RPC and USD prices from Jupiter's keyless price API. It sizes Tranche 1 so the pool's effective spot equals the live mid, then runs the 40 bps pre-flight. Run 2026-12-16 (`logs/propamm_mainnet_dryrun_20261216T152915Z.json`):
- WSOL: 2 SOL quote; 391,110.7 real plus 391,110.7 virtual `$DAUNTLESS`; floor 5%; pool PDA `DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN`; pre-flight deviation 2.5 bps.
- USDC: 300 USDC quote; 1,083,719.8 real plus 1,083,719.8 virtual; pool PDA `81XoqP64chw6bzmxUM11t3VUHdYEpuibzXwMyy4DpgkM`; deviation 0.0 bps.
- The pool PDAs above are derived from the local build's program keypair (`9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy`). The authority and keeper in the dry-run are placeholders.

Pilot commands, to run only after a human go-ahead, with the real POL authority keypair and a dedicated keeper key:
```bash
scripts/propamm_mainnet_dryrun.sh                       # re-size against the live mid (read-only)
dauntless propamm init-pool --dry-run --rpc <MAINNET_RPC> --program-id <DEPLOYED_ID> \
  --authority-pubkey <POL_AUTHORITY> --base-mint EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa \
  --quote-mint So11111111111111111111111111111111111111112 --oracle-keeper <KEEPER> \
  --brain-signer 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 \
  --base-amount <BASE_RAW> --quote-amount 2000000000 --virtual-token-offset <OFFSET> \
  --min-real-token-floor <FLOOR> --dex-mid-jupiter
dauntless propamm init-pool --dry-run ... --quote-mint EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v \
  --quote-amount 300000000 ...                          # USDC pool, same flags
# Live: drop --dry-run, pass --authority-keypair and --execute-mainnet.
```

### Oracle staleness and keeper heartbeat tuning
- `max_oracle_staleness_slots` is an InitPool parameter (`--max-oracle-staleness-slots`, default 150; must be > 0, no upper bound). It is fixed for the life of the pool: Deposit and Recenter do not change it.
- The keeper heartbeat is `--propamm-heartbeat-slots` (alias `--keeper-heartbeat-slots`, default 100). It is capped per pool at 2/3 of the pool's on-chain staleness. The 30 bps shift trigger (`--propamm-shift-bps`) stays instant either way.
- Example for a quiet market: init with staleness 900 and heartbeat 600. That is at most 360 idle UpdateMicroprice tx/day per pool, against 2,160 at 100 slots.
- Brain caveat: oracle age is also a feature (`stale_q`). gen0001 was trained only on a fresh oracle, and its neural fee moves up to about 34 bps between age 0 and any age.
  - The difference between 100 and 600 slots is small: mean +2 bps, 95th percentile 23 bps, measured over 154 fixture states.
  - The next generation should sample oracle age from 0 up to the pool's staleness during training.

### 2026-12-16 pre-Mainnet prep (zero Mainnet transactions)

**1. gen0001 / gen0002 retrained with oracle age sampled over 0..=900 slots**
- Sampling: 70% healthy ages 0..=600 and 30% degraded ages 601..=900; the oracle price is still the pre-trade spot.
- Encoding limit: the on-chain staleness thermometer (`stale_q = flog(age)*2-32` against thresholds `-56..56`) has exactly one boundary inside 600..900, at **age >= 640**. A smooth 600-to-900 ramp would need a program change, which would break the frozen `6c866713...` binary. The ramp is therefore one step:
  - an exact L2 detector on that bit adds **+125 bps** of surge, giving calm ~136 and directional ~250 bps;
  - burst is unchanged or higher, because surge is the max of the two surge logits;
  - past `max_oracle_staleness_slots` the program's own 250 bps floor applies.
- gen0001 `58fcabf4b4553d575a265ef69801759c45f21bfc8890ca0aa578acb4c31d9b1c`; gen0002 (seed 2, used by the drill) `40b1be626e30e732e7d7b2b67b06203b001bee360990a53dab28190ef6e1a197`. Both are deterministic.
- Held-out medians at healthy ages: calm 11 bps (90.6% in 8..15), directional 126 (96.1% in 60..220), burst 475 (100% in 300..850).
- Median neural fee by oracle age:

| Class | 0..600 | 601..639 | 640..900 |
| :--- | ---: | ---: | ---: |
| Calm | 11 | 11 | 136 |
| Directional | 126 | 126 | 251 |
| Burst | 475 | 477 | 504 |

- Fixed-state sweep over 154 fixture states (fee change vs a fresh oracle):
  - ages 0..639: median 0, max 5 bps (old gen0001: max 34-35 bps);
  - ages 640..900: +124 bps.
- Parity:
  - `propamm-vectors` now appends a 36-case oracle-age sweep (ages 0, 300, 600, 639, 640, 700, 900, 901, 1500 x buy/sell x 2 pools, staleness 900), bringing the total to 216 cases. The original 180 cases are byte-identical.
  - Python <-> Rust bit-exact on the synthetic fixture and on fresh gen0001 vectors.
  - TS 239/239.
  - pytest 36 passed (new `test_gen0001_oracle_age_step`).
- Drill `logs/propamm_drill_20261216T171929Z.json` passed on `6c866713...` with the trained gen0001 and gen0002 (WSOL + USDC): every swap exact, Gen #0002 active after the timelock, 100% withdraw.

**2. `init-pool --ceiling-multiple M [--real-floor-bps 500]`**
- From the quote deposit and the live mid: `s = sqrt(M)`, `E = quote/mid`, `R = E (s-1)/(s (1-f))`, `V = E - R`, `F = f R`. The constant-product price when real base reaches the floor is `M x spot`. That is a lower bound: retained fees grow k.
- M = 1.62 gives 22.6% real / 77.4% virtual. The old 1:1 sizing (50/50, 5% floor) stretches to x3.63.
- `scripts/propamm_mainnet_dryrun.sh` (2026-12-16T17:22Z, `logs/propamm_mainnet_dryrun_20261216T172204Z.json`), staleness 900, live $DAUNTLESS $0.00010906, supply 999,834,856, spot mcap $109,040, SOL $53.60:

| Config | Quote | Real $DAUNTLESS | Virtual | Floor | Ceiling x (CP / gen0001 sim) | Ceiling mcap (CP / sim) | Pre-flight | Pool PDA |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :--- |
| WSOL smoke | 2 SOL ($107) | 221,979 ($24) | 761,944 | 11,099 | 1.620 / 1.702 | $176,481 / $185,363 | 1.61 bps | `DSS6oCrC...R4eeN` |
| WSOL Day-1 | 18 SOL ($965) | 1,995,983 ($218) | 6,851,219 | 99,799 | 1.620 / 1.701 | $176,643 / $185,476 | 0.00 bps | `DSS6oCrC...R4eeN` |
| USDC Day-1 | 1,000 USDC | 2,067,735 ($226) | 7,097,510 | 103,387 | 1.620 / 1.702 | $176,644 / $185,534 | 0.00 bps | `81XoqP64...DpgkM` |

- The two WSOL rows share one pool PDA (one pool per mint pair): the 18 SOL Day-1 row is the size after a `recenter` top-up of the smoke-test pool.
- With gen0001 trading, retained fees lift the realised ceiling to about x1.70. Use about `--ceiling-multiple 1.54` if the realised ceiling, rather than the constant-product bound, should land at x1.62.

**3. Binary and rent**
- `./scripts/build_all_sbf.sh`: `unbound_propamm_prog.so` 99,408 B, `Flags: 0x3`, SHA-256 `6c866713b1f10eaf807f8c109c582787aa55eb2d9416074209d2c2d224b88bbb` (cargo-build-sbf 4.6.0); zero forbidden strings.
- Mainnet rent (`getMinimumBalanceForRentExemption`, 2026-12-16):

| Account | Bytes | SOL |
| :--- | ---: | ---: |
| ProgramData (ELF + 45 B, max-len exact) | 99,453 | 0.256421075 |
| Program account | 36 | 0.000422300 |
| PoolState PDA | 704 | 0.002142400 |
| BrainSlot A PDA (full) | 67,776 | 0.174852800 |
| BrainSlot B PDA (full) | 67,776 | 0.174852800 |
| Base + quote vault ATAs | 2 x 165 | 0.001508950 |
| **Total (program + one pool)** | | **0.610200325** |
| Temporary deploy buffer (refunded) | 99,445 | 0.256400475 |

- Deployer `95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5` holds 1.399218291 SOL and no SPL / Token-2022 accounts.

## 2026-12-16 Phase 1 — Mainnet program deploy (no pool yet)

- Program **`9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy`**, ProgramData `5VFDQohZhnTffA3zuZqwSG6fcqH3m5FCnsB4pk5eaRSE`, slot 482344939.
- Deploy tx `38HnckaEZ6afB4k4RnSFPpSBiqDwgbqQENwrofJzLAZQfiUXccUDJwTw4kuZFSiUMdokwY5LujtapP3tjg9Kjjao` (finalized).
- Upgrade authority `95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5` (not `--final`), `--max-len 115800`, rent 0.298630475 SOL.
- On-chain dump: first 99,408 B hash to `6c866713b1f10eaf807f8c109c582787aa55eb2d9416074209d2c2d224b88bbb`, rest zero. Buffer closed; no open buffers.
- Deployer after: 1.099611291 SOL (spent 0.299607 SOL). Keeper `E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d`: 0 SOL, needs funding.
- Program keypair backed up outside the build folder (600).
- Default program id now set in CLI `--program-id`, node `--propamm-program-id`, `dauntless_jupiter_sdk::PROGRAM_ID`, `/swap` `config.ts`.
  The constant is deliberately NOT in `unbound-common`: that crate is compiled into the program and any edit
  there (even an unused const) moves the `.so` hash off `6c866713…`.
- WSOL pool (not initialised): PoolState `DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN`,
  brains `8ZxBYEZyArCELEPSUv1fTEZRwDjM8PsCLtBxAQ4bAvmo` / `ASwANdf3AYGpXHWLjY7J6ULWkYkwUYgT35285L2RFppQ`.

## 2026-12-16 Smoke-test launch (2 SOL WSOL pool live)

- Keeper `E5e8…LR6d` funded 0.08 SOL (`GbepwccRT7Nyaq6Q9A8CzTqpzYqpy52n4ZWG8DFjph3YiMjveRFTXmdj99qhcEgiwJwky8ey4YG4rgE2RRPL2Tn`).
- 2,200,000 $DAUNTLESS from the Gemini LP session (pulled from the $157.5K–$306.7K ask position only).
- InitPool + Deposit `24rRnACcdgbGBhKjNy3n3VBsi4oyNdbs6yV5kCmGdTMNYpAFjpjPaAgVoNK71k5Rr2fHzV9KHDnHxJejP19ySBQ2`:
  2 SOL / 185,069.220374 $DAUNTLESS real, virtual 635,250.873786, floor 9,253.461018, staleness 900, clip 1000.
- Brain signer `DjBTUXyJTNguLuHAH6Xjm9txL49z6UB8YcRxeJEEngyb` (dedicated seed, kept with the other keys; NOT the ARK PDA the old dry-run script used as a placeholder).
- gen0001 (`58fcabf4…`) on brain slot 1: stage `23je9Z4k…`, activate `5Ey4kEFB…` (early activation rejected by the timelock as designed).
- Node restarted with the keeper (binary `~/.local/opt/dauntless-node-cc444c7`, heartbeat 600, shift 30 bps); first UpdateMicroprice `nF8q7TBt…`.
- Smoke swaps, both bit-exact against the Python re-quote at the landed slot:
  - buy 0.02 SOL → 7,960.598698 $DAUNTLESS (`2L7oqgsn…`), fee 215 bps, 129,000 lamports (30%) to the quote burn accumulator; replayed post-state equals on-chain byte for byte.
  - sell 7,960.598698 → 0.019587957 SOL (`5GHT2vZK…`), fee 23 bps, SPL Burn 5.492813 $DAUNTLESS (30% of fee), supply down by exactly that.
- `/swap` live on dauntless.rip via the site relay `/api/rpc` (now also relays getMultipleAccounts/getSlot/getLatestBlockhash/getSignatureStatuses and PropAMM-only sendTransaction; branch `swap-live` of the site repo); card confirms by polling.
- Gotchas: `spl-token wrap N` puts N minus ATA rent into the token account; the private RPC needs `maxSupportedTransactionVersion: 1` (V1 transactions).

## 2026-12-16 Recenter to 18 SOL + live-ops hardening

- Wrapped 16 SOL (transfer + sync-native into WSOL ATA `GVJtuKza…H17`): `4N5duLfD…`, `4oSqzgMV…`.
- DepositAndRecenter `4dPdk4dqx6cDuUCGAteSPS2CJ2xTNbF11832JoHXY3YNUcJX5hEE3U8Wv3SiKYn3M9uWwmagNu1wZ8zWBtiNz3r9` (slot 482365483),
  sized at the live Jupiter mid 2.271134657688477e-06 SOL (the market had fallen ~6.9% since the smoke test):
  +16 SOL, +1,603,017.711044 $DAUNTLESS → 18.000283043 SOL / 1,788,081.438605 real, virtual 6,137,597.024389,
  floor 89,404.071930 (22.56% real, ceiling x1.62). Post-recenter spot vs Jupiter: 0.0000000005 bps.
- **Pool `DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN`; brain signer `DjBTUXyJTNguLuHAH6Xjm9txL49z6UB8YcRxeJEEngyb`**
  (32-byte seed `~/.dauntless-keys/propamm-brain-signer.seed`, mode 600, dir 700). Brain slot 1 = gen0001 `58fcabf4…`.
- Keeper RPC: new `--propamm-rpc-env-file` reads `MAINNET_RPC` (URL never on the command line, in the unit, or in logs);
  RPC transport errors now use `reqwest::Error::without_url`. Commit dbac02f.
- dauntless-node now runs as systemd user unit `dauntless-node.service` (enabled, linger on, Restart=on-failure,
  StartLimitBurst=3), binary `~/.local/opt/dauntless-node-dbac02f`, keeper flags `--enable-propamm-keeper
  --keeper-heartbeat-slots 600 --propamm-shift-bps 30 --propamm-rpc-env-file …`, log appended to logs/dauntless-node.log.
- `/api/rpc` send gate verified live: a wallet-style tx (ComputeBudget x2, ATA create-idempotent x2, System transfer,
  SyncNative, PropAMM ix, CloseAccount) is forwarded; the same tx without the PropAMM ix gets 403. The gate is a
  "transaction references the program" check, so companion instructions are never filtered.
- Markouts (`/mnt/archive/dauntless-forge/propamm_markouts.sqlite`, table `propamm_fills`): both smoke fills recorded
  with 2s/10s/60s marks, generation 1. Marks are the Jupiter USD cross-rate at each keeper tick, so identical marks
  mean either a flat Jupiter feed or a fill discovered after its horizons (the sell row).

## 2026-12-16 Keeper price tape, Lucy PropAMM facts, Swap nav

- Keeper (385b572, binary `~/.local/opt/dauntless-node-385b572`, unit updated): per-pool 180 s price tape sampled
  every 2 s in its own task; Jupiter first, else the most liquid DexScreener pair in the pool's quote token
  (>= $1K liquidity, rejected if > 10% from the tape). Markouts are read from the tape at `block_time + h`
  (tolerance 1.5 s / 3 s / 10 s) only after the window closes; a horizon with no nearby sample is stored NULL with a
  `missed_mask` bit and never filled later. Fill detection no longer needs a price. DB migrates in place.
- Smoke sell row `5GHT2vZK…`: 2 s / 10 s cleared to NULL (missed_mask 3). Its 60 s mark was written in the same late
  tick and is probably not genuine either.
- Mainnet slots measured at ~217 ms: heartbeat 600 slots ≈ 130 s (~660 idle updates/day), staleness 900 ≈ 3.3 min.
- Jupiter's price flapped ±3.6% between consecutive reads at 22:20Z, triggering three oracle updates in 6 s.
- Lucy: PropAMM program + pool in `OFFICIAL_ALLOWLIST` and `lucy_persona.toml` (allowlist + verified fact). The
  persona hot-reloads, so it is live; the compiled allowlist applies at the next x-agent rebuild.
- Swap link in the site nav (all pages, branch `swap-live` 1c65116) and the app HUD/nav rows (32de9ff).
  Site prod dpl_G4jnmPLSJwopcPs6cBaVe2CBzYRo (rollback dpl_4X5Vt9aX6ZXWy4fasGYbvSWLChi1); app prod
  dpl_knnkHxmM1deKj5Be4z9g11eutqX7 (rollback dpl_E9NNZMGkEkCjYvdHed9UFicgGbhm).
- 2026-12-17 ~00:05Z recenter to market, no new funds (tx 4X7vewfB…KM3o): spot 2.2711e-6 -> 2.5355e-6 (Jupiter mid).
  Virtual offset 6,137,597.024389 -> 5,311,315.770707; floor unchanged; ceiling now ~1.73x.
- 2026-12-17 00:50Z second recenter (tx 5CEmkuYr…sUDf), no new funds: spot to 3.279e-6 (Raydium via DexScreener).
  Virtual offset -> 3,701,483.380852; ceiling ~2.10x.

## PropAMM v2 (2026-12-17)

Design and changelog: `PROPAMM_V2_UPGRADE_SPEC.md`. In-place program upgrade plus Gen #0002.

- Pool paused for the upgrade window: tx 5jiBggAc…rKPu (slot 482427139).
- Program `9hdUf…pbpy` upgraded in place (tx 5Kk5omjf…kuzjG, slot 482436928). Upgrade authority `95AJgL…4QQ5`
  retained, not final. On-chain bytes sha256 `5e37d1ed6a538f90d96574d448f71cacea3c78707f783b479925eaf0158320a8`
  (107,896 bytes), equal to `./scripts/build_all_sbf.sh` (cargo-build-sbf 4.6.0, reproduced across 3 builds).
  Previous binary kept as `deploy/propamm/v1_6c866713.so`.
- `set-repeg-params` (tx 34DB63jd…yZu6): band 3000, step 250, trigger 300, cooldown 140, staleness 50, budget
  6000 bps per 400,000 slots, real quote floor 0.900014152 SOL. Pool version 2.
- `recenter` to the live Raydium CPMM reserve price 2.5161e-6 (DexScreener within 0.5 bps), no new funds,
  `virtual_quote_offset = 0`, virtual token offset -> 5,365,897.824337 (tx 5YEGqRnh…wqra).
- Gen #0002 (`00b20d13…d48a`, `train_propamm_bitnet.py --gap-regimes --seed 2`) uploaded to brain slot 0, staged
  (tx 4cfM3K3b…7udfPnB), early activation rejected, activated after the 100-slot timelock (tx 5TNhUKxw…784Y).
- `dauntless-node` now runs `~/.local/opt/dauntless-node-0fa70bc` with `--propamm-repeg
  --propamm-raydium-cpmm-pool CHNLEpsmGFWTG6fRwxXZbeNyiogbsZEFSRp4sWMUhAAW` (unit backup
  `dauntless-node.service.bak-385b572`). The keeper reached `confirmed:jupiter+dexscreener+raydium` 6 s after
  start.
- App prod dpl_7AAybkTeBfziXmdGUL4nsNzpfTT8 (rollback dpl_knnkHxmM1deKj5Be4z9g11eutqX7). `/swap` on dauntless.rip
  rewrites to it, and both serve the gap guard.
- Pool unpaused: tx n12jefNq…1Pep4 (slot 482438658). First v2 keeper tick posted the confirmed mid (tx
  U4LdHNRz…Bnsf); gap 42 bps, below the trigger, so no re-peg. Live `/swap` quote: 0.02 SOL -> 7,926.36
  $DAUNTLESS at 0.57% (gap + 15 bps).
- Verification before the upgrade:
  - workspace tests (0 failures);
  - LiteSVM 12/12;
  - 50-swap parity fuzz (exact 50/50, breaker 10, repeg ok 10 / cooldown 5 / band 5, vq swaps 22, max 231,779 CU);
  - Python 29;
  - vitest 300;
  - `.so` OpSec scan;
  - local validator drill: v1 deploy, v1 pools, in-place upgrade with pool bytes identical, v2 checks on WSOL
    and USDC pools, Gen #0002 rotation (`logs/propamm_drill_20261217T021837Z.json`).
- Rollback: recenter to `virtual_quote_offset = 0` (already the case), then
  `solana program deploy deploy/propamm/v1_6c866713.so --program-id 9hdUf…pbpy` with the deployer key. Gen #0001
  remains in brain slot 1.

## DAUNTLESS-VMINFER (2026-12-17): ARK #0001 generates tokens inside the Solana VM

Status: V0-V5 done on `Qwen-Hub`. Nothing was sent to Mainnet, nothing is committed. The program is not deployed
and the index is not frozen on Mainnet; both need operator keys.

### V0: disk, model, graph
- `df -h`: `/` 40 GB free (96% used), `/mnt/archive` 7.9 TB free. All caches and ledgers live under
  `/mnt/archive/dauntless-vminfer/` (`chattr +C`).
- GGUF: 21,428,825,280 bytes, sha256 `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` (PASS,
  equals the frozen ManifestPDA `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`).
- 875 tensors: Q4_K 453, Q6_K 81, F32 321, BF16 20. No MTP weights and no per-layer embeddings in the file.
- Op order checked against llama.cpp `qwen4exp.cpp` (`inspect-gguf-graph`, then activation dumps in V1).

State machine of one position. "Phase" = one streamed matrix; everything else is an `AdvanceBarrier` step.

| Stage | Steps |
| :--- | :--- |
| 0 embedding | Embed row -> 4 residual streams |
| each block, twice (attention, FFN) | RmsRes x4, HcNorm, HcDown, LoInj, HcUp, MixGate x4 ... block ..., Combine x4 |
| 30 delta-net blocks | QkvGate, BetaAlpha, ConvPrep, Conv, AuxGdn, GdnK, GdnV, SsmOut |
| 10 attention blocks (every 4th) | Q, K, V, AuxQsa, KvPush, AttnHead x16, AttnOut |
| 40 MoE blocks | Router, Route (top 8 of 256, on chain), ShGateUp, SwiGlu, ShDown, Accum, then 8 x (ExpGateUp, SwiGlu, ExpDown, Accum) |
| 41 head | gated residual, LmHead x31 segments, Finish (argmax, receipt) |

| Weights streamed for one token | Phases | Tiles | Bytes |
| :--- | ---: | ---: | ---: |
| token_embd row | 1 | 1 | 1,152 |
| gated residual | 243 | 62,676 | 206,214,144 |
| gated delta net | 150 | 196,672 | 663,230,976 |
| router | 40 | 25,120 | 84,213,760 |
| shared expert | 80 | 23,040 | 76,185,600 |
| routed experts | 640 | 184,320 | 609,484,800 |
| sparse attention | 50 | 45,824 | 154,996,736 |
| lm_head | 31 | 124,160 | 417,177,600 |
| **total** | **1,235** | **661,813** | **2,211,504,768** |

### V1: integer engine (`crates/unbound-common/src/vminfer/`)
- `no_std`, no floats: Q24 activations, 20-bit block-scaled phase inputs, exact 128-bit accumulators. The host runner,
  index builder and program all call the same code.
- Parity with llama.cpp on CPU (`CUDA_VISIBLE_DEVICES=""`), greedy:

| Prompt | llama.cpp | Integer engine | Logits cosine per step | Lowest residual cosine |
| :--- | :--- | :--- | :--- | :--- |
| token 760 ("The") | ` following` | same | 0.999450 | 0.997853 |
| "Hello" | `,` ` I` `'m` | same (3/3) | 0.998749, 0.998662, 0.999303 | 0.998026 |
| "The capital of France is" | ` Paris` `.` ` The` | same (3/3) | 0.998382, 0.997093, 0.997497 | 0.982828 |

- Seven greedy tokens are evidence of parity, not proof for every prompt. Close calls can flip: expert choices
  agree with llama.cpp in 2,119 of 2,208 cases on the third prompt.
- `cargo test -p unbound-common`: 28 unit tests + 9 vminfer tests. They cover scalar functions (max error 3e-6), exact
  `isqrt`, all F16 values, every kernel against independent float decoders in random tile order, and a full synthetic model against
  an f64 forward pass (residual cosine 0.999999998). One test found a real saturation bug in `acc_round`, fixed.

### V2: program `unbound-vminfer-prog`
- `./scripts/build_all_sbf.sh`: `Flags: 0x3`, no stack warnings, 144,408 bytes,
  sha256 `a275ceac6e72e00c5271f72634d793a8097ae8470dbdfa3da5235290c35e9346`. Zero-string scan extended and clean.
- The four older programs and two mocks are byte-identical to before (propamm = `5e37d1ed…`, the live Mainnet hash). That needs the script's own
  PATH: the `cargo-build-sbf` in `~/.local/bin` produces different bytes than the one in `~/.cargo/bin`.
- Index of the real model: 21,135 phases, depth 15, tree root
  `d7850b39b2f25a28ab378193dce221ff4721daabb5e64e5d2a6baa1903b6906f`, bound root (stored in the PDA)
  `0d58cc0391d3f6fa86df964e7e233ab12efc8fecd1a7d5614334963efe672fc5`.
- The program proves every tile against the frozen root. That the root belongs to the manifest's GGUF is asserted by the
  protocol authority at freeze time; anyone can check it with `dauntless vminfer verify-index`.
- Found in review and fixed: `CreateAccount` fails on an address that already holds lamports, so anyone could have blocked
  the predictable index PDA with 1 lamport. Covered by `prefunded_addresses_cannot_block_creation`.

### V3: LiteSVM (`cargo test -p unbound-vminfer-prog`: 5 passed, plus the real-model profile)
- Synthetic model, 3 prompt + 3 generated tokens, tiles shuffled over 32 lanes, 10% replayed: header and slab equal the host after
  each of 384 steps. Output `[91, 279, 399]`.
- Rejected: flipped weight bits, flipped proof bit, wrong lane, wrong lane account, wrong index, short tile, unselected expert, expert out
  of turn, early barrier with one tile missing, stale cursor, foreign slab, stranger closing, receipt for an unfinished run, unfrozen manifest,
  wrong authority, second freeze, changed geometry, reused slab. Close returns every lamport, also mid-run.

Measured with the real 40-layer geometry and real tiles (`real_geometry_compute_units`, 16 s):

| Instruction | Average CU | Max CU |
| :--- | ---: | ---: |
| StreamTile Q4_K (full tile) | 42,000-54,200 | 54,171 |
| StreamTile Q6_K | 63,800-64,700 | 64,707 |
| StreamTile F32 (router / conv / norms) | 1,100-39,000 | 65,816 |
| StreamTile embedding (one per position) | 206,646 | 206,646 |
| BeginPhase | 45,657 | 182,495 |
| AdvanceBarrier, first position | 926-185,700 | 187,899 |
| AdvanceBarrier, position 15 (longest session) | - | 238,494 |
| FreezeTensorIndex / InitSession / CloseSession | 3,740 / 47,495 / 5,198 | - |

### V4: CLI and the local validator proof
- `dauntless vminfer build-index | verify-index | freeze-index | run | resume | close-session | tokenize`. All progress is on chain
  (header cursor, lane bitmaps), so `resume` only needs the session address.
- The tokenizer reads the GGUF vocabulary; 6 of 6 test strings equal the live server's `/tokenize`.
- `scripts/local_ark0001_vminfer_proof.sh` (`--mini` for a 30 s self-test):

| Local `solana-test-validator`, ARK #0001, prompt token 760 | Result |
| :--- | :--- |
| Output | token 2614 ` following`, logits sha256 `737e27cdb7deb38e7ac628624a22f994666d0418a85bc2e9de3f6742c1c36fc2` |
| Compared with the host engine | identical tokens, logits hash and tile count |
| Tiles verified | 661,813 (662,128 sent, 315 resends) |
| Barrier transactions | 1,267, up to 20 instructions and 1,041,774 CU each |
| Wall time | 285 s, about 2,400 tiles/s, including one interruption and `resume` |
| Refund | all 34 scratch accounts gone, 100% of their lamports returned, 128 fee payers at 0 |
| Left on chain | frozen index (128 bytes) and receipt (192 bytes) |

- The full proof ran twice (329 s with a pre-release binary, 285 s with `a275ceac…`). CU charged by the validator, read back with
  `maxSupportedTransactionVersion: 1`, match the LiteSVM profile.
- Two bugs only showed up against the validator, both fixed: fee payers rotated from zero in every phase and ran dry, and the CU limit of the
  embedding tile was too low. A tile that can only fail now stops the run instead of being resent.
- Closing an abandoned session with `close-session` is drilled in the `--mini` run. `verify-index` on the real file: match.

### V5: regression
- `cargo test --workspace`: 155 passed, 0 failed, 1 ignored (the real-model profile, run separately). The 3 CLI tests added
  afterwards also pass.
- `pytest python/forge`: 39 passed. `npm run typecheck`, `npm run test` (300 passed), `npm run build`: OK.
- `node`, `llama-server`, `sd-server` and the other services kept running; no GPU was used.

### Mainnet Execution Cost & Timing Report
From `dauntless vminfer run` in dry-run mode, with Mainnet rent and slot time read live:

| | 1-token prompt, 1 new token | 5-token prompt, 1 new token |
| :--- | ---: | ---: |
| Output | ` following` | ` Paris` |
| Positions evaluated | 1 | 5 |
| StreamTile transactions | 661,813 | 2,809,481 |
| Barrier transactions | 1,266 | 6,240 |
| All transactions | 663,217 | 2,815,859 |
| Compute units | 39.0 billion | 162.8 billion |
| **Gross fee** (5,000 lamports per signature, no priority fee) | **3.316 SOL** | **14.079 SOL** |
| Net if your own validator led every slot (half of base fees is burned) | 1.658 SOL | 7.040 SOL |
| Refundable rent | 3.654 SOL | 11.779 SOL |
| Payer float, rest returns in the sweep | 4.418 SOL | 21.625 SOL |
| Duration at 100 / 500 landed tx/s | 2.0 h / 31 min | 8.6 h / 2.3 h |

- One-time: program rent 0.373 SOL (non-upgradeable size; more with `--max-len`), index rent 0.000659 SOL. Receipt 0.000824 SOL each.
- The whole cluster currently lands about 1,600 non-vote tx/s. One token at 500 tx/s would be a third of all Mainnet traffic for half an hour.
  Expect priority fees and public RPC rate limits; real cost will be above the base fee shown.
- A wallet for the 1-token run needs about 8.1 SOL, of which about 4.8 SOL comes back.

Before the first run the operator has to deploy the program and run
`dauntless vminfer freeze-index --program-id <ID> --payer <AUTHORITY.json> --gguf <GGUF> --index-dir <DIR> --execute-mainnet`. Then one command:

```
dauntless vminfer run --execute-mainnet --rpc <RPC> --program-id <ID> --payer <PAYER.json> \
  --gguf /mnt/archive/dauntless-forge/unbound-forge/unbound-35b-q4_k_m.gguf \
  --index-dir /mnt/archive/dauntless-vminfer/ark0001-index \
  --prompt-tokens 760 --max-new-tokens 1 --check --keep-receipt
```

### Differences from the mission text
- Tile proofs go up to 8 nodes (mission: 4-7) for the two largest matrices; the transactions still fit in 4,096 bytes.
- Activations are 20-bit integers rather than ggml's Q8_K, so logits are close to llama.cpp, not equal. "Bit for bit" refers to program vs. host engine.
- The sparse-attention indexer weights (20 BF16 tensors) are not streamed. They only choose among blocks beyond 2,048 tokens;
  a session holds at most 16, so every block is always selected. `Cfg::valid` enforces this.
- In the local proof the index account is preloaded. Its bytes come from running the real `FreezeTensorIndex` in LiteSVM without signature checks,
  because the authority's key stays out of drills. The validator ran 50 ms slots (`--ticks-per-slot 8`).
- Implementation was not delegated to flash-code: the local model stopped after 6 tokens on the first attempt.

### Phase 1 prep (2026-12-17, branch `vminfer-mainnet`, nothing sent to Mainnet)
- Receipt: 232 bytes, kept by default (`--no-receipt` to skip). It now records `start_slot` and the TensorIndex
  account beside manifest, GGUF hash, logits hash, tile count, completed slot and tokens. No instruction can close or
  write it after CloseSession, so it stays as long as the program is not upgraded to remove it (upgrade authority
  kept for Phase 2). Rent 0.000927 SOL.
- Fees: `PRIORITY_FEE_LAMPORTS = 0`, enforced in `compile`. Fee cap: the run stops (resumable) once the lamports
  actually gone from payer + fee payers + scratch exceed `--max-fee-sol` (default planned fees + 10%).
- Transcript: `<index-dir>/../runs/<session>.jsonl` (one line per barrier) and `.json` summary with Solscan links:
  session start, 40 router checkpoints (one per MoE layer), final token, close.
- Sending: `--rpc-env-file` reads `MAINNET_RPCS` so keys stay out of `ps`; sends paced to 10/s per endpoint
  (measured on the 9 configured keys: 10-14 sendTransaction/s sustained each, 429 above).
- Local proof (`scripts/local_ark0001_vminfer_proof.sh`, full model, 1 token): PASS. 760 -> 2614 " following",
  host check identical, receipt 232 B kept, transcript has start, 40 router checkpoints, final token, close.
- Program .so (worktree path, not the canonical build): 144,584 bytes, sha256
  `e1deff1f8e3f225153e1f36ee5fd417acc6533c4bc8ad0e614231f2ff9517062`. Other programs byte-identical.
- Mainnet dry run (prompt "Truth"): 663,217 tx, 3.316 SOL fees, 3.654 SOL refundable rent, 4.418 SOL payer float.
- 12-word preview (CPU, `CUDA_VISIBLE_DEVICES=""`): 11/12 match llama.cpp; Crypto differs (ours "zo" 11.54 vs
  " is" 11.46; llama " is" 11.50 vs "zo" 11.21). Solana, Sovereign and Unstoppable are not one token; replaced by
  Genesis, Proof, Infinity.

### Mainnet word and deploy prep (2026-12-17, 0 SOL)
- No spelling of "dauntless" is one token: `dauntless`/`Dauntless`/` dauntless`/` Dauntless` are 3, `DAUNTLESS` 3,
  `Daunt`/`daunt` 2. Both engines agree on all 7: `Daunt` -> "less" (lead 2.99 ours, 3.48 llama.cpp), `daunt` ->
  "less", the four full spellings -> " task" (` Dauntless` -> " "), `DAUNTLESS` -> ",".
- Fees (Mainnet dry run): 1 prompt token 3.316 SOL, 2 tokens 6.007 SOL (1,201,365 tx), 3 tokens 8.698 SOL (1,739,513 tx).
- `unbound_vminfer_prog.so` sha256 `e1deff1f8e3f225153e1f36ee5fd417acc6533c4bc8ad0e614231f2ff9517062` built with
  `scripts/build_all_sbf.sh` at two different paths (same bytes; PropAMM from the same build = live `5e37d1ed`).
  Zero-string scan passes (0 x "dauntless", "unbound", "qwen", "gguf", home paths). Program id
  `wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J` (unused on Mainnet), keypair backed up to `~/.dauntless-keys/` (600).
- RPC pool (`Endpoints` in vminfer.rs): rate-limited endpoints rest 2 s doubling to 60 s, ones answering "max usage
  reached" / 401-403 are dropped for the run, pace = 10/s x usable endpoints, all dropped = resumable stop. Tested
  against mock endpoints; full local proof PASS again.

### Squeezes for "Daunt" -> "less" (2026-12-17, 0 SOL on Mainnet)
1. **Batched prompt positions.** Prompt positions now go through each layer in batches of two (`MAX_BATCH = 2`):
   every dense matrix, norm, router and the shared expert stream once, with one i128 accumulator set per position
   in each lane. The vector steps run per position inside AdvanceBarrier, tok_0 before tok_1 (causal). Routed
   experts stream once for the union of both positions' choices, in slot order; each position adds only its own
   experts with its own weights. Output head runs only for the last prompt position.
2. **Smaller slab.** Per-position scratch (mixer, attention, feed-forward parts) overlays itself; the shared input
   buffer is reused; a session with a prompt of at most 2 tokens and 1 new token keeps history for one layer
   only. Slab: 1 token 605,440 B, Daunt 953,280 B (was 2,062,056 B). A test checks for every prompt/output length
   that regions alive at the same time never overlap.
3. **Tile packing: checked, not changed.** Tiles average 3,341 B on the wire, not ~3,050 B. One more block per tile
   where it fits saves 2.8% (643,140 vs 661,812 tiles per position), trimming lane-boundary waste 2.1%; both need a
   new TensorIndex, a re-freeze and program changes for under 3%, so the index stays as is.
4. **Deploy at 1x and a tight float.** `scripts/vminfer_mainnet_deploy.sh` (dry run unless `--execute-mainnet`)
   deploys with `--max-len` = ELF size. Fee payers get quarter installments refilled as they spend (at most
   1.77 SOL out at a time for Daunt); the fee cap is planned fees + 0.35 SOL; the wallet pre-check asks for rent +
   planned fees + 0.35 SOL + payer reserves.

Lanes grew to 12,416 B (two accumulator sets), above the 10,240 B a program may give an account it creates in one
instruction. InitSession opens lanes at 10,240 B funded for the full size; the new `GrowLanes` (0x06) instruction,
in the same transaction, zero-extends them. Only full lanes take tiles; CloseSession accepts either size. The
vminfer program now enables pinocchio's `account-resize` (PropAMM and reflex already did; PropAMM stays `5e37d1ed`).

Compute units were refitted from the real model in LiteSVM (1- and 2-position prompts): a 10,000 CU transaction
base, reduce chunks scaled by the accumulators they fold, BeginPhase 15,000 + 174,000 per position. The real
geometry test now sends every transaction with exactly the budget the crank requests: all fit.

Checks (all CPU, `CUDA_VISIBLE_DEVICES=""`):
- Host engine, unchanged results: 760 -> " following" logits `737e27cd...`; "Daunt" -> "less" logits
  `1412be6b...` (same hash as before batching); "daunt" -> "less"; 5-token Paris prompt vs llama.cpp: 3/3 greedy
  match, 2119/2208 experts shared, lowest residual cosine 0.9828.
- LiteSVM: 7/7 incl. shuffled tiles with replays bit-identical to host on a 3-token prompt (batch of 2, then 1),
  and the new GrowLanes test; real geometry for 760 and Daunt: slab and logits identical to host.
- Local validator (`scripts/local_ark0001_vminfer_proof.sh --prompt-tokens 29426,3722`, EXPECT_TILES=804118):
  PASS. "less", logits `1412be6b...`, 804,118 tiles, host check identical, 40 router checkpoints, 2,005 barrier
  transactions, interrupt + resume, all 34 scratch accounts closed, payers swept to 0, 421 s.
- `unbound_vminfer_prog.so` 161,456 B, sha256 `a493a72581c8f06a002f605c8f073568e29bb8f396edb95b81b0901851db507f`
  (worktree build; grew 16.9 KB from the batching code). OpSec zero-string scan passes.

Mainnet dry run, "Daunt" -> "less" (2 prompt tokens, 1 new):

| | Before | Now |
| :--- | ---: | ---: |
| Transactions | 1,201,365 | 806,317 |
| Fees (burned) | 6.007 SOL | 4.032 SOL |
| Refundable rent (slab, header, 32 lanes) | 6.012 SOL | 3.494 SOL |
| Margin over fees | ~0.6 SOL | 0.350 SOL |
| Payer reserves (128 x 890,880, swept back) | | 0.114 SOL |
| Program, 1x (`--max-len` 161,456) | | 0.417 SOL once |
| Index + receipt | | 0.0016 SOL |
| **Wallet before the run** | 15.75 SOL | **8.41 SOL** (8.65 with the fee cap's upper bound) |
| **Not returned** | 6.76 SOL | **4.45 SOL** (fees 4.03 + program 0.42) |

The fee cap is 4.619 SOL: the planner cannot know beforehand which experts the two positions share, so it counts
every expert for both. Rent below ~3.5 SOL is out of reach with two positions of i128 accumulators: the 32 lanes
alone are 1.03 SOL, the slab holds two positions' working state.

## DAUNTLESS-VMINFER on Solana Mainnet (2026-12-18): "Daunt" -> "less"

ARK #0001 (Qwen4 35B-A3B, Q4_K_M) chose one token on Solana Mainnet; the program, tensor index and receipt are on chain.

| Step | Account / signature |
|---|---|
| Program (1x, 161,456 B, sha256 a493a725…, authority 95AJg) | wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J, deploy 3YhgR6ox6uNysVVBhBfRgE1utiLnWEPDMZdcWSXeDLbHGjhVAx1UJEbPXJNyqvqgi4sQGx2QKsZECN2gxrEvbR5y |
| TensorIndex (frozen, manifest 56CH51…, root 0d58cc03…) | 3yg2VGsehuun5gKEJix7gZRGhYyXXD2q4ffB6py5gLuS, freeze 29cUuhJXLfZow1oMKbcLJzhDg81eijmFxZ9R1wPFfSL7yKPEys4fm69MbPbWPQi1kdVpk4iZQTGXCVG2FgpsAbMM |
| InitSession (header 5LxDky…) | 2h4mn2XYDhr1EdRkzo68oENFpURUSKoCVc8rckGZeogLawnTFe8fgSdqpog4MKpWv526NWXZGfjvvetntz1i9GUw |
| Token 1657 "less" chosen on chain (argmax of 248,320 logits) | 3kwz3qzyqhY49gY2oTgKbgV9x6pyLZkxwLNGXpXte7mhCmzLMGrzsjzpLCza6TZWXyE3HLraH1yEknrNpKD5zHmo |
| CloseSession (34 scratch accounts, 3.494460400 SOL rent returned) | 3AJxYR4pJ2jJMeH2fQk8e6xdw6QDnf5TypcchKLyuXMV16cUYebzvSoNAH3DUtSfcM5cJ4VCpmawKfMyWG7rSVzr |
| Receipt (232 B, kept) | E99jHcH1YAcfjiSpB8S1X4Y276bAheBDmYDScUnV6VKp |

- Slots 482,858,427 to 482,906,623. 804,118 tiles verified against the index, 40 router checkpoints, 1,964 barriers in the transcript.
- Logits sha256 1412be6bd0915d1bc3ff5c0e987260af8e09ae318e0ec6ff0fa900125d8627bf: identical to the host engine and to both local-validator proofs (`--check`: identical tokens, logits hash and tile count).
- Receipt bytes decode to completed slot 482906623, 804,118 tiles, prompt [29426, 3722] -> [1657], gguf sha256 9f1f7cbb…, logits hash 1412be6b….
- After the run the program owns exactly two accounts: the index (128 B) and the receipt (232 B). All 128 fee payers are at 0 lamports.
- Full transcript with a Solscan link per barrier: /mnt/archive/dauntless-vminfer/runs/5LxDkyNCUKimCD6Tn34P86AqEGCp6Bz6foce45owoXEb.jsonl.

SOL, wallet 95AJg: 8.843614006 before the deploy, 4.382006324 after the sweep, net 4.461607682.

| Item | SOL |
|---|---|
| Program deploy (ProgramData rent + deploy fees; rent returns only if the program is closed) | 0.417480 |
| TensorIndex rent (permanent) | 0.000659 |
| Receipt rent (permanent) | 0.000927 |
| Transaction fees (all at 5,000 lamports, zero priority fee, including the stalled first attempts) | 4.042542 |
| Session rent locked, then returned at close | 3.494460 |

Plan said 4.032 SOL of fees; the overshoot is tiles re-sent during the first RPC-only attempts.

Findings:
- Helius answered 429 at about 8.5 sends/s across all nine keys together, whatever the per-key caps. The fix was `--quic-tpu-rate`: tiles go straight to the leaders over QUIC (unbound_blaster::QuicTpuSender), 91 tiles/s steady, 35 send errors in 798,917 sends. RPC stays for reads, barriers and funding; the keepers' key (pool #1) stayed capped at 6/s and the vault keeper logged no 429s.
- The final payer sweep stopped on one 429. The sweep now retries a failed round, and `dauntless vminfer sweep-payers` sweeps the payers when no session is open (dry run by default). It returned the last 0.49 SOL.
- OpSec incident: `solana program deploy` printed the 12-word seed of its ephemeral buffer keypair. The buffer was closed by the deploy (verified AccountNotFound), the phrase was scrubbed from mainnet-deploy.log, and the deploy script now uses a private `--buffer` keypair and filters such lines (commit e575cf0).
- Implementation was done directly, not delegated to flash-code: its sandbox has no Rust toolchain, and this work touches determinism, hashing, security and fees.
