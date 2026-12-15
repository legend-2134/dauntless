# DAUNTLESS (Solana L1 Open-Source AI Ark)

Permanent on-chain cryptographic integrity anchoring, redundant ledger-history weight availability, boot-attested inference, and native `sBPFv3` neural execution for frontier open-weight AI models on Solana Mainnet.

- **Live Web App & Terminal:** https://dauntless.rip
- **Interactive Visual Proof:** https://dauntless.rip/proof
- **Verification Docs:** https://dauntless.rip/docs
- **AI Agent Verification Spec (raw Markdown):** https://dauntless.rip/llms.txt
- **Reproduce & Verify Walkthrough (zero RPC API keys):** https://dauntless.rip/verify#reproduce
- **Offline Browser Ed25519 Receipt Verifier:** https://dauntless.rip/verify#receipt-verifier
- **Live Boot-Attested Node Health:** https://api.dauntless.rip/v1/health

---

## Architecture Truth Model: Permanent Integrity Anchor, Redundant Availability

DAUNTLESS deliberately separates **permanent consensus account state** from **bulk weight calldata in ledger history**:

1. **Consensus Account State (Permanent, Rent-Exempt on Every Validator):**
   - `ManifestPDA` ([`56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`](https://solscan.io/account/56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66)): 144-byte frozen PDA (`frozen = 1`) finalized via tx [`4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3`](https://solscan.io/tx/4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3). Permanently locks `model_id`, `total_chunks`, `archive_bytes`, `start_slot..end_slot`, domain-separated SHA-256 `merkle_root`, canonical `gguf_sha256`, and the RFC 8439 ChaCha20 `cloak_key`.
   - `ReflexWeightsPDA` ([`22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG`](https://solscan.io/account/22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG)): 67,776-byte frozen PDA holding 18 `txv1` chunks of a 264K-parameter ternary BitNet executed natively inside Solana validators via `sBPFv3` `InferSync`.
   - `OracleEnclavePDA` ([`E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A`](https://solscan.io/account/E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A)): registrar-authorized async CPI oracle enclave record bound to `ManifestPDA` and `gguf_sha256`.

2. **Ledger History (Redundant Availability, Not Consensus Rent):**
   - All **`5,235,387 / 5,235,387`** chunks (`20,438,950,664` bytes `UNB1` `zstd -22`, slots `481302900..481332862`) live in Solana Mainnet ledger history as `txv1` calldata (`maxSupportedTransactionVersion: 1`, `96 CU` cap, `31 CUs` actual).
   - Validators prune old ledger history on a rolling window; bulk calldata is **not** consensus-rented account state. Long-term chunk availability relies on redundant archives: archival RPCs / Bigtable, Project Old Faithful `.car` archives, peer seeders, and torrents.
   - Because every chunk is bound to the permanent consensus `merkle_root` and canonical `gguf_sha256` (`9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0`, `21,428,825,280` bytes), any untrusted mirror, archive RPC, or `.car` file can serve the weights and a verifier can prove bit-exact authenticity with zero trust in the host.

3. **Pull Reality:**
   - Reading `ManifestPDA` (`getAccountInfo`) and inspecting individual chunks or `InferSync` proofs is keyless and instant on public Solana RPC.
   - A full from-scratch reconstruction walks the blocks in each Ark's slot range with `getBlock` (`maxSupportedTransactionVersion: 1` as a JSON integer): keyless public RPC works but is rate limited, and repeated `--rpc` endpoints speed it up and cross-check providers. The offline alternative streams Project Old Faithful `epoch-1114.car` via `dauntless pull --car`. ARK #0002 has been rebuilt this way end to end (see below).

---

## Live Solana Mainnet Deployment (`ARK #0001`)

`ARK #0001` (`DAUNTLESS-35B`, `Qwen4-35B-A3B` TableFree x OBLITERATUS, custom imatrix Q4_K_M, 128K context):

| Resource | Address / Value |
| --- | --- |
| **Frozen `ManifestPDA` (`model_id = 1`)** | [`56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`](https://solscan.io/account/56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66) |
| **`0x01 FinalizeManifest` Freeze Tx** | [`4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3`](https://solscan.io/tx/4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3) |
| **`ManifestProg` (`sBPFv3`, upgraded slot `481468388`)** | [`AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`](https://solscan.io/account/AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe) |
| **`ReflexProg` (`sBPFv3`, upgraded slot `481468455`)** | [`BZnidpUZ3JdnjmoA7fHLPWGo4fmZW8qotjLRwzjpL2aM`](https://solscan.io/account/BZnidpUZ3JdnjmoA7fHLPWGo4fmZW8qotjLRwzjpL2aM) |
| **Frozen `ReflexWeightsPDA` (18 `txv1` chunks)** | [`22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG`](https://solscan.io/account/22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG) |
| **Live On-Chain `InferSync` Proof (`227,770 CUs`)** | [`4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27`](https://solscan.io/tx/4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27) |
| **`OracleProg` (`sBPFv3`, upgraded slot `481468566`)** | [`B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj`](https://solscan.io/account/B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj) |
| **Live `OracleEnclavePDA`** | [`E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A`](https://solscan.io/account/E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A) |
| **Deployer / Upgrade Authority (Active, NOT `--final`)** | [`95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`](https://solscan.io/account/95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5) |
| **`$DAUNTLESS` Token Mint (CA)** | `EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa` |
| **Inscribed Chunks (`txv1`, 3,904B payload)** | `5,235,387` chunks (`0` missing), slots `481302900..481332862` |
| **Packed `UNB1` Archive Size (`zstd -22`)** | `20,438,950,664` bytes (`20.44 GB`) |
| **Canonical GGUF Size & SHA-256** | `21,428,825,280` bytes (`21.43 GB`), `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` |
| **Merkle Root (cloaked chunks)** | `22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8` |
| **Node Attestation Pubkey (Ed25519)** | `E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d` |

## Live Solana Mainnet Deployment (`ARK #0002`)

`ARK #0002` (`RealVisXL V5.0 Lightning`, uncensored photorealistic SDXL Lightning, single self-contained `Q4_K` GGUF with FP16 VAE, 6-step `euler`/`sgm_uniform`, live on `POST /v1/images` at `~3.6s` per 1024x1024):

| Resource | Address / Value |
| --- | --- |
| **Frozen `ManifestPDA` (`model_id = 2`)** | [`pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk`](https://solscan.io/account/pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk) |
| **`0x01 FinalizeManifest` Freeze Tx** | [`Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS`](https://solscan.io/tx/Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS) |
| **Inscribed Chunks (`txv1`, 3,904B payload)** | `641,121` chunks (`0` missing), slots `481440115..481492349` |
| **Packed `UNB1` Archive Size (`zstd -22`)** | `2,502,932,671` bytes (`2.50 GB`) |
| **Canonical GGUF Size & SHA-256** | `2,798,492,912` bytes (`2.80 GB`), `36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e` |
| **Merkle Root (cloaked chunks)** | `0ce7b6a2dc15d2500860b49389de3758ebceaed27f853277f9e8343bf5584774` |
| **ChaCha20 `cloak_key` (revealed on-chain)** | `5516bbf3fa8c30afe0b869d0a6ecbe204981ca93d51f0e070d5c01083ba3f9df` |

## Live Solana Mainnet Deployment (`ARK #0003`: Kimi K3.1 Pro 1.56 TB Solana-Anchored Torrent)

Instead of burning thousands of SOL inscribing 1.56 TB of raw weight calldata on-chain, `ARK #0003` (`moonshotai/Kimi-K3.1-Pro`, 2.8T-parameter MoE / 104B active, pinned commit `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, unmodified stock weights) inscribes the complete `938,519`-byte BitTorrent `.torrent` file (46,533 × 32 MiB piece hashes + all 112 files / 96 MXFP4 shards + BEP-19 Hugging Face webseed) directly in 241 cleartext `txv1` chunks and freezes its SHA-256 + Merkle root in consensus `ManifestPDA` (`model_id = 3`):

| Resource | Address / Value |
| --- | --- |
| **Frozen `ManifestPDA` (`model_id = 3`)** | [`6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB`](https://solscan.io/account/6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB) |
| **`0x01 FinalizeManifest` Freeze Tx** | [`3BTy1kyUc7krNKDq3fZK4aosRRAorrKWQcNztpcFu88Zi3Ea89cNrgdUkuFS4L6d99RamYtxQZESgUZcp4ecrNSo`](https://solscan.io/tx/3BTy1kyUc7krNKDq3fZK4aosRRAorrKWQcNztpcFu88Zi3Ea89cNrgdUkuFS4L6d99RamYtxQZESgUZcp4ecrNSo) |
| **On-Chain `.torrent` Calldata (`txv1`, cleartext)** | `241` chunks (`938,519` bytes), slots `481523587..481523709` |
| **On-Chain `.torrent` SHA-256 & Merkle Root** | SHA-256 `cb19805cfd6e29ec8322acb26890b56f4503e7b73fa9befa3511fb3d6dcf72f6`, Merkle `f610aaf134b5e28fb024088a0ff58c353e9a8a1b67e8491f4ad09a7e0a89a8ff` |
| **BitTorrent v1 Infohash (SHA-1)** | `1d8d33053b6af171dae97a7fdcd72658366f62dd` |
| **Canonical `info` Dict SHA-256** | `f2d6cec7b9b12d828728ea4eb264249fc0b777de1b583506f272d35b841781f7` |
| **Model Footprint & Pieces** | `1,561,355,967,331` bytes (`1.5614 TB`), `112` files (`96` MXFP4 shards), `46,533 × 32 MiB` pieces |
| **112-File SHA-256 Merkle Root** | `0089e3fc937bab9fa630155f4e7734d3308bf61e640845a0acf272089623e25e` |
| **Direct `.torrent` & `SHA256SUMS`** | https://dauntless.rip/ark0003-kimi-k3.1-pro.torrent · https://dauntless.rip/ARK0003-SHA256SUMS.txt |

### On-Chain Security Hardening (Upgraded on Mainnet, Pre-Finalization)

All three `sBPFv3` programs were audited and upgraded on Solana Mainnet (upgrade authority `95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5` remains active and has **not** been burned with `--final`):

1. **Authorized Registrar & Request-to-Enclave Binding (`OracleProg`):** `0x00 RegisterEnclave` and `0x04 RevokeEnclave` require the authorized protocol registrar signer; `0x01 RequestInference` binds every `PromptRequestPDA` (`216B` header) to an active, non-expired `target_enclave_pda`; `0x02 FulfillInference` rejects any other enclave even with a valid Ed25519 signature.
2. **Enforced Canonical 50/50 Burn / Toll Split (`OracleProg` & `ReflexProg`):** Validates canonical `CANONICAL_BURN_VAULT` (`1nc1nerator11111111111111111111111111111111`) and `CANONICAL_TREASURY` (`95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5`) with writability, account-distinctness, signer checks, and checked arithmetic.
3. **Compile-Time Anchored `ManifestProg` ID (`ReflexProg` & `OracleProg`):** Anchors `CANONICAL_MANIFEST_PROGRAM_ID` (`AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`) as a constant and verifies both account ownership and canonical PDA seeds (`[MANIFEST_SEED_PREFIX, model_id_le, &[bump]]`).
4. **Protocol Authority Gate on `FinalizeManifest` & `InitReflexPda` (`ManifestProg` & `ReflexProg`):** Requires `CANONICAL_PROTOCOL_AUTHORITY` signer so unauthorized accounts cannot squat future `model_id` slots (`ARK #0002+`).

---

## Don't Trust, Verify (Zero API Keys Required)

### 1. Decode the Frozen 144-Byte `ManifestPDA` From Public Solana Mainnet RPC

```bash
curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"getAccountInfo","params":["56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",{"encoding":"base64"}]}' \
  | python3 -c 'import sys,json,base64,struct
v=json.load(sys.stdin)["result"]["value"]
b=base64.b64decode(v["data"][0])
assert v["owner"]=="AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe" and len(b)==144 and b[10]==1
print("frozen:",b[10],"chunks:",struct.unpack_from("<I",b,12)[0],"archive_bytes:",struct.unpack_from("<Q",b,16)[0],"slots:",struct.unpack_from("<QQ",b,24))
print("merkle_root:",b[40:72].hex())
print("gguf_sha256:",b[72:104].hex())
print("cloak_key:",b[104:136].hex())'
```

### 2. Reproduce & Verify (All Arks, Zero RPC API Keys)

Visual walkthrough with an in-browser ManifestPDA check: https://dauntless.rip/verify#reproduce

Pipeline:
1. Frozen `ManifestPDA` (consensus account state, permanent): `frozen = 1`, `merkle_root`, canonical GGUF `SHA-256`, revealed `ChaCha20` `cloak_key`. One keyless `getAccountInfo`.
2. `txv1` chunks in Solana ledger history (redundant availability): RPC `getBlock` with `"maxSupportedTransactionVersion": 1` as a JSON integer (not a string), OR Project Old Faithful `https://files.old-faithful.net/1114/epoch-1114.car` (`432,104,277,326` bytes, byte-range capable). All three Arks sit in epoch `1114`.
3. Recompute the chunk Merkle root and compare to the PDA, `ChaCha20` uncloak (nonce = 8 zero bytes || `chunk_idx` LE), `UNB1` unpack (`zstd -22` segments + per-tensor byte-plane transpose reversal) into `.gguf`.
4. Local `sha256sum` comparison + keyless `dauntless verify` (expect `"verified":true`).

Build once:
```bash
git clone https://github.com/legend-2134/dauntless && cd dauntless
cargo build --release -p unbound-cli
```

#### ARK #0002 (`model_id = 2`, RealVisXL V5.0 Lightning): STATUS 100% RECONSTRUCTED & VERIFIED
- ManifestPDA `pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk`, freeze tx `Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS`
- `641,121 / 641,121` chunks across slots `481440115..481492349` (5,835 blocks), `2,798,492,912`-byte GGUF, SHA-256 `36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e`
- Rebuilt end to end from Mainnet ledger history; `sha256sum` matched and keyless `dauntless verify` returned `verified: true`.
```bash
./target/release/dauntless pull --model 2 --rpc https://api.mainnet-beta.solana.com --concurrency 4 \
  --out ark0002-realvisxl-v5-lightning.gguf
sha256sum ark0002-realvisxl-v5-lightning.gguf   # 36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e
./target/release/dauntless verify --manifest pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk \
  --gguf ark0002-realvisxl-v5-lightning.gguf    # {"frozen":true,...,"verified":true}
```

#### ARK #0001 (`model_id = 1`, Qwen4-35B Obliterated): STATUS FULL PULL IN PROGRESS
- ManifestPDA `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`, freeze tx `4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3`
- `5,235,387` chunks across slots `481302900..481332862` (`26,713` blocks), `21,428,825,280`-byte GGUF, SHA-256 `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0`
- Manifest decode and sample chunk checks pass; the full public reconstruction run is underway and this status changes to VERIFIED only after `sha256sum` and `dauntless verify` both match.

Option A, target-slot RPC (downloads only the 26,713 blocks holding its chunks; keyless public RPC works but is rate limited, so expect hours; repeat `--rpc` to add endpoints; streams to disk with low RAM):
```bash
./target/release/dauntless pull --model 1 --rpc https://api.mainnet-beta.solana.com --concurrency 4 \
  --out ark0001-qwen4-35b-obliterated.gguf
```

Option B, Old Faithful epoch 1114 `.car` (fully offline and RPC-independent for chunks, but downloads the whole ~432 GB epoch, about 20x the model, and the `.car` path currently buffers chunks in RAM: budget about 64 GB):
```bash
curl -L -C - -o epoch-1114.car https://files.old-faithful.net/1114/epoch-1114.car
./target/release/dauntless pull --manifest 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 \
  --rpc https://api.mainnet-beta.solana.com --car epoch-1114.car --out ark0001-qwen4-35b-obliterated.gguf
```

Then:
```bash
sha256sum ark0001-qwen4-35b-obliterated.gguf   # 9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0
./target/release/dauntless verify --manifest 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 \
  --gguf ark0001-qwen4-35b-obliterated.gguf
```

#### ARK #0003 (`model_id = 3`, Kimi-K3.1-Pro torrent anchor): STATUS TORRENT ANCHOR
- ManifestPDA `6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB` (the `gguf_sha256` field anchors the 938,519-byte `.torrent`).
```bash
curl -sO https://dauntless.rip/ark0003-kimi-k3.1-pro.torrent
sha256sum ark0003-kimi-k3.1-pro.torrent   # cb19805cfd6e29ec8322acb26890b56f4503e7b73fa9befa3511fb3d6dcf72f6
./target/release/dauntless verify --manifest 6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB --gguf ark0003-kimi-k3.1-pro.torrent
```

### 3. Build SBF Binaries & Run Full Test Suite

The LiteSVM integration tests execute the compiled `sBPFv3` `.so` artifacts in `target/deploy/`, including the two standalone mock CPI test fixtures (`crates/unbound-oracle-prog/tests/mock-oracle-consumer` and `crates/unbound-reflex-prog/tests/mock-defi-caller`).

**On a build host with the Solana SBF toolchain (`cargo build-sbf`):**

```bash
# 1. Build all 3 production sBPFv3 programs + both mock CPI test fixtures into target/deploy/
./scripts/build_all_sbf.sh

# 2. Run all Rust unit, LiteSVM exploit/regression, OpSec binary scan, and E2E tests
cargo test --workspace

# 3. Run web app tests
cd apps/cyber-terminal && npm test
```

**In a sandbox without the Solana SBF toolchain (`cargo build-sbf` unavailable):**

```bash
# Compile-check all workspace crates and test targets (no SBF compiler required)
cargo check --workspace --tests

# Run all non-SBF host tests (codec, Merkle, ChaCha20, BitNet parity, receipts, node boot gate & scheduler)
cargo test -p unbound-common
cargo test -p unbound-node
cargo test -p unbound-cli --bins
```

---

## Monorepo Architecture

| Path | Description |
| --- | --- |
| `crates/unbound-manifest-prog` | Minimal `sBPFv3` Solana program accepting `0x00` `txv1` weight chunks (`31 CUs` actual / `96 CU` budget) and authority-gated `0x01 FinalizeManifest` freezing the 144-byte `ManifestState` PDA |
| `crates/unbound-reflex-prog` | Native `sBPFv3` Solana program storing a 264K-parameter ternary BitNet in `ReflexWeightsPDA`, executing deterministic on-chain `InferSync` in ~227K CUs with canonical 50/50 BurnVault/Treasury toll enforcement |
| `crates/unbound-oracle-prog` | Async CPI oracle program with registrar-authorized enclaves, request-to-enclave binding, native Ed25519 precompile verification, `RevokeEnclave`, and canonical 50/50 BurnVault split |
| `crates/unbound-common` | Shared `UNB1` byte-plane `zstd -22` packer/unpacker, ChaCha20 cloaking, domain-separated SHA-256 Merkle tree, `ManifestState` binary codec, canonical Mainnet constants, and 168-byte `UNBOUND_RCPT_V1` Ed25519 receipts |
| `crates/unbound-blaster` | 256-wallet deterministic HD `txv1` inscriber with direct Mainnet leader QUIC TPU fan-out, multi-shard bitmap partitioning, finalize, and treasury sweep |
| `crates/unbound-cli` | Trustless `dauntless pull` weight reconstructor (archive RPC + Old Faithful `.car` stream), X25519 dead-drop, and `unbound-native-drill` |
| `crates/unbound-node` | Boot-attested sovereign inference daemon (`dauntless-node`) that hashes the local GGUF against the frozen Mainnet `ManifestPDA` before serving, enforces `$DAUNTLESS` SIWS token gating, and signs Ed25519 receipts |
| `apps/cyber-terminal` | Production Next.js web app deployed at `https://dauntless.rip` (`/`, `/proof`, `/docs`, `/llms.txt`, `/verify`, `/onchain`, `/terminal`) |
| `python/forge` | Weight-grafting (`TableFree x OBLITERATUS`) and `imatrix` quantization forge scripts |
| `scripts/build_all_sbf.sh` | Reproducible `sBPFv3` (`--arch v3`) build script for all 3 programs plus both mock CPI test fixtures |

---

## License

MIT
