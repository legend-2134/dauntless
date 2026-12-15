# DAUNTLESS Solana Mainnet End-to-End Reconstruction & Cryptographic Proof

**Verification Date:** `2026-12-15` (UTC)  
**Repository:** `https://github.com/legend-2134/dauntless`  
**Manifest Program (`sBPFv3`):** `AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`  
**Ledger Source Used:** Solana Mainnet Archive RPC `getBlock` (`encoding: "base64"`, `transactionDetails: "full"`, `maxSupportedTransactionVersion: 1` as JSON integer, `txv1` / `0x81` wire prefix; `9` redacted Helius Mainnet archive endpoints with `firstAvailableBlock = 0`)  
**Keyless Public Archive Alternative (Live):** Project Old Faithful Epoch 1114 `.car` (`https://files.old-faithful.net/1114/epoch-1114.car`, `432,104,277,326` bytes, `HTTP 200`, `accept-ranges: bytes`, published `2026-12-15T10:24:32Z`)  
**Zero Secrets Notice:** Zero private keys, keypairs, seed files, or RPC/RunPod API keys are included in this report or any saved logs.

---

## Executive Summary — Bit-for-Bit Match on Both Arks

Both **ARK #0002 (RealVisXL V5.0 Lightning, 2.80 GB)** and **ARK #0001 (Qwen4-35B Obliterated, 21.43 GB)** were reconstructed from scratch into a clean directory (`/mnt/archive/dauntless-reconstruct-proof/`) exclusively from confirmed Solana Mainnet Epoch 1114 `txv1` ledger transactions. Every single on-chain invariant — `frozen == 1`, chunk count, domain-separated cloaked binary SHA-256 Merkle root, ChaCha20 decryption via on-chain `cloak_key`, `UNB1` (`zstd -22` + inverse byte-plane transposition) archive size & GGUF byte count, independent `sha256sum`, and keyless `dauntless verify` against public `https://api.mainnet-beta.solana.com` — **matched bit-for-bit**.

| Field | ARK #0002 — RealVisXL V5.0 Lightning (`model_id = 2`) | ARK #0001 — Qwen4-35B Obliterated (`model_id = 1`) |
| --- | --- | --- |
| **ManifestPDA (144 B)** | `pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk` | `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66` |
| **Owner Program** | `AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe` | `AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe` |
| **`frozen` / `bump`** | `1` / `255` | `1` / `255` |
| **`0x01 FinalizeManifest` Freeze Tx (`txv1`)** | `Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS` | `4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3` |
| **Freeze Slot / BlockTime / CUs / Fee** | `481492352` / `1797269296` / `3,200` CUs / `5,000` lamports (`377B`, `0x81`, `err: null`) | `481332866` / `1797234792` / `3,181` CUs / `5,000` lamports (`377B`, `0x81`, `err: null`) |
| **Recorded Slot Window** | `481440115..481492349` (`52,235` slots) | `481302900..481332862` (`29,963` slots) |
| **Blocks Fetched / Skipped / Conflicts / Retries** | `5,835` active blocks / `0` / `0` / `1` | `26,599` confirmed blocks / `0` / `0` / `17` |
| **Discovery Mode** | `pipelined_signatures_active_slots_to_getBlock_txv1` | `direct_getBlocks_to_getBlock_txv1` |
| **Chunks Pulled / Expected** | `641,121 / 641,121` (`419,711` dupes skipped) | `5,235,387 / 5,235,387` (`164,626` dupes skipped) |
| **Merkle Root (On-Chain & Recomputed)** | `0ce7b6a2dc15d2500860b49389de3758ebceaed27f853277f9e8343bf5584774` (**MATCH**) | `22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8` (**MATCH**) |
| **Revealed On-Chain ChaCha20 `cloak_key`** | `5516bbf3fa8c30afe0b869d0a6ecbe204981ca93d51f0e070d5c01083ba3f9df` | `5f07db4deb7d78844565238e60df8545dc895fdbdc5a7814b0454aca1110a4d9` |
| **Uncloaked `UNB1` Archive Bytes** | `2,502,932,671` (**EXACT**) | `20,438,950,664` (**EXACT**) |
| **Reconstructed GGUF Bytes** | `2,798,492,912` (**EXACT**) | `21,428,825,280` (**EXACT**) |
| **Expected Canonical SHA-256** | `36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e` | `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` |
| **Actual `sha256sum` on Output File** | `36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e` (**EXACT**) | `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` (**EXACT**) |
| **Keyless `dauntless verify` (`api.mainnet-beta.solana.com`)** | `verified: true`, `frozen: true` | `verified: true`, `frozen: true` |
| **Wall Time (Pull / Unpack+Verify / Total)** | `48m 29s` / `10.8s` / `48m 41s` | `5h 20m 50s` / `53m 15s` (HDD) / `6h 14m 16s` |

---

## Exact Reproducible Commands

### 1. Keyless On-Chain `ManifestPDA` Check (Zero API Keys Required)

Anyone can verify the frozen 144-byte `ManifestPDA` accounts directly against Solana's public RPC:

```bash
# ARK #0002 (RealVisXL V5.0 Lightning)
curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"getAccountInfo","params":["pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",{"encoding":"base64"}]}' \
  | python3 -c 'import sys,json,base64,struct
v=json.load(sys.stdin)["result"]["value"]
b=base64.b64decode(v["data"][0])
assert v["owner"]=="AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe" and len(b)==144 and b[10]==1
print("model_id:",struct.unpack_from("<H",b,8)[0],"frozen:",b[10],"chunks:",struct.unpack_from("<I",b,12)[0],"archive_bytes:",struct.unpack_from("<Q",b,16)[0],"slots:",struct.unpack_from("<QQ",b,24))
print("merkle_root:",b[40:72].hex())
print("gguf_sha256:",b[72:104].hex())
print("cloak_key:",b[104:136].hex())'

# ARK #0001 (Qwen4-35B Obliterated)
curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"getAccountInfo","params":["56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",{"encoding":"base64"}]}' \
  | python3 -c 'import sys,json,base64,struct
v=json.load(sys.stdin)["result"]["value"]
b=base64.b64decode(v["data"][0])
assert v["owner"]=="AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe" and len(b)==144 and b[10]==1
print("model_id:",struct.unpack_from("<H",b,8)[0],"frozen:",b[10],"chunks:",struct.unpack_from("<I",b,12)[0],"archive_bytes:",struct.unpack_from("<Q",b,16)[0],"slots:",struct.unpack_from("<QQ",b,24))
print("merkle_root:",b[40:72].hex())
print("gguf_sha256:",b[72:104].hex())
print("cloak_key:",b[104:136].hex())'
```

### 2. Reconstruct & Verify From Solana Mainnet Archive RPC (`txv1`)

```bash
cargo build --release -p unbound-cli --bin dauntless

# Load archive RPC URL(s) via environment variable (keeps keys out of CLI args and logs)
export MAINNET_RPCS="<REDACTED_SOLANA_MAINNET_ARCHIVE_RPC_URLS>"

# ARK #0002 (641,121 chunks -> 2,798,492,912 B GGUF)
./target/release/dauntless pull \
  --model 2 \
  --program-id AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe \
  --concurrency 12 \
  --out /mnt/archive/dauntless-reconstruct-proof/ark0002-realvisxl-v5-lightning-reconstructed.gguf

sha256sum /mnt/archive/dauntless-reconstruct-proof/ark0002-realvisxl-v5-lightning-reconstructed.gguf
# 36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e  ark0002-realvisxl-v5-lightning-reconstructed.gguf

./target/release/dauntless verify \
  --manifest pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk \
  --rpc https://api.mainnet-beta.solana.com \
  --gguf /mnt/archive/dauntless-reconstruct-proof/ark0002-realvisxl-v5-lightning-reconstructed.gguf

# ARK #0001 (5,235,387 chunks -> 21,428,825,280 B GGUF)
./target/release/dauntless pull \
  --model 1 \
  --program-id AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe \
  --concurrency 12 \
  --out /mnt/archive/dauntless-reconstruct-proof/ark0001-qwen4-35b-obliterated-reconstructed.gguf

sha256sum /mnt/archive/dauntless-reconstruct-proof/ark0001-qwen4-35b-obliterated-reconstructed.gguf
# 9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0  ark0001-qwen4-35b-obliterated-reconstructed.gguf

./target/release/dauntless verify \
  --manifest 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 \
  --rpc https://api.mainnet-beta.solana.com \
  --gguf /mnt/archive/dauntless-reconstruct-proof/ark0001-qwen4-35b-obliterated-reconstructed.gguf
```

### 3. 100% Keyless Offline Alternative (Project Old Faithful Epoch 1114 `.car`)

```bash
# Public Epoch 1114 archive (432.1 GB, zero API keys)
curl -O https://files.old-faithful.net/1114/epoch-1114.car

./target/release/dauntless pull \
  --model 2 \
  --rpc https://api.mainnet-beta.solana.com \
  --car epoch-1114.car \
  --out ark0002-realvisxl-v5-lightning.gguf
```

---

## Verified Local Artifacts on Qwen-Hub

Preserved cleanly under `/mnt/archive/dauntless-reconstruct-proof/` (all temporary `.archive.unb1.tmp` files removed; audited for zero secrets/API keys):

- `ark0002-realvisxl-v5-lightning-reconstructed.gguf` (`2,798,492,912` bytes)
- `ark0002-pull-result.json`, `ark0002-pull.log`, `ark0002-sha256sum.txt`, `ark0002-verify.json`
- `ark0001-qwen4-35b-obliterated-reconstructed.gguf` (`21,428,825,280` bytes)
- `ark0001-pull-result.json`, `ark0001-pull.log`, `ark0001-sha256sum.txt`, `ark0001-verify.json`
- `MAINNET_RECONSTRUCTION_PROOF.md`

---

## Concise Public Summary (Ready to Share With Skeptics)

> **Don't trust, verify.** We just ran a clean-room, end-to-end reconstruction of both DAUNTLESS Mainnet Arks strictly from Solana Mainnet Epoch 1114 `txv1` (`maxSupportedTransactionVersion: 1`) ledger history — zero IPFS, zero Arweave, zero Hugging Face, zero private mirrors:
>
> - **ARK #0002 (RealVisXL V5.0 Lightning, 2.80 GB):** Pulled all `641,121 / 641,121` chunks across slots `481440115..481492349` → cloaked Merkle root `0ce7b6a2dc15d2500860b49389de3758ebceaed27f853277f9e8343bf5584774` matched frozen ManifestPDA `pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk` → ChaCha20 uncloaked with on-chain key → `UNB1` (`zstd -22` + byte-plane reversal) unpacked to `2,798,492,912` bytes → `sha256sum` = `36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e` (**exact bit-for-bit match**).
> - **ARK #0001 (Qwen4-35B Obliterated, 21.43 GB):** Pulled all `5,235,387 / 5,235,387` chunks across slots `481302900..481332862` → cloaked Merkle root `22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8` matched frozen ManifestPDA `56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66` → ChaCha20 uncloaked with on-chain key → `UNB1` unpacked to `21,428,825,280` bytes → `sha256sum` = `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` (**exact bit-for-bit match**).
> - **Verify yourself (0 API keys required):** Read both frozen 144-byte ManifestPDAs from `https://api.mainnet-beta.solana.com`, and pull from any Solana Mainnet archive RPC (`txv1`) or directly from Project Old Faithful's live public Epoch 1114 archive at `https://files.old-faithful.net/1114/epoch-1114.car`. Repo: `https://github.com/legend-2134/dauntless`.
