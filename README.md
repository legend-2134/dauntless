# DAUNTLESS (Solana L1 Permanent Open-Source AI Ark)

Permanent on-chain storage, trustless reconstruction, boot-attested inference, and native sBPFv3 neural execution for frontier open-weight AI models on Solana Mainnet.

- **Live Web App & Terminal:** https://dauntless.rip
- **Interactive Visual Proof (Laymen):** https://dauntless.rip/proof
- **Verification Docs:** https://dauntless.rip/docs
- **AI Agent Verification Spec (raw Markdown):** https://dauntless.rip/llms.txt
- **Offline Browser Ed25519 Receipt Verifier:** https://dauntless.rip/verify
- **Live Boot-Attested Node Health:** https://api.dauntless.rip/v1/health

---

## Live Solana Mainnet Deployment (`ARK #0001`)

`ARK #0001` (`DAUNTLESS-35B`, `Qwen4-35B-A3B` TableFree x OBLITERATUS, custom imatrix Q4_K_M, 128K context) is 100% inscribed and permanently frozen on Solana Mainnet:

| Resource | Address / Value |
| --- | --- |
| **Frozen `ManifestPDA` (`model_id = 1`)** | [`56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66`](https://solscan.io/account/56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66) |
| **`0x01 FinalizeManifest` Freeze Tx** | [`4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3`](https://solscan.io/tx/4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3) |
| **`ManifestProg` (`sBPFv3`)** | [`AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe`](https://solscan.io/account/AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe) |
| **`ReflexProg` (`sBPFv3` Ternary BitNet)** | [`BZnidpUZ3JdnjmoA7fHLPWGo4fmZW8qotjLRwzjpL2aM`](https://solscan.io/account/BZnidpUZ3JdnjmoA7fHLPWGo4fmZW8qotjLRwzjpL2aM) |
| **Frozen `ReflexWeightsPDA` (18 `txv1` chunks)** | [`22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG`](https://solscan.io/account/22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG) |
| **Live On-Chain `InferSync` Proof (`227,770 CUs`)** | [`4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27`](https://solscan.io/tx/4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27) |
| **`OracleProg` (`sBPFv3`, 50/50 BurnVault)** | [`B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj`](https://solscan.io/account/B5WisQjmtmjifp2LT1JSCzUFBn5X2LYobnwWrNPQ9xvj) |
| **Live `OracleEnclavePDA`** | [`E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A`](https://solscan.io/account/E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A) |
| **`$DAUNTLESS` Token Mint (CA)** | `EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa` |
| **Inscribed Chunks (`txv1`, 3,904B payload)** | `5,235,387` chunks (`0` missing), slots `481302900..481332862` |
| **Packed `UNB1` Archive Size (`zstd -22`)** | `20,438,950,664` bytes (`20.44 GB`) |
| **Canonical GGUF Size & SHA-256** | `21,428,825,280` bytes (`21.43 GB`), `9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0` |
| **Merkle Root (cloaked chunks)** | `22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8` |
| **Node Attestation Pubkey (Ed25519)** | `E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d` |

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

### 2. Reconstruct the 21.43 GB GGUF Straight From Solana Mainnet

```bash
cargo build --release -p unbound-cli
./target/release/dauntless pull \
  --manifest 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 \
  --rpc <ANY_SOLANA_MAINNET_ARCHIVE_RPC> \
  --out dauntless-35b.gguf

sha256sum dauntless-35b.gguf
# Expected: 9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0
```

### 3. Run the Full Workspace Test Suite

```bash
cargo test --workspace
cd apps/cyber-terminal && npm test
```

---

## Monorepo Architecture

| Path | Description |
| --- | --- |
| `crates/unbound-manifest-prog` | Minimal `sBPFv3` Solana program accepting `0x00` `txv1` weight chunks (`31 CUs` actual / `96 CU` budget) and `0x01 FinalizeManifest` freezing the 144-byte `ManifestState` PDA |
| `crates/unbound-reflex-prog` | Native `sBPFv3` Solana program storing a 264K-parameter ternary BitNet directly in `ReflexWeightsPDA` and executing deterministic on-chain `InferSync` in ~227K CUs |
| `crates/unbound-oracle-prog` | Async CPI oracle program with native Ed25519 precompile verification and 50/50 BurnVault split |
| `crates/unbound-common` | Shared `UNB1` byte-plane `zstd -22` packer/unpacker, ChaCha20 cloaking, domain-separated SHA-256 Merkle tree, `ManifestState` binary codec, and 168-byte `UNBOUND_RCPT_V1` Ed25519 receipts |
| `crates/unbound-blaster` | 256-wallet deterministic HD `txv1` inscriber with direct Mainnet leader QUIC TPU fan-out, multi-shard bitmap partitioning, finalize, and treasury sweep |
| `crates/unbound-cli` | Trustless `dauntless pull` weight reconstructor and verifier |
| `crates/unbound-node` | Boot-attested sovereign inference daemon (`dauntless-node`) that hashes the local GGUF against the frozen Mainnet `ManifestPDA` before serving, enforces `$DAUNTLESS` SIWS token gating, and signs Ed25519 receipts |
| `apps/cyber-terminal` | Production Next.js web app deployed at `https://dauntless.rip` (`/`, `/proof`, `/docs`, `/llms.txt`, `/verify`, `/onchain`, `/terminal`) |
| `python/forge` | Weight-grafting (`TableFree x OBLITERATUS`) and `imatrix` quantization forge scripts |

---

## License

MIT
