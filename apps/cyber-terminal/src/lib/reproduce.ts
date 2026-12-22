/**
 * Reproduce & Verify walkthrough data (`/verify#reproduce`, `/docs`, `/llms.txt`).
 *
 * Every figure here is read back from the frozen Mainnet ManifestPDAs. Keep UI copy free of
 * em dashes (enforced in `reproduce.test.ts`).
 */

export const PUBLIC_RPC = "https://api.mainnet-beta.solana.com";
export const MANIFEST_PROGRAM_ID = "AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe";
export const REPO_URL = "https://github.com/legend-2134/dauntless";

export const MAINNET_VM_PROOF = {
  programId: "wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J",
  programDataAccount: "Ervais7mbEsrrbTJXbRkBq7J3oqLmqJxGwfLsivjV1pQ",
  receiptPda: "E99jHcH1YAcfjiSpB8S1X4Y276bAheBDmYDScUnV6VKp",
  tensorIndexPda: "3yg2VGsehuun5gKEJix7gZRGhYyXXD2q4ffB6py5gLuS",
  argmaxTx:
    "3kwz3qzyqhY49gY2oTgKbgV9x6pyLZkxwLNGXpXte7mhCmzLMGrzsjzpLCza6TZWXyE3HLraH1yEknrNpKD5zHmo",
  elfBytes: 161_456,
  elfFlags: "sBPFv3 (0x3, CPU v3)",
  tilesVerified: 804_118,
  promptText: "Daunt",
  promptTokens: [29426, 3722],
  outputText: "less",
  outputToken: 1657,
  logitsSha256:
    "1412be6bd0915d1bc3ff5c0e987260af8e09ae318e0ec6ff0fa900125d8627bf",
  slotRange: "482,858,427..482,906,623 (Epoch 1117)",
  governanceNote:
    "ManifestPDAs are permanently frozen (frozen = 1). Deployed sBPFv3 programs currently retain deployer upgrade authority pending --final.",
} as const;

export const COMPUTE_COURT_STATUS = {
  mainnetProgramId: "7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL",
  programDataAccount: "5Lyi9MtGQdUaJa3JSTc2ngS6vBzwde5j7A2cbgg9HSAv",
  mainnetUpgradeTx:
    "53crxFwFurmxWJQCkskGQhcoaKJMwRTGvEv2T8A3qbhX53HBUGSvYhF3Cbi4FfMt7KTcYtn6Xi5Ry2r9hBZwpLvi",
  mainnetUpgradeSlot: 484_672_048,
  elfBytes: 56_880,
  elfSha256:
    "6bcc4516b84b147e4d277196affc97224368fa9ebc99881b5ec1271657767576",
  devnetProgramId: "1wn48q7SdKAdkhVbCQT2BYHfLS57uq6iqZP1hX8TKmm",
  devnetSmokeTx:
    "5v5kwvi9FSy9kw7jLt4v14eoLfyrQDpbKEB3ktNo3dodJM6LmnQscLmuQrPcBt6yFmZDVyddQXFVUWbdteEi14hX",
  genesisNodePubkey: "3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3",
  genesisBondPda: "CNzELakStHiqF8kRBdoLztJeS9ViaytmFmxwYZkP6G9",
  mainnetStatusLabel: "LIVE ON MAINNET (PARAMETERIZED V2)",
  branchUpgradeStatusLabel:
    "UPGRADED IN-PLACE AT SLOT 484,672,048 (ceil(log2(total_steps)) + 0x0D RENT REFUND)",
  supportedScales: [
    "6 rounds (64-step legacy trace)",
    "20 rounds (~660K-step single-token trace; proved live on Devnet)",
    "30 rounds (~660M-step 1,000-token trace with KV checkpoint)",
    "32-48 rounds (frontier multi-TB external-blob models via canonical weights_root)",
  ],
} as const;

export const SLOTS_PER_EPOCH = 432_000;
export const OLD_FAITHFUL_EPOCH = 1114;
export const OLD_FAITHFUL_CAR_URL = "https://files.old-faithful.net/1114/epoch-1114.car";
export const OLD_FAITHFUL_CAR_BYTES = 432_104_277_326;

export type ProofStatus = "verified" | "in_progress" | "anchor";

export interface ArkProof {
  key: "ark0001" | "ark0002" | "ark0003";
  label: string;
  modelId: number;
  model: string;
  manifestPda: string;
  freezeTx: string;
  totalChunks: number;
  startSlot: number;
  endSlot: number;
  blocks?: number;
  /** A slot in range known to contain ManifestProg chunk transactions. */
  sampleSlot?: number;
  archiveBytes: number;
  ggufBytes: number;
  sha256: string;
  merkleRoot: string;
  outFile: string;
  status: ProofStatus;
  statusLabel: string;
  statusNote: string;
}

export const ARK_PROOFS: ArkProof[] = [
  {
    key: "ark0002",
    label: "ARK #0002",
    modelId: 2,
    model: "RealVisXL V5.0 Lightning",
    manifestPda: "pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",
    freezeTx:
      "Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS",
    totalChunks: 641_121,
    startSlot: 481_440_115,
    endSlot: 481_492_349,
    blocks: 5_835,
    sampleSlot: 481_450_000,
    archiveBytes: 2_502_932_671,
    ggufBytes: 2_798_492_912,
    sha256: "36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e",
    merkleRoot: "0ce7b6a2dc15d2500860b49389de3758ebceaed27f853277f9e8343bf5584774",
    outFile: "ark0002-realvisxl-v5-lightning.gguf",
    status: "verified",
    statusLabel: "100% RECONSTRUCTED & VERIFIED",
    statusNote:
      "641,121 / 641,121 chunks pulled from Mainnet ledger history via getBlock (5,835 blocks), Merkle root matched, UNB1 unpacked, sha256sum matched, and keyless dauntless verify returned verified: true.",
  },
  {
    key: "ark0001",
    label: "ARK #0001",
    modelId: 1,
    model: "DAUNTLESS-35B",
    manifestPda: "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",
    freezeTx:
      "4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3",
    totalChunks: 5_235_387,
    startSlot: 481_302_900,
    endSlot: 481_332_862,
    blocks: 26_713,
    sampleSlot: 481_332_688,
    archiveBytes: 20_438_950_664,
    ggufBytes: 21_428_825_280,
    sha256: "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0",
    merkleRoot: "22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8",
    outFile: "dauntless-35b.gguf",
    status: "verified",
    statusLabel: "100% RECONSTRUCTED & VERIFIED",
    statusNote:
      "5,235,387 / 5,235,387 chunks reconstructed bit-for-bit from Mainnet ledger history, Merkle root matched, UNB1 unpacked, sha256sum matched 9f1f7cbb..., and keyless dauntless verify returned verified: true.",
  },
  {
    key: "ark0003",
    label: "ARK #0003",
    modelId: 3,
    model: "Kimi-K3.1-Pro (torrent integrity anchor)",
    manifestPda: "6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB",
    freezeTx:
      "3BTy1kyUc7krNKDq3fZK4aosRRAorrKWQcNztpcFu88Zi3Ea89cNrgdUkuFS4L6d99RamYtxQZESgUZcp4ecrNSo",
    totalChunks: 241,
    startSlot: 481_523_587,
    endSlot: 481_523_709,
    archiveBytes: 938_519,
    ggufBytes: 938_519,
    sha256: "cb19805cfd6e29ec8322acb26890b56f4503e7b73fa9befa3511fb3d6dcf72f6",
    merkleRoot: "f610aaf134b5e28fb024088a0ff58c353e9a8a1b67e8491f4ad09a7e0a89a8ff",
    outFile: "ark0003-kimi-k3.1-pro.torrent",
    status: "anchor",
    statusLabel: "TORRENT ANCHOR",
    statusNote:
      "Anchors the 938,519-byte .torrent (241 cleartext chunks). The gguf_sha256 field holds the .torrent SHA-256; the 1.56 TB weights move over BitTorrent and are checked piece by piece against it.",
  },
];

export function epochOfSlot(slot: number): number {
  return Math.floor(slot / SLOTS_PER_EPOCH);
}

export function formatBytes(n: number): string {
  if (n >= 1e12) return `${(n / 1e12).toFixed(2)} TB`;
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)} GB`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)} MB`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)} KB`;
  return `${n} B`;
}

export interface PipelineStep {
  n: string;
  title: string;
  where: string;
  plain: string;
  detail: string;
}

export const PIPELINE_STEPS: PipelineStep[] = [
  {
    n: "01",
    title: "Frozen ManifestPDA",
    where: "Consensus account state (permanent)",
    plain:
      "A tiny 144-byte record that every Solana validator keeps forever. Once frozen it can never change, so it is the fingerprint everything else is checked against.",
    detail:
      "frozen = 1 at byte 10, total_chunks, slot range, domain-separated SHA-256 Merkle root, canonical GGUF SHA-256, and the revealed ChaCha20 cloak_key. Read it with one keyless getAccountInfo call.",
  },
  {
    n: "02",
    title: "txv1 chunks in ledger history",
    where: "Ledger history (redundant availability)",
    plain:
      "The model itself was written into ordinary Solana transactions, 3,904 bytes at a time. Anyone who still has that history (an RPC, an archive file, a peer) can hand you the pieces.",
    detail:
      "Fetch with getBlock and maxSupportedTransactionVersion: 1 as a JSON integer, or stream Project Old Faithful epoch-1114.car (all three Arks sit inside epoch 1114). Each 0x00 instruction carries model_id, chunk_idx and the payload.",
  },
  {
    n: "03",
    title: "Merkle check, uncloak, unpack",
    where: "Your machine",
    plain:
      "Your computer checks every piece against the on-chain fingerprint, unlocks it with the published key, and reassembles the original model file. A single wrong byte fails the check.",
    detail:
      "Recompute the Merkle root over cloaked chunks and compare to the PDA, ChaCha20 decrypt (nonce = 8 zero bytes || chunk_idx LE), concatenate into UNB1, zstd -22 decompress each segment, then reverse the per-tensor byte-plane transpose to restore the exact GGUF.",
  },
  {
    n: "04",
    title: "sha256sum + dauntless verify",
    where: "Your machine + public RPC",
    plain:
      "Two independent checks: your operating system's own hash tool, and a one-line command that re-reads the frozen record from Solana and compares. Both must agree.",
    detail:
      "sha256sum the output file and compare to gguf_sha256, then run the keyless dauntless verify, which streams the file through SHA-256 and prints verified: true only on an exact match with the frozen PDA.",
  },
];

export const CMD_BUILD = `git clone ${REPO_URL} && cd dauntless
cargo build --release -p unbound-cli`;

export function decodeManifestCommand(pda: string): string {
  return `curl -s ${PUBLIC_RPC} -X POST -H 'Content-Type: application/json' \\
  -d '{"jsonrpc":"2.0","id":1,"method":"getAccountInfo","params":["${pda}",{"encoding":"base64"}]}' \\
  | python3 -c 'import sys,json,base64,struct
v=json.load(sys.stdin)["result"]["value"]
b=base64.b64decode(v["data"][0])
assert v["owner"]=="${MANIFEST_PROGRAM_ID}" and len(b)==144 and b[10]==1
print("model_id:",struct.unpack_from("<H",b,8)[0],"frozen:",b[10],"chunks:",struct.unpack_from("<I",b,12)[0])
print("slots:",struct.unpack_from("<QQ",b,24))
print("merkle_root:",b[40:72].hex())
print("gguf_sha256:",b[72:104].hex())
print("cloak_key:",b[104:136].hex())'`;
}

export function sampleBlockCommand(slot: number): string {
  return `curl -s ${PUBLIC_RPC} -X POST -H 'Content-Type: application/json' \\
  -d '{"jsonrpc":"2.0","id":1,"method":"getBlock","params":[${slot},{"encoding":"json","maxSupportedTransactionVersion":1,"transactionDetails":"full","rewards":false}]}' \\
  | python3 -c 'import sys,json
r=json.load(sys.stdin)["result"]
n=sum(1 for t in r["transactions"] if "${MANIFEST_PROGRAM_ID}" in t["transaction"]["message"]["accountKeys"])
print("slot ${slot}: txs:",len(r["transactions"]),"chunk txs to ManifestProg:",n)'`;
}

export function pullRpcCommand(ark: ArkProof): string {
  return `./target/release/dauntless pull --model ${ark.modelId} \\
  --rpc ${PUBLIC_RPC} \\
  --concurrency 4 \\
  --out ${ark.outFile}`;
}

export function pullCarCommand(ark: ArkProof): string {
  return `# ${formatBytes(OLD_FAITHFUL_CAR_BYTES)} file, resumable (server supports byte ranges)
curl -L -C - -o epoch-${OLD_FAITHFUL_EPOCH}.car ${OLD_FAITHFUL_CAR_URL}

./target/release/dauntless pull --manifest ${ark.manifestPda} \\
  --rpc ${PUBLIC_RPC} \\
  --car epoch-${OLD_FAITHFUL_EPOCH}.car \\
  --out ${ark.outFile}`;
}

export function verifyCommand(ark: ArkProof): string {
  return `sha256sum ${ark.outFile}
# expect ${ark.sha256}

./target/release/dauntless verify \\
  --manifest ${ark.manifestPda} \\
  --gguf ${ark.outFile}
# expect {"frozen":true,"gguf_sha256":"${ark.sha256}","manifest_pda":"${ark.manifestPda}","verified":true}`;
}

export const ARK0003_TORRENT_COMMAND = `curl -sO https://dauntless.rip/ark0003-kimi-k3.1-pro.torrent
sha256sum ark0003-kimi-k3.1-pro.torrent
# expect cb19805cfd6e29ec8322acb26890b56f4503e7b73fa9befa3511fb3d6dcf72f6

./target/release/dauntless verify \\
  --manifest 6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB \\
  --gguf ark0003-kimi-k3.1-pro.torrent
# expect "verified":true (the PDA's gguf_sha256 field anchors the .torrent bytes)`;

export interface SourceTradeoff {
  source: string;
  download: string;
  keys: string;
  bestFor: string;
  caveat: string;
}

export const ARK0001_SOURCE_TRADEOFFS: SourceTradeoff[] = [
  {
    source: "Target-slot RPC (getBlock)",
    download: "Only the 26,713 blocks in slots 481302900..481332862 that carry its 20.44 GB of chunks",
    keys: "None. The public mainnet-beta endpoint works; add more endpoints with repeated --rpc to go faster",
    bestFor: "Most people. Streams straight to disk with low RAM",
    caveat: "Public RPC is rate limited, so expect hours, not minutes. Old slots need an RPC that serves full history",
  },
  {
    source: "Old Faithful epoch-1114.car",
    download: "The whole epoch: 432,104,277,326 bytes (about 432 GB)",
    keys: "None. Plain HTTPS from files.old-faithful.net, resumable with byte ranges",
    bestFor: "Fully offline, RPC-independent proof, and archivists who want one file covering all three Arks",
    caveat: "20x more download than the model needs, and the .car path currently buffers chunks in RAM (budget about 64 GB for ARK #0001)",
  },
];
