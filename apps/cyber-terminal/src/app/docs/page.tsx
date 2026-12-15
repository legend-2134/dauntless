import type { Metadata } from "next";
import Link from "next/link";
import {
  ARK_PROOFS,
  OLD_FAITHFUL_CAR_BYTES,
  OLD_FAITHFUL_CAR_URL,
  type ProofStatus,
} from "@/lib/reproduce";

const STATUS_STYLE: Record<ProofStatus, string> = {
  verified: "border-[#00ff66] text-[#00ff66]",
  in_progress: "border-amber-400/70 text-amber-300",
  anchor: "border-cyan-400/70 text-cyan-300",
};

export const metadata: Metadata = {
  title: "DAUNTLESS // On-Chain Verification Docs",
  description:
    "Zero-trust Solana Mainnet verification guide for DAUNTLESS ARK #0001 (5,235,387 txv1 chunks, frozen ManifestPDA, on-chain BitNet inference, and Ed25519 receipts). Agent-readable spec at /llms.txt.",
};

const ADDRESSES = [
  {
    label: "Frozen ManifestPDA (ARK #0001)",
    value: "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",
    href: "https://solscan.io/account/56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",
    note: "144-byte immutable manifest: 5,235,387 chunks, Merkle root, GGUF SHA-256, ChaCha20 reveal key",
  },
  {
    label: "FinalizeManifest Freeze Tx (ARK #0001)",
    value: "4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3",
    href: "https://solscan.io/tx/4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3",
    note: "Exact Solana Mainnet slot freezing ARK #0001 and publishing the ChaCha20 reveal key",
  },
  {
    label: "Frozen ManifestPDA (ARK #0002 - RealVisXL V5.0 Lightning)",
    value: "pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",
    href: "https://solscan.io/account/pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",
    note: "144-byte immutable manifest (model_id = 2): 641,121 chunks (2.50 GB UNB1 / 2.80 GB Q4_K GGUF, FP16 VAE), slots 481440115..481492349, GGUF SHA-256 36e54413...62951e",
  },
  {
    label: "FinalizeManifest Freeze Tx (ARK #0002)",
    value: "Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS",
    href: "https://solscan.io/tx/Lg1GmdcQru6EKGrXYnoDkQ5Vedr9Q891TpuijvC2wZYrxBEUX19Spb8oar3hkzFZnD8HjfQyGwBDa1k3RhEfuJS",
    note: "Exact Solana Mainnet tx freezing ARK #0002 (uncensored image model) via hardened ManifestProg",
  },
  {
    label: "Frozen ManifestPDA (ARK #0003 - Kimi K3.1 Pro 1.56 TB Torrent)",
    value: "6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB",
    href: "https://solscan.io/account/6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB",
    note: "144-byte immutable manifest (model_id = 3): anchors 241 on-chain .torrent chunks (938,519B, SHA-256 cb19805c...72f6) covering all 112 files / 96 MXFP4 shards (1.5614 TB, 46,533 x 32MiB pieces, BitTorrent infohash 1d8d33053b6af171dae97a7fdcd72658366f62dd)",
  },
  {
    label: "FinalizeManifest Freeze Tx (ARK #0003)",
    value: "3BTy1kyUc7krNKDq3fZK4aosRRAorrKWQcNztpcFu88Zi3Ea89cNrgdUkuFS4L6d99RamYtxQZESgUZcp4ecrNSo",
    href: "https://solscan.io/tx/3BTy1kyUc7krNKDq3fZK4aosRRAorrKWQcNztpcFu88Zi3Ea89cNrgdUkuFS4L6d99RamYtxQZESgUZcp4ecrNSo",
    note: "Exact Solana Mainnet tx freezing ARK #0003 (Kimi K3.1 Pro 2.8T MoE) torrent integrity anchor (slots 481523587..481523709)",
  },
  {
    label: "ManifestProg (sBPFv3)",
    value: "AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe",
    href: "https://solscan.io/account/AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe",
    note: "Receives all 5,235,387 txv1 3,904B weight-chunk inscriptions (96 CU each)",
  },
  {
    label: "Sample Raw Weight Chunk Tx",
    value: "Rnmn7C9uZT4qPsZY5aTVnWS5jpMKryJrKQjQbd2BbvRKQsRGKPZ3czkPG1PVrWseU3c2Mbx7BdSvk7TFrcyy9aN",
    href: "https://solscan.io/tx/Rnmn7C9uZT4qPsZY5aTVnWS5jpMKryJrKQjQbd2BbvRKQsRGKPZ3czkPG1PVrWseU3c2Mbx7BdSvk7TFrcyy9aN",
    note: "Single live 96 CU txv1 calldata chunk on Solana Mainnet (slot 481332688)",
  },
  {
    label: "ReflexWeightsPDA (264K BitNet)",
    value: "22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG",
    href: "https://solscan.io/account/22jF5mnsNKM5GL4kysxQ9ydq7fzPjRhCBRMSUmUGmGwG",
    note: "18 txv1 chunks of ternary neural weights stored directly inside Solana account state",
  },
  {
    label: "On-Chain InferSync Proof Tx",
    value: "4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27",
    href: "https://solscan.io/tx/4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27",
    note: "Live sBPFv3 ternary BitNet forward pass inside a Mainnet validator (227,770 CUs)",
  },
  {
    label: "OracleEnclavePDA (50/50 BurnVault)",
    value: "E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A",
    href: "https://solscan.io/account/E49FM3AvobXjFZDEvA5MZu6LcvV4BEk5s56EuojiGe8A",
    note: "Async CPI oracle enclave with native Ed25519 precompile verification",
  },
  {
    label: "Deployer Wallet (27.33 SOL L1 Spend)",
    value: "95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5",
    href: "https://solscan.io/account/95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5",
    note: "32 SOL funded -> 256 HD wallets -> 4.6667 SOL swept back = 27.33 SOL burned in L1 base fees",
  },
  {
    label: "Node Attestation Ed25519 Pubkey",
    value: "E5e8MAYLeWucnECAZXysRNCc9NSKdEFeDu6BLxnxLR6d",
    href: "https://api.dauntless.rip/v1/health",
    note: "Signs every 168-byte UNBOUND_RCPT_V1 chat receipt bound to the frozen ManifestPDA",
  },
];

const MANIFEST_FIELDS = [
  { offset: "0..8", len: "8 B", name: "discriminator", val: "Opaque 8-byte tag" },
  { offset: "8..10", len: "2 B", name: "model_id (u16 LE)", val: "1" },
  { offset: "10..11", len: "1 B", name: "frozen (u8)", val: "1 (immutable)" },
  { offset: "11..12", len: "1 B", name: "bump (u8)", val: "Canonical PDA bump" },
  { offset: "12..16", len: "4 B", name: "total_chunks (u32 LE)", val: "5,235,387" },
  { offset: "16..24", len: "8 B", name: "archive_bytes (u64 LE)", val: "20,438,950,664" },
  { offset: "24..40", len: "16 B", name: "start_slot / end_slot", val: "481302900 .. 481332862" },
  {
    offset: "40..72",
    len: "32 B",
    name: "merkle_root",
    val: "22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8",
  },
  {
    offset: "72..104",
    len: "32 B",
    name: "gguf_sha256",
    val: "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0",
  },
  {
    offset: "104..136",
    len: "32 B",
    name: "cloak_key (ChaCha20)",
    val: "5f07db4deb7d78844565238e60df8545dc895fdbdc5a7814b0454aca1110a4d9",
  },
  { offset: "136..144", len: "8 B", name: "reserved", val: "0x0000000000000000" },
];

const CMD_DECODE_MANIFEST = `curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \\
  -d '{"jsonrpc":"2.0","id":1,"method":"getAccountInfo","params":["56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",{"encoding":"base64"}]}' \\
  | python3 -c 'import sys,json,base64,struct
v=json.load(sys.stdin)["result"]["value"]
b=base64.b64decode(v["data"][0])
assert v["owner"]=="AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe" and len(b)==144 and b[10]==1
print("frozen:",b[10],"chunks:",struct.unpack_from("<I",b,12)[0],"archive_bytes:",struct.unpack_from("<Q",b,16)[0],"slots:",struct.unpack_from("<QQ",b,24))
print("merkle_root:",b[40:72].hex())
print("gguf_sha256:",b[72:104].hex())
print("cloak_key:",b[104:136].hex())'`;

const CMD_INSPECT_CHUNK = `curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \\
  -d '{"jsonrpc":"2.0","id":1,"method":"getTransaction","params":["Rnmn7C9uZT4qPsZY5aTVnWS5jpMKryJrKQjQbd2BbvRKQsRGKPZ3czkPG1PVrWseU3c2Mbx7BdSvk7TFrcyy9aN",{"encoding":"jsonParsed","maxSupportedTransactionVersion":1}]}' \\
  | python3 -c 'import sys,json
r=json.load(sys.stdin)["result"]
print("slot:",r["slot"],"err:",r["meta"]["err"],"CUs:",r["meta"]["computeUnitsConsumed"],"fee:",r["meta"]["fee"])'`;

const CMD_INSPECT_BITNET = `curl -s https://api.mainnet-beta.solana.com -X POST -H 'Content-Type: application/json' \\
  -d '{"jsonrpc":"2.0","id":1,"method":"getTransaction","params":["4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27",{"encoding":"json","maxSupportedTransactionVersion":1}]}' \\
  | python3 -c 'import sys,json
r=json.load(sys.stdin)["result"]
print("slot:",r["slot"],"err:",r["meta"]["err"],"CUs:",r["meta"]["computeUnitsConsumed"],"returnData:",r["meta"].get("returnData"))'`;

const CMD_HEALTH = `curl -s https://api.dauntless.rip/v1/health | python3 -m json.tool`;

export default function DocsPage() {
  return (
    <main className="mx-auto min-h-screen max-w-4xl px-6 py-10 font-mono text-xs break-words text-[#e4ebf1]">
      <div className="mb-8 flex flex-wrap items-center justify-between gap-4 border-b border-[#1e2630] pb-4">
        <span className="font-bold tracking-widest text-[#00ff66]">
          DAUNTLESS // ZERO-TRUST VERIFICATION DOCS
        </span>
        <div className="flex flex-wrap gap-4 text-[11px]">
          <Link href="/" className="text-[#7f8d9c] hover:text-[#00ff66]">
            HOME
          </Link>
          <a
            href="/proof"
            className="text-emerald-300 hover:underline"
          >
            VISUAL PROOF
          </a>
          <Link href="/verify#reproduce" className="font-bold text-[#00ff66] hover:underline">
            REPRODUCE &amp; VERIFY
          </Link>
          <a
            href="/llms.txt"
            className="text-cyan-300 hover:underline"
          >
            RAW /llms.txt
          </a>
          <a
            href="https://github.com/legend-2134/dauntless"
            target="_blank"
            rel="noreferrer"
            className="text-[#7f8d9c] hover:text-[#00ff66]"
          >
            GITHUB
          </a>
          <Link href="/verify#receipt-verifier" className="text-[#7f8d9c] hover:text-[#00ff66]">
            RECEIPT VERIFIER
          </Link>
          <Link href="/onchain" className="text-[#7f8d9c] hover:text-[#00ff66]">
            ON-CHAIN TELEMETRY
          </Link>
          <Link href="/terminal" className="text-[#00ff66] hover:underline">
            TERMINAL →
          </Link>
        </div>
      </div>

      {/* Agent-first callout */}
      <section className="mb-8 rounded border border-cyan-500/40 bg-cyan-950/20 p-5">
        <div className="mb-2 text-[11px] font-bold tracking-widest text-cyan-300">
          FOR AI AGENTS &amp; AUTOMATED AUDITORS
        </div>
        <p className="mb-3 leading-relaxed text-[#c6d3df]">
          Point any AI agent directly at{" "}
          <a
            href="/llms.txt"
            className="font-bold text-[#00ff66] underline"
          >
            https://dauntless.rip/llms.txt
          </a>
          . It serves a plain-text Markdown specification with every live Solana
          Mainnet address, exact binary offsets, and zero-API-key RPC commands
          so an agent can independently audit the entire 21.43 GB inscription in
          seconds.
        </p>
        <pre className="overflow-x-auto rounded border border-[#1e2630] bg-[#070a0f] p-3 text-[11px] text-[#00ff66]">
          curl -s https://dauntless.rip/llms.txt
        </pre>
      </section>

      {/* Reproduce & Verify entry */}
      <section className="mb-8 rounded border border-[#00ff66]/40 bg-[#00ff66]/[0.04] p-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
          <div className="text-[11px] font-bold tracking-widest text-[#00ff66]">
            REPRODUCE &amp; VERIFY IT YOURSELF (ZERO RPC API KEYS)
          </div>
          <Link
            href="/verify#reproduce"
            className="border border-[#00ff66] bg-[#00ff66] px-3 py-1 text-[10px] font-bold tracking-widest text-black hover:bg-[#00ff66]/90"
          >
            OPEN THE VISUAL WALKTHROUGH →
          </Link>
        </div>
        <p className="mb-3 leading-relaxed text-[#c6d3df]">
          Frozen ManifestPDA → txv1 chunks from ledger history (keyless <code className="text-white">getBlock</code>{" "}
          or{" "}
          <a href={OLD_FAITHFUL_CAR_URL} className="text-cyan-300 underline">
            Old Faithful epoch-1114.car
          </a>
          , {OLD_FAITHFUL_CAR_BYTES.toLocaleString()} bytes) → Merkle check, ChaCha20 uncloak, UNB1
          unpack → <code className="text-white">sha256sum</code> + keyless{" "}
          <code className="text-white">dauntless verify</code>. Each step has copy-paste commands and an
          in-browser ManifestPDA check.
        </p>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          {ARK_PROOFS.map((ark) => (
            <Link
              key={ark.key}
              href="/verify#reproduce"
              className="block border border-[#1e2630] bg-[#070a0f] p-3 hover:border-[#00ff66]/60"
            >
              <div className="font-bold text-white">{ark.label}</div>
              <div className="text-[10px] text-[#7f8d9c]">{ark.model}</div>
              <div
                className={`mt-2 inline-block border px-1.5 py-0.5 text-[9px] font-bold tracking-widest ${STATUS_STYLE[ark.status]}`}
              >
                {ark.statusLabel}
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* Truth Model */}
      <section className="mb-10 rounded border border-emerald-500/30 bg-[#0b0f14] p-5">
        <h2 className="mb-2 text-sm font-bold tracking-widest text-[#00ff66]">
          0. ARCHITECTURE TRUTH MODEL: PERMANENT INTEGRITY ANCHOR, REDUNDANT AVAILABILITY
        </h2>
        <div className="space-y-2.5 leading-relaxed text-[#c6d3df]">
          <p>
            <strong className="text-white">Consensus Account State (Permanent):</strong>{" "}
            <code className="text-cyan-300">ManifestPDA</code> (144 bytes, frozen),{" "}
            <code className="text-cyan-300">ReflexWeightsPDA</code> (67,776 bytes, 18 txv1 chunks, 264K ternary BitNet), and{" "}
            <code className="text-cyan-300">OracleEnclavePDA</code> live in rent-exempt Solana validator account state.
          </p>
          <p>
            <strong className="text-white">Ledger History (Redundant Availability, Not Consensus Rent):</strong>{" "}
            All <strong className="text-white">5,235,387</strong> weight chunks (20,438,950,664 bytes{" "}
            <code className="text-white">UNB1</code> <code className="text-white">zstd -22</code>, slots{" "}
            <code className="text-white">481302900..481332862</code>) live in Solana ledger history as{" "}
            <code className="text-white">txv1</code> calldata. Validators prune old ledger history on a rolling window; long-term chunk availability comes from archival RPCs / Bigtable, Project Old Faithful{" "}
            <code className="text-white">.car</code> archives, peer seeders, and torrents, while every byte is cryptographically anchored to the permanent on-chain Merkle root and canonical GGUF SHA-256.
          </p>
          <p>
            <strong className="text-white">Multi-Terabyte Torrent Anchoring (ARK #0003 - Kimi K3.1 Pro 1.56 TB):</strong>{" "}
            Instead of burning thousands of SOL inscribing 1.56 TB of raw chunks directly in calldata,{" "}
            <code className="text-cyan-300">ARK #0003</code> inscribes the complete{" "}
            <code className="text-white">938,519</code>-byte{" "}
            <code className="text-white">.torrent</code> file (all 46,533 x 32 MiB piece hashes + 112 file paths/sizes + BEP-19 Hugging Face webseed) across{" "}
            <code className="text-white">241</code> cleartext <code className="text-white">txv1</code> chunks and freezes its SHA-256 + Merkle root inside consensus{" "}
            <code className="text-cyan-300">ManifestPDA 6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB</code>. Download{" "}
            <a href="/ark0003-kimi-k3.1-pro.torrent" className="text-[#00ff66] underline">
              /ark0003-kimi-k3.1-pro.torrent
            </a>{" "}
            and{" "}
            <a href="/ARK0003-SHA256SUMS.txt" className="text-cyan-300 underline">
              /ARK0003-SHA256SUMS.txt
            </a>{" "}
            and verify every byte against Solana Mainnet.
          </p>
          <p>
            <strong className="text-white">Pull Reality &amp; Upgrade Status:</strong>{" "}
            Decoding <code className="text-white">ManifestPDA</code> is keyless and instant on public RPC. Full reconstruction walks the 26,713 blocks in the ARK #0001 slot range with keyless{" "}
            <code className="text-white">getBlock</code> (public RPC works, rate limited; add endpoints to go faster) or streams the offline Old Faithful{" "}
            <code className="text-white">epoch-1114.car</code>. ARK #0002 has been rebuilt this way end to end. All 3 <code className="text-white">sBPFv3</code> programs were hardened and upgraded in slots{" "}
            <code className="text-white">481468388..481468566</code>; deployer upgrade authority remains active (not yet burned with <code className="text-white">--final</code>).
          </p>
        </div>
      </section>

      {/* Live Mainnet Addresses */}
      <section className="mb-10">
        <h1 className="mb-3 text-sm font-bold tracking-widest text-white">
          1. VERIFIED SOLANA MAINNET ADDRESSES (ARK #0001)
        </h1>
        <p className="mb-4 leading-relaxed text-[#94a3b8]">
          The entire 21.43 GB <code className="text-white">DAUNTLESS-35B</code>{" "}
          model (<code className="text-white">Qwen4-35B-A3B</code> TableFree x
          OBLITERATUS, custom imatrix Q4_K_M) is cryptographically anchored in consensus state and inscribed across{" "}
          <strong className="text-white">5,235,387</strong> ChaCha20-cloaked{" "}
          <code className="text-white">txv1</code> chunks in Solana Mainnet
          slots <code className="text-white">481302900..481332862</code>.
        </p>
        <div className="divide-y divide-[#1e2630] rounded border border-[#1e2630] bg-[#0b0f14]">
          {ADDRESSES.map((item) => (
            <div key={item.label} className="p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-bold text-white">{item.label}</span>
                <a
                  href={item.href}
                  target="_blank"
                  rel="noreferrer"
                  className="text-[11px] text-[#00ff66] hover:underline"
                >
                  VERIFY ON EXPLORER ↗
                </a>
              </div>
              <div className="mt-1 break-all font-mono text-[11px] text-cyan-300">
                {item.value}
              </div>
              <div className="mt-1 text-[11px] text-[#7f8d9c]">{item.note}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Terminal Commands */}
      <section className="mb-10 space-y-6">
        <h2 className="text-sm font-bold tracking-widest text-white">
          2. ZERO-TRUST VERIFICATION COMMANDS (NO API KEY NEEDED)
        </h2>

        <div>
          <div className="mb-1.5 font-bold text-[#00ff66]">
            Check A: Decode the Frozen 144-Byte ManifestPDA Direct From Solana Mainnet
          </div>
          <pre className="overflow-x-auto rounded border border-[#1e2630] bg-[#070a0f] p-3.5 text-[11px] leading-relaxed text-[#d7e2ec]">
            {CMD_DECODE_MANIFEST}
          </pre>
        </div>

        <div>
          <div className="mb-1.5 font-bold text-[#00ff66]">
            Check B: Inspect a Live 96 CU txv1 Weight-Chunk Transaction
          </div>
          <pre className="overflow-x-auto rounded border border-[#1e2630] bg-[#070a0f] p-3.5 text-[11px] leading-relaxed text-[#d7e2ec]">
            {CMD_INSPECT_CHUNK}
          </pre>
        </div>

        <div>
          <div className="mb-1.5 font-bold text-[#00ff66]">
            Check C: Verify On-Chain sBPFv3 BitNet Neural Inference (227,770 CUs)
          </div>
          <pre className="overflow-x-auto rounded border border-[#1e2630] bg-[#070a0f] p-3.5 text-[11px] leading-relaxed text-[#d7e2ec]">
            {CMD_INSPECT_BITNET}
          </pre>
        </div>

        <div>
          <div className="mb-1.5 font-bold text-[#00ff66]">
            Check D: Verify Boot-Attested Node Health (SHA-256 Locked to Frozen PDA)
          </div>
          <pre className="overflow-x-auto rounded border border-[#1e2630] bg-[#070a0f] p-3.5 text-[11px] leading-relaxed text-[#d7e2ec]">
            {CMD_HEALTH}
          </pre>
        </div>
      </section>

      {/* 144-byte Binary Layout */}
      <section className="mb-10">
        <h2 className="mb-3 text-sm font-bold tracking-widest text-white">
          3. FROZEN 144-BYTE MANIFEST BINARY LAYOUT
        </h2>
        <div className="overflow-x-auto rounded border border-[#1e2630] bg-[#0b0f14]">
          <table className="w-full text-left text-[11px]">
            <thead className="border-b border-[#1e2630] text-[#7f8d9c]">
              <tr>
                <th className="px-3 py-2">OFFSET</th>
                <th className="px-3 py-2">LEN</th>
                <th className="px-3 py-2">FIELD</th>
                <th className="px-3 py-2">MAINNET VALUE</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1e2630]/60">
              {MANIFEST_FIELDS.map((f) => (
                <tr key={f.offset}>
                  <td className="whitespace-nowrap px-3 py-2 text-[#7f8d9c]">
                    {f.offset}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-[#7f8d9c]">
                    {f.len}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 font-bold text-white">
                    {f.name}
                  </td>
                  <td className="break-all px-3 py-2 text-cyan-300">{f.val}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Reconstruction Protocol */}
      <section className="mb-8 rounded border border-[#1e2630] bg-[#0b0f14] p-5">
        <h2 className="mb-2 text-sm font-bold tracking-widest text-white">
          4. TRUSTLESS WEIGHT RECONSTRUCTION PROTOCOL
        </h2>
        <p className="mb-3 leading-relaxed text-[#94a3b8]">
          ARK #0001 shown. The same five steps rebuilt ARK #0002 end to end (641,121 / 641,121 chunks,
          SHA-256 36e54413...62951e). Step-by-step commands for every Ark:{" "}
          <Link href="/verify#reproduce" className="text-[#00ff66] underline">
            /verify#reproduce
          </Link>
          .
        </p>
        <ol className="list-decimal space-y-2 pl-5 leading-relaxed text-[#c6d3df]">
          <li>
            Read <code className="text-white">56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66</code>{" "}
            from Solana Mainnet to get{" "}
            <code className="text-white">total_chunks=5235387</code>, slot span{" "}
            <code className="text-white">481302900..481332862</code>,{" "}
            <code className="text-white">merkle_root</code>,{" "}
            <code className="text-white">gguf_sha256</code>, and{" "}
            <code className="text-white">cloak_key</code>.
          </li>
          <li>
            Pull all <code className="text-white">0x00</code> chunk instructions
            targeting <code className="text-white">AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe</code>{" "}
            across slots <code className="text-white">481302900..481332862</code>{" "}
            (26,713 blocks) with <code className="text-white">getBlock</code> and{" "}
            <code className="text-white">maxSupportedTransactionVersion: 1</code> as a JSON integer (keyless
            public RPC works, rate limited), or offline from Project Old Faithful{" "}
            <code className="break-all text-white">{OLD_FAITHFUL_CAR_URL}</code> (whole epoch, about 432 GB).
          </li>
          <li>
            Verify the domain-separated SHA-256 Merkle root over all 5,235,387
            cloaked chunks equals{" "}
            <code className="break-all text-cyan-300">
              22bace2389578ff96291d87964c37bc1795bbfe6d29401d77c6a36174cd684b8
            </code>
            .
          </li>
          <li>
            Decrypt each chunk with RFC 8439 ChaCha20 using{" "}
            <code className="text-white">cloak_key</code> and nonce{" "}
            <code className="text-white">
              [0,0,0,0,0,0,0,0, chunk_idx_le(4B)]
            </code>
            , concatenate into <code className="text-white">archive.unb1</code>{" "}
            (20,438,950,664 bytes), decompress all 1,279{" "}
            <code className="text-white">zstd -22</code> frames, and reverse the per-tensor byte-plane
            transpose recorded in UNB1 Segment 0.
          </li>
          <li>
            Verify <code className="text-white">sha256sum dauntless.gguf</code>{" "}
            equals{" "}
            <code className="break-all text-[#00ff66]">
              9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0
            </code>
            , then run{" "}
            <code className="text-white">
              dauntless verify --manifest 56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66 --gguf dauntless.gguf
            </code>{" "}
            (keyless) and expect <code className="text-white">&quot;verified&quot;:true</code>.
          </li>
        </ol>
      </section>
    </main>
  );
}
