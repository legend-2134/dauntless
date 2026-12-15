"use client";

import { useState } from "react";
import {
  ARK0001_SOURCE_TRADEOFFS,
  ARK0003_TORRENT_COMMAND,
  ARK_PROOFS,
  CMD_BUILD,
  MANIFEST_PROGRAM_ID,
  OLD_FAITHFUL_CAR_BYTES,
  OLD_FAITHFUL_CAR_URL,
  PIPELINE_STEPS,
  PUBLIC_RPC,
  decodeManifestCommand,
  formatBytes,
  pullCarCommand,
  pullRpcCommand,
  sampleBlockCommand,
  verifyCommand,
  type ArkProof,
  type ProofStatus,
} from "@/lib/reproduce";

const STATUS_STYLE: Record<ProofStatus, string> = {
  verified: "border-[#00ff66] bg-[#00ff66]/10 text-[#00ff66]",
  in_progress: "border-amber-400/70 bg-amber-400/10 text-amber-300",
  anchor: "border-cyan-400/70 bg-cyan-400/10 text-cyan-300",
};

const STEP_ACCENT = [
  "border-emerald-400/50 text-emerald-300",
  "border-cyan-400/50 text-cyan-300",
  "border-[#e4ebf1]/30 text-[#e4ebf1]",
  "border-[#00ff66]/60 text-[#00ff66]",
];

function StatusBadge({ ark }: { ark: ArkProof }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 border px-2 py-0.5 text-[10px] font-bold tracking-widest ${STATUS_STYLE[ark.status]}`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full bg-current ${ark.status === "in_progress" ? "animate-pulse" : ""}`}
      />
      {ark.statusLabel}
    </span>
  );
}

function CommandBlock({ title, cmd }: { title: string; cmd: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      setCopied(false);
    }
  }
  return (
    <div className="min-w-0">
      <div className="mb-1 flex items-center justify-between gap-2">
        <span className="font-bold text-[#00ff66]">{title}</span>
        <button
          type="button"
          onClick={copy}
          className="shrink-0 border border-[#1e2630] px-2 py-0.5 text-[10px] tracking-widest text-[#7f8d9c] hover:border-[#00ff66] hover:text-[#00ff66]"
        >
          {copied ? "COPIED" : "COPY"}
        </button>
      </div>
      <pre className="overflow-x-auto border border-[#1e2630] bg-[#070a0f] p-3 text-[11px] leading-relaxed text-[#d7e2ec]">
        {cmd}
      </pre>
    </div>
  );
}

interface DecodedManifest {
  owner: string;
  modelId: number;
  frozen: number;
  totalChunks: number;
  startSlot: number;
  endSlot: number;
  merkleRoot: string;
  ggufSha256: string;
  cloakKey: string;
}

function hex(bytes: Uint8Array): string {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchManifest(pda: string): Promise<DecodedManifest> {
  const res = await fetch(PUBLIC_RPC, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "getAccountInfo",
      params: [pda, { encoding: "base64" }],
    }),
  });
  const json = await res.json();
  const value = json?.result?.value;
  if (!value) throw new Error(json?.error?.message ?? "account not found");
  const bin = atob(value.data[0]);
  const b = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  if (b.length !== 144) throw new Error(`expected 144 bytes, got ${b.length}`);
  const dv = new DataView(b.buffer);
  return {
    owner: value.owner,
    modelId: dv.getUint16(8, true),
    frozen: b[10],
    totalChunks: dv.getUint32(12, true),
    startSlot: Number(dv.getBigUint64(24, true)),
    endSlot: Number(dv.getBigUint64(32, true)),
    merkleRoot: hex(b.slice(40, 72)),
    ggufSha256: hex(b.slice(72, 104)),
    cloakKey: hex(b.slice(104, 136)),
  };
}

function LiveManifestCheck({ ark }: { ark: ArkProof }) {
  const [state, setState] = useState<
    | { kind: "idle" }
    | { kind: "loading" }
    | { kind: "done"; m: DecodedManifest }
    | { kind: "error"; msg: string }
  >({ kind: "idle" });

  async function run() {
    setState({ kind: "loading" });
    try {
      setState({ kind: "done", m: await fetchManifest(ark.manifestPda) });
    } catch (err) {
      setState({ kind: "error", msg: err instanceof Error ? err.message : "request failed" });
    }
  }

  const rows =
    state.kind === "done"
      ? [
          { k: "owner", v: state.m.owner, ok: state.m.owner === MANIFEST_PROGRAM_ID },
          { k: "frozen", v: String(state.m.frozen), ok: state.m.frozen === 1 },
          { k: "model_id", v: String(state.m.modelId), ok: state.m.modelId === ark.modelId },
          {
            k: "total_chunks",
            v: state.m.totalChunks.toLocaleString(),
            ok: state.m.totalChunks === ark.totalChunks,
          },
          {
            k: "slots",
            v: `${state.m.startSlot}..${state.m.endSlot}`,
            ok: state.m.startSlot === ark.startSlot && state.m.endSlot === ark.endSlot,
          },
          { k: "merkle_root", v: state.m.merkleRoot, ok: state.m.merkleRoot === ark.merkleRoot },
          { k: "gguf_sha256", v: state.m.ggufSha256, ok: state.m.ggufSha256 === ark.sha256 },
          { k: "cloak_key", v: state.m.cloakKey, ok: true },
        ]
      : [];
  const allOk = rows.length > 0 && rows.every((r) => r.ok);

  return (
    <div className="border border-[#1e2630] bg-[#0b0d10] p-4 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="font-bold tracking-widest text-[#e4ebf1]">
            TRY STEP 01 RIGHT NOW, IN THIS BROWSER
          </div>
          <div className="mt-1 text-[11px] text-[#7f8d9c]">
            One keyless getAccountInfo call to public Solana RPC. Nothing from dauntless.rip is
            trusted: the page only decodes the 144 bytes Solana returns.
          </div>
        </div>
        <button
          type="button"
          onClick={run}
          disabled={state.kind === "loading"}
          className="border border-[#00ff66] bg-[#00ff66] px-4 py-2 font-bold tracking-widest text-black hover:bg-[#00ff66]/90 disabled:opacity-60"
        >
          {state.kind === "loading" ? "READING MAINNET..." : `READ ${ark.label} PDA`}
        </button>
      </div>

      {state.kind === "error" && (
        <div className="mt-3 border border-[#ff3b5c] bg-[#ff3b5c]/10 p-3 text-[#ff3b5c]">
          RPC ERROR: {state.msg}. Public RPC can rate limit browsers; the curl command below does
          the same check from a terminal.
        </div>
      )}

      {state.kind === "done" && (
        <div className="mt-3 min-w-0">
          <div
            className={`mb-2 font-bold tracking-widest ${allOk ? "text-[#00ff66]" : "text-[#ff3b5c]"}`}
          >
            {allOk
              ? "MATCH // FROZEN ON MAINNET, EVERY FIELD EQUALS THE PUBLISHED VALUE"
              : "MISMATCH // A FIELD DIFFERS FROM THE PUBLISHED VALUE"}
          </div>
          <div className="divide-y divide-[#151c24] border border-[#1e2630]">
            {rows.map((r) => (
              <div key={r.k} className="grid grid-cols-[110px_1fr_20px] gap-2 p-2 text-[11px]">
                <span className="text-[#7f8d9c]">{r.k}</span>
                <span className="break-all text-cyan-300">{r.v}</span>
                <span className={r.ok ? "text-[#00ff66]" : "text-[#ff3b5c]"}>
                  {r.ok ? "✓" : "✗"}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function Figure({ k, v, href }: { k: string; v: string; href?: string }) {
  return (
    <div className="min-w-0 border border-[#1e2630] bg-[#0b0d10] p-2.5">
      <div className="text-[10px] tracking-widest text-[#7f8d9c]">{k}</div>
      {href ? (
        <a
          href={href}
          target="_blank"
          rel="noreferrer"
          className="mt-0.5 block break-all text-cyan-300 hover:text-[#00ff66] hover:underline"
        >
          {v} ↗
        </a>
      ) : (
        <div className="mt-0.5 break-all text-[#e4ebf1]">{v}</div>
      )}
    </div>
  );
}

function ArkPanel({ ark }: { ark: ArkProof }) {
  const [source, setSource] = useState<"rpc" | "car">("rpc");
  const isTorrent = ark.status === "anchor";

  return (
    <div className="space-y-5 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-sm font-bold text-white">
            {ark.label} <span className="text-[#7f8d9c]">model_id = {ark.modelId}</span>
          </div>
          <div className="text-[11px] text-[#7f8d9c]">{ark.model}</div>
        </div>
        <StatusBadge ark={ark} />
      </div>
      <p className="leading-relaxed text-[#c6d3df]">{ark.statusNote}</p>

      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <Figure
          k="FROZEN MANIFESTPDA"
          v={ark.manifestPda}
          href={`https://solscan.io/account/${ark.manifestPda}`}
        />
        <Figure k="FREEZE TX" v={ark.freezeTx} href={`https://solscan.io/tx/${ark.freezeTx}`} />
        <Figure
          k="CHUNKS"
          v={`${ark.totalChunks.toLocaleString()} / ${ark.totalChunks.toLocaleString()}${isTorrent ? " (cleartext)" : ""}`}
        />
        <Figure
          k="SLOTS"
          v={`${ark.startSlot}..${ark.endSlot}${ark.blocks ? ` (${ark.blocks.toLocaleString()} blocks)` : ""}`}
        />
        <Figure
          k={isTorrent ? ".TORRENT SIZE" : "GGUF SIZE"}
          v={`${ark.ggufBytes.toLocaleString()} bytes (${formatBytes(ark.ggufBytes)})`}
        />
        <Figure k={isTorrent ? ".TORRENT SHA-256" : "GGUF SHA-256"} v={ark.sha256} />
      </div>

      <LiveManifestCheck ark={ark} />

      <div className="space-y-4">
        {!isTorrent && <CommandBlock title="0. Build the CLI (Rust, once)" cmd={CMD_BUILD} />}
        <CommandBlock
          title="1. Decode the frozen ManifestPDA (curl + python3)"
          cmd={decodeManifestCommand(ark.manifestPda)}
        />
        {ark.sampleSlot !== undefined && (
          <CommandBlock
            title="2. Spot-check one block of chunks in ledger history (getBlock, txv1)"
            cmd={sampleBlockCommand(ark.sampleSlot)}
          />
        )}

        {isTorrent ? (
          <CommandBlock
            title="2. Check the anchored .torrent (sha256sum + keyless dauntless verify)"
            cmd={`${CMD_BUILD}\n\n${ARK0003_TORRENT_COMMAND}`}
          />
        ) : (
          <>
            {ark.key === "ark0001" && (
              <div className="min-w-0">
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <span className="font-bold text-[#00ff66]">3. Pick a chunk source</span>
                  {(["rpc", "car"] as const).map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSource(s)}
                      className={`border px-2.5 py-1 text-[10px] tracking-widest ${
                        source === s
                          ? "border-[#00ff66] bg-[#00ff66]/15 text-[#00ff66]"
                          : "border-[#1e2630] text-[#7f8d9c] hover:text-white"
                      }`}
                    >
                      {s === "rpc" ? "TARGET-SLOT RPC" : "OLD FAITHFUL .CAR"}
                    </button>
                  ))}
                </div>
                <div className="overflow-x-auto border border-[#1e2630] bg-[#0b0d10]">
                  <table className="w-full min-w-[640px] border-collapse text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-[#1e2630] text-[#7f8d9c]">
                        <th className="p-2.5">SOURCE</th>
                        <th className="p-2.5">DOWNLOAD</th>
                        <th className="p-2.5">KEYS</th>
                        <th className="p-2.5">BEST FOR</th>
                        <th className="p-2.5">CAVEAT</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#151c24]">
                      {ARK0001_SOURCE_TRADEOFFS.map((t, i) => (
                        <tr
                          key={t.source}
                          className={
                            (i === 0 && source === "rpc") || (i === 1 && source === "car")
                              ? "bg-[#00ff66]/[0.06]"
                              : ""
                          }
                        >
                          <td className="p-2.5 font-bold text-[#e4ebf1]">{t.source}</td>
                          <td className="p-2.5 text-[#c6d3df]">{t.download}</td>
                          <td className="p-2.5 text-[#c6d3df]">{t.keys}</td>
                          <td className="p-2.5 text-[#c6d3df]">{t.bestFor}</td>
                          <td className="p-2.5 text-[#7f8d9c]">{t.caveat}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
            <CommandBlock
              title={
                source === "car" && ark.key === "ark0001"
                  ? `3. Pull from Old Faithful epoch-1114.car (${formatBytes(OLD_FAITHFUL_CAR_BYTES)})`
                  : "3. Pull, Merkle-check, uncloak and unpack (keyless public RPC)"
              }
              cmd={source === "car" && ark.key === "ark0001" ? pullCarCommand(ark) : pullRpcCommand(ark)}
            />
            <CommandBlock title="4. Verify locally (sha256sum + keyless dauntless verify)" cmd={verifyCommand(ark)} />
          </>
        )}
      </div>
    </div>
  );
}

export function ReproduceWalkthrough() {
  const [mode, setMode] = useState<"plain" | "technical">("plain");
  const [activeKey, setActiveKey] = useState<ArkProof["key"]>("ark0002");
  const active = ARK_PROOFS.find((a) => a.key === activeKey) ?? ARK_PROOFS[0];

  return (
    <section id="reproduce" className="scroll-mt-6 space-y-8 text-xs min-w-0">
      <div>
        <h1 className="text-base font-bold tracking-widest text-[#00ff66]">
          REPRODUCE &amp; VERIFY // ZERO RPC API KEYS
        </h1>
        <p className="mt-2 max-w-3xl leading-relaxed text-[#c6d3df]">
          Rebuild a DAUNTLESS model file from Solana yourself and prove it is bit-for-bit the one
          frozen on Mainnet. You do not need to trust this website, an API provider, or us: every
          step below runs against public infrastructure and ends in a hash you compute.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="border border-emerald-500/40 bg-emerald-950/20 p-4">
          <div className="font-bold tracking-widest text-emerald-300">PERMANENT INTEGRITY ANCHOR</div>
          <p className="mt-1.5 leading-relaxed text-[#c6d3df]">
            Consensus account state. The frozen 144-byte ManifestPDA lives on every validator,
            rent exempt, forever. It cannot hold 21 GB, but it holds the fingerprints that decide
            whether any copy is genuine.
          </p>
        </div>
        <div className="border border-cyan-500/40 bg-cyan-950/20 p-4">
          <div className="font-bold tracking-widest text-cyan-300">REDUNDANT AVAILABILITY</div>
          <p className="mt-1.5 leading-relaxed text-[#c6d3df]">
            Ledger history. The chunk transactions are served by archival RPCs, Old Faithful .car
            archives, peers and torrents. Validators prune history, so any one source may vanish;
            none of them has to be trusted, because the anchor checks every byte.
          </p>
        </div>
      </div>

      <div>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-sm font-bold tracking-widest text-white">THE PIPELINE</h2>
          <div className="flex border border-[#1e2630]">
            {(["plain", "technical"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                className={`px-3 py-1 text-[10px] tracking-widest ${
                  mode === m ? "bg-[#00ff66] font-bold text-black" : "text-[#7f8d9c] hover:text-white"
                }`}
              >
                {m === "plain" ? "PLAIN ENGLISH" : "TECHNICAL"}
              </button>
            ))}
          </div>
        </div>

        <ol className="grid grid-cols-1 gap-3 lg:grid-cols-4">
          {PIPELINE_STEPS.map((step, i) => (
            <li key={step.n} className="relative flex min-w-0">
              <div className={`flex w-full flex-col border bg-[#0b0d10] p-4 ${STEP_ACCENT[i]}`}>
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-2xl font-bold">{step.n}</span>
                  <span className="text-right text-[9px] tracking-widest text-[#7f8d9c]">
                    {step.where.toUpperCase()}
                  </span>
                </div>
                <div className="mt-2 font-bold text-white">{step.title}</div>
                <p className="mt-2 leading-relaxed text-[#c6d3df]">
                  {mode === "plain" ? step.plain : step.detail}
                </p>
              </div>
              {i < PIPELINE_STEPS.length - 1 && (
                <span
                  aria-hidden
                  className="pointer-events-none absolute z-10 select-none text-[#00ff66] max-lg:-bottom-3 max-lg:left-1/2 max-lg:-translate-x-1/2 max-lg:rotate-90 lg:-right-3 lg:top-1/2 lg:-translate-y-1/2"
                >
                  ▶
                </span>
              )}
            </li>
          ))}
        </ol>
        <p className="mt-3 text-[11px] text-[#7f8d9c]">
          Chunk sources: keyless public RPC <code className="text-[#e4ebf1]">{PUBLIC_RPC}</code> via
          getBlock, or Project Old Faithful{" "}
          <a href={OLD_FAITHFUL_CAR_URL} className="text-cyan-300 underline">
            epoch-1114.car
          </a>{" "}
          ({OLD_FAITHFUL_CAR_BYTES.toLocaleString()} bytes, byte-range capable). All three Arks sit
          in epoch 1114.
        </p>
      </div>

      <div>
        <h2 className="mb-3 text-sm font-bold tracking-widest text-white">RUN IT YOURSELF</h2>
        <div className="mb-4 flex flex-wrap gap-2">
          {ARK_PROOFS.map((ark) => (
            <button
              key={ark.key}
              type="button"
              onClick={() => setActiveKey(ark.key)}
              className={`flex items-center gap-2 border px-3 py-2 text-left ${
                ark.key === activeKey
                  ? "border-[#00ff66] bg-[#00ff66]/10"
                  : "border-[#1e2630] bg-[#0b0d10] hover:border-[#7f8d9c]"
              }`}
            >
              <span className="font-bold text-white">{ark.label}</span>
              <span
                className={`h-2 w-2 rounded-full ${
                  ark.status === "verified"
                    ? "bg-[#00ff66]"
                    : ark.status === "in_progress"
                      ? "animate-pulse bg-amber-400"
                      : "bg-cyan-400"
                }`}
              />
            </button>
          ))}
        </div>
        <div className="border border-[#1e2630] bg-[#080a0d] p-4 sm:p-5">
          <ArkPanel key={active.key} ark={active} />
        </div>
      </div>
    </section>
  );
}
