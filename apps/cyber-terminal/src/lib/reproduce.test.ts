import { describe, expect, it } from "vitest";
import {
  ARK0001_SOURCE_TRADEOFFS,
  ARK0003_TORRENT_COMMAND,
  ARK_PROOFS,
  OLD_FAITHFUL_EPOCH,
  PIPELINE_STEPS,
  decodeManifestCommand,
  epochOfSlot,
  pullCarCommand,
  pullRpcCommand,
  sampleBlockCommand,
  verifyCommand,
} from "./reproduce";

const byKey = Object.fromEntries(ARK_PROOFS.map((a) => [a.key, a]));

describe("Reproduce & Verify walkthrough data", () => {
  it("pins the published Mainnet figures for every Ark", () => {
    expect(byKey.ark0002).toMatchObject({
      modelId: 2,
      manifestPda: "pqZqqPCFSs8hWMa2TwzS1kSAnJmPNZpGFhD8NJiwGCk",
      totalChunks: 641_121,
      startSlot: 481_440_115,
      endSlot: 481_492_349,
      ggufBytes: 2_798_492_912,
      sha256: "36e544130374b4144f4abaabb678a8bed7436d76605e2c350c8c0c320862951e",
      status: "verified",
    });
    expect(byKey.ark0001).toMatchObject({
      modelId: 1,
      manifestPda: "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66",
      totalChunks: 5_235_387,
      blocks: 26_713,
      ggufBytes: 21_428_825_280,
      sha256: "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0",
    });
    expect(byKey.ark0003.manifestPda).toBe("6j1Dy52HLnwziGjcPhdKp8gdCGUAatAXwiBvqN9Vv4EB");
  });

  it("keeps every Ark inside the Old Faithful epoch the .car option points at", () => {
    for (const ark of ARK_PROOFS) {
      expect(epochOfSlot(ark.startSlot)).toBe(OLD_FAITHFUL_EPOCH);
      expect(epochOfSlot(ark.endSlot)).toBe(OLD_FAITHFUL_EPOCH);
      if (ark.sampleSlot !== undefined) {
        expect(ark.sampleSlot).toBeGreaterThanOrEqual(ark.startSlot);
        expect(ark.sampleSlot).toBeLessThanOrEqual(ark.endSlot);
      }
    }
  });

  it("sends maxSupportedTransactionVersion as a JSON integer, never a string", () => {
    const cmd = sampleBlockCommand(481_332_688);
    expect(cmd).toContain('"maxSupportedTransactionVersion":1');
    expect(cmd).not.toContain('"maxSupportedTransactionVersion":"1"');
  });

  it("builds keyless commands that never reference an API key", () => {
    const all = ARK_PROOFS.flatMap((a) => [
      decodeManifestCommand(a.manifestPda),
      pullRpcCommand(a),
      pullCarCommand(a),
      verifyCommand(a),
    ]).concat(ARK0003_TORRENT_COMMAND);
    for (const cmd of all) {
      expect(cmd).not.toMatch(/api[-_]?key|helius|quicknode|runpod/i);
    }
    expect(pullRpcCommand(byKey.ark0001)).toContain("dauntless pull --model 1");
    expect(verifyCommand(byKey.ark0002)).toContain('"verified":true');
  });

  it("uses zero em dashes in walkthrough copy", () => {
    const copy = JSON.stringify([ARK_PROOFS, PIPELINE_STEPS, ARK0001_SOURCE_TRADEOFFS]);
    expect(copy).not.toContain("—");
  });
});
