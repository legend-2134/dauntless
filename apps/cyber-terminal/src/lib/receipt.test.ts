import fs from "node:fs";
import path from "node:path";
import * as ed from "@noble/ed25519";
import { describe, expect, it } from "vitest";
import {
  buildOracleFulfillMessage,
  ORACLE_FULFILL_MSG_LEN,
  verifyOracleCallbackReceipt,
  type OracleCallbackReceipt,
} from "./onchain";
import {
  assertValidReasoningEffort,
  buildCanonicalPreimage,
  bytesToHex,
  encodeBase58,
  float32ToBits,
  RECEIPT_PREIMAGE_LEN,
  sha256Hex,
  verifyInferenceReceipt,
  type InferenceReceipt,
} from "./receipt";

describe("UNBOUND-L1 Browser Ed25519 Receipt Verifier", () => {
  it("verifies a canonically signed 168-byte UNBOUND_RCPT_V1 receipt and rejects tampering", async () => {
    const privKey = ed.utils.randomPrivateKey();
    const pubKey = await ed.getPublicKeyAsync(privKey);
    const manifestPdaBytes = new Uint8Array(32).fill(0x42);

    const prompt = "audit Token-2022 mint authorities";
    const thinking = "inspecting 82-byte base mint layout";
    const output = "mintAuthority=null, freezeAuthority=null";

    const [promptSha, thinkingSha, outputSha] = await Promise.all([
      sha256Hex(prompt),
      sha256Hex(thinking),
      sha256Hex(output),
    ]);

    const unsignedReceipt: InferenceReceipt = {
      manifest_pda: encodeBase58(manifestPdaBytes),
      slot: 310_555_001,
      prompt_sha256: promptSha,
      thinking_sha256: thinkingSha,
      output_sha256: outputSha,
      seed: 1337,
      temp_bits: float32ToBits(0.7),
      min_p_bits: float32ToBits(0.08),
      node_pubkey: encodeBase58(pubKey),
      signature: "",
    };

    const preimage = buildCanonicalPreimage(unsignedReceipt);
    expect(preimage.length).toBe(RECEIPT_PREIMAGE_LEN);

    const sig = await ed.signAsync(preimage, privKey);
    const signedReceipt: InferenceReceipt = {
      ...unsignedReceipt,
      signature: bytesToHex(sig),
    };

    // Valid signature + valid content digests
    const ok = await verifyInferenceReceipt(signedReceipt, {
      prompt,
      thinking,
      output,
    });
    expect(ok.valid).toBe(true);
    expect(ok.signatureValid).toBe(true);
    expect(ok.promptHashValid).toBe(true);
    expect(ok.thinkingHashValid).toBe(true);
    expect(ok.outputHashValid).toBe(true);

    // Tampered slot must fail Ed25519 verification
    const badSlot = await verifyInferenceReceipt(
      { ...signedReceipt, slot: signedReceipt.slot + 1 },
      { prompt, thinking, output }
    );
    expect(badSlot.valid).toBe(false);
    expect(badSlot.signatureValid).toBe(false);

    // Tampered output text must fail WebCrypto SHA-256 verification
    const badOutput = await verifyInferenceReceipt(signedReceipt, {
      prompt,
      thinking,
      output: "forged output",
    });
    expect(badOutput.valid).toBe(false);
    expect(badOutput.signatureValid).toBe(true);
    expect(badOutput.outputHashValid).toBe(false);
  });

  it("enforces valid DAUNTLESS-35B reasoning_effort values and rejects medium", () => {
    expect(assertValidReasoningEffort("off")).toBe("off");
    expect(assertValidReasoningEffort("low")).toBe("low");
    expect(assertValidReasoningEffort("high")).toBe("high");
    expect(assertValidReasoningEffort("xhigh")).toBe("xhigh");
    expect(() => assertValidReasoningEffort("medium")).toThrow();
  });

  it("strictly isolates @solana/wallet-adapter to /terminal routes only", () => {
    const appDir = path.resolve(__dirname, "../app");
    const nonWalletRoutes = [
      path.join(appDir, "layout.tsx"),
      path.join(appDir, "page.tsx"),
      path.join(appDir, "verify/page.tsx"),
      path.join(appDir, "onchain/page.tsx"),
      path.resolve(__dirname, "../components/dauntless/DauntlessExperience.tsx"),
    ];
    for (const file of nonWalletRoutes) {
      const src = fs.readFileSync(file, "utf8");
      expect(src).not.toMatch(/from\s+["']@solana\/wallet-adapter/);
      expect(src).not.toMatch(/from\s+["']@solana\/web3\.js/);
      expect(src).not.toContain("WalletProviderShell");
    }

    const terminalLayout = fs.readFileSync(
      path.join(appDir, "terminal/layout.tsx"),
      "utf8"
    );
    expect(terminalLayout).toContain("WalletProviderShell");

    // Verify SovereigntyDrawer AND LazyVipWalletModal NEVER request blind transactions
    for (const rel of [
      "../components/terminal/SovereigntyDrawer.tsx",
      "../components/dauntless/LazyVipWalletModal.tsx",
    ]) {
      const src = fs.readFileSync(path.resolve(__dirname, rel), "utf8");
      expect(src).toContain("signMessage");
      expect(src).not.toContain("sendTransaction");
      expect(src).not.toContain("signTransaction");
    }
  });

  it("verifies canonical 184-byte UNB_ORACLE_V1 Ed25519 callback receipts", async () => {
    const privKey = ed.utils.randomPrivateKey();
    const pubKey = await ed.getPublicKeyAsync(privKey);
    const unsigned: OracleCallbackReceipt = {
      request_pda: encodeBase58(new Uint8Array(32).fill(0x11)),
      manifest_pda: encodeBase58(new Uint8Array(32).fill(0x22)),
      prompt_sha256: await sha256Hex("audit hook"),
      thinking_sha256: await sha256Hex("thinking"),
      output_sha256: await sha256Hex("SAFE"),
      seed: 1337,
      enclave_signing_key: encodeBase58(pubKey),
      signature_hex: "",
    };
    const msg = buildOracleFulfillMessage(unsigned);
    expect(msg.length).toBe(ORACLE_FULFILL_MSG_LEN);
    const sig = await ed.signAsync(msg, privKey);
    const signed: OracleCallbackReceipt = {
      ...unsigned,
      signature_hex: bytesToHex(sig),
    };
    expect(await verifyOracleCallbackReceipt(signed)).toBe(true);
    expect(
      await verifyOracleCallbackReceipt({ ...signed, seed: 1338 })
    ).toBe(false);
  });
});
