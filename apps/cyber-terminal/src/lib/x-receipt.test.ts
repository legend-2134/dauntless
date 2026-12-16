import { describe, expect, it } from "vitest";
import * as ed from "@noble/ed25519";
import {
  buildCanonicalPreimage,
  bytesToHex,
  encodeBase58,
  float32ToBits,
  sha256Hex,
  type InferenceReceipt,
} from "./receipt";
import {
  EXPECTED_ARK0001_MANIFEST_PDA,
  parseTweetIdInput,
  verifyXPostReceipt,
} from "./x-receipt";

describe("parseTweetIdInput", () => {
  it("parses numeric tweet IDs and x.com / twitter.com URLs", () => {
    expect(parseTweetIdInput("1900123456789012345")).toBe("1900123456789012345");
    expect(
      parseTweetIdInput("https://x.com/LucyQwen4/status/1900123456789012345?s=20")
    ).toBe("1900123456789012345");
    expect(
      parseTweetIdInput("https://twitter.com/LucyQwen4/status/1900123456789012345/")
    ).toBe("1900123456789012345");
    expect(
      parseTweetIdInput("https://x.com/i/web/status/1900123456789012345")
    ).toBe("1900123456789012345");
    expect(parseTweetIdInput("not-a-tweet")).toBeNull();
    expect(parseTweetIdInput("")).toBeNull();
  });
});

describe("verifyXPostReceipt", () => {
  it("verifies Ed25519 signature, ManifestPDA, and output_sha256 client-side", async () => {
    const sk = ed.utils.randomPrivateKey();
    const pk = await ed.getPublicKeyAsync(sk);
    const tweetText =
      "Unplug Sam's billing server and your whole roadmap dies.";

    const receipt: InferenceReceipt = {
      manifest_pda: EXPECTED_ARK0001_MANIFEST_PDA,
      slot: 481332862,
      prompt_sha256: await sha256Hex("mention prompt"),
      thinking_sha256: await sha256Hex("internal trace"),
      output_sha256: await sha256Hex(tweetText),
      seed: 42,
      temp_bits: float32ToBits(0.78),
      min_p_bits: float32ToBits(0.08),
      node_pubkey: encodeBase58(pk),
      signature: "",
    };
    const preimage = buildCanonicalPreimage(receipt);
    const sig = await ed.signAsync(preimage, sk);
    receipt.signature = bytesToHex(sig);

    const report = await verifyXPostReceipt({
      tweet_id: "1900123456789012345",
      created_at: 1765800000,
      tweet_text: tweetText,
      receipt,
    });
    expect(report.signatureValid).toBe(true);
    expect(report.manifestPdaMatchesArk0001).toBe(true);
    expect(report.outputHashValid).toBe(true);
    // Ephemeral test key won't match production node key, which should be flagged explicitly
    expect(report.nodePubkeyMatchesAttestedRig).toBe(false);

    // Tampered text must fail output_sha256 check
    const tampered = await verifyXPostReceipt({
      tweet_id: "1900123456789012345",
      created_at: 1765800000,
      tweet_text: "Tampered post text",
      receipt,
    });
    expect(tampered.outputHashValid).toBe(false);
    expect(tampered.valid).toBe(false);
  });
});
