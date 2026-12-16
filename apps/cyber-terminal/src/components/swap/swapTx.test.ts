import { describe, expect, it } from "vitest";
import { ComputeBudgetProgram, Keypair, PublicKey, SystemProgram } from "@solana/web3.js";
import { decodePool } from "@/lib/propamm";
import { previewPoolBytes } from "@/lib/propamm/preview";
import { ASSOCIATED_TOKEN_PROGRAM_ID, TOKEN_PROGRAM_ID, WSOL_MINT, buildSwapInstructions, swapIxData } from "./swapTx";

const user = Keypair.generate().publicKey;
const programId = Keypair.generate().publicKey;
const poolAddress = Keypair.generate().publicKey;

function pool(quoteMint: PublicKey) {
  const p = decodePool(previewPoolBytes("SOL"));
  p.baseMint = Keypair.generate().publicKey.toBytes();
  p.quoteMint = quoteMint.toBytes();
  p.baseVault = Keypair.generate().publicKey.toBytes();
  p.quoteVault = Keypair.generate().publicKey.toBytes();
  p.brains = [Keypair.generate().publicKey.toBytes(), Keypair.generate().publicKey.toBytes()];
  p.activeSlot = 1;
  return p;
}

describe("swap instruction", () => {
  it("encodes [0x01, in u64 LE, min_out u64 LE, dir u8]", () => {
    expect(Array.from(swapIxData(0x0102030405060708n, 9n, true))).toEqual([
      1, 8, 7, 6, 5, 4, 3, 2, 1, 9, 0, 0, 0, 0, 0, 0, 0, 1,
    ]);
    expect(swapIxData(1n, 1n, false)[17]).toBe(0);
  });

  it("SOL in: CU limit, ATAs, wrap, swap with 9 accounts in order, close", () => {
    const p = pool(WSOL_MINT);
    const ixs = buildSwapInstructions({ user, programId, poolAddress, pool: p, inAmount: 5n, minOut: 4n, quoteToBase: true });
    const progs = ixs.map((i) => i.programId.toBase58());
    expect(progs).toEqual([
      ComputeBudgetProgram.programId.toBase58(),
      ASSOCIATED_TOKEN_PROGRAM_ID.toBase58(),
      ASSOCIATED_TOKEN_PROGRAM_ID.toBase58(),
      SystemProgram.programId.toBase58(),
      TOKEN_PROGRAM_ID.toBase58(),
      programId.toBase58(),
      TOKEN_PROGRAM_ID.toBase58(),
    ]);
    // SetComputeUnitLimit(280_000)
    expect(Array.from(ixs[0].data)).toEqual([2, 0xc0, 0x45, 0x04, 0x00]);
    expect(Array.from(ixs[4].data)).toEqual([17]);
    expect(Array.from(ixs[6].data)).toEqual([9]);
    const swap = ixs[5];
    expect(swap.keys.map((k) => [k.isSigner, k.isWritable])).toEqual([
      [true, false],
      [false, true],
      [false, false],
      [false, true],
      [false, true],
      [false, true],
      [false, true],
      [false, true],
      [false, false],
    ]);
    expect(swap.keys[0].pubkey.equals(user)).toBe(true);
    expect(swap.keys[1].pubkey.equals(poolAddress)).toBe(true);
    expect(swap.keys[2].pubkey.toBytes()).toEqual(p.brains[1]);
    expect(swap.keys[5].pubkey.toBytes()).toEqual(p.baseVault);
    expect(swap.keys[6].pubkey.toBytes()).toEqual(p.quoteVault);
    expect(swap.keys[7].pubkey.toBytes()).toEqual(p.baseMint);
    expect(swap.keys[8].pubkey.equals(TOKEN_PROGRAM_ID)).toBe(true);
    // source is the WSOL ATA that was funded and synced
    expect(swap.keys[3].pubkey.equals(ixs[3].keys[1].pubkey)).toBe(true);
    expect(swap.keys[3].pubkey.equals(ixs[6].keys[0].pubkey)).toBe(true);
  });

  it("USDC sell: no wrap, no close", () => {
    const p = pool(new PublicKey("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"));
    const ixs = buildSwapInstructions({ user, programId, poolAddress, pool: p, inAmount: 5n, minOut: 4n, quoteToBase: false });
    expect(ixs.length).toBe(3);
    expect(ixs[2].data[17]).toBe(0);
  });
});
