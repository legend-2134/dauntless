// Builds the `0x01 Swap` transaction for DAUNTLESS-PROPAMM with @solana/web3.js only.

import {
  ComputeBudgetProgram,
  PublicKey,
  SystemProgram,
  Transaction,
  TransactionInstruction,
} from "@solana/web3.js";
import { Buffer } from "buffer";
import { IX_SWAP, SWAP_DATA_LEN, activeBrain, type PoolState } from "@/lib/propamm";

export const TOKEN_PROGRAM_ID = new PublicKey("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA");
export const ASSOCIATED_TOKEN_PROGRAM_ID = new PublicKey("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL");
export const WSOL_MINT = new PublicKey("So11111111111111111111111111111111111111112");
export const SWAP_COMPUTE_UNIT_LIMIT = 280_000;

export function associatedTokenAddress(owner: PublicKey, mint: PublicKey): PublicKey {
  return PublicKey.findProgramAddressSync(
    [owner.toBuffer(), TOKEN_PROGRAM_ID.toBuffer(), mint.toBuffer()],
    ASSOCIATED_TOKEN_PROGRAM_ID
  )[0];
}

/** Associated Token Account program `CreateIdempotent` (instruction 1). */
function createAtaIdempotentIx(payer: PublicKey, ata: PublicKey, owner: PublicKey, mint: PublicKey) {
  return new TransactionInstruction({
    programId: ASSOCIATED_TOKEN_PROGRAM_ID,
    keys: [
      { pubkey: payer, isSigner: true, isWritable: true },
      { pubkey: ata, isSigner: false, isWritable: true },
      { pubkey: owner, isSigner: false, isWritable: false },
      { pubkey: mint, isSigner: false, isWritable: false },
      { pubkey: SystemProgram.programId, isSigner: false, isWritable: false },
      { pubkey: TOKEN_PROGRAM_ID, isSigner: false, isWritable: false },
    ],
    data: Buffer.from([1]),
  });
}

/** SPL Token `SyncNative` (instruction 17). */
function syncNativeIx(account: PublicKey) {
  return new TransactionInstruction({
    programId: TOKEN_PROGRAM_ID,
    keys: [{ pubkey: account, isSigner: false, isWritable: true }],
    data: Buffer.from([17]),
  });
}

/** SPL Token `CloseAccount` (instruction 9). */
function closeAccountIx(account: PublicKey, destination: PublicKey, owner: PublicKey) {
  return new TransactionInstruction({
    programId: TOKEN_PROGRAM_ID,
    keys: [
      { pubkey: account, isSigner: false, isWritable: true },
      { pubkey: destination, isSigner: false, isWritable: true },
      { pubkey: owner, isSigner: true, isWritable: false },
    ],
    data: Buffer.from([9]),
  });
}

/** `[0x01, in_amount u64 LE, min_out u64 LE, quote_to_base u8]`. */
export function swapIxData(inAmount: bigint, minOut: bigint, quoteToBase: boolean): Uint8Array {
  const d = new Uint8Array(SWAP_DATA_LEN);
  const v = new DataView(d.buffer);
  d[0] = IX_SWAP;
  v.setBigUint64(1, inAmount, true);
  v.setBigUint64(9, minOut, true);
  d[17] = quoteToBase ? 1 : 0;
  return d;
}

export interface SwapTxParams {
  user: PublicKey;
  programId: PublicKey;
  poolAddress: PublicKey;
  pool: PoolState;
  inAmount: bigint;
  minOut: bigint;
  quoteToBase: boolean;
}

/**
 * Instructions, in order: compute-unit limit, idempotent ATA creation, SOL wrap (create WSOL
 * ATA, transfer lamports, SyncNative) when SOL is the input, the swap, and closing the WSOL
 * ATA when SOL is on either side (unwraps back to native SOL).
 */
export function buildSwapInstructions(p: SwapTxParams): TransactionInstruction[] {
  const baseMint = new PublicKey(p.pool.baseMint);
  const quoteMint = new PublicKey(p.pool.quoteMint);
  const quoteIsSol = quoteMint.equals(WSOL_MINT);
  const userBase = associatedTokenAddress(p.user, baseMint);
  const userQuote = associatedTokenAddress(p.user, quoteMint);
  const [src, dst] = p.quoteToBase ? [userQuote, userBase] : [userBase, userQuote];

  const ixs: TransactionInstruction[] = [
    ComputeBudgetProgram.setComputeUnitLimit({ units: SWAP_COMPUTE_UNIT_LIMIT }),
  ];
  if (p.quoteToBase) {
    ixs.push(createAtaIdempotentIx(p.user, userBase, p.user, baseMint));
    if (quoteIsSol) {
      ixs.push(createAtaIdempotentIx(p.user, userQuote, p.user, quoteMint));
      ixs.push(SystemProgram.transfer({ fromPubkey: p.user, toPubkey: userQuote, lamports: p.inAmount }));
      ixs.push(syncNativeIx(userQuote));
    }
  } else {
    ixs.push(createAtaIdempotentIx(p.user, userQuote, p.user, quoteMint));
  }

  ixs.push(
    new TransactionInstruction({
      programId: p.programId,
      keys: [
        { pubkey: p.user, isSigner: true, isWritable: false },
        { pubkey: p.poolAddress, isSigner: false, isWritable: true },
        { pubkey: new PublicKey(activeBrain(p.pool)), isSigner: false, isWritable: false },
        { pubkey: src, isSigner: false, isWritable: true },
        { pubkey: dst, isSigner: false, isWritable: true },
        { pubkey: new PublicKey(p.pool.baseVault), isSigner: false, isWritable: true },
        { pubkey: new PublicKey(p.pool.quoteVault), isSigner: false, isWritable: true },
        { pubkey: baseMint, isSigner: false, isWritable: true },
        { pubkey: TOKEN_PROGRAM_ID, isSigner: false, isWritable: false },
      ],
      data: Buffer.from(swapIxData(p.inAmount, p.minOut, p.quoteToBase)),
    })
  );

  if (quoteIsSol) ixs.push(closeAccountIx(userQuote, p.user, p.user));
  return ixs;
}

export function buildSwapTransaction(p: SwapTxParams): Transaction {
  const tx = new Transaction();
  tx.add(...buildSwapInstructions(p));
  tx.feePayer = p.user;
  return tx;
}
