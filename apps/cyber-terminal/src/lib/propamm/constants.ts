// Constants of DAUNTLESS-PROPAMM, mirrored from `crates/unbound-common/src/propamm.rs` and
// `crates/unbound-common/src/onchain.rs`. The parity test checks them against the fixture.

export const POOL_DISCRIMINATOR = Uint8Array.of(0x5d, 0xbd, 0x3f, 0x36, 0x10, 0x3b, 0x7a, 0x9d);
export const BRAIN_DISCRIMINATOR = Uint8Array.of(0x87, 0x27, 0x08, 0x10, 0xd0, 0x8d, 0x9e, 0x86);

export const IX_SWAP = 0x01;
export const SWAP_DATA_LEN = 18;

export const BPS = 10_000n;
export const MIN_FEE_BPS = 5;
export const MAX_BASE_FEE_BPS = 500;
export const MAX_SURGE_BPS = 500;
export const MAX_FEE_BPS = 1_000;
export const STALE_ORACLE_FEE_FLOOR_BPS = 250;
export const FX_SHIELD_MARGIN_BPS = 15;
export const ADVERSE_BREAKER_BPS = 900;
export const REPEG_WINDOW_SLOTS = 400_000n;
export const BURN_SHARE_BPS = 3_000n;
export const SLOPE_MIN_Q32 = 3_650_722_201n;
export const SLOPE_MAX_Q32 = 6_442_450_944n;
export const ROTATION_TIMELOCK_SLOTS = 100n;
export const MAX_EFFECTIVE_RESERVE = 1n << 62n;
export const LOGIT_HALF_RANGE = 2_048;
export const DIV_BPS_BITS = 40n;
export const NO_PENDING_SLOT = 0xff;

export const THERMO = [-56, -40, -24, -8, 8, 24, 40, 56] as const;

export const FLAG_SAME_SLOT = 1;
export const FLAG_STALE_FLOOR = 2;
export const FLAG_FX_SHIELD = 4;
export const FLAG_SURGE = 8;
export const FLAG_SLOPE_K_BOUND = 16;

// BitNet kernel (256 -> 512 -> 256 -> 8), weights blob layout.
export const REFLEX_IN_DIM = 256;
export const REFLEX_H1_DIM = 512;
export const REFLEX_H2_DIM = 256;
export const REFLEX_OUT_DIM = 8;
export const REFLEX_INPUT_DEADZONE = 16;
export const L1_WEIGHTS_OFFSET = 0;
export const L1_THRESH_OFFSET = 32_768;
export const L2_WEIGHTS_OFFSET = 33_792;
export const L2_THRESH_OFFSET = 66_560;
export const L3_WEIGHTS_OFFSET = 67_072;
export const L3_SCALES_OFFSET = 67_584;
export const L3_BIASES_OFFSET = 67_616;
export const REFLEX_WEIGHTS_BLOB_SIZE = 67_648;
export const BRAIN_HEADER_SIZE = 128;
export const BRAIN_PDA_SIZE = 67_776;
export const POOL_STATE_SIZE = 704;

/** Logit roles, in kernel output order. */
export const LOGIT_ROLES = [
  "buy base fee",
  "sell base fee",
  "burst surge",
  "sandwich surge",
  "buy slope",
  "sell slope",
  "inventory bias",
  "confidence",
] as const;

// Integer bounds.
export const U64_MAX = (1n << 64n) - 1n;
export const I64_MAX = (1n << 63n) - 1n;
export const I64_MIN = -(1n << 63n);
export const U32_MAX = 0xffff_ffff;

export type PropErrorName =
  | "Paused"
  | "ZeroAmount"
  | "ClipExceeded"
  | "CeilingBreached"
  | "SlippageExceeded"
  | "ZeroOutput"
  | "MathOverflow"
  | "BrainNotReady"
  | "InvariantViolated"
  | "EmptyReserves"
  | "BadAccount"
  | "BadSignature"
  | "TimelockActive"
  | "NoPendingRotation"
  | "RotationPending"
  | "BadChunk"
  | "BadGeneration"
  | "ReserveTooLarge"
  | "BadParams"
  | "AdverseGapBreaker"
  | "RepegDisabled"
  | "RepegCooldown"
  | "RepegOracleStale"
  | "RepegBelowTrigger"
  | "RepegBandExhausted"
  | "RepegBudgetExhausted";

/** Program custom error codes (`PropError as u32`). */
export const PROP_ERROR_CODES: Record<PropErrorName, number> = {
  Paused: 1,
  ZeroAmount: 2,
  ClipExceeded: 3,
  CeilingBreached: 4,
  SlippageExceeded: 5,
  ZeroOutput: 6,
  MathOverflow: 7,
  BrainNotReady: 8,
  InvariantViolated: 9,
  EmptyReserves: 10,
  BadAccount: 11,
  BadSignature: 12,
  TimelockActive: 13,
  NoPendingRotation: 14,
  RotationPending: 15,
  BadChunk: 16,
  BadGeneration: 17,
  ReserveTooLarge: 18,
  BadParams: 19,
  AdverseGapBreaker: 20,
  RepegDisabled: 21,
  RepegCooldown: 22,
  RepegOracleStale: 23,
  RepegBelowTrigger: 24,
  RepegBandExhausted: 25,
  RepegBudgetExhausted: 26,
};

/** Error with the Rust `PropError` variant name in `kind`. */
export class PropAmmError extends Error {
  readonly kind: PropErrorName;
  constructor(kind: PropErrorName) {
    super(kind);
    this.kind = kind;
    this.name = "PropAmmError";
  }
  get code(): number {
    return PROP_ERROR_CODES[this.kind];
  }
}
