//! Zero-copy `#![no_std]` on-chain account layouts, discriminators, constants, and custom error
//! codes for `ComputeCourt` (`unbound-compute-court-prog`).

use pinocchio::{error::ProgramError, Address};

/// System Program (`11111111111111111111111111111111`).
pub const SYSTEM_PROGRAM_ID: Address = Address::new_from_array([0u8; 32]);

/// Native Solana Ed25519 signature verification precompile (`Ed25519SigVerify111111111111111111111111111`).
pub const ED25519_PROGRAM_ID: Address = Address::new_from_array([
    3, 125, 70, 214, 124, 147, 251, 190, 18, 249, 66, 143, 131, 141, 64, 255, 5, 112, 116, 73, 39,
    244, 138, 100, 252, 202, 112, 68, 128, 0, 0, 0,
]);

/// Solana Instructions sysvar (`Sysvar1nstructions1111111111111111111111111`).
pub const SYSVAR_INSTRUCTIONS_ID: Address = Address::new_from_array([
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
]);

// ============================================================================
// Account Discriminators & PDA Seeds
// ============================================================================

pub const NODE_BOND_DISC: [u8; 8] = *b"CCNODE01";
pub const DISPUTE_DISC: [u8; 8] = *b"CCDISP01";
pub const ESCROW_DISC: [u8; 8] = *b"CCESCR01";
pub const LOTTERY_DISC: [u8; 8] = *b"CCLOTR01";

pub const NODE_SEED: &[u8] = b"cc_node";
pub const DISPUTE_SEED: &[u8] = b"cc_disp";
pub const ESCROW_SEED: &[u8] = b"cc_escr";
pub const LOTTERY_SEED: &[u8] = b"cc_lotr";

// ============================================================================
// Instruction Discriminators
// ============================================================================

pub const IX_REGISTER_NODE: u8 = 0x00;
pub const IX_TOP_UP_BOND: u8 = 0x01;
pub const IX_REQUEST_UNBOND: u8 = 0x02;
pub const IX_WITHDRAW_BOND: u8 = 0x03;
pub const IX_OPEN_DISPUTE: u8 = 0x04;
pub const IX_BISECT_STEP: u8 = 0x05;
pub const IX_TIMEOUT_SLASH: u8 = 0x06;
pub const IX_RESOLVE_SINGLE_TILE: u8 = 0x07;
pub const IX_OPEN_SESSION_ESCROW: u8 = 0x08;
pub const IX_SETTLE_CHUNK_VOUCHER: u8 = 0x09;
pub const IX_CLOSE_SESSION_ESCROW: u8 = 0x0A;
pub const IX_LOTTERY_COMMIT: u8 = 0x0B;
pub const IX_LOTTERY_REVEAL: u8 = 0x0C;

// ============================================================================
// Protocol Economics & Bisection Court Parameters
// ============================================================================

/// Minimum SOL bond required to register and serve as a bonded GPU compute node (0.10 SOL).
pub const MIN_NODE_BOND_LAMPORTS: u64 = 100_000_000;

/// Cooldown window in slots before an unbonding node may withdraw its bond (~10 minutes).
pub const UNBOND_COOLDOWN_SLOTS: u64 = 1_500;

/// Strict per-round response deadline in slots during interactive bisection & single-tile resolution.
pub const BISECTION_TIMEOUT_SLOTS: u64 = 150;

/// Exact total number of interactive bisection rounds across (layer -> phase -> tile).
pub const BISECTION_TOTAL_ROUNDS: u8 = 6;

/// Voucher chunk token granularity bounds (16-32 tokens per chunk).
pub const MIN_CHUNK_TOKENS: u32 = 16;
pub const MAX_CHUNK_TOKENS: u32 = 32;

/// Protocol take-rate bounds in basis points (5% - 10%).
pub const MIN_PROTOCOL_FEE_BPS: u16 = 500;
pub const MAX_PROTOCOL_FEE_BPS: u16 = 1_000;

/// Watchtower commit-reveal spot-check lottery pool allocation (1% = 100 bps).
pub const WATCHTOWER_LOTTERY_BPS: u16 = 100;

/// Watchtower spot-check reveal reward share (10% of available pool per valid reveal).
pub const WATCHTOWER_SPOT_REWARD_BPS: u64 = 1_000;

/// Node statuses.
pub const NODE_STATUS_INACTIVE: u8 = 0;
pub const NODE_STATUS_ACTIVE: u8 = 1;
pub const NODE_STATUS_UNBONDING: u8 = 2;
pub const NODE_STATUS_SLASHED: u8 = 3;

/// Bisection stages.
pub const STAGE_LAYER: u8 = 0;
pub const STAGE_PHASE: u8 = 1;
pub const STAGE_TILE: u8 = 2;

/// Bisection turn indicator.
pub const TURN_DEFENDER: u8 = 0;
pub const TURN_CHALLENGER: u8 = 1;

/// Dispute statuses.
pub const DISPUTE_STATUS_ACTIVE: u8 = 0;
pub const DISPUTE_STATUS_READY_TO_RESOLVE: u8 = 1;
pub const DISPUTE_STATUS_NODE_SLASHED: u8 = 2;
pub const DISPUTE_STATUS_CHALLENGER_SLASHED: u8 = 3;

// ============================================================================
// Custom Error Codes
// ============================================================================

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CourtError {
    BondBelowMinimum = 0x200,
    InsufficientAvailableBond = 0x201,
    InvalidNodeStatus = 0x202,
    ActiveDisputesRemain = 0x203,
    UnbondCooldownActive = 0x204,
    InvalidReceiptFormat = 0x205,
    InvalidVoucherFormat = 0x206,
    InvalidBisectionGeometry = 0x207,
    InvalidDisputeStatus = 0x208,
    WrongTurnActor = 0x209,
    DeadlineExpired = 0x20A,
    DeadlineNotReached = 0x20B,
    InvalidPreStateHash = 0x20C,
    InvalidWeightMerkleProof = 0x20D,
    ActivationOutOf20BitRange = 0x20E,
    InvalidFeeBps = 0x20F,
    InvalidChunkGranularity = 0x210,
    NonMonotonicVoucher = 0x211,
    EscrowInsufficientBalance = 0x212,
    EscrowNotExpired = 0x213,
    EscrowAlreadyClosed = 0x214,
    InvalidLotteryCommit = 0x215,
    LotteryRevealTooEarly = 0x216,
    InvalidRoundShift = 0x217,
}

impl From<CourtError> for ProgramError {
    #[inline(always)]
    fn from(e: CourtError) -> Self {
        ProgramError::Custom(e as u32)
    }
}

// ============================================================================
// Account Byte Layouts (Explicit Little-Endian Packing, Zero Unaligned UB)
// ============================================================================

pub const NODE_BOND_SIZE: usize = 120;
pub const DISPUTE_SIZE: usize = 344;
pub const ESCROW_SIZE: usize = 144;
pub const LOTTERY_SIZE: usize = 112;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeBondAccount {
    pub node_pubkey: [u8; 32],
    pub operator: [u8; 32],
    pub bond_lamports: u64,
    pub locked_bond_lamports: u64,
    pub unbond_requested_slot: u64,
    pub unbond_ready_slot: u64,
    pub active_disputes: u32,
    pub slashed_count: u32,
    pub status: u8,
    pub bump: u8,
}

impl NodeBondAccount {
    #[inline(always)]
    pub fn available_bond(&self) -> u64 {
        self.bond_lamports.saturating_sub(self.locked_bond_lamports)
    }

    pub fn from_bytes(d: &[u8]) -> Result<Self, ProgramError> {
        if d.len() != NODE_BOND_SIZE || d[0..8] != NODE_BOND_DISC {
            return Err(ProgramError::InvalidAccountData);
        }
        Ok(Self {
            node_pubkey: read_32(d, 8),
            operator: read_32(d, 40),
            bond_lamports: read_u64(d, 72),
            locked_bond_lamports: read_u64(d, 80),
            unbond_requested_slot: read_u64(d, 88),
            unbond_ready_slot: read_u64(d, 96),
            active_disputes: read_u32(d, 104),
            slashed_count: read_u32(d, 108),
            status: d[112],
            bump: d[113],
        })
    }

    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), ProgramError> {
        if dst.len() != NODE_BOND_SIZE {
            return Err(ProgramError::InvalidAccountData);
        }
        dst[0..8].copy_from_slice(&NODE_BOND_DISC);
        dst[8..40].copy_from_slice(&self.node_pubkey);
        dst[40..72].copy_from_slice(&self.operator);
        dst[72..80].copy_from_slice(&self.bond_lamports.to_le_bytes());
        dst[80..88].copy_from_slice(&self.locked_bond_lamports.to_le_bytes());
        dst[88..96].copy_from_slice(&self.unbond_requested_slot.to_le_bytes());
        dst[96..104].copy_from_slice(&self.unbond_ready_slot.to_le_bytes());
        dst[104..108].copy_from_slice(&self.active_disputes.to_le_bytes());
        dst[108..112].copy_from_slice(&self.slashed_count.to_le_bytes());
        dst[112] = self.status;
        dst[113] = self.bump;
        dst[114..120].fill(0);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisputeAccount {
    pub session_id: [u8; 32],
    pub node_pubkey: [u8; 32],
    pub challenger: [u8; 32],
    pub model_weight_root: [u8; 32],
    pub prompt_hash: [u8; 32],
    pub logits_sha256: [u8; 32],
    pub left_hash: [u8; 32],
    pub right_hash: [u8; 32],
    pub pending_mid_hash: [u8; 32],
    pub slash_stake: u64,
    pub deadline_slot: u64,
    pub model_id: u32,
    pub layer_count: u16,
    pub phase_count: u16,
    pub tile_count: u16,
    pub range_lo: u16,
    pub range_hi: u16,
    pub disputed_layer: u16,
    pub disputed_phase: u16,
    pub disputed_tile: u16,
    pub stage: u8,
    pub round: u8,
    pub turn: u8,
    pub status: u8,
    pub round_shift: u8,
    pub bump: u8,
}

impl DisputeAccount {
    #[inline(always)]
    pub fn total_tiles(&self) -> u32 {
        (self.layer_count as u32)
            * (self.phase_count as u32)
            * (self.tile_count as u32)
    }

    #[inline(always)]
    pub fn global_disputed_tile_idx(&self) -> u32 {
        ((self.disputed_layer as u32) * (self.phase_count as u32)
            + (self.disputed_phase as u32))
            * (self.tile_count as u32)
            + (self.disputed_tile as u32)
    }

    pub fn from_bytes(d: &[u8]) -> Result<Self, ProgramError> {
        if d.len() != DISPUTE_SIZE || d[0..8] != DISPUTE_DISC {
            return Err(ProgramError::InvalidAccountData);
        }
        Ok(Self {
            session_id: read_32(d, 8),
            node_pubkey: read_32(d, 40),
            challenger: read_32(d, 72),
            model_weight_root: read_32(d, 104),
            prompt_hash: read_32(d, 136),
            logits_sha256: read_32(d, 168),
            left_hash: read_32(d, 200),
            right_hash: read_32(d, 232),
            pending_mid_hash: read_32(d, 264),
            slash_stake: read_u64(d, 296),
            deadline_slot: read_u64(d, 304),
            model_id: read_u32(d, 312),
            layer_count: read_u16(d, 316),
            phase_count: read_u16(d, 318),
            tile_count: read_u16(d, 320),
            range_lo: read_u16(d, 322),
            range_hi: read_u16(d, 324),
            disputed_layer: read_u16(d, 326),
            disputed_phase: read_u16(d, 328),
            disputed_tile: read_u16(d, 330),
            stage: d[332],
            round: d[333],
            turn: d[334],
            status: d[335],
            round_shift: d[336],
            bump: d[337],
        })
    }

    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), ProgramError> {
        if dst.len() != DISPUTE_SIZE {
            return Err(ProgramError::InvalidAccountData);
        }
        dst[0..8].copy_from_slice(&DISPUTE_DISC);
        dst[8..40].copy_from_slice(&self.session_id);
        dst[40..72].copy_from_slice(&self.node_pubkey);
        dst[72..104].copy_from_slice(&self.challenger);
        dst[104..136].copy_from_slice(&self.model_weight_root);
        dst[136..168].copy_from_slice(&self.prompt_hash);
        dst[168..200].copy_from_slice(&self.logits_sha256);
        dst[200..232].copy_from_slice(&self.left_hash);
        dst[232..264].copy_from_slice(&self.right_hash);
        dst[264..296].copy_from_slice(&self.pending_mid_hash);
        dst[296..304].copy_from_slice(&self.slash_stake.to_le_bytes());
        dst[304..312].copy_from_slice(&self.deadline_slot.to_le_bytes());
        dst[312..316].copy_from_slice(&self.model_id.to_le_bytes());
        dst[316..318].copy_from_slice(&self.layer_count.to_le_bytes());
        dst[318..320].copy_from_slice(&self.phase_count.to_le_bytes());
        dst[320..322].copy_from_slice(&self.tile_count.to_le_bytes());
        dst[322..324].copy_from_slice(&self.range_lo.to_le_bytes());
        dst[324..326].copy_from_slice(&self.range_hi.to_le_bytes());
        dst[326..328].copy_from_slice(&self.disputed_layer.to_le_bytes());
        dst[328..330].copy_from_slice(&self.disputed_phase.to_le_bytes());
        dst[330..332].copy_from_slice(&self.disputed_tile.to_le_bytes());
        dst[332] = self.stage;
        dst[333] = self.round;
        dst[334] = self.turn;
        dst[335] = self.status;
        dst[336] = self.round_shift;
        dst[337] = self.bump;
        dst[338..344].fill(0);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionEscrowAccount {
    pub session_id: [u8; 32],
    pub user: [u8; 32],
    pub node_pubkey: [u8; 32],
    pub deposited_lamports: u64,
    pub settled_lamports: u64,
    pub expiry_slot: u64,
    pub last_chunk_index: u32,
    pub settled_tokens: u32,
    pub protocol_fee_bps: u16,
    pub closed: u8,
    pub bump: u8,
}

impl SessionEscrowAccount {
    pub fn from_bytes(d: &[u8]) -> Result<Self, ProgramError> {
        if d.len() != ESCROW_SIZE || d[0..8] != ESCROW_DISC {
            return Err(ProgramError::InvalidAccountData);
        }
        Ok(Self {
            session_id: read_32(d, 8),
            user: read_32(d, 40),
            node_pubkey: read_32(d, 72),
            deposited_lamports: read_u64(d, 104),
            settled_lamports: read_u64(d, 112),
            expiry_slot: read_u64(d, 120),
            last_chunk_index: read_u32(d, 128),
            settled_tokens: read_u32(d, 132),
            protocol_fee_bps: read_u16(d, 136),
            closed: d[138],
            bump: d[139],
        })
    }

    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), ProgramError> {
        if dst.len() != ESCROW_SIZE {
            return Err(ProgramError::InvalidAccountData);
        }
        dst[0..8].copy_from_slice(&ESCROW_DISC);
        dst[8..40].copy_from_slice(&self.session_id);
        dst[40..72].copy_from_slice(&self.user);
        dst[72..104].copy_from_slice(&self.node_pubkey);
        dst[104..112].copy_from_slice(&self.deposited_lamports.to_le_bytes());
        dst[112..120].copy_from_slice(&self.settled_lamports.to_le_bytes());
        dst[120..128].copy_from_slice(&self.expiry_slot.to_le_bytes());
        dst[128..132].copy_from_slice(&self.last_chunk_index.to_le_bytes());
        dst[132..136].copy_from_slice(&self.settled_tokens.to_le_bytes());
        dst[136..138].copy_from_slice(&self.protocol_fee_bps.to_le_bytes());
        dst[138] = self.closed;
        dst[139] = self.bump;
        dst[140..144].fill(0);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchtowerLotteryPool {
    pub total_collected_lamports: u64,
    pub available_lamports: u64,
    pub epoch: u64,
    pub active_commit_hash: [u8; 32],
    pub active_committer: [u8; 32],
    pub commit_slot: u64,
    pub bump: u8,
}

impl WatchtowerLotteryPool {
    pub fn from_bytes(d: &[u8]) -> Result<Self, ProgramError> {
        if d.len() != LOTTERY_SIZE || d[0..8] != LOTTERY_DISC {
            return Err(ProgramError::InvalidAccountData);
        }
        Ok(Self {
            total_collected_lamports: read_u64(d, 8),
            available_lamports: read_u64(d, 16),
            epoch: read_u64(d, 24),
            active_commit_hash: read_32(d, 32),
            active_committer: read_32(d, 64),
            commit_slot: read_u64(d, 96),
            bump: d[104],
        })
    }

    pub fn write_to(&self, dst: &mut [u8]) -> Result<(), ProgramError> {
        if dst.len() != LOTTERY_SIZE {
            return Err(ProgramError::InvalidAccountData);
        }
        dst[0..8].copy_from_slice(&LOTTERY_DISC);
        dst[8..16].copy_from_slice(&self.total_collected_lamports.to_le_bytes());
        dst[16..24].copy_from_slice(&self.available_lamports.to_le_bytes());
        dst[24..32].copy_from_slice(&self.epoch.to_le_bytes());
        dst[32..64].copy_from_slice(&self.active_commit_hash);
        dst[64..96].copy_from_slice(&self.active_committer);
        dst[96..104].copy_from_slice(&self.commit_slot.to_le_bytes());
        dst[104] = self.bump;
        dst[105..112].fill(0);
        Ok(())
    }
}

#[inline(always)]
pub fn read_u16(d: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([d[at], d[at + 1]])
}

#[inline(always)]
pub fn read_u32(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

#[inline(always)]
pub fn read_u64(d: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        d[at],
        d[at + 1],
        d[at + 2],
        d[at + 3],
        d[at + 4],
        d[at + 5],
        d[at + 6],
        d[at + 7],
    ])
}

#[inline(always)]
pub fn read_32(d: &[u8], at: usize) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(&d[at..at + 32]);
    out
}
