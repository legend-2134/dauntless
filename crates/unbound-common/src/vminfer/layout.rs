//! Zero-copy account layouts.

use super::arch::{Cfg, LANES, MAX_TOKENS, MAX_USED};
use super::fx::bfp_bytes;
use super::kernels::Acc;

pub const HEADER_DISC: u64 = 0x9c41_d7e2_5a0b_83f6;
pub const LANE_DISC: u64 = 0xb36e_08fd_c274_1a95;
pub const SLAB_DISC: u64 = 0xe7a5_9310_4dcb_f268;
pub const INDEX_DISC: u64 = 0xd182_6fb9_07e4_ac53;
pub const RECEIPT_DISC: u64 = 0xa90f_be36_71d8_54c2;

pub const IX_FREEZE_INDEX: u8 = 0x00;
pub const IX_INIT_SESSION: u8 = 0x01;
pub const IX_BEGIN_PHASE: u8 = 0x02;
pub const IX_STREAM_TILE: u8 = 0x03;
pub const IX_ADVANCE: u8 = 0x04;
pub const IX_CLOSE: u8 = 0x05;

pub const INDEX_SEED: &[u8] = &[0x7b, 0xe1, 0x94, 0x0c, 0xd8, 0x33, 0xaf, 0x52];
pub const HEADER_SEED: &[u8] = &[0xc9, 0x16, 0xf4, 0x8d, 0x21, 0xba, 0x05, 0x9e];
pub const LANE_SEED: &[u8] = &[0x3d, 0xa8, 0xd6, 0x11, 0xe2, 0x97, 0x8b, 0xf0];
pub const RECEIPT_SEED: &[u8] = &[0x84, 0xfb, 0x02, 0xc5, 0xee, 0x19, 0xb7, 0xd3];

pub const MODE_READY: u32 = 1;
pub const MODE_STREAM: u32 = 2;
pub const MODE_DONE: u32 = 3;

/// Frozen commitment to one model's weight tree (128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorIndex {
    pub disc: u64,
    pub frozen: u8,
    pub bump: u8,
    pub reserved: [u8; 2],
    pub n_phases: u32,
    pub manifest: [u8; 32],
    pub gguf_sha256: [u8; 32],
    /// First 16 bytes of the geometry hash; the full hash is folded into `phase_root`.
    pub cfg_hash: [u8; 16],
    pub phase_root: [u8; 32],
}
pub const INDEX_SIZE: usize = 128;

/// Final result of a session (232 bytes), also kept in the header until it closes. Once
/// `CloseSession` copies it out, no instruction writes or closes it again.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Receipt {
    pub disc: u64,
    /// Slot of `InitSession`.
    pub start_slot: u64,
    pub completed_slot: u64,
    /// Weight tiles verified against the frozen index.
    pub total_tiles: u64,
    pub prompt_len: u8,
    pub n_out: u8,
    pub bump: u8,
    pub reserved: [u8; 5],
    pub manifest: [u8; 32],
    /// The frozen `TensorIndex` account the run was checked against.
    pub index: [u8; 32],
    pub gguf_sha256: [u8; 32],
    pub logits_sha256: [u8; 32],
    /// Prompt followed by output, 20 bits are enough but u32 keeps it simple.
    pub tokens: [u32; MAX_TOKENS],
}
pub const RECEIPT_SIZE: usize = 232;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Header {
    pub disc: u64,
    pub cfg: Cfg,
    pub index: [u8; 32],
    pub manifest: [u8; 32],
    pub gguf_sha256: [u8; 32],
    pub phase_root: [u8; 32],
    pub slab: [u8; 32],
    pub authority: [u8; 32],
    pub refund_to: [u8; 32],
    pub nonce: u64,
    pub n_phases: u32,
    pub lane_bumps: [u8; LANES],
    pub bump: u8,
    pub pad: [u8; 3],

    pub prompt_len: u32,
    pub max_new: u32,
    pub n_out: u32,
    pub tokens: [u32; MAX_TOKENS + 1],

    /// Cursor: position, stage, program counter, chunk.
    pub tok: u32,
    pub stage: u32,
    pub pc: u32,
    pub chunk: u32,
    pub mode: u32,

    /// Active phase.
    pub epoch: u32,
    pub phase: u32,
    pub ty: u32,
    pub ne0: u32,
    pub rows: u32,
    pub x_frac: u32,
    pub only_lane: u32,
    pub only_tile: u32,

    pub selected: [u32; MAX_USED],
    pub pad2: u32,
    /// Router weights of the selected experts and of the shared expert, Q24.
    pub weights: [i64; MAX_USED],
    pub shared_weight: i64,

    pub best_logit: i64,
    pub best_id: u32,
    pub pad3: u32,
    pub total_tiles: u64,
    pub logits_sha256: [u8; 32],
    pub receipt: Receipt,
    pub lane_roots: [[u8; 32]; LANES],
}
pub const HEADER_SIZE: usize = core::mem::size_of::<Header>();

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LaneHead {
    pub disc: u64,
    pub header: [u8; 32],
    pub lane: u32,
    pub epoch: u32,
    pub completed: u32,
    pub pad: u32,
    pub bitmap: [u64; 4],
    pub reserved: [u64; 5],
}
pub const LANE_HEAD: usize = 128;
pub const LANE_DATA: usize = 8192;
pub const LANE_SIZE: usize = LANE_HEAD + LANE_DATA;
pub const MAX_LANE_TILES: u32 = 256;

const _: () = assert!(core::mem::size_of::<TensorIndex>() == INDEX_SIZE);
const _: () = assert!(core::mem::size_of::<Receipt>() == RECEIPT_SIZE);
const _: () = assert!(core::mem::size_of::<LaneHead>() == LANE_HEAD);
const _: () = assert!(HEADER_SIZE % 8 == 0 && HEADER_SIZE <= 10_240);

/// Types whose every bit pattern is valid and that have no padding.
///
/// # Safety
/// Implementors must be `repr(C)` plain integers without implicit padding.
pub unsafe trait Pod: Copy {}
unsafe impl Pod for TensorIndex {}
unsafe impl Pod for Receipt {}
unsafe impl Pod for Header {}
unsafe impl Pod for LaneHead {}
unsafe impl Pod for i64 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for Acc {}

pub fn cast<T: Pod>(b: &[u8]) -> Option<&T> {
    cast_slice(b.get(..core::mem::size_of::<T>())?)?.first()
}

pub fn cast_mut<T: Pod>(b: &mut [u8]) -> Option<&mut T> {
    cast_slice_mut(b.get_mut(..core::mem::size_of::<T>())?)?.first_mut()
}

pub fn cast_slice<T: Pod>(b: &[u8]) -> Option<&[T]> {
    if b.as_ptr() as usize % core::mem::align_of::<T>() != 0 {
        return None;
    }
    // SAFETY: aligned, in bounds, and `Pod` accepts every bit pattern.
    Some(unsafe {
        core::slice::from_raw_parts(b.as_ptr().cast(), b.len() / core::mem::size_of::<T>())
    })
}

pub fn cast_slice_mut<T: Pod>(b: &mut [u8]) -> Option<&mut [T]> {
    if b.as_ptr() as usize % core::mem::align_of::<T>() != 0 {
        return None;
    }
    // SAFETY: as above, and the borrow is exclusive.
    Some(unsafe {
        core::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), b.len() / core::mem::size_of::<T>())
    })
}

pub fn bytes_of<T: Pod>(v: &T) -> &[u8] {
    // SAFETY: `Pod` has no padding, so every byte is initialized.
    unsafe { core::slice::from_raw_parts((v as *const T).cast(), core::mem::size_of::<T>()) }
}

/// Word region `[start, start + len)` of the slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reg {
    pub at: usize,
    pub len: usize,
}

/// Slab map, in 8-byte words.
#[derive(Clone, Copy, Debug)]
pub struct Regions {
    /// Quantized phase input and its sums over 16 entries.
    pub x: Reg,
    pub bs: Reg,
    /// The parallel residual streams, their normed copy and the mixer gate.
    pub res: Reg,
    pub xn: Reg,
    pub gate: Reg,
    pub inj: Reg,
    pub lo: Reg,
    pub mix: Reg,
    pub blk: Reg,
    pub out: Reg,
    pub proj: Reg,
    pub conv: Reg,
    pub ba: Reg,
    pub aux: Reg,
    pub y: Reg,
    pub gu: Reg,
    pub h: Reg,
    pub logr: Reg,
    pub tmp: Reg,
    /// Recurrent and attention history.
    pub conv_hist: Reg,
    pub gdn_k: Reg,
    pub gdn_u: Reg,
    pub gdn_g: Reg,
    pub kv: Reg,
    pub words: usize,
}

pub const SLAB_HEAD_WORDS: usize = 8;

impl Regions {
    pub fn new(c: &Cfg, positions: u32) -> Self {
        let mut at = SLAB_HEAD_WORDS;
        let mut r = |len: u32| {
            let g = Reg { at, len: len as usize };
            at += len as usize;
            g
        };
        let ds = bfp_bytes(c.d_state as usize) as u32 / 8;
        let hd = bfp_bytes(c.head_dim as usize) as u32 / 8;
        let full = c.full_before(c.n_layer);
        let gdn = c.n_layer - full;
        let dot_in = c.hc_dim().max(c.v_dim()).max(c.attn_dim()).max(c.n_ff).max(c.n_ff_sh);
        let blocks = c.conv_dim() / c.d_state;
        let regs = Self {
            x: r(dot_in.max(c.d_conv * c.conv_dim())),
            bs: r(dot_in / 16),
            res: r(c.hc_dim()),
            xn: r(c.hc_dim()),
            gate: r(c.hc_dim()),
            inj: r(c.hc),
            lo: r(c.hc_rank),
            mix: r(c.n_embd),
            blk: r(c.n_embd),
            out: r(c.n_embd.max(c.hc_rank + c.hc)),
            proj: r((c.conv_dim() + c.v_dim()).max(2 * (c.attn_dim() + c.n_kv * c.head_dim))),
            conv: r(c.conv_dim()),
            ba: r(2 * c.v_heads),
            aux: r((2 * c.v_heads + c.d_state).max(2 * c.head_dim)),
            y: r(c.v_dim().max(c.attn_dim())),
            gu: r(2 * c.n_ff.max(c.n_ff_sh)),
            h: r(c.n_ff.max(c.n_ff_sh)),
            logr: r(c.n_expert + 1),
            tmp: r(1024),
            conv_hist: r(gdn * conv_slots(c, positions) * blocks * ds),
            gdn_k: r(gdn * positions * c.k_heads * ds),
            gdn_u: r(gdn * positions * c.v_heads * ds),
            gdn_g: r(gdn * positions * c.v_heads),
            kv: r(full * positions * c.n_kv * 2 * hd),
            words: 0,
        };
        Self { words: at, ..regs }
    }

    pub fn bytes(&self) -> usize {
        self.words * 8
    }
}

/// Past positions the causal convolution has to keep.
pub const fn conv_slots(c: &Cfg, positions: u32) -> u32 {
    if positions - 1 < c.d_conv - 1 {
        positions - 1
    } else {
        c.d_conv - 1
    }
}

/// Exclusive view of the slab that hands out several disjoint regions at once.
pub struct Slab<'a> {
    base: *mut i64,
    words: usize,
    _own: core::marker::PhantomData<&'a mut [i64]>,
}

impl<'a> Slab<'a> {
    pub fn new(b: &'a mut [u8]) -> Option<Self> {
        let w: &mut [i64] = cast_slice_mut(b)?;
        Some(Self { base: w.as_mut_ptr(), words: w.len(), _own: core::marker::PhantomData })
    }

    /// # Safety
    /// Callers must not hold two overlapping regions at the same time. Distinct fields of
    /// [`Regions`] never overlap.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get(&self, r: Reg) -> &'a mut [i64] {
        if r.at + r.len > self.words {
            return &mut [];
        }
        core::slice::from_raw_parts_mut(self.base.add(r.at), r.len)
    }

    /// Same as [`Slab::get`] for a packed history region.
    ///
    /// # Safety
    /// As for [`Slab::get`].
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_bytes(&self, r: Reg) -> &'a mut [u8] {
        if r.at + r.len > self.words {
            return &mut [];
        }
        core::slice::from_raw_parts_mut(self.base.add(r.at).cast(), r.len * 8)
    }
}
