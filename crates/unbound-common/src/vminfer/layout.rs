//! Zero-copy account layouts.

use super::arch::{Cfg, LANES, MAX_BATCH, MAX_TOKENS, MAX_UNION, MAX_USED};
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
pub const IX_GROW_LANES: u8 = 0x06;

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

    /// Cursor: first position of the batch, stage, program counter, chunk.
    pub tok: u32,
    pub stage: u32,
    pub pc: u32,
    pub chunk: u32,
    pub mode: u32,
    /// Positions `tok..tok + nb` go through the layers together. Steps that run once per
    /// position are at position `tok + bpos`.
    pub nb: u32,
    pub bpos: u32,
    pub n_union: u32,

    /// Active phase.
    pub epoch: u32,
    pub phase: u32,
    pub ty: u32,
    pub ne0: u32,
    pub rows: u32,
    pub only_lane: u32,
    pub only_tile: u32,
    pub pad2: u32,
    /// Fraction bits of the quantized input of each accumulator slot.
    pub x_frac: [u32; MAX_BATCH],

    /// Experts each position of the batch chose, and their union in streaming order.
    pub selected: [[u32; MAX_USED]; MAX_BATCH],
    pub union: [u32; MAX_UNION],
    /// Router weights of each position's experts and of the shared expert, Q24.
    pub weights: [[i64; MAX_USED]; MAX_BATCH],
    pub shared_weight: [i64; MAX_BATCH],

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
/// One 16-byte accumulator per row for every position of a batch: the widest matrix has 384
/// rows per lane.
pub const LANE_DATA: usize = MAX_BATCH * 384 * 16;
pub const LANE_SIZE: usize = LANE_HEAD + LANE_DATA;
/// A program can give an account it creates at most 10,240 bytes in one instruction. InitSession
/// opens each lane at this size with the rent of a full lane, and GrowLanes, the next instruction
/// of the same transaction, extends it with zeros to `LANE_SIZE`.
pub const LANE_OPEN: usize = if LANE_SIZE < 10_240 { LANE_SIZE } else { 10_240 };
pub const MAX_LANE_TILES: u32 = 256;

const _: () = assert!(core::mem::size_of::<TensorIndex>() == INDEX_SIZE);
const _: () = assert!(core::mem::size_of::<Receipt>() == RECEIPT_SIZE);
const _: () = assert!(core::mem::size_of::<LaneHead>() == LANE_HEAD);
const _: () = assert!(HEADER_SIZE % 8 == 0 && HEADER_SIZE <= 10_240);
// `Pod` needs a header without padding: the u32 fields before the i64 ones come in even numbers.
const _: () = assert!(
    core::mem::offset_of!(Header, weights) == core::mem::offset_of!(Header, union) + 4 * MAX_UNION
        && core::mem::offset_of!(Header, tok) % 8 == 0
);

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
///
/// Shared by the whole batch: the quantized phase input (one slot per position), loaded
/// auxiliary weights, scratch, and the recurrent and attention history. Every position has its
/// own copy of the rest. Inside a position's copy the three parts of a layer reuse one area:
/// the mixer (`xn`, `gate`, `lo`), the attention block (`proj`, `conv`, `ba`, `y`) and the
/// feed-forward block (`logr`, `gu`, `h`) are never alive at the same time, and no step takes
/// regions of two of them at once.
#[derive(Clone, Copy, Debug)]
pub struct Regions {
    /// Quantized phase input and its sums over 16 entries; slot `i` starts `i * xs` words in.
    pub x: Reg,
    pub bs: Reg,
    pub xs: usize,
    pub aux: Reg,
    pub tmp: Reg,
    /// The parallel residual streams, the mixer's injection weights, its output, the block
    /// output and the matrix output that the vector steps read.
    pub res: Reg,
    pub inj: Reg,
    pub mix: Reg,
    pub blk: Reg,
    pub out: Reg,
    pub xn: Reg,
    pub gate: Reg,
    pub lo: Reg,
    pub proj: Reg,
    pub conv: Reg,
    pub ba: Reg,
    pub y: Reg,
    pub logr: Reg,
    pub gu: Reg,
    pub h: Reg,
    /// Words between the copies of two positions.
    pub stride: usize,
    /// Recurrent and attention history.
    pub conv_hist: Reg,
    pub gdn_k: Reg,
    pub gdn_u: Reg,
    pub gdn_g: Reg,
    pub kv: Reg,
    pub words: usize,
}

pub const SLAB_HEAD_WORDS: usize = 8;

/// The whole session is one batch: the prompt fits in it and nothing is generated after the
/// first output token, so each layer's history is dead once the layer is done.
pub const fn single_batch(prompt_len: u32, max_new: u32) -> bool {
    prompt_len as usize <= MAX_BATCH && max_new == 1
}

impl Regions {
    pub fn new(c: &Cfg, prompt_len: u32, max_new: u32) -> Self {
        let positions = prompt_len + max_new - 1;
        let copies = prompt_len.clamp(1, MAX_BATCH as u32) as usize;
        let single = single_batch(prompt_len, max_new);
        let mut at = SLAB_HEAD_WORDS;
        fn take(at: &mut usize, len: usize) -> Reg {
            let g = Reg { at: *at, len };
            *at += len;
            g
        }
        let w = |v: u32| v as usize;
        let ds = bfp_bytes(w(c.d_state)) / 8;
        let hd = bfp_bytes(w(c.head_dim)) / 8;
        let full = w(c.full_before(c.n_layer));
        let gdn = w(c.n_layer) - full;
        let (gdn_layers, full_layers) = if single { (gdn.min(1), full.min(1)) } else { (gdn, full) };
        let blocks = w(c.conv_dim() / c.d_state);
        let p = w(positions);
        let xs = w(c.hc_dim().max(c.v_dim()).max(c.attn_dim()).max(c.n_ff).max(c.n_ff_sh));

        let x = take(&mut at, (copies * xs).max(w(c.d_conv * c.conv_dim())));
        let bs = take(&mut at, copies * xs / 16);
        let aux = take(&mut at, w((2 * c.v_heads + c.d_state).max(2 * c.head_dim)));
        let tmp = take(&mut at, 1024);
        let base = at;
        let res = take(&mut at, w(c.hc_dim()));
        let inj = take(&mut at, w(c.hc));
        let mix = take(&mut at, w(c.n_embd));
        let blk = take(&mut at, w(c.n_embd));
        let out = take(&mut at, w(c.n_embd.max(c.hc_rank + c.hc)));
        let shared = at;
        let part = |lens: &[usize]| {
            let mut a = shared;
            let regs: [Reg; 4] = core::array::from_fn(|i| {
                let len = lens.get(i).copied().unwrap_or(0);
                let g = Reg { at: a, len };
                a += len;
                g
            });
            (regs, a)
        };
        let ([xn, gate, lo, _], e1) = part(&[w(c.hc_dim()), w(c.hc_dim()), w(c.hc_rank)]);
        let ([proj, conv, ba, y], e2) = part(&[
            w((c.conv_dim() + c.v_dim()).max(2 * (c.attn_dim() + c.n_kv * c.head_dim))),
            w(c.conv_dim()),
            w(2 * c.v_heads),
            w(c.v_dim().max(c.attn_dim())),
        ]);
        let ([logr, gu, h, _], e3) = part(&[w(c.n_expert + 1), w(2 * c.n_ff.max(c.n_ff_sh)), w(c.n_ff.max(c.n_ff_sh))]);
        let stride = e1.max(e2).max(e3) - base;
        at = base + copies * stride;
        let conv_hist = take(&mut at, gdn_layers * w(conv_slots(c, positions)) * blocks * ds);
        let gdn_k = take(&mut at, gdn_layers * p * w(c.k_heads) * ds);
        let gdn_u = take(&mut at, gdn_layers * p * w(c.v_heads) * ds);
        let gdn_g = take(&mut at, gdn_layers * p * w(c.v_heads));
        let kv = take(&mut at, full_layers * p * w(c.n_kv) * 2 * hd);
        Self {
            x, bs, xs, aux, tmp, res, inj, mix, blk, out, xn, gate, lo, proj, conv, ba, y, logr, gu, h,
            stride, conv_hist, gdn_k, gdn_u, gdn_g, kv, words: at,
        }
    }

    pub fn bytes(&self) -> usize {
        self.words * 8
    }

    /// The map with the per-position regions of position `b` of the batch.
    pub fn pos(&self, b: u32) -> Self {
        let d = b as usize * self.stride;
        let m = |g: Reg| Reg { at: g.at + d, len: g.len };
        Self {
            res: m(self.res),
            inj: m(self.inj),
            mix: m(self.mix),
            blk: m(self.blk),
            out: m(self.out),
            xn: m(self.xn),
            gate: m(self.gate),
            lo: m(self.lo),
            proj: m(self.proj),
            conv: m(self.conv),
            ba: m(self.ba),
            y: m(self.y),
            logr: m(self.logr),
            gu: m(self.gu),
            h: m(self.h),
            ..*self
        }
    }

    /// Input slot `i` of a batched matrix, and its sums.
    pub fn x_slot(&self, i: u32) -> (Reg, Reg) {
        let i = i as usize;
        (Reg { at: self.x.at + i * self.xs, len: self.xs }, Reg { at: self.bs.at + i * self.xs / 16, len: self.xs / 16 })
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
