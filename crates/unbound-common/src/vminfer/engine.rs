//! The state machine shared by the on-chain program and the host reference runner.
//!
//! A session repeats three moves until `MODE_DONE`: [`begin_phase`] opens one weight matrix,
//! [`stream_tile`] feeds its tiles in any order, [`advance`] folds a finished matrix into the
//! slab or runs one chunk of a non-linear step.

use super::arch::*;
use super::fx::*;
use super::kernels::{self, acc_round, type_info, Acc};
use super::layout::*;

/// SHA-256 over concatenated parts (syscall on chain, `sha2` on the host).
pub trait Sha {
    fn hashv(parts: &[&[u8]]) -> [u8; 32];
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Layout = 0x100,
    Config,
    Mode,
    Cursor,
    PhaseProof,
    TileProof,
    TileIndex,
    TileSize,
    Lane,
    Epoch,
    Incomplete,
    TensorType,
    Prompt,
}

type Res<T = ()> = Result<T, Fault>;

#[inline(always)]
fn need(ok: bool, f: Fault) -> Res {
    if ok {
        Ok(())
    } else {
        Err(f)
    }
}

pub fn node_hash<S: Sha>(l: &[u8; 32], r: &[u8; 32]) -> [u8; 32] {
    S::hashv(&[&[1], l, r])
}

pub fn tile_leaf<S: Sha>(lane: u32, tile: u32, payload: &[u8]) -> [u8; 32] {
    let t = (tile as u16).to_le_bytes();
    S::hashv(&[&[0, lane as u8, t[0], t[1]], payload])
}

pub fn phase_leaf<S: Sha>(phase: u32, ty: u32, shape: &Shape, roots: &[u8]) -> [u8; 32] {
    let mut d = [2u8; 17];
    d[1..5].copy_from_slice(&phase.to_le_bytes());
    d[5..9].copy_from_slice(&ty.to_le_bytes());
    d[9..13].copy_from_slice(&shape.ne0.to_le_bytes());
    d[13..17].copy_from_slice(&shape.rows.to_le_bytes());
    S::hashv(&[&d, roots])
}

pub const fn tree_depth(leaves: u32) -> u32 {
    if leaves <= 1 {
        0
    } else {
        32 - (leaves - 1).leading_zeros()
    }
}

/// Root implied by a leaf, its position and its sibling path (32 bytes per level).
#[inline(never)]
pub fn climb<S: Sha>(mut h: [u8; 32], mut at: u32, path: &[u8]) -> [u8; 32] {
    for sib in path.chunks_exact(32) {
        h = if at & 1 == 0 {
            S::hashv(&[&[1], &h, sib])
        } else {
            S::hashv(&[&[1], sib, &h])
        };
        at >>= 1;
    }
    h
}

/// Root that the frozen index stores: the tree root bound to the model geometry.
pub fn bind_root<S: Sha>(tree: &[u8; 32], cfg: &Cfg) -> [u8; 32] {
    S::hashv(&[&[3], tree, &cfg.to_bytes()])
}

impl Header {
    pub fn op(&self) -> Op {
        self.cfg.op(self.stage, self.pc, &self.union[..self.n_union as usize])
    }

    pub fn positions(&self) -> u32 {
        self.prompt_len + self.max_new - 1
    }

    /// Position a per-position step works on.
    pub fn pos(&self) -> u32 {
        self.tok + self.bpos
    }

    pub fn regions(&self) -> Regions {
        Regions::new(&self.cfg, self.prompt_len, self.max_new)
    }

    /// Each layer's history only lives while the layer runs.
    pub fn single(&self) -> bool {
        single_batch(self.prompt_len, self.max_new)
    }

    /// Value an `AdvanceBarrier` must quote, so stale or reordered steps are rejected.
    pub fn cursor(&self) -> u64 {
        (self.tok as u64) << 48
            | (self.stage as u64) << 40
            | (self.bpos as u64) << 32
            | (self.pc as u64) << 16
            | (self.mode as u64) << 14
            | self.chunk as u64
    }

    pub fn emb_phase(&self) -> u32 {
        self.tokens[self.pos() as usize] / EMB_ROWS
    }

    /// The current matrix runs once for the whole batch: a layer matrix of row dot products.
    /// Everything else runs once per position.
    pub fn batched(&self) -> bool {
        match self.op() {
            Op::Mat(m) => self.stage >= 1 && self.stage <= self.cfg.n_layer && self.shape(m).kind == Kind::Dot,
            _ => false,
        }
    }

    /// Accumulator slots of the current matrix.
    pub fn slots(&self) -> u32 {
        if self.batched() {
            self.nb
        } else {
            1
        }
    }

    /// Whether position `b` of the batch takes part in the current step: only the last one
    /// needs the output head, auxiliary weights load once, and a routed expert serves the
    /// positions that chose it.
    pub fn active(&self, b: u32) -> bool {
        if b >= self.nb {
            return false;
        }
        if self.stage > self.cfg.n_layer {
            return b + 1 == self.nb;
        }
        if let Op::Mat(m) = self.op() {
            if self.shape(m).kind == Kind::Load {
                return b == 0;
            }
        }
        match self.cfg.routed_slot(self.stage, self.pc, self.n_union) {
            Some(slot) => {
                let e = self.union[slot as usize];
                self.selected[b as usize][..self.cfg.n_used as usize].contains(&e)
            }
            None => true,
        }
    }

    fn next_active(&self, from: u32) -> Option<u32> {
        (from..self.nb).find(|&b| self.active(b))
    }

    pub fn shape(&self, m: Mat) -> Shape {
        self.cfg.shape(m, self.emb_phase())
    }

    pub fn phase_of(&self, m: Mat) -> u32 {
        self.cfg.phase_index(self.stage.saturating_sub(1), m, self.emb_phase())
    }

    /// Chunks the current step takes in its current mode.
    pub fn chunks(&self) -> u32 {
        match self.op() {
            Op::Mat(m) => {
                let shape = self.shape(m);
                Cut::new(&shape, self.ty)
                    .map_or(1, |c| (LANES as u32).div_ceil(c.lanes_per_reduce(self.slots())))
            }
            Op::Vec(v) => self.cfg.vec_chunks(v),
            Op::End => 0,
        }
    }

    /// Tiles lane `lane` must receive in the active phase.
    pub fn expected(&self, shape: &Shape, cut: &Cut, lane: u32) -> u32 {
        if shape.kind == Kind::Row {
            (lane == self.only_lane) as u32
        } else {
            cut.lane_tiles(shape, lane)
        }
    }

    /// Writes the fields of a fresh session. Keys and bumps are the caller's job.
    pub fn start(&mut self, cfg: &Cfg, prompt: &[u32], max_new: u32) -> Res {
        need(cfg.valid(), Fault::Config)?;
        let n = prompt.len() + max_new as usize;
        need(!prompt.is_empty() && max_new > 0 && n <= MAX_TOKENS, Fault::Prompt)?;
        for (i, &t) in prompt.iter().enumerate() {
            need(t < cfg.n_vocab, Fault::Prompt)?;
            self.tokens[i] = t;
        }
        self.disc = HEADER_DISC;
        self.cfg = *cfg;
        self.n_phases = cfg.n_phases();
        self.prompt_len = prompt.len() as u32;
        self.max_new = max_new;
        self.nb = self.prompt_len.min(MAX_BATCH as u32);
        self.mode = MODE_READY;
        self.best_logit = i64::MIN;
        Ok(())
    }

    /// Moves the cursor to the next step of the schedule.
    ///
    /// A per-position step runs for every active position before the schedule moves on, except
    /// the vector step that prepares a per-position matrix's input (`RmsRes` before `HcNorm`,
    /// `ConvPrep` before `Conv`): the input area is shared, so that pair runs position by
    /// position.
    pub fn step_done(&mut self) {
        self.chunk = 0;
        self.mode = MODE_READY;
        if !self.batched() {
            let local = |op: Op| matches!(op, Op::Mat(Mat::HcNorm(_) | Mat::Conv));
            let next = self.cfg.op(self.stage, self.pc + 1, &self.union[..self.n_union as usize]);
            if local(next) {
                self.pc += 1;
                return;
            }
            if let Some(b) = self.next_active(self.bpos + 1) {
                if local(self.op()) {
                    self.pc -= 1;
                }
                self.bpos = b;
                return;
            }
        }
        self.pc += 1;
        if self.op() == Op::End {
            self.pc = 0;
            self.stage += 1;
            if self.stage == self.cfg.n_layer + 1 && self.tok + self.nb < self.prompt_len {
                // only the last prompt position needs logits: on to the next batch
                self.tok += self.nb;
                self.nb = (self.prompt_len - self.tok).min(MAX_BATCH as u32);
                self.stage = 0;
            }
        }
        self.bpos = self.next_active(0).unwrap_or(0);
    }
}

/// Where a matrix phase reads its input and writes its output.
fn wiring(r: &Regions, c: &Cfg, m: Mat) -> (Option<Reg>, Reg) {
    let part = |g: Reg, at: u32, len: u32| Reg { at: g.at + at as usize, len: len as usize };
    let kv = c.n_kv * c.head_dim;
    match m {
        Mat::Embed => (None, r.res),
        Mat::HcNorm(_) => (None, r.xn),
        Mat::HcDown(_) => (Some(r.xn), r.out),
        Mat::HcUp(_) => (Some(r.lo), r.gate),
        Mat::QkvGate => (Some(r.mix), r.proj),
        Mat::BetaAlpha => (Some(r.mix), r.ba),
        Mat::Conv => (None, r.conv),
        Mat::AuxGdn | Mat::AuxQsa => (None, r.aux),
        Mat::SsmOut => (Some(part(r.y, 0, c.v_dim())), r.blk),
        Mat::Q => (Some(r.mix), r.proj),
        Mat::K => (Some(r.mix), part(r.proj, 2 * c.attn_dim(), kv)),
        Mat::V => (Some(r.mix), part(r.proj, 2 * c.attn_dim() + kv, kv)),
        Mat::AttnOut => (Some(part(r.y, 0, c.attn_dim())), r.blk),
        Mat::Router => (Some(r.mix), r.logr),
        Mat::ShGateUp | Mat::ExpGateUp(_) => (Some(r.mix), r.gu),
        Mat::ShDown => (Some(part(r.h, 0, c.n_ff_sh)), r.out),
        Mat::ExpDown(_) => (Some(part(r.h, 0, c.n_ff)), r.out),
        Mat::LmHead(_) => (Some(r.mix), r.out),
    }
}

/// Scales `src` to 20-bit magnitudes and sums every 16 entries. Returns the fraction bits.
#[inline(never)]
fn quantize(src: &[i64], x: &mut [i64], bs: &mut [i64]) -> u32 {
    let m = max_abs(src);
    let left = if m == 0 { 0 } else { norm_shift(m, 20) };
    for ((s, d), b) in src.chunks_exact(16).zip(x.chunks_exact_mut(16)).zip(bs) {
        let mut sum = 0;
        for (&s, d) in s.iter().zip(d) {
            let q = shift(s, left);
            *d = q;
            sum += q;
        }
        *b = sum;
    }
    (FRAC as i32 + left) as u32
}

/// Opens the matrix the cursor points at. `roots` are the 32 lane roots, `path` proves them
/// against the phase-tree root in the header.
#[inline(never)]
pub fn begin_phase<S: Sha>(
    h: &mut Header,
    slab: &mut [u8],
    ty: u32,
    roots: &[u8],
    path: &[u8],
    verify: bool,
) -> Res {
    need(h.mode == MODE_READY, Fault::Mode)?;
    let Op::Mat(m) = h.op() else {
        return Err(Fault::Mode);
    };
    let shape = h.shape(m);
    let phase = h.phase_of(m);
    let cut = Cut::new(&shape, ty).ok_or(Fault::TensorType)?;
    need(cut.lane_tiles(&shape, 0) <= MAX_LANE_TILES, Fault::TensorType)?;
    if verify {
        need(roots.len() == 32 * LANES, Fault::PhaseProof)?;
        need(path.len() as u32 == 32 * tree_depth(h.n_phases), Fault::PhaseProof)?;
        let leaf = phase_leaf::<S>(phase, ty, &shape, roots);
        need(climb::<S>(leaf, phase, path) == h.phase_root, Fault::PhaseProof)?;
        for (d, s) in h.lane_roots.iter_mut().zip(roots.chunks_exact(32)) {
            d.copy_from_slice(s);
        }
    }
    let r = h.regions();
    let s = Slab::new(slab).ok_or(Fault::Layout)?;
    let batched = h.batched();
    for slot in 0..h.slots() {
        if batched && !h.active(slot) {
            continue;
        }
        let rb = r.pos(if batched { slot } else { h.bpos });
        let (x, bs) = r.x_slot(slot);
        h.x_frac[slot as usize] = match wiring(&rb, &h.cfg, m).0 {
            // SAFETY: the input region is never `x` or `bs`.
            Some(src) => unsafe { quantize(s.get(src), s.get(x), s.get(bs)) },
            None if m == Mat::Conv => 16,
            None => 20,
        };
    }
    if shape.kind == Kind::Row {
        let row = h.tokens[h.pos() as usize] % EMB_ROWS;
        h.only_lane = row / cut.rows_per_lane;
        h.only_tile = row % cut.rows_per_lane;
    }
    h.phase = phase;
    h.ty = ty;
    h.ne0 = shape.ne0;
    h.rows = shape.rows;
    h.epoch += 1;
    h.chunk = 0;
    h.mode = MODE_STREAM;
    Ok(())
}

/// Resets a lane for the phase that [`begin_phase`] just opened.
#[inline(always)]
pub fn clear_lane(h: &Header, lane: &mut [u8]) -> Res {
    let used = match h.op() {
        Op::Mat(Mat::Embed) => 0,
        _ => h.rows.div_ceil(LANES as u32) as usize * 16 * h.slots() as usize,
    };
    let (head, data) = lane.split_at_mut(LANE_HEAD);
    let head: &mut LaneHead = cast_mut(head).ok_or(Fault::Layout)?;
    head.epoch = h.epoch;
    head.completed = 0;
    head.bitmap = [0; 4];
    data[..used].fill(0);
    Ok(())
}

/// Feeds one tile. Returns `false` if the lane already had it.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn stream_tile<S: Sha>(
    h: &Header,
    slab: &[u8],
    lane: &mut [u8],
    lane_id: u32,
    tile: u32,
    path: &[u8],
    payload: &[u8],
    verify: bool,
) -> Res<bool> {
    need(h.mode == MODE_STREAM, Fault::Mode)?;
    need(lane.len() == LANE_SIZE && lane_id < LANES as u32, Fault::Lane)?;
    let (head, data) = lane.split_at_mut(LANE_HEAD);
    let head: &mut LaneHead = cast_mut(head).ok_or(Fault::Layout)?;
    need(head.lane == lane_id, Fault::Lane)?;
    need(head.epoch == h.epoch, Fault::Epoch)?;
    let Op::Mat(m) = h.op() else {
        return Err(Fault::Mode);
    };
    let shape = h.shape(m);
    let cut = Cut::new(&shape, h.ty).ok_or(Fault::TensorType)?;
    let tiles = cut.lane_tiles(&shape, lane_id);
    need(tile < tiles, Fault::TileIndex)?;
    if shape.kind == Kind::Row {
        need(lane_id == h.only_lane && tile == h.only_tile, Fault::TileIndex)?;
    }
    need(payload.len() as u32 == cut.tile_bytes(&shape, lane_id, tile), Fault::TileSize)?;
    if verify {
        need(path.len() as u32 == 32 * tree_depth(tiles), Fault::TileProof)?;
        let leaf = tile_leaf::<S>(lane_id, tile, payload);
        let root = climb::<S>(leaf, tile, path);
        need(root == h.lane_roots[lane_id as usize], Fault::TileProof)?;
    }
    let (word, bit) = ((tile / 64) as usize, 1u64 << (tile % 64));
    if head.bitmap[word] & bit != 0 {
        return Ok(false);
    }
    head.bitmap[word] |= bit;
    head.completed += 1;

    let first = (tile * cut.tile_blocks) as usize;
    match shape.kind {
        Kind::Row => kernels::decode_row(h.ty, payload, cast_slice_mut(data).ok_or(Fault::Layout)?),
        Kind::Load => {
            kernels::tile_load(h.ty, payload, first, cast_slice_mut(data).ok_or(Fault::Layout)?)
        }
        kind => {
            let r = h.regions();
            let words: &[i64] = cast_slice(slab).ok_or(Fault::Layout)?;
            let reg = |g: Reg| words.get(g.at..g.at + g.len).ok_or(Fault::Layout);
            let local = kind == Kind::Local;
            let skip = if local { lane_id * cut.rows_per_lane * shape.ne0 } else { 0 };
            let acc: &mut [Acc] = cast_slice_mut(data).ok_or(Fault::Layout)?;
            let per = cut.rows_per_lane as usize;
            let batched = h.batched();
            for slot in 0..h.slots() {
                if batched && !h.active(slot) {
                    continue;
                }
                // a per-position matrix of local rows reads the whole input area
                let (x, bs) = if local { (r.x, r.bs) } else { r.x_slot(slot) };
                let at = slot as usize * per;
                kernels::tile_dot(
                    h.ty,
                    payload,
                    first,
                    cut.blocks_per_row as usize,
                    local,
                    &reg(x)?[skip as usize..],
                    reg(bs)?,
                    acc.get_mut(at..at + per).ok_or(Fault::Layout)?,
                );
            }
        }
    }
    Ok(true)
}

/// Runs the step named by `cursor`: one reduce chunk of a fully streamed matrix, or one chunk
/// of a vector op. `lanes` must hold all lanes for a matrix and may be empty otherwise.
/// Returns `true` once the session is finished.
#[inline(never)]
pub fn advance<S: Sha>(
    h: &mut Header,
    slab: &mut [u8],
    lanes: &[&[u8]],
    cursor: u64,
    slot: u64,
) -> Res<bool> {
    need(h.mode != MODE_DONE, Fault::Mode)?;
    need(cursor == h.cursor(), Fault::Cursor)?;
    let r = h.regions();
    let s = Slab::new(slab).ok_or(Fault::Layout)?;
    let last = h.chunk + 1 >= h.chunks();
    match h.op() {
        Op::Mat(m) => {
            need(h.mode == MODE_STREAM, Fault::Mode)?;
            need(lanes.len() == LANES, Fault::Lane)?;
            reduce::<S>(h, &s, &r, m, lanes)?;
        }
        Op::Vec(v) => {
            need(h.mode == MODE_READY, Fault::Mode)?;
            if v == VecOp::Finish {
                return Ok(finish(h, slot));
            }
            run_vec(h, &s, &r, v);
        }
        Op::End => return Err(Fault::Mode),
    }
    if last {
        h.step_done();
    } else {
        h.chunk += 1;
    }
    Ok(false)
}

#[inline(never)]
fn reduce<S: Sha>(h: &mut Header, s: &Slab, r: &Regions, m: Mat, lanes: &[&[u8]]) -> Res {
    let shape = h.shape(m);
    let cut = Cut::new(&shape, h.ty).ok_or(Fault::TensorType)?;
    let frac = type_info(h.ty).ok_or(Fault::TensorType)?.frac;
    let slots = h.slots();
    let batched = h.batched();
    let per = cut.lanes_per_reduce(slots);
    let from = h.chunk * per;
    let to = (from + per).min(LANES as u32);
    for k in from..to {
        let b = lanes[k as usize];
        need(b.len() == LANE_SIZE, Fault::Lane)?;
        let head: &LaneHead = cast(b).ok_or(Fault::Layout)?;
        let want = h.expected(&shape, &cut, k);
        need(head.lane == k && head.epoch == h.epoch, Fault::Epoch)?;
        need(head.completed == want, Fault::Incomplete)?;
        h.total_tiles += want as u64;
        let data = &b[LANE_HEAD..];
        let rows = cut.lane_rows(&shape, k) as usize;
        let row0 = (k * cut.rows_per_lane) as usize;
        match m {
            Mat::Embed => {
                if want == 1 {
                    let src: &[i32] = cast_slice(data).ok_or(Fault::Layout)?;
                    // SAFETY: single live region.
                    spread(src, unsafe { s.get(r.pos(h.bpos).res) }, h.cfg.n_embd as usize);
                }
            }
            Mat::LmHead(seg) => {
                let acc: &[Acc] = cast_slice(&data[..16 * rows]).ok_or(Fault::Layout)?;
                pick(h, acc, frac, seg * LM_ROWS + row0 as u32);
                h.logits_sha256 = S::hashv(&[&h.logits_sha256, &data[..16 * rows]]);
            }
            _ => {
                let lane_rows = cut.rows_per_lane as usize * 16;
                for slot in 0..slots {
                    if batched && !h.active(slot) {
                        continue;
                    }
                    let at = slot as usize * lane_rows;
                    let acc: &[Acc] = cast_slice(&data[at..at + 16 * rows]).ok_or(Fault::Layout)?;
                    let rb = r.pos(if batched { slot } else { h.bpos });
                    // SAFETY: single live region.
                    let dst = unsafe { s.get(wiring(&rb, &h.cfg, m).1) };
                    settle(acc, &mut dst[row0.min(shape.rows as usize)..], frac + h.x_frac[slot as usize] - FRAC);
                }
            }
        }
    }
    Ok(())
}

/// Every residual stream starts as a copy of the embedding.
#[inline(never)]
fn spread(src: &[i32], res: &mut [i64], n: usize) {
    for stream in res.chunks_exact_mut(n) {
        for (d, &v) in stream.iter_mut().zip(src) {
            *d = v as i64;
        }
    }
}

#[inline(never)]
fn settle(acc: &[Acc], dst: &mut [i64], s: u32) {
    for (d, a) in dst.iter_mut().zip(acc) {
        *d = acc_round(a, s);
    }
}

/// Greedy choice; ties keep the lowest token id because rows arrive in ascending order.
#[inline(never)]
fn pick(h: &mut Header, acc: &[Acc], frac: u32, first: u32) {
    let s = frac + h.x_frac[0] - FRAC;
    let (mut best, mut id) = (h.best_logit, h.best_id);
    for (i, a) in acc.iter().enumerate() {
        let v = acc_round(a, s);
        if v > best {
            best = v;
            id = first + i as u32;
        }
    }
    h.best_logit = best;
    h.best_id = id;
}

#[inline(never)]
fn finish(h: &mut Header, slot: u64) -> bool {
    let id = h.best_id;
    h.tokens[(h.prompt_len + h.n_out) as usize] = id;
    h.n_out += 1;
    if h.n_out < h.max_new && id != h.cfg.eos {
        // the new token is the next position, on its own
        h.tok += h.nb;
        h.nb = 1;
        h.bpos = 0;
        h.stage = 0;
        h.pc = 0;
        h.chunk = 0;
        h.best_logit = i64::MIN;
        h.best_id = 0;
        return false;
    }
    h.mode = MODE_DONE;
    let rc = &mut h.receipt;
    rc.disc = RECEIPT_DISC;
    rc.completed_slot = slot;
    rc.total_tiles = h.total_tiles;
    rc.prompt_len = h.prompt_len as u8;
    rc.n_out = h.n_out as u8;
    rc.manifest = h.manifest;
    rc.gguf_sha256 = h.gguf_sha256;
    rc.logits_sha256 = h.logits_sha256;
    rc.tokens.copy_from_slice(&h.tokens[..MAX_TOKENS]);
    true
}

fn run_vec(h: &mut Header, s: &Slab, r: &Regions, v: VecOp) {
    let b = h.bpos;
    let r = &r.pos(b);
    match v {
        VecOp::RmsRes => rms_res(h, s, r),
        VecOp::LoInj(w) => lo_inj(h, s, r, w),
        VecOp::MixGate => mix_gate(h, s, r),
        VecOp::ConvPrep => conv_prep(h, s, r),
        VecOp::GdnK => gdn_k(h, s, r),
        VecOp::GdnV => gdn_v(h, s, r),
        VecOp::KvPush => kv_push(h, s, r),
        VecOp::AttnHead => attn_head(h, s, r),
        VecOp::Route => {
            route(h, s, r, b as usize);
            if b + 1 == h.nb {
                union_of(h);
            }
        }
        VecOp::SwiGlu => swiglu(h, s, r),
        VecOp::Accum(slot) => accum(h, s, r, slot, b as usize),
        VecOp::Combine => combine(h, s, r),
        VecOp::Finish => {}
    }
}

/// The experts of the batch in streaming order: each position's choice in its own order,
/// without repeats. With one position this is its own choice.
#[inline(never)]
fn union_of(h: &mut Header) {
    let mut n = 0;
    for b in 0..h.nb as usize {
        for i in 0..h.cfg.n_used as usize {
            let e = h.selected[b][i];
            if !h.union[..n].contains(&e) {
                h.union[n] = e;
                n += 1;
            }
        }
    }
    h.n_union = n as u32;
}

fn sub(v: &mut [i64], i: usize, n: usize) -> &mut [i64] {
    &mut v[i * n..(i + 1) * n]
}

// In every function below the regions taken from the slab are distinct fields of `Regions`,
// which is what `Slab::get` asks for.

/// `v / d` rounded toward zero. The VM has no signed division instruction.
#[inline(always)]
fn tdiv(v: i64, d: u64) -> i64 {
    let q = (v.unsigned_abs() / d) as i64;
    if v < 0 {
        -q
    } else {
        q
    }
}

#[inline(never)]
fn rms_res(h: &Header, s: &Slab, r: &Regions) {
    let n = h.cfg.n_embd as usize;
    let i = h.chunk as usize;
    let (res, x) = unsafe { (s.get(r.res), s.get(r.x)) };
    norm_into(sub(res, i, n), sub(x, i, n), n as u64, h.cfg.eps_q60, 20);
}

#[inline(never)]
fn lo_inj(h: &Header, s: &Slab, r: &Regions, w: Hc) {
    let hc = h.cfg.hc as u64;
    let rank = h.cfg.hc_rank as usize;
    let (out, lo, inj) = unsafe { (s.get(r.out), s.get(r.lo), s.get(r.inj)) };
    for (d, &v) in lo.iter_mut().zip(out.iter()) {
        *d = silu(tdiv(v, hc));
    }
    if w != Hc::Head {
        for (d, &v) in inj.iter_mut().zip(&out[rank..]) {
            *d = tdiv(v, hc);
        }
    }
}

#[inline(never)]
fn mix_gate(h: &Header, s: &Slab, r: &Regions) {
    let n = h.cfg.n_embd as usize;
    let i = h.chunk as usize;
    let (xn, gate, mix) = unsafe { (s.get(r.xn), s.get(r.gate), s.get(r.mix)) };
    if i == 0 {
        mix.fill(0);
    }
    for ((m, &x), &g) in mix.iter_mut().zip(sub(xn, i, n).iter()).zip(sub(gate, i, n).iter()) {
        *m += rshr(x * sigmoid(g), FRAC);
    }
    if h.chunk + 1 == h.cfg.hc {
        for m in mix {
            *m = tdiv(*m, h.cfg.hc as u64);
        }
    }
}

#[inline(never)]
fn combine(h: &Header, s: &Slab, r: &Regions) {
    let n = h.cfg.n_embd as usize;
    let i = h.chunk as usize;
    let (res, blk, inj) = unsafe { (s.get(r.res), s.get(r.blk), s.get(r.inj)) };
    // the scatter weight is 2 * sigmoid, hence one bit less shift
    let w = sigmoid(inj[i]);
    for (d, &b) in sub(res, i, n).iter_mut().zip(blk.iter()) {
        *d = clamp_abs(*d + rshr(b * w, FRAC - 1), 1 << 40);
    }
}

/// Index of the current layer's history among the recurrent layers. A single-batch session
/// keeps only the layer that is running.
fn gdn_index(h: &Header) -> usize {
    let il = h.stage - 1;
    if h.single() {
        0
    } else {
        (il - h.cfg.full_before(il)) as usize
    }
}

#[inline(never)]
fn conv_prep(h: &Header, s: &Slab, r: &Regions) {
    let c = &h.cfg;
    let ds = c.d_state as usize;
    let taps = c.d_conv as usize;
    let blocks = (c.conv_dim() / c.d_state) as usize;
    let slots = conv_slots(c, h.positions()) as usize;
    let sz = bfp_bytes(ds);
    let t = h.pos() as usize;
    let (proj, x, hist) = unsafe { (s.get(r.proj), s.get(r.x), s.get_bytes(r.conv_hist)) };
    let layer = gdn_index(h) * slots * blocks * sz;
    let from = (h.chunk * CONV_CHUNK) as usize;
    for b in from..(from + CONV_CHUNK as usize).min(blocks) {
        let x = sub(x, b, ds * taps);
        let cur = sub(proj, b, ds);
        for k in 0..taps - 1 {
            let back = taps - 1 - k;
            if t >= back {
                let at = layer + (((t - back) % slots) * blocks + b) * sz;
                bfp_unpack(&hist[at..at + sz], &mut x[k..], taps, 8);
            } else {
                for d in x[k..].iter_mut().step_by(taps) {
                    *d = 0;
                }
            }
        }
        for (d, &v) in x[taps - 1..].iter_mut().step_by(taps).zip(cur.iter()) {
            *d = rshr(v, 8);
        }
        if t + 1 < h.positions() as usize {
            let at = layer + ((t % slots) * blocks + b) * sz;
            bfp_pack(cur, &mut hist[at..at + sz]);
        }
    }
}

/// SiLU then L2 norm of the query and key heads, in place; keys go to the history.
#[inline(never)]
fn gdn_k(h: &Header, s: &Slab, r: &Regions) {
    let c = &h.cfg;
    let ds = c.d_state as usize;
    let kh = c.k_heads as usize;
    let sz = bfp_bytes(ds);
    let (conv, tmp, hist) = unsafe { (s.get(r.conv), s.get(r.tmp), s.get_bytes(r.gdn_k)) };
    let base = (gdn_index(h) * h.positions() as usize + h.pos() as usize) * kh * sz;
    let from = (h.chunk * GDN_K_CHUNK) as usize;
    for i in from..(from + GDN_K_CHUNK as usize).min(kh) {
        for j in [i, kh + i] {
            let v = sub(conv, j, ds);
            for (d, &x) in tmp.iter_mut().zip(v.iter()) {
                *d = silu(x);
            }
            norm_into(&tmp[..ds], v, 1, c.eps_q60, FRAC as i32);
        }
        bfp_pack(sub(conv, kh + i, ds), &mut hist[base + i * sz..base + (i + 1) * sz]);
    }
}

/// Delta rule per value head, with the state kept as a sum of decayed outer products
/// `S_t = sum_s exp(G_t - G_s) u_s k_s^T`.
#[inline(never)]
fn gdn_v(h: &Header, s: &Slab, r: &Regions) {
    let from = (h.chunk * GDN_V_CHUNK) as usize;
    for i in from..(from + GDN_V_CHUNK as usize).min(h.cfg.v_heads as usize) {
        gdn_head(h, s, r, i);
    }
}

#[inline(never)]
fn gdn_head(h: &Header, s: &Slab, r: &Regions, i: usize) {
    let c = &h.cfg;
    let ds = c.d_state as usize;
    let (kh, vh) = (c.k_heads as usize, c.v_heads as usize);
    let sz = bfp_bytes(ds);
    let t = h.pos() as usize;
    let layer = gdn_index(h) * h.positions() as usize;
    let (conv, ba, aux, tmp) = unsafe { (s.get(r.conv), s.get(r.ba), s.get(r.aux), s.get(r.tmp)) };
    let (hk, hu, hg) = unsafe { (s.get_bytes(r.gdn_k), s.get_bytes(r.gdn_u), s.get(r.gdn_g)) };
    let ki = i % kh;
    let (pred, rest) = tmp.split_at_mut(ds);
    let (out, rest) = rest.split_at_mut(ds);
    let u = &mut rest[..ds];
    let q = &conv[ki * ds..(ki + 1) * ds];
    let k = &conv[(kh + ki) * ds..(kh + ki + 1) * ds];
    let v = &conv[(2 * kh + i) * ds..(2 * kh + i + 1) * ds];

    // aux = [a | dt | norm]
    let gate = mul(softplus(ba[vh + i] + aux[vh + i]), aux[i]);
    let prev = if t == 0 { 0 } else { hg[(layer + t - 1) * vh + i] };
    let cum = prev + gate;
    hg[(layer + t) * vh + i] = cum;

    pred.fill(0);
    out.fill(0);
    for p in 0..t {
        let past = hg[(layer + p) * vh + i] - cum;
        let decay = exp_neg(past.max(0));
        let ku = ((layer + p) * kh + ki) * sz;
        let uu = ((layer + p) * vh + i) * sz;
        let (pk, pu) = (&hk[ku..ku + sz], &hu[uu..uu + sz]);
        bfp_axpy(pu, rshr(bfp_dot(pk, k) * decay, 30), pred);
        bfp_axpy(pu, rshr(bfp_dot(pk, q) * decay, 30), out);
    }
    let beta = sigmoid(ba[i]);
    for ((u, &v), &p) in u.iter_mut().zip(v).zip(pred.iter()) {
        *u = rshr((silu(v) - p) * beta, FRAC);
    }
    let uu = ((layer + t) * vh + i) * sz;
    bfp_pack(u, &mut hu[uu..uu + sz]);
    let mut kq = 0;
    for (&a, &b) in k.iter().zip(q) {
        kq += a * b;
    }
    let kq = rshr(kq, FRAC);
    let scale = isqrt((1 << 60) / ds as u64) as i64;
    for (o, &u) in out.iter_mut().zip(u.iter()) {
        *o = rshr((*o + rshr(u * kq, FRAC)) * scale, 30);
    }
    let (y, proj) = unsafe { (s.get(r.y), s.get(r.proj)) };
    let y = sub(y, i, ds);
    norm_into(out, y, ds as u64, c.eps_q60, FRAC as i32);
    let z = &proj[c.conv_dim() as usize + i * ds..];
    for ((y, &g), &z) in y.iter_mut().zip(&aux[2 * vh..]).zip(z) {
        *y = rshr(mul(*y, g) * sigmoid(z), FRAC);
    }
}

fn kv_at(h: &Header, pos: usize, head: usize) -> usize {
    let c = &h.cfg;
    let layer = if h.single() { 0 } else { c.full_before(h.stage - 1) as usize };
    ((layer * h.positions() as usize + pos) * c.n_kv as usize + head)
        * 2
        * bfp_bytes(c.head_dim as usize)
}

#[inline(never)]
fn kv_push(h: &Header, s: &Slab, r: &Regions) {
    let c = &h.cfg;
    let hd = c.head_dim as usize;
    let sz = bfp_bytes(hd);
    let j = h.chunk as usize;
    let (proj, aux, tmp, kv) =
        unsafe { (s.get(r.proj), s.get(r.aux), s.get(r.tmp), s.get_bytes(r.kv)) };
    let base = 2 * c.attn_dim() as usize + j * hd;
    let k = &mut tmp[..hd];
    norm_into(&proj[base..base + hd], k, hd as u64, c.eps_q60, FRAC as i32);
    for (k, &g) in k.iter_mut().zip(&aux[hd..2 * hd]) {
        *k = mul(*k, g);
    }
    rope(k, h.pos() as usize);
    let at = kv_at(h, h.pos() as usize, j);
    bfp_pack(k, &mut kv[at..at + sz]);
    let v = base + c.n_kv as usize * hd;
    bfp_pack(&proj[v..v + hd], &mut kv[at + sz..at + 2 * sz]);
}

/// One query head. Block selection keeps every cell here: `Cfg::valid` guarantees that the
/// sparse-attention budget covers `MAX_TOKENS`.
#[inline(never)]
fn attn_head(h: &Header, s: &Slab, r: &Regions) {
    let c = &h.cfg;
    let hd = c.head_dim as usize;
    let sz = bfp_bytes(hd);
    let i = h.chunk as usize;
    let j = i / (c.n_head / c.n_kv) as usize;
    let t = h.pos() as usize;
    let (proj, aux, tmp, kv, y) =
        unsafe { (s.get(r.proj), s.get(r.aux), s.get(r.tmp), s.get_bytes(r.kv), s.get(r.y)) };
    let (q, rest) = tmp.split_at_mut(hd);
    let (score, rest) = rest.split_at_mut(MAX_TOKENS);
    let out = &mut rest[..hd];
    let src = &proj[2 * i * hd..2 * (i + 1) * hd];
    norm_into(&src[..hd], q, hd as u64, c.eps_q60, FRAC as i32);
    for (q, &g) in q.iter_mut().zip(&aux[..hd]) {
        *q = mul(*q, g);
    }
    rope(q, t);
    let scale = isqrt((1 << 60) / hd as u64) as i64;
    let mut top = i64::MIN;
    for (p, sc) in score[..=t].iter_mut().enumerate() {
        let at = kv_at(h, p, j);
        *sc = rshr(bfp_dot(&kv[at..at + sz], q) * scale, 30);
        top = top.max(*sc);
    }
    let mut sum = 0;
    for sc in score[..=t].iter_mut() {
        *sc = exp_neg(top - *sc);
        sum += *sc;
    }
    out.fill(0);
    for (p, sc) in score[..=t].iter().enumerate() {
        let at = kv_at(h, p, j) + sz;
        bfp_axpy(&kv[at..at + sz], (*sc << FRAC) / sum, out);
    }
    for ((y, &o), &g) in sub(y, i, hd).iter_mut().zip(out.iter()).zip(&src[hd..]) {
        *y = rshr(o * sigmoid(g), FRAC);
    }
}

/// Top experts by router logit (ties keep the lower id) and their renormalized softmax.
#[inline(never)]
fn route(h: &mut Header, s: &Slab, r: &Regions, b: usize) {
    let n = h.cfg.n_expert as usize;
    let used = h.cfg.n_used as usize;
    let (logr, blk) = unsafe { (s.get(r.logr), s.get(r.blk)) };
    let mut taken = [0u64; 4];
    let mut sum = 0;
    let mut top = 0;
    for slot in 0..used {
        let (mut best, mut id) = (i64::MIN, 0);
        for (e, &v) in logr[..n].iter().enumerate() {
            if v > best && taken[e / 64] >> (e % 64) & 1 == 0 {
                best = v;
                id = e;
            }
        }
        taken[id / 64] |= 1 << (id % 64);
        if slot == 0 {
            top = best;
        }
        h.selected[b][slot] = id as u32;
        h.weights[b][slot] = exp_neg(top - best);
        sum += h.weights[b][slot];
    }
    for w in &mut h.weights[b][..used] {
        *w = (*w << FRAC) / sum;
    }
    h.shared_weight[b] = sigmoid(logr[n]);
    blk.fill(0);
}

#[inline(never)]
fn swiglu(h: &Header, s: &Slab, r: &Regions) {
    // `rows` still describes the [gate | up] matrix that was just reduced
    let n = (h.rows / 2) as usize;
    let (gu, out) = unsafe { (s.get(r.gu), s.get(r.h)) };
    let (g, u) = gu.split_at(n);
    for ((o, &g), &u) in out[..n].iter_mut().zip(g).zip(u) {
        *o = mul(silu(g), u);
    }
}

#[inline(never)]
fn accum(h: &Header, s: &Slab, r: &Regions, slot: u32, b: usize) {
    let w = if slot == SHARED {
        h.shared_weight[b]
    } else {
        // `slot` indexes the union; the weight is the one this position gave that expert
        let e = h.union[slot as usize];
        let used = h.cfg.n_used as usize;
        match h.selected[b][..used].iter().position(|&x| x == e) {
            Some(i) => h.weights[b][i],
            None => return,
        }
    };
    let (out, blk) = unsafe { (s.get(r.out), s.get(r.blk)) };
    for (b, &o) in blk.iter_mut().zip(out.iter()) {
        *b = clamp_abs(*b + rshr(o * w, FRAC), 1 << 38);
    }
}
