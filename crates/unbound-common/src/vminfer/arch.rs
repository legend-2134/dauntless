//! Model geometry, the canonical list of weight matrices ("phases"), and the fixed order in
//! which one token visits them. Host runner, index builder and program share this file.

pub const LANES: usize = 32;
/// Prompt plus generated positions per session.
pub const MAX_TOKENS: usize = 16;
/// Rows of `output.weight` per phase and of `token_embd.weight` per phase.
pub const LM_ROWS: u32 = 8192;
pub const EMB_ROWS: u32 = 4096;
pub const MAX_USED: usize = 8;
/// Prompt positions that go through the layers together, one layer at a time.
pub const MAX_BATCH: usize = 2;
/// Experts a batch can stream in one layer: the union of every position's choice.
pub const MAX_UNION: usize = MAX_BATCH * MAX_USED;
pub const CFG_WORDS: usize = 28;
pub const CFG_BYTES: usize = CFG_WORDS * 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Cfg {
    /// Norm epsilon with 60 fractional bits.
    pub eps_q60: u64,
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_vocab: u32,
    pub hc: u32,
    pub hc_rank: u32,
    /// Every `full_interval`-th layer is full attention, the rest are gated delta nets.
    pub full_interval: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub rope_base: u32,
    pub d_conv: u32,
    pub d_state: u32,
    pub k_heads: u32,
    pub v_heads: u32,
    pub n_expert: u32,
    pub n_used: u32,
    pub n_ff: u32,
    pub n_ff_sh: u32,
    /// Sparse-attention budget and block size, in tokens.
    pub qsa_top_k: u32,
    pub qsa_block: u32,
    /// Generation stops after this token; `u32::MAX` disables it.
    pub eos: u32,
    pub reserved: [u32; 4],
}

/// Which hyper-connection mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hc {
    Attn,
    Ffn,
    Head,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mat {
    Embed,
    HcNorm(Hc),
    HcDown(Hc),
    HcUp(Hc),
    QkvGate,
    BetaAlpha,
    Conv,
    AuxGdn,
    SsmOut,
    Q,
    K,
    V,
    AuxQsa,
    AttnOut,
    Router,
    ShGateUp,
    ShDown,
    ExpGateUp(u32),
    ExpDown(u32),
    LmHead(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecOp {
    RmsRes,
    LoInj(Hc),
    MixGate,
    ConvPrep,
    GdnK,
    GdnV,
    KvPush,
    AttnHead,
    Route,
    SwiGlu,
    /// Adds the weighted expert output; the argument is the routed slot or `SHARED`.
    Accum(u32),
    Combine,
    Finish,
}

pub const SHARED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Mat(Mat),
    Vec(VecOp),
    /// Past the end of this stage's program.
    End,
}

/// How a tile is consumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Row dot product with a shared input vector.
    Dot,
    /// Row `r` owns inputs `x[r * ne0 ..]` (element-wise scale, depthwise convolution).
    Local,
    /// Raw values.
    Load,
    /// One embedding row.
    Row,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub ne0: u32,
    pub rows: u32,
    pub kind: Kind,
}

const HC_SLOTS: u32 = 3;
const ATTN_SLOTS: u32 = 5;
const FIXED_SLOTS: u32 = 2 * HC_SLOTS + ATTN_SLOTS + 3;

impl Cfg {
    pub fn to_bytes(&self) -> [u8; CFG_BYTES] {
        // SAFETY: repr(C), no padding (8 + 26 * 4 = 112 bytes), all fields are plain integers.
        unsafe { core::mem::transmute(*self) }
    }

    pub fn from_bytes(b: &[u8; CFG_BYTES]) -> Self {
        // SAFETY: as above; every bit pattern is a valid value.
        unsafe { core::mem::transmute(*b) }
    }

    /// Bounds that the fixed-size accounts and the overflow analysis rely on.
    pub fn valid(&self) -> bool {
        let max = |v: u32, m: u32| v > 0 && v <= m;
        max(self.n_layer, 64)
            && max(self.n_embd, 2048)
            && self.n_embd % 16 == 0
            && max(self.n_vocab, 1 << 20)
            && self.hc > 1
            && self.hc <= 8
            && max(self.hc_dim(), 8192)
            && max(self.hc_rank, 512)
            && self.hc_rank % 16 == 0
            && max(self.full_interval, 64)
            && max(self.n_kv, 8)
            && max(self.n_head, 64)
            && self.n_head % self.n_kv == 0
            && max(self.head_dim, 256)
            && self.head_dim >= 64
            && self.head_dim % 4 == 0
            && self.rope_dim == 64
            && self.rope_base == super::fx::ROPE_BASE
            && self.d_conv == 4
            && max(self.d_state, 128)
            && self.d_state % 4 == 0
            && max(self.k_heads, 64)
            && max(self.v_heads, 64)
            && self.v_heads % self.k_heads == 0
            && max(self.conv_dim(), 8192)
            && max(self.conv_dim() + self.v_dim(), 12288)
            && max(self.attn_dim() * 2, 8192)
            && max(self.n_expert, 256)
            && max(self.n_used, MAX_USED as u32)
            && self.n_used <= self.n_expert
            && max(self.n_ff, 2048)
            && max(self.n_ff_sh, 2048)
            && self.n_ff % 16 == 0
            && self.n_ff_sh % 16 == 0
            // With at most MAX_TOKENS cells every block is inside the sparse-attention budget,
            // so block selection keeps all of them and the indexer tensors cannot matter.
            && self.qsa_top_k >= MAX_TOKENS as u32
            && max(self.qsa_block, self.qsa_top_k)
    }

    pub const fn hc_dim(&self) -> u32 {
        self.hc * self.n_embd
    }
    pub const fn v_dim(&self) -> u32 {
        self.v_heads * self.d_state
    }
    pub const fn conv_dim(&self) -> u32 {
        2 * self.k_heads * self.d_state + self.v_dim()
    }
    pub const fn attn_dim(&self) -> u32 {
        self.n_head * self.head_dim
    }
    pub const fn is_full(&self, il: u32) -> bool {
        (il + 1) % self.full_interval == 0
    }
    /// Number of full-attention layers before layer `il`.
    pub const fn full_before(&self, il: u32) -> u32 {
        il / self.full_interval
    }
    pub const fn lm_phases(&self) -> u32 {
        self.n_vocab.div_ceil(LM_ROWS)
    }
    pub const fn emb_phases(&self) -> u32 {
        self.n_vocab.div_ceil(EMB_ROWS)
    }
    const fn layer_phases(&self) -> u32 {
        FIXED_SLOTS + 2 * self.n_expert
    }
    pub const fn n_phases(&self) -> u32 {
        self.n_layer * self.layer_phases() + HC_SLOTS + self.lm_phases() + self.emb_phases()
    }

    /// Leaf position of a matrix in the global phase tree. `arg` is the embedding phase.
    pub fn phase_index(&self, il: u32, m: Mat, emb_phase: u32) -> u32 {
        let head = self.n_layer * self.layer_phases();
        let hc = |w: Hc, k: u32| match w {
            Hc::Attn => il * self.layer_phases() + k,
            Hc::Ffn => il * self.layer_phases() + HC_SLOTS + k,
            Hc::Head => head + k,
        };
        let at = |k: u32| il * self.layer_phases() + 2 * HC_SLOTS + k;
        match m {
            Mat::HcNorm(w) => hc(w, 0),
            Mat::HcDown(w) => hc(w, 1),
            Mat::HcUp(w) => hc(w, 2),
            Mat::QkvGate | Mat::Q => at(0),
            Mat::BetaAlpha | Mat::K => at(1),
            Mat::Conv | Mat::V => at(2),
            Mat::AuxGdn | Mat::AuxQsa => at(3),
            Mat::SsmOut | Mat::AttnOut => at(4),
            Mat::Router => at(5),
            Mat::ShGateUp => at(6),
            Mat::ShDown => at(7),
            Mat::ExpGateUp(e) => at(8 + 2 * e),
            Mat::ExpDown(e) => at(9 + 2 * e),
            Mat::LmHead(s) => head + HC_SLOTS + s,
            Mat::Embed => head + HC_SLOTS + self.lm_phases() + emb_phase,
        }
    }

    pub fn shape(&self, m: Mat, emb_phase: u32) -> Shape {
        let s = |ne0, rows, kind| Shape { ne0, rows, kind };
        let n = self.n_embd;
        let seg = |i: u32, size: u32| (self.n_vocab - i * size).min(size);
        match m {
            Mat::Embed => s(n, seg(emb_phase, EMB_ROWS), Kind::Row),
            Mat::HcNorm(_) => s(1, self.hc_dim(), Kind::Local),
            Mat::HcDown(Hc::Head) => s(self.hc_dim(), self.hc_rank, Kind::Dot),
            Mat::HcDown(_) => s(self.hc_dim(), self.hc_rank + self.hc, Kind::Dot),
            Mat::HcUp(_) => s(self.hc_rank, self.hc_dim(), Kind::Dot),
            Mat::QkvGate => s(n, self.conv_dim() + self.v_dim(), Kind::Dot),
            Mat::BetaAlpha => s(n, 2 * self.v_heads, Kind::Dot),
            Mat::Conv => s(self.d_conv, self.conv_dim(), Kind::Local),
            Mat::AuxGdn => s(1, 2 * self.v_heads + self.d_state, Kind::Load),
            Mat::SsmOut => s(self.v_dim(), n, Kind::Dot),
            Mat::Q => s(n, 2 * self.attn_dim(), Kind::Dot),
            Mat::K | Mat::V => s(n, self.n_kv * self.head_dim, Kind::Dot),
            Mat::AuxQsa => s(1, 2 * self.head_dim, Kind::Load),
            Mat::AttnOut => s(self.attn_dim(), n, Kind::Dot),
            Mat::Router => s(n, self.n_expert + 1, Kind::Dot),
            Mat::ShGateUp => s(n, 2 * self.n_ff_sh, Kind::Dot),
            Mat::ShDown => s(self.n_ff_sh, n, Kind::Dot),
            Mat::ExpGateUp(_) => s(n, 2 * self.n_ff, Kind::Dot),
            Mat::ExpDown(_) => s(self.n_ff, n, Kind::Dot),
            Mat::LmHead(i) => s(n, seg(i, LM_ROWS), Kind::Dot),
        }
    }

    /// Index of `pc` inside the feed-forward part of a layer, past its mixer.
    fn ffn_k(&self, stage: u32, pc: u32) -> Option<u32> {
        if stage == 0 || stage > self.n_layer || pc < 6 {
            return None;
        }
        let attn = if self.is_full(stage - 1) { 8 } else { 9 };
        (pc - 6).checked_sub(attn + 6)
    }

    /// Slot of the expert list that step `pc` works on, if it belongs to a routed expert.
    pub fn routed_slot(&self, stage: u32, pc: u32, n_sel: u32) -> Option<u32> {
        let k = self.ffn_k(stage, pc)?.checked_sub(6)?;
        (k / 4 < n_sel).then_some(k / 4)
    }

    /// The program of one position: stage 0 is the embedding, stages `1..=n_layer` are layers,
    /// stage `n_layer + 1` is the output head. `sel` lists the experts of the layer in the order
    /// they stream (on chain: the union of the batch's choices).
    pub fn op(&self, stage: u32, pc: u32, sel: &[u32]) -> Op {
        use VecOp::*;
        if stage == 0 {
            return if pc == 0 { Op::Mat(Mat::Embed) } else { Op::End };
        }
        let mix = |w: Hc, pc: u32| match pc {
            0 => Op::Vec(RmsRes),
            1 => Op::Mat(Mat::HcNorm(w)),
            2 => Op::Mat(Mat::HcDown(w)),
            3 => Op::Vec(LoInj(w)),
            4 => Op::Mat(Mat::HcUp(w)),
            _ => Op::Vec(MixGate),
        };
        if stage > self.n_layer {
            let lm = self.lm_phases();
            return match pc {
                0..=5 => mix(Hc::Head, pc),
                _ if pc - 6 < lm => Op::Mat(Mat::LmHead(pc - 6)),
                _ if pc - 6 == lm => Op::Vec(Finish),
                _ => Op::End,
            };
        }
        if pc < 6 {
            return mix(Hc::Attn, pc);
        }
        let mut pc = pc - 6;
        if self.is_full(stage - 1) {
            match pc {
                0 => return Op::Mat(Mat::Q),
                1 => return Op::Mat(Mat::K),
                2 => return Op::Mat(Mat::V),
                3 => return Op::Mat(Mat::AuxQsa),
                4 => return Op::Vec(KvPush),
                5 => return Op::Vec(AttnHead),
                6 => return Op::Mat(Mat::AttnOut),
                7 => return Op::Vec(Combine),
                _ => pc -= 8,
            }
        } else {
            match pc {
                0 => return Op::Mat(Mat::QkvGate),
                1 => return Op::Mat(Mat::BetaAlpha),
                2 => return Op::Vec(ConvPrep),
                3 => return Op::Mat(Mat::Conv),
                4 => return Op::Mat(Mat::AuxGdn),
                5 => return Op::Vec(GdnK),
                6 => return Op::Vec(GdnV),
                7 => return Op::Mat(Mat::SsmOut),
                8 => return Op::Vec(Combine),
                _ => pc -= 9,
            }
        }
        if pc < 6 {
            return mix(Hc::Ffn, pc);
        }
        match pc - 6 {
            0 => Op::Mat(Mat::Router),
            1 => Op::Vec(Route),
            2 => Op::Mat(Mat::ShGateUp),
            3 => Op::Vec(SwiGlu),
            4 => Op::Mat(Mat::ShDown),
            5 => Op::Vec(Accum(SHARED)),
            k => {
                let (slot, part) = ((k - 6) / 4, (k - 6) % 4);
                if slot < sel.len() as u32 {
                    let e = sel[slot as usize];
                    match part {
                        0 => Op::Mat(Mat::ExpGateUp(e)),
                        1 => Op::Vec(SwiGlu),
                        2 => Op::Mat(Mat::ExpDown(e)),
                        _ => Op::Vec(Accum(slot)),
                    }
                } else if k - 6 == 4 * sel.len() as u32 {
                    Op::Vec(Combine)
                } else {
                    Op::End
                }
            }
        }
    }

    /// Number of independent chunks (one `AdvanceBarrier` each) of a vector op.
    pub fn vec_chunks(&self, op: VecOp) -> u32 {
        match op {
            VecOp::RmsRes | VecOp::MixGate | VecOp::Combine => self.hc,
            VecOp::ConvPrep => self.conv_dim().div_ceil(CONV_CHUNK * self.d_state),
            VecOp::GdnK => self.k_heads.div_ceil(GDN_K_CHUNK),
            VecOp::GdnV => self.v_heads.div_ceil(GDN_V_CHUNK),
            VecOp::KvPush => self.n_kv,
            VecOp::AttnHead => self.n_head,
            _ => 1,
        }
    }
}

/// Channel blocks per `ConvPrep` chunk, heads per `GdnK` / `GdnV` chunk.
pub const CONV_CHUNK: u32 = 16;
pub const GDN_K_CHUNK: u32 = 4;
pub const GDN_V_CHUNK: u32 = 2;

/// How a phase is cut into lanes and tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    pub rows_per_lane: u32,
    pub blocks_per_row: u32,
    pub tile_blocks: u32,
    pub block_bytes: u32,
}

impl Cut {
    pub fn new(shape: &Shape, ty: u32) -> Option<Self> {
        let t = super::kernels::type_info(ty)?;
        if shape.ne0 % t.elems != 0 {
            return None;
        }
        let blocks_per_row = shape.ne0 / t.elems;
        let tile_blocks = match shape.kind {
            Kind::Row => blocks_per_row,
            _ => t.tile_blocks,
        };
        Some(Self {
            rows_per_lane: shape.rows.div_ceil(LANES as u32),
            blocks_per_row,
            tile_blocks,
            block_bytes: t.bytes,
        })
    }

    pub fn lane_rows(&self, shape: &Shape, lane: u32) -> u32 {
        shape.rows.saturating_sub(lane * self.rows_per_lane).min(self.rows_per_lane)
    }

    pub fn lane_tiles(&self, shape: &Shape, lane: u32) -> u32 {
        (self.lane_rows(shape, lane) * self.blocks_per_row).div_ceil(self.tile_blocks)
    }

    /// Byte length of a tile.
    pub fn tile_bytes(&self, shape: &Shape, lane: u32, tile: u32) -> u32 {
        let blocks = self.lane_rows(shape, lane) * self.blocks_per_row;
        (blocks - tile * self.tile_blocks).min(self.tile_blocks) * self.block_bytes
    }

    /// Lanes one reduce chunk folds, with `slots` accumulator sets per lane.
    pub fn lanes_per_reduce(&self, slots: u32) -> u32 {
        (4096 / (self.rows_per_lane * slots)).clamp(1, LANES as u32)
    }
}
