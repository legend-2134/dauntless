//! Instruction data encoders for the on-chain program (accounts are listed in its docs).

use super::arch::*;
use super::gguf::{Gguf, Source};
use super::index::{lane_tree, Index, Tree};
use super::layout::*;

pub struct InitArgs<'a> {
    pub nonce: u64,
    pub header_bump: u8,
    pub lane_bumps: [u8; LANES],
    pub prompt: &'a [u32],
    pub max_new: u8,
    pub refund_to: [u8; 32],
}

pub fn freeze_index(ix: &Index, bump: u8) -> Vec<u8> {
    let mut d = vec![IX_FREEZE_INDEX, bump];
    d.extend_from_slice(&ix.cfg.n_phases().to_le_bytes());
    d.extend_from_slice(&ix.cfg.to_bytes());
    d.extend_from_slice(&ix.tree.root());
    d
}

pub fn init_session(a: &InitArgs, cfg: &Cfg, tree_root: &[u8; 32]) -> Vec<u8> {
    let mut d = vec![IX_INIT_SESSION];
    d.extend_from_slice(&a.nonce.to_le_bytes());
    d.push(a.header_bump);
    d.extend_from_slice(&a.lane_bumps);
    d.extend_from_slice(&[a.prompt.len() as u8, a.max_new]);
    d.extend_from_slice(&a.refund_to);
    d.extend_from_slice(tree_root);
    d.extend_from_slice(&cfg.to_bytes());
    for t in a.prompt {
        d.extend_from_slice(&t.to_le_bytes());
    }
    d
}

pub fn begin_phase(ix: &Index, phase: u32, cursor: u64) -> Vec<u8> {
    let mut d = vec![IX_BEGIN_PHASE, ix.types[phase as usize] as u8];
    d.extend_from_slice(&cursor.to_le_bytes());
    d.extend_from_slice(ix.roots[phase as usize].as_flattened());
    d.extend_from_slice(&ix.tree.path(phase as usize));
    d
}

pub fn stream_tile(g: &Gguf, s: &Source, tree: &Tree, lane: u32, tile: u32) -> Vec<u8> {
    let path = tree.path(tile as usize);
    let mut d = vec![IX_STREAM_TILE, lane as u8];
    d.extend_from_slice(&(tile as u16).to_le_bytes());
    d.push((path.len() / 32) as u8);
    d.extend_from_slice(&path);
    d.extend_from_slice(&g.tile(s, lane, tile));
    d
}

/// Every tile instruction of one lane, as `(tile, data)`.
pub fn lane_tiles(g: &Gguf, s: &Source, lane: u32) -> Vec<(u32, Vec<u8>)> {
    let tree = lane_tree(g, s, lane);
    (0..s.cut.lane_tiles(&s.shape, lane)).map(|t| (t, stream_tile(g, s, &tree, lane, t))).collect()
}

pub fn advance(cursor: u64) -> Vec<u8> {
    let mut d = vec![IX_ADVANCE];
    d.extend_from_slice(&cursor.to_le_bytes());
    d
}

/// Accounts: the 32 lanes of a session, writable.
pub fn grow_lanes() -> Vec<u8> {
    vec![IX_GROW_LANES]
}

pub fn close_session(receipt_bump: Option<u8>) -> Vec<u8> {
    vec![IX_CLOSE, receipt_bump.is_some() as u8, receipt_bump.unwrap_or(0)]
}

/// Compute units of one step without the transaction's own overhead (`TX_BASE_CU`): the highest
/// measured in the VM with the full-size model (see PROGRESS.md). Attention and delta-net steps
/// read one more history entry per position. A reduce chunk folds `lanes_per_reduce(slots)` lanes
/// of `slots` accumulator sets: small matrices fold every lane at once, so a batch of two doubles
/// the chunk; wide ones fold fewer lanes per chunk and keep its cost.
pub fn step_cu(h: &Header) -> u32 {
    match h.op() {
        Op::Vec(v) => match v {
            VecOp::RmsRes => 67_300,
            VecOp::LoInj(_) => 12_800,
            VecOp::MixGate => 107_900,
            VecOp::ConvPrep => 128_700,
            VecOp::GdnK => 90_100,
            VecOp::GdnV => 53_100 + 13_300 * h.pos(),
            VecOp::KvPush => 26_700,
            VecOp::AttnHead => 34_300 + 7_100 * h.pos(),
            VecOp::Route => 19_700,
            VecOp::SwiGlu => 29_000,
            VecOp::Accum(_) | VecOp::Combine => 32_900,
            VecOp::Finish => 1_100,
        },
        Op::Mat(m) => {
            let one = match m {
                Mat::Embed => 64_300,
                Mat::HcNorm(_) => 125_000,
                Mat::Conv => 126_900,
                Mat::HcUp(_) => 130_200,
                Mat::Q => 128_800,
                Mat::QkvGate => 119_200,
                Mat::K | Mat::V => 26_800,
                Mat::AuxQsa => 22_200,
                Mat::AuxGdn => 13_000,
                Mat::BetaAlpha => 12_800,
                Mat::HcDown(_) => 19_400,
                Mat::Router => 19_400,
                Mat::SsmOut | Mat::AttnOut | Mat::ShDown => 73_000,
                Mat::ExpDown(_) => 76_500,
                Mat::ShGateUp => 42_600,
                Mat::ExpGateUp(_) => 46_000,
                Mat::LmHead(_) => 180_700,
            };
            let slots = h.slots();
            match Cut::new(&h.shape(m), h.ty) {
                Some(c) if slots > 1 => {
                    let (wide, one_set) = (c.lanes_per_reduce(slots) * slots, c.lanes_per_reduce(1));
                    (one as u64 * wide as u64).div_ceil(one_set as u64) as u32
                }
                _ => one,
            }
        }
        Op::End => 0,
    }
}

/// Instruction entry, account loading and the header checks every barrier transaction pays once.
pub const TX_BASE_CU: u32 = 10_000;

/// BeginPhase proves the phase and quantizes the input of each active position.
pub fn begin_cu(h: &Header) -> u32 {
    15_000 + 174_000 * h.slots()
}

pub const INIT_CU: u32 = 47_500;
pub const FREEZE_CU: u32 = 3_800;
pub const CLOSE_CU: u32 = 7_500;

/// Highest compute units of one `StreamTile` for this matrix and weight type.
pub fn tile_cu(m: Mat, ty: u32) -> u32 {
    match (m, ty) {
        (Mat::Embed, _) => 214_000,
        (Mat::HcNorm(_), _) => 33_800,
        (Mat::AuxGdn | Mat::AuxQsa, _) => 1_800,
        (Mat::Conv, _) => 65_900,
        (Mat::Router, _) => 50_500,
        (_, super::kernels::Q4_K) => 54_200,
        (_, super::kernels::Q6_K) => 64_800,
        _ => 100_000,
    }
}

/// A transaction may ask for at most this much.
pub const TX_CU: u32 = 1_400_000;

/// Measured cost plus 30%.
pub fn with_margin(cu: u32) -> u32 {
    (cu as u64 * 13 / 10).min(TX_CU as u64) as u32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Advance { cursor: u64, lanes: bool },
    Begin { phase: u32, cursor: u64 },
}

/// Longest run of barrier steps that can share one transaction from the state `h`, where all
/// tiles of an open phase are in. Ends with the next `BeginPhase` when there is room. Stops where
/// the next phase depends on something only the chain knows yet: the routed experts or the
/// sampled token. Returns the steps and their compute units.
pub fn plan(h: &Header, begin_bytes: usize) -> (Vec<Step>, u32) {
    // payer, program, session accounts, signature, message framing
    let mut bytes = 35 * 32 + 64 + 200;
    let (mut steps, mut cu, mut routed) = (Vec::new(), TX_BASE_CU, false);
    let mut v = *h;
    let mut fits = |c: u32, b: usize, cu: &mut u32| {
        let ok = with_margin(*cu + c) < TX_CU && bytes + b <= 4096;
        if ok {
            *cu += c;
            bytes += b;
        }
        ok
    };
    while v.mode != MODE_DONE {
        let op = v.op();
        if v.mode == MODE_READY {
            if let Op::Mat(m) = op {
                let unknown = routed && matches!(m, Mat::ExpGateUp(_) | Mat::ExpDown(_));
                if !unknown && fits(begin_cu(&v), begin_bytes + 40, &mut cu) {
                    steps.push(Step::Begin { phase: v.phase_of(m), cursor: v.cursor() });
                }
                break;
            }
        }
        let lanes = v.mode == MODE_STREAM;
        if !fits(step_cu(&v), if lanes { 48 } else { 16 }, &mut cu) {
            break;
        }
        steps.push(Step::Advance { cursor: v.cursor(), lanes });
        match op {
            Op::Vec(VecOp::Finish) | Op::End => break,
            Op::Vec(VecOp::Route) => routed = true,
            _ => {}
        }
        if v.chunk + 1 < v.chunks() {
            v.chunk += 1;
        } else {
            v.step_done();
        }
    }
    (steps, cu)
}
