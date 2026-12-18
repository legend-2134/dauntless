//! Host reference runner: the same engine as the program, driven straight from the GGUF.

use super::arch::*;
use super::engine::*;
use super::gguf::Gguf;
use super::index::HostSha;
use super::layout::*;
use crate::error::CommonError;
use rayon::prelude::*;

/// 8-byte aligned account buffer.
#[derive(Clone)]
pub struct Buf(Vec<u64>);

impl Buf {
    pub fn zeroed(bytes: usize) -> Self {
        Self(vec![0; bytes.div_ceil(8)])
    }
    pub fn from_bytes(b: &[u8]) -> Self {
        let mut s = Self::zeroed(b.len());
        s.bytes_mut()[..b.len()].copy_from_slice(b);
        s
    }
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: u64 memory is valid as bytes.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), self.0.len() * 8) }
    }
}

pub fn fault(f: Fault) -> CommonError {
    CommonError::Vminfer(format!("engine fault {f:?}"))
}

pub struct HostSession<'a> {
    pub gguf: &'a Gguf,
    pub header: Buf,
    pub slab: Buf,
    pub lanes: Vec<Buf>,
}

/// Called after every completed program step with the position it ran for (the first of the
/// batch for a batched matrix), its stage and the step.
pub type Probe<'p> = dyn FnMut(&HostSession, u32, u32, Op) + 'p;

impl<'a> HostSession<'a> {
    pub fn new(gguf: &'a Gguf, cfg: &Cfg, prompt: &[u32], max_new: u32) -> Result<Self, CommonError> {
        let mut header = Buf::zeroed(HEADER_SIZE);
        let h: &mut Header = cast_mut(header.bytes_mut()).unwrap();
        h.start(cfg, prompt, max_new).map_err(fault)?;
        let slab = Buf::zeroed(h.regions().bytes());
        let lanes = (0..LANES as u32)
            .map(|k| {
                let mut b = Buf::zeroed(LANE_SIZE);
                let l: &mut LaneHead = cast_mut(b.bytes_mut()).unwrap();
                l.disc = LANE_DISC;
                l.lane = k;
                b
            })
            .collect();
        Ok(Self { gguf, header, slab, lanes })
    }

    pub fn head(&self) -> &Header {
        cast(self.header.bytes()).unwrap()
    }

    /// Words of one slab region, for inspection.
    pub fn region(&self, r: Reg) -> &[i64] {
        &cast_slice::<i64>(self.slab.bytes()).unwrap()[r.at..r.at + r.len]
    }

    pub fn regions(&self) -> Regions {
        self.head().regions()
    }

    /// Runs one whole program step: a full matrix, or every chunk of a vector op.
    pub fn step(&mut self) -> Result<bool, CommonError> {
        let h = *self.head();
        if h.mode == MODE_DONE {
            return Ok(true);
        }
        if let Op::Mat(m) = h.op() {
            let src = self.gguf.source(&h.cfg, h.stage.saturating_sub(1), m, h.emb_phase())?;
            let hm: &mut Header = cast_mut(self.header.bytes_mut()).unwrap();
            begin_phase::<HostSha>(hm, self.slab.bytes_mut(), src.ty, &[], &[], false).map_err(fault)?;
            let h = *hm;
            let (g, slab) = (self.gguf, self.slab.bytes());
            self.lanes.par_iter_mut().enumerate().try_for_each(|(k, lane)| {
                let k = k as u32;
                clear_lane(&h, lane.bytes_mut())?;
                for t in 0..src.cut.lane_tiles(&src.shape, k) {
                    if src.shape.kind == Kind::Row && (k != h.only_lane || t != h.only_tile) {
                        continue;
                    }
                    let p = g.tile(&src, k, t);
                    stream_tile::<HostSha>(&h, slab, lane.bytes_mut(), k, t, &[], &p, false)?;
                }
                Ok(())
            }).map_err(fault)?;
        }
        let at = (h.tok, h.stage, h.pc, h.bpos);
        loop {
            let hm: &mut Header = cast_mut(self.header.bytes_mut()).unwrap();
            let lanes: Vec<&[u8]> = self.lanes.iter().map(|l| l.bytes()).collect();
            let cursor = hm.cursor();
            if advance::<HostSha>(hm, self.slab.bytes_mut(), &lanes, cursor, 0).map_err(fault)? {
                return Ok(true);
            }
            if (hm.tok, hm.stage, hm.pc, hm.bpos) != at {
                return Ok(false);
            }
        }
    }

    pub fn run(&mut self, probe: &mut Probe) -> Result<Receipt, CommonError> {
        loop {
            let (tok, stage, op) = (self.head().pos(), self.head().stage, self.head().op());
            let done = self.step()?;
            probe(self, tok, stage, op);
            if done {
                return Ok(self.head().receipt);
            }
        }
    }
}
