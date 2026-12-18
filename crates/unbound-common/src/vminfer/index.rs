//! Two-tier Merkle commitment over the raw weights: tiles -> 32 lane roots -> phase leaf ->
//! one phase tree. The cache file keeps the lane roots; tile proofs are rebuilt on demand.

use super::arch::*;
use super::engine::{bind_root, node_hash, phase_leaf, tile_leaf, tree_depth, Sha};
use super::gguf::{Gguf, Source};
use super::kernels::{self, type_info};
use super::layout::{TensorIndex, INDEX_DISC};
use crate::error::CommonError;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::path::Path;

pub struct HostSha;
impl Sha for HostSha {
    fn hashv(parts: &[&[u8]]) -> [u8; 32] {
        let mut h = Sha256::new();
        for p in parts {
            h.update(p);
        }
        h.finalize().into()
    }
}

/// Full binary tree; an odd last node is paired with itself.
pub struct Tree(Vec<Vec<[u8; 32]>>);

impl Tree {
    pub fn new(leaves: Vec<[u8; 32]>) -> Self {
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let l = levels.last().unwrap();
            let up = l.chunks(2).map(|p| node_hash::<HostSha>(&p[0], p.last().unwrap())).collect();
            levels.push(up);
        }
        Self(levels)
    }
    /// Root, or zero for an empty lane.
    pub fn root(&self) -> [u8; 32] {
        self.0.last().unwrap().first().copied().unwrap_or_default()
    }
    pub fn path(&self, mut at: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for l in &self.0[..self.0.len() - 1] {
            out.extend_from_slice(l.get(at ^ 1).unwrap_or(&l[at]));
            at >>= 1;
        }
        out
    }
}

pub fn lane_tree(g: &Gguf, s: &Source, lane: u32) -> Tree {
    let n = s.cut.lane_tiles(&s.shape, lane);
    Tree::new((0..n).map(|t| tile_leaf::<HostSha>(lane, t, &g.tile(s, lane, t))).collect())
}

pub type Roots = [[u8; 32]; LANES];

fn bad(m: impl Into<String>) -> CommonError {
    CommonError::Vminfer(m.into())
}

/// Rejects float weights that the fixed-point kernels cannot represent.
fn check_floats(g: &Gguf, s: &Source) -> Result<(), CommonError> {
    if s.info.elems != 1 || s.ty == kernels::F16 {
        return Ok(());
    }
    for &(at, len) in &s.parts {
        let b = &g.map[at as usize..(at + len) as usize];
        let top = match s.ty {
            kernels::F32 => b.chunks_exact(4).map(|w| u16::from_le_bytes([w[2], w[3]])).max_by_key(|v| v & 0x7fff),
            _ => b.chunks_exact(2).map(|w| u16::from_le_bytes([w[0], w[1]])).max_by_key(|v| v & 0x7fff),
        };
        // |w| < 512 keeps every product below 2^63; NaN and infinity are larger still
        if top.is_some_and(|v| v & 0x7fff >= 0x4400) {
            return Err(bad(format!("phase {}: weight out of range", s.phase)));
        }
    }
    Ok(())
}

pub struct Index {
    pub cfg: Cfg,
    pub gguf_sha256: [u8; 32],
    pub types: Vec<u32>,
    pub roots: Vec<Roots>,
    pub tree: Tree,
}

const MAGIC: &[u8; 8] = b"VMIDX\0\0\x01";

impl Index {
    fn assemble(g: &Gguf, cfg: Cfg, sha: [u8; 32], types: Vec<u32>, roots: Vec<Roots>) -> Result<Self, CommonError> {
        let sources = g.sources(&cfg)?;
        if sources.len() != roots.len() || sources.iter().zip(&types).any(|(s, t)| s.ty != *t) {
            return Err(bad("index does not match this model"));
        }
        let leaves = sources
            .iter()
            .zip(&roots)
            .map(|(s, r)| phase_leaf::<HostSha>(s.phase, s.ty, &s.shape, r.as_flattened()))
            .collect();
        Ok(Self { cfg, gguf_sha256: sha, types, roots, tree: Tree::new(leaves) })
    }

    /// Hashes every phase and the whole file, in file order so a spinning disk reads once.
    pub fn build(g: &Gguf, progress: &(dyn Fn(usize, usize) + Sync)) -> Result<Self, CommonError> {
        let mut file = Sha256::new();
        let mut hashed = 0usize;
        let cfg = g.cfg()?;
        let sources = g.sources(&cfg)?;
        let mut order: Vec<usize> = (0..sources.len()).collect();
        order.sort_by_key(|&i| sources[i].parts[0].0);
        let mut roots = vec![[[0u8; 32]; LANES]; sources.len()];
        let mut done = 0;
        for (n, batch) in order.chunks(96).enumerate() {
            let until = order.get((n + 1) * 96).map_or(g.map.len(), |&i| sources[i].parts[0].0 as usize);
            let until = until.max(hashed);
            file.update(&g.map[hashed..until]);
            hashed = until;
            let part = batch
                .par_iter()
                .map(|&i| {
                    check_floats(g, &sources[i])?;
                    let r: Roots = std::array::from_fn(|k| lane_tree(g, &sources[i], k as u32).root());
                    Ok((i, r))
                })
                .collect::<Result<Vec<_>, CommonError>>()?;
            for (i, r) in part {
                roots[i] = r;
            }
            done += batch.len();
            progress(done, sources.len());
        }
        let types = sources.iter().map(|s| s.ty).collect();
        Self::assemble(g, cfg, file.finalize().into(), types, roots)
    }

    pub fn save(&self, path: &Path) -> Result<(), CommonError> {
        let mut b = MAGIC.to_vec();
        b.extend_from_slice(&self.cfg.to_bytes());
        b.extend_from_slice(&self.gguf_sha256);
        b.extend_from_slice(&self.tree.root());
        for (t, r) in self.types.iter().zip(&self.roots) {
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(r.as_flattened());
        }
        std::fs::write(path, b).map_err(|e| bad(format!("{}: {e}", path.display())))
    }

    /// Loads the cache and recomputes the phase tree from it.
    pub fn load(g: &Gguf, path: &Path) -> Result<Self, CommonError> {
        let b = std::fs::read(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        let head = 8 + CFG_BYTES + 64;
        if b.len() < head || &b[..8] != MAGIC || (b.len() - head) % (4 + 32 * LANES) != 0 {
            return Err(bad("not an index file"));
        }
        let cfg = Cfg::from_bytes(b[8..8 + CFG_BYTES].try_into().unwrap());
        if cfg != g.cfg()? {
            return Err(bad("index geometry does not match the model"));
        }
        let sha = b[8 + CFG_BYTES..][..32].try_into().unwrap();
        let (mut types, mut roots) = (Vec::new(), Vec::new());
        for p in b[head..].chunks_exact(4 + 32 * LANES) {
            types.push(u32::from_le_bytes(p[..4].try_into().unwrap()));
            roots.push(std::array::from_fn(|k| p[4 + 32 * k..][..32].try_into().unwrap()));
        }
        let ix = Self::assemble(g, cfg, sha, types, roots)?;
        if ix.tree.root()[..] != b[head - 32..head] {
            return Err(bad("index root mismatch"));
        }
        Ok(ix)
    }

    /// The 128-byte account that gets frozen on chain.
    pub fn account(&self, manifest: [u8; 32], bump: u8) -> TensorIndex {
        let cfg_hash = HostSha::hashv(&[&self.cfg.to_bytes()]);
        TensorIndex {
            disc: INDEX_DISC,
            frozen: 1,
            bump,
            reserved: [0; 2],
            n_phases: self.cfg.n_phases(),
            manifest,
            gguf_sha256: self.gguf_sha256,
            cfg_hash: cfg_hash[..16].try_into().unwrap(),
            phase_root: bind_root::<HostSha>(&self.tree.root(), &self.cfg),
        }
    }

    pub fn depth(&self) -> u32 {
        tree_depth(self.cfg.n_phases())
    }

    /// Longest tile proof of any phase.
    pub fn max_tile_depth(&self, g: &Gguf) -> Result<u32, CommonError> {
        Ok(g.sources(&self.cfg)?.iter().map(|s| tree_depth(s.cut.lane_tiles(&s.shape, 0))).max().unwrap_or(0))
    }
}

/// Bytes of weights and number of tiles one full token streams.
pub fn token_budget(g: &Gguf, c: &Cfg) -> Result<Vec<(&'static str, u64, u64, u64)>, CommonError> {
    let mut rows: Vec<(&'static str, u64, u64, u64)> = Vec::new();
    let mut add = |name: &'static str, s: &Source| {
        let tiles: u64 = (0..LANES as u32).map(|k| s.cut.lane_tiles(&s.shape, k) as u64).sum();
        let bytes: u64 = s.parts.iter().map(|p| p.1).sum();
        let (tiles, bytes) = match s.shape.kind {
            Kind::Row => (1, (s.cut.blocks_per_row * s.cut.block_bytes) as u64),
            _ => (tiles, bytes),
        };
        match rows.iter_mut().find(|r| r.0 == name) {
            Some(r) => {
                r.1 += 1;
                r.2 += tiles;
                r.3 += bytes;
            }
            None => rows.push((name, 1, tiles, bytes)),
        }
    };
    // expert tensors of one layer share a size, so any selection costs the same
    let sel: Vec<u32> = (0..c.n_used).collect();
    for stage in 0..=c.n_layer + 1 {
        for pc in 0.. {
            match c.op(stage, pc, &sel) {
                Op::End => break,
                Op::Vec(_) => {}
                Op::Mat(m) => {
                    let name = match m {
                        Mat::Embed => "token_embd row",
                        Mat::HcNorm(_) | Mat::HcDown(_) | Mat::HcUp(_) => "gated residual",
                        Mat::QkvGate | Mat::BetaAlpha | Mat::Conv | Mat::AuxGdn | Mat::SsmOut => "gated delta net",
                        Mat::Q | Mat::K | Mat::V | Mat::AuxQsa | Mat::AttnOut => "sparse attention",
                        Mat::Router => "router",
                        Mat::ShGateUp | Mat::ShDown => "shared expert",
                        Mat::ExpGateUp(_) | Mat::ExpDown(_) => "routed experts",
                        Mat::LmHead(_) => "lm_head",
                    };
                    add(name, &g.source(c, stage.saturating_sub(1), m, 0)?);
                }
            }
        }
    }
    Ok(rows)
}

/// Weight types in the file: `(type, tensors, bytes)`.
pub fn type_histogram(g: &Gguf) -> Vec<(u32, u64, u64)> {
    let mut v: Vec<(u32, u64, u64)> = Vec::new();
    for (_, t) in &g.tensors {
        debug_assert!(type_info(t.ty).is_some());
        match v.iter_mut().find(|r| r.0 == t.ty) {
            Some(r) => {
                r.1 += 1;
                r.2 += t.len;
            }
            None => v.push((t.ty, 1, t.len)),
        }
    }
    v
}
