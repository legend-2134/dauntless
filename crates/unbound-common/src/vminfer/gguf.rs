//! Read-only GGUF access: metadata, tensor table and raw weight slices through `mmap`.

use super::arch::*;
use super::kernels::{type_info, TypeInfo, MAX_TILE_BYTES};
use crate::error::CommonError;
use memmap2::Mmap;
use std::{borrow::Cow, collections::BTreeMap, fs::File, path::Path};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U(u64),
    I(i64),
    /// Raw IEEE-754 bits of an `f32` / `f64`, so nothing is rounded on the way through.
    F32(u32),
    F64(u64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U(v) => Some(*v),
            Value::I(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub ty: u32,
    /// Absolute file offset and byte length.
    pub at: u64,
    pub len: u64,
}

pub struct Gguf {
    pub map: Mmap,
    pub meta: BTreeMap<String, Value>,
    /// In file order.
    pub tensors: Vec<(String, Tensor)>,
    pub by_name: BTreeMap<String, usize>,
    pub header_bytes: u64,
}

struct Cur<'a> {
    b: &'a [u8],
    at: usize,
}

fn bad(m: impl Into<String>) -> CommonError {
    CommonError::Vminfer(m.into())
}

impl Cur<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], CommonError> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| bad("truncated GGUF header"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, CommonError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, CommonError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, CommonError> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value, CommonError> {
        Ok(match ty {
            0 => Value::U(self.take(1)?[0] as u64),
            1 => Value::I(self.take(1)?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F32(self.u32()?),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let (t, n) = (self.u32()?, self.u64()?);
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(t)?);
                }
                Value::Arr(v)
            }
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F64(self.u64()?),
            _ => return Err(bad(format!("unknown GGUF value type {ty}"))),
        })
    }
}

/// `round(x * 2^60)` of an `f32` given by its bits, for small positive values.
fn f32_q60(bits: u32) -> u64 {
    let e = ((bits >> 23) & 255) as i32;
    let m = ((bits & 0x7f_ffff) | 0x80_0000) as u64;
    let sh = e - 150 + 60;
    if sh >= 0 {
        m << sh.min(40)
    } else {
        m >> (-sh).min(63)
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self, CommonError> {
        let file = File::open(path).map_err(|e| bad(format!("{}: {e}", path.display())))?;
        // SAFETY: model files are treated as immutable; a concurrent truncation would fault.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| bad(e.to_string()))?;
        let mut c = Cur { b: &map, at: 0 };
        if c.take(4)? != b"GGUF" || c.u32()? != 3 {
            return Err(bad("not a GGUF v3 file"));
        }
        let (n_tensors, n_meta) = (c.u64()?, c.u64()?);
        let mut meta = BTreeMap::new();
        for _ in 0..n_meta {
            let k = c.string()?;
            let t = c.u32()?;
            meta.insert(k, c.value(t)?);
        }
        let mut raw = Vec::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()?;
            let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>, _>>()?;
            let (ty, rel) = (c.u32()?, c.u64()?);
            raw.push((name, dims, ty, rel));
        }
        let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
        let header_bytes = c.at as u64;
        let base = header_bytes.next_multiple_of(align.max(1));
        let mut tensors = Vec::new();
        for (name, dims, ty, rel) in raw {
            let t = type_info(ty).ok_or_else(|| bad(format!("{name}: unsupported type {ty}")))?;
            let n: u64 = dims.iter().product();
            let len = n / t.elems as u64 * t.bytes as u64;
            let at = base + rel;
            if n % t.elems as u64 != 0 || at + len > map.len() as u64 {
                return Err(bad(format!("{name}: bad size or offset")));
            }
            tensors.push((name, Tensor { dims, ty, at, len }));
        }
        tensors.sort_by_key(|(_, t)| t.at);
        let by_name = tensors.iter().enumerate().map(|(i, (n, _))| (n.clone(), i)).collect();
        Ok(Self { map, meta, tensors, by_name, header_bytes })
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, CommonError> {
        let i = self.by_name.get(name).ok_or_else(|| bad(format!("missing tensor {name}")))?;
        Ok(&self.tensors[*i].1)
    }

    fn u(&self, key: &str) -> Result<u32, CommonError> {
        let v = self.meta.get(&format!("qwen4exp.{key}")).and_then(Value::as_u64);
        v.and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(format!("missing key {key}")))
    }

    fn f(&self, key: &str) -> Result<u32, CommonError> {
        match self.meta.get(&format!("qwen4exp.{key}")) {
            Some(Value::F32(b)) => Ok(*b),
            _ => Err(bad(format!("missing key {key}"))),
        }
    }

    /// Reads the geometry and checks every assumption the integer engine makes about it.
    pub fn cfg(&self) -> Result<Cfg, CommonError> {
        if self.meta.get("general.architecture") != Some(&Value::Str("qwen4exp".into())) {
            return Err(bad("architecture is not qwen4exp"));
        }
        if self.by_name.contains_key("per_layer_token_embd.weight") {
            return Err(bad("per-layer n-gram embeddings are not supported"));
        }
        let blocks = self.u("block_count")?;
        let n_layer = blocks - self.u("nextn_predict_layers").unwrap_or(0);
        let full_interval = self.u("full_attention_interval")?;
        if let Some(Value::Arr(a)) = self.meta.get("qwen4exp.attention.recurrent_layers") {
            for (i, v) in a.iter().take(n_layer as usize).enumerate() {
                if *v != Value::Bool((i as u32 + 1) % full_interval != 0) {
                    return Err(bad(format!("layer {i} breaks the attention interval")));
                }
            }
        }
        let head_dim = self.u("attention.key_length")?;
        if self.u("attention.value_length")? != head_dim {
            return Err(bad("key and value lengths differ"));
        }
        if self.f("rope.freq_base")? != 10_000_000f32.to_bits() {
            return Err(bad("unexpected RoPE base"));
        }
        let ratio = match self.meta.get("qwen4exp.attention.compress_ratios") {
            Some(Value::Arr(a)) => {
                a.iter().filter_map(Value::as_u64).find(|&v| v > 0).unwrap_or(1) as u32
            }
            _ => 1,
        };
        let eos = self.meta.get("tokenizer.ggml.eos_token_id").and_then(Value::as_u64);
        let c = Cfg {
            eps_q60: f32_q60(self.f("attention.layer_norm_rms_epsilon")?),
            n_layer,
            n_embd: self.u("embedding_length")?,
            n_vocab: self.tensor("token_embd.weight")?.dims[1] as u32,
            hc: self.u("hyper_connection.count")?,
            hc_rank: self.u("hyper_connection.low_rank")?,
            full_interval,
            n_head: self.u("attention.head_count")?,
            n_kv: self.u("attention.head_count_kv")?,
            head_dim,
            rope_dim: self.u("rope.dimension_count")?,
            rope_base: super::fx::ROPE_BASE,
            d_conv: self.u("ssm.conv_kernel")?,
            d_state: self.u("ssm.state_size")?,
            k_heads: self.u("ssm.group_count")?,
            v_heads: self.u("ssm.time_step_rank")?,
            n_expert: self.u("expert_count")?,
            n_used: self.u("expert_used_count")?,
            n_ff: self.u("expert_feed_forward_length")?,
            n_ff_sh: self.u("expert_shared_feed_forward_length")?,
            qsa_top_k: self.u("attention.indexer.top_k")?,
            qsa_block: ratio,
            eos: eos.map_or(u32::MAX, |v| v as u32),
            reserved: [0; 4],
        };
        if !c.valid() {
            return Err(bad(format!("unsupported geometry {c:?}")));
        }
        Ok(c)
    }

    /// Text of a vocabulary entry with GPT-2 byte-level escapes undone.
    pub fn token_text(&self, id: u32) -> String {
        match self.meta.get("tokenizer.ggml.tokens") {
            Some(Value::Arr(v)) => match v.get(id as usize) {
                Some(Value::Str(s)) => String::from_utf8_lossy(&unescape(s)).into_owned(),
                _ => format!("<{id}>"),
            },
            _ => format!("<{id}>"),
        }
    }
}

/// GPT-2's printable stand-in for a byte.
pub fn byte_char(b: u8) -> char {
    let plain = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    if plain(b) {
        b as char
    } else {
        let n = (0..b).filter(|&x| !plain(x)).count() as u32;
        char::from_u32(256 + n).unwrap()
    }
}

fn unescape(s: &str) -> Vec<u8> {
    let table: BTreeMap<char, u8> = (0..=255u8).map(|b| (byte_char(b), b)).collect();
    let mut out = Vec::new();
    for ch in s.chars() {
        match table.get(&ch) {
            Some(&b) => out.push(b),
            None => out.extend_from_slice(ch.to_string().as_bytes()),
        }
    }
    out
}

/// Raw bytes of one phase: one or more file slices that follow each other logically.
#[derive(Clone, Debug)]
pub struct Source {
    pub phase: u32,
    pub ty: u32,
    pub info: TypeInfo,
    pub shape: Shape,
    pub cut: Cut,
    pub parts: Vec<(u64, u64)>,
}

impl Gguf {
    /// Locates matrix `m` of layer `il`. `emb` selects the embedding phase.
    pub fn source(&self, c: &Cfg, il: u32, m: Mat, emb: u32) -> Result<Source, CommonError> {
        let n = |s: &str| format!("blk.{il}.{s}");
        let hc = |w: Hc, part: &str, merged: &str| match w {
            Hc::Attn => n(&format!("hc_attn_{merged}.weight")),
            Hc::Ffn => n(&format!("hc_ffn_{merged}.weight")),
            Hc::Head => format!("output_hc_{part}.weight"),
        };
        // (tensor, slice index, slice count)
        let whole = |s: String| (s, 0u64, 1u64);
        let exp = |s: &str, e: u32| (n(s), e as u64, c.n_expert as u64);
        let names: Vec<(String, u64, u64)> = match m {
            Mat::Embed => vec![whole("token_embd.weight".into())],
            Mat::LmHead(_) => vec![whole("output.weight".into())],
            Mat::HcNorm(w) => vec![whole(hc(w, "norm", "norm"))],
            Mat::HcDown(w) => vec![whole(hc(w, "down", "down_inject"))],
            Mat::HcUp(w) => vec![whole(hc(w, "up", "up"))],
            Mat::QkvGate => vec![whole(n("attn_qkv_gate.weight"))],
            Mat::BetaAlpha => vec![whole(n("ssm_beta_alpha.weight"))],
            Mat::Conv => vec![whole(n("ssm_conv1d.weight"))],
            Mat::AuxGdn => ["ssm_a", "ssm_dt.bias", "ssm_norm.weight"].map(|s| whole(n(s))).into(),
            Mat::SsmOut => vec![whole(n("ssm_out.weight"))],
            Mat::Q => vec![whole(n("attn_q.weight"))],
            Mat::K => vec![whole(n("attn_k.weight"))],
            Mat::V => vec![whole(n("attn_v.weight"))],
            Mat::AuxQsa => {
                ["attn_q_norm.weight", "attn_k_norm.weight"].map(|s| whole(n(s))).into()
            }
            Mat::AttnOut => vec![whole(n("attn_output.weight"))],
            Mat::Router => {
                ["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"].map(|s| whole(n(s))).into()
            }
            Mat::ShGateUp => {
                ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"].map(|s| whole(n(s))).into()
            }
            Mat::ShDown => vec![whole(n("ffn_down_shexp.weight"))],
            Mat::ExpGateUp(e) => {
                vec![exp("ffn_gate_exps.weight", e), exp("ffn_up_exps.weight", e)]
            }
            Mat::ExpDown(e) => vec![exp("ffn_down_exps.weight", e)],
        };
        let shape = c.shape(m, emb);
        let ty = self.tensor(&names[0].0)?.ty;
        let info = type_info(ty).unwrap();
        let what = || names[0].0.clone();
        let cut = Cut::new(&shape, ty).ok_or_else(|| bad(format!("{}: bad block size", what())))?;
        let mut parts = Vec::new();
        for (name, i, of) in &names {
            let t = self.tensor(name)?;
            if t.ty != ty {
                return Err(bad(format!("{name}: type differs from {}", what())));
            }
            let len = t.len / of;
            parts.push((t.at + i * len, len));
        }
        let row_bytes = (cut.blocks_per_row * cut.block_bytes) as u64;
        let size = shape.rows as u64 * row_bytes;
        let first_row = match m {
            Mat::Embed => emb * EMB_ROWS,
            Mat::LmHead(s) => s * LM_ROWS,
            _ => 0,
        } as u64;
        let have: u64 = parts.iter().map(|p| p.1).sum();
        match m {
            Mat::Embed | Mat::LmHead(_) if have == c.n_vocab as u64 * row_bytes => {
                parts = vec![(parts[0].0 + first_row * row_bytes, size)];
            }
            _ if have == size => {}
            _ => return Err(bad(format!("{}: {have} bytes, expected {size}", what()))),
        }
        if cut.tile_blocks * cut.block_bytes > MAX_TILE_BYTES as u32 {
            return Err(bad(format!("{}: rows do not fit a transaction", what())));
        }
        let phase = c.phase_index(il, m, emb);
        Ok(Source { phase, ty, info, shape, cut, parts })
    }

    /// Every phase in tree order.
    pub fn sources(&self, c: &Cfg) -> Result<Vec<Source>, CommonError> {
        let mut v = Vec::new();
        for il in 0..c.n_layer {
            let hc = |w| [Mat::HcNorm(w), Mat::HcDown(w), Mat::HcUp(w)];
            v.extend(hc(Hc::Attn).map(|m| (il, m)));
            v.extend(hc(Hc::Ffn).map(|m| (il, m)));
            let attn = if c.is_full(il) {
                [Mat::Q, Mat::K, Mat::V, Mat::AuxQsa, Mat::AttnOut]
            } else {
                [Mat::QkvGate, Mat::BetaAlpha, Mat::Conv, Mat::AuxGdn, Mat::SsmOut]
            };
            v.extend(attn.map(|m| (il, m)));
            v.extend([Mat::Router, Mat::ShGateUp, Mat::ShDown].map(|m| (il, m)));
            for e in 0..c.n_expert {
                v.extend([(il, Mat::ExpGateUp(e)), (il, Mat::ExpDown(e))]);
            }
        }
        v.extend([Mat::HcNorm(Hc::Head), Mat::HcDown(Hc::Head), Mat::HcUp(Hc::Head)].map(|m| (0, m)));
        v.extend((0..c.lm_phases()).map(|s| (0, Mat::LmHead(s))));
        let mut out = v
            .into_iter()
            .map(|(il, m)| self.source(c, il, m, 0))
            .collect::<Result<Vec<_>, _>>()?;
        for e in 0..c.emb_phases() {
            out.push(self.source(c, 0, Mat::Embed, e)?);
        }
        for (i, s) in out.iter().enumerate() {
            if s.phase != i as u32 {
                return Err(bad(format!("phase order mismatch at {i}")));
            }
        }
        Ok(out)
    }

    /// Raw bytes of one tile.
    pub fn tile(&self, s: &Source, lane: u32, tile: u32) -> Cow<'_, [u8]> {
        let blocks = lane * s.cut.rows_per_lane * s.cut.blocks_per_row + tile * s.cut.tile_blocks;
        let mut at = blocks as u64 * s.cut.block_bytes as u64;
        let mut left = s.cut.tile_bytes(&s.shape, lane, tile) as u64;
        let mut joined = Vec::new();
        for &(start, len) in &s.parts {
            if at >= len {
                at -= len;
                continue;
            }
            let n = left.min(len - at);
            let part = &self.map[(start + at) as usize..(start + at + n) as usize];
            if joined.is_empty() && n == left {
                return Cow::Borrowed(part);
            }
            joined.extend_from_slice(part);
            left -= n;
            at = 0;
            if left == 0 {
                break;
            }
        }
        Cow::Owned(joined)
    }
}
