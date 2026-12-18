//! Integer kernels and functions against independent floating-point references.

use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use unbound_common::vminfer::{
    arch::*, engine::*, fx, gguf::Gguf, host::*, index::*, kernels::*, layout::*, mini::mini_gguf,
};

const Q: f64 = 16777216.0;

fn open_mini(seed: u64) -> (Gguf, std::path::PathBuf) {
    let p = std::env::temp_dir().join(format!("vminfer-mini-{}-{seed}.gguf", std::process::id()));
    std::fs::write(&p, mini_gguf(seed)).unwrap();
    (Gguf::open(&p).unwrap(), p)
}

#[test]
fn scalar_functions_match_f64() {
    let mut worst = [0.0f64; 4];
    for i in -400_000i64..400_000 {
        let x = i * 1009;
        let f = x as f64 / Q;
        let sig = 1.0 / (1.0 + (-f).exp());
        worst[0] = worst[0].max((fx::sigmoid(x) as f64 / Q - sig).abs());
        worst[1] = worst[1].max((fx::silu(x) as f64 / Q - f * sig).abs() / f.abs().max(1.0));
        if i % 16 == 0 {
            worst[2] = worst[2].max((fx::softplus(x) as f64 / Q - f.exp().ln_1p()).abs());
        }
        if x >= 0 {
            worst[3] = worst[3].max((fx::exp_neg(x) as f64 / 64.0 / Q - (-f).exp()).abs());
        }
    }
    println!("max error: sigmoid {:.2e} silu {:.2e} softplus {:.2e} exp {:.2e}", worst[0], worst[1], worst[2], worst[3]);
    assert!(worst.iter().all(|&e| e < 4e-6), "{worst:?}");
}

#[test]
fn isqrt_is_exact() {
    let mut r = StdRng::seed_from_u64(1);
    let edges = [0, 1, 2, 3, 4, u32::MAX as u64, 1 << 62, u64::MAX, (1 << 32) - 1];
    for x in edges.into_iter().chain((0..100_000).map(|i| r.gen::<u64>() >> (i % 64))) {
        let s = fx::isqrt(x) as u128;
        assert!(s * s <= x as u128 && (s + 1) * (s + 1) > x as u128, "{x}");
    }
}

#[test]
fn norms_and_rope_match_f64() {
    let mut r = StdRng::seed_from_u64(2);
    let eps = 1e-6f64;
    let eps_q60 = (eps * (1u64 << 60) as f64) as u64;
    for n in [16usize, 64, 128, 256, 2048] {
        for scale in [1e-6, 1e-4, 0.01, 1.0, 50.0, 4000.0] {
            let v: Vec<i64> = (0..n).map(|_| ((r.gen::<f64>() * 2.0 - 1.0) * scale * Q) as i64).collect();
            let sum: f64 = v.iter().map(|&x| (x as f64 / Q).powi(2)).sum();
            for (div, want) in [(n as u64, (sum / n as f64 + eps).sqrt()), (1, (sum + eps).sqrt())] {
                let mut out = vec![0; n];
                fx::norm_into(&v, &mut out, div, eps_q60, 24);
                for (&o, &x) in out.iter().zip(&v) {
                    let w = x as f64 / Q / want;
                    assert!((o as f64 / Q - w).abs() < 2e-6 * w.abs().max(1.0), "n {n} scale {scale}");
                }
            }
        }
    }
    for pos in 0..fx::MAX_POS {
        let v: Vec<i64> = (0..128).map(|_| r.gen_range(-3 * fx::ONE..3 * fx::ONE)).collect();
        let mut o = v.clone();
        fx::rope(&mut o, pos);
        for i in 0..32 {
            let th = pos as f64 * 1e7f64.powf(-(i as f64) / 32.0);
            let (a, b) = (v[i] as f64 / Q, v[i + 32] as f64 / Q);
            assert!((o[i] as f64 / Q - (a * th.cos() - b * th.sin())).abs() < 1e-6);
            assert!((o[i + 32] as f64 / Q - (a * th.sin() + b * th.cos())).abs() < 1e-6);
        }
        assert_eq!(o[64..], v[64..], "entries past the rotary part stay untouched");
    }
}

#[test]
fn float_unpackers_match_ieee() {
    for bits in 0..=u16::MAX {
        let e = (bits >> 10) & 31;
        if e == 31 {
            continue;
        }
        let f = (bits & 1023) as f64;
        let m = if e == 0 { f * 2f64.powi(-24) } else { (1024.0 + f) * 2f64.powi(e as i32 - 25) };
        let want = if bits >> 15 == 1 { -m } else { m };
        assert_eq!(fx::f16_q24(bits) as f64, want * Q);
    }
    let mut r = StdRng::seed_from_u64(3);
    for _ in 0..200_000 {
        let v = (r.gen::<f32>() * 2.0 - 1.0) * 10f32.powi(r.gen_range(-12..3));
        let got = fx::f32_fx(v.to_bits(), 28) as f64 / (1u64 << 28) as f64;
        assert!((got - v as f64).abs() <= 2f64.powi(-29), "{v}");
    }
}

/// Textbook decoders written separately from the kernels.
fn decode(ty: u32, b: &[u8]) -> Vec<f64> {
    let h = |i: usize| fx::f16_q24(u16::from_le_bytes([b[i], b[i + 1]])) as f64 / Q;
    match ty {
        Q8_0 => (0..32).map(|i| h(0) * (b[2 + i] as i8 as f64)).collect(),
        Q4_K | Q5_K => {
            let s = &b[4..16];
            let k = |i: usize| u32::from_le_bytes(s[4 * i..4 * i + 4].try_into().unwrap());
            let (u0, u1, u2) = (k(0), k(1), k(2));
            // the kmask unpacking used by ggml
            let w = [
                u0 & 0x3f3f3f3f,
                (u2 & 0x0f0f0f0f) | (((u0 >> 6) & 0x03030303) << 4),
                u1 & 0x3f3f3f3f,
                ((u2 >> 4) & 0x0f0f0f0f) | (((u1 >> 6) & 0x03030303) << 4),
            ];
            let at = |base: usize, j: usize| (w[base + j / 4] >> (8 * (j % 4))) & 255;
            (0..256)
                .map(|i| {
                    let (g, j) = (i / 64, i % 64);
                    let qs = if ty == Q4_K { &b[16..] } else { &b[48..] };
                    let byte = qs[g * 32 + j % 32];
                    let mut q = if j < 32 { byte & 15 } else { byte >> 4 } as u32;
                    if ty == Q5_K {
                        let bit = 1u8 << (2 * g + j / 32);
                        q += if b[16 + j % 32] & bit != 0 { 16 } else { 0 };
                    }
                    h(0) * at(0, i / 32) as f64 * q as f64 - h(2) * at(2, i / 32) as f64
                })
                .collect()
        }
        Q6_K => {
            let mut out = vec![0.0; 256];
            for half in 0..2 {
                let (ql, qh) = (&b[64 * half..], &b[128 + 32 * half..]);
                for j in 0..32 {
                    let q = [
                        (ql[j] & 15) | ((qh[j] & 3) << 4),
                        (ql[j + 32] & 15) | (((qh[j] >> 2) & 3) << 4),
                        (ql[j] >> 4) | (((qh[j] >> 4) & 3) << 4),
                        (ql[j + 32] >> 4) | (((qh[j] >> 6) & 3) << 4),
                    ];
                    for (k, q) in q.into_iter().enumerate() {
                        let i = 128 * half + 32 * k + j;
                        out[i] = h(208) * (b[192 + i / 16] as i8 as f64) * (q as f64 - 32.0);
                    }
                }
            }
            out
        }
        F16 => vec![h(0)],
        BF16 => vec![f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64],
        _ => vec![f32::from_le_bytes(b[..4].try_into().unwrap()) as f64],
    }
}

#[test]
fn every_kernel_matches_a_float_dot_product() {
    let mut r = StdRng::seed_from_u64(4);
    for ty in [Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32] {
        let t = type_info(ty).unwrap();
        let (cols, rows) = (512usize, 3usize);
        let per_row = cols / t.elems as usize;
        let mut raw = vec![0u8; per_row * rows * t.bytes as usize];
        r.fill(&mut raw[..]);
        for b in raw.chunks_exact_mut(t.bytes as usize) {
            // keep scales finite and moderate, signs random
            let mut small = |i: usize| b[i + 1] = (b[i + 1] & 0x83) | 0x30;
            match ty {
                Q4_K | Q5_K => [0, 2].map(&mut small).len(),
                Q6_K => [208].map(&mut small).len(),
                Q8_0 | F16 => [0].map(&mut small).len(),
                _ => {
                    let v = (r.gen::<f32>() * 2.0 - 1.0).to_le_bytes();
                    let n = b.len();
                    b.copy_from_slice(&v[4 - n..]);
                    0
                }
            };
        }
        let x: Vec<i64> = (0..cols).map(|_| r.gen_range(-(1 << 20)..=1 << 20)).collect();
        let bs: Vec<i64> = x.chunks(16).map(|c| c.iter().sum()).collect();
        let w: Vec<f64> = raw.chunks_exact(t.bytes as usize).flat_map(|b| decode(ty, b)).collect();

        // uneven tiles in random order, as parallel senders would deliver them
        let mut cuts: Vec<usize> = (0..=per_row * rows).step_by(if t.elems == 1 { 77 } else { 1 }).collect();
        cuts.push(per_row * rows);
        let mut tiles: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1])).filter(|t| t.0 < t.1).collect();
        let mut first: Option<Vec<Acc>> = None;
        for _ in 0..4 {
            tiles.shuffle(&mut r);
            let mut acc = vec![[0u64; 2]; rows];
            for &(a, b) in &tiles {
                let bytes = t.bytes as usize;
                tile_dot(ty, &raw[a * bytes..b * bytes], a, per_row, false, &x, &bs, &mut acc);
            }
            assert_eq!(first.get_or_insert_with(|| acc.clone()), &acc, "order changed the sum");
        }
        for (i, a) in first.unwrap().iter().enumerate() {
            let exact: f64 = (0..cols).map(|j| w[i * cols + j] * x[j] as f64).sum();
            let got = (((a[1] as u128) << 64) | a[0] as u128) as i128 as f64 / 2f64.powi(t.frac as i32);
            let tol = 1e-9 * exact.abs().max(1.0) + if t.frac == 28 { cols as f64 * 2f64.powi(-9) } else { 0.0 };
            assert!((got - exact).abs() <= tol, "type {ty} row {i}: {got} vs {exact}");
        }
        let mut row = vec![0i32; cols];
        let n = per_row * t.bytes as usize;
        decode_row(ty, &raw[..n], &mut row);
        for (&d, &f) in row.iter().zip(&w) {
            let f = (f * Q).clamp(i32::MIN as f64, i32::MAX as f64);
            assert!((d as f64 - f).abs() <= 0.51, "type {ty} decode {d} vs {f}");
        }
    }
}

#[test]
fn accumulator_rounding_matches_i128() {
    let mut r = StdRng::seed_from_u64(5);
    for _ in 0..200_000 {
        let v = (r.gen::<i128>()) >> r.gen_range(0..128);
        let s = r.gen_range(1..64u32);
        let want = ((v >> (s - 1)) + 1 >> 1).clamp(-(1 << 38), 1 << 38) as i64;
        assert_eq!(acc_round(&[v as u64, (v >> 64) as u64], s), want, "{v} >> {s}");
    }
}

/// The low-rank delta-rule state must equal the dense recurrence it replaces, and attention,
/// routing and the mixers must equal a plain f64 forward pass of the same weights.
#[test]
fn mini_model_matches_an_f64_forward_pass() {
    let (g, path) = open_mini(7);
    let c = g.cfg().unwrap();
    let prompt = [3u32, 141, 59, 265, 358, 97];
    let mut s = HostSession::new(&g, &c, &prompt, 4).unwrap();
    // the engine runs prompt positions in batches, layer by layer: keep each position's residual
    // after each layer, then replay the f64 model position by position
    let mut seen = std::collections::HashMap::new();
    let mut after = std::collections::HashMap::new();
    let np = prompt.len() as u32;
    let rc = s
        .run(&mut |s, tok, stage, op| {
            if op != Op::Vec(VecOp::Combine) {
                return;
            }
            let n = seen.entry((tok, stage)).or_insert(0);
            *n += 1;
            if *n == 2 {
                let b = if tok < np { tok % MAX_BATCH as u32 } else { 0 };
                after.insert((tok, stage), s.region(s.regions().pos(b).res).to_vec());
            }
        })
        .unwrap();
    let mut dense = Dense::new(&g, &c);
    let mut worst = 1.0f64;
    for t in 0..np + 3 {
        dense.embed(rc.tokens[t as usize]);
        for stage in 1..=c.n_layer {
            dense.layer(stage - 1, t as usize);
            let mine = &after[&(t, stage)];
            let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
            for (&x, y) in mine.iter().zip(dense.res.iter().flatten()) {
                let x = x as f64 / Q;
                ab += x * y;
                aa += x * x;
                bb += y * y;
            }
            worst = worst.min(ab / (aa * bb).sqrt());
        }
    }
    assert_eq!(after.len() as u32, (np + 3) * c.n_layer);
    println!("mini tokens {:?}, lowest residual cosine vs f64 {worst:.9}", &rc.tokens[..10]);
    assert!(worst > 0.999_999, "{worst}");
    assert_eq!((rc.prompt_len, rc.n_out), (6, 4));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn index_round_trips_and_detects_changes() {
    let (g, path) = open_mini(8);
    let ix = Index::build(&g, &|_, _| {}).unwrap();
    assert_eq!(ix.gguf_sha256, HostSha::hashv(&[&g.map]));
    let file = path.with_extension("idx");
    ix.save(&file).unwrap();
    let back = Index::load(&g, &file).unwrap();
    assert_eq!(back.account([1; 32], 2), ix.account([1; 32], 2));
    for s in g.sources(&ix.cfg).unwrap() {
        let leaf = phase_leaf::<HostSha>(s.phase, s.ty, &s.shape, ix.roots[s.phase as usize].as_flattened());
        assert_eq!(climb::<HostSha>(leaf, s.phase, &ix.tree.path(s.phase as usize)), ix.tree.root());
    }
    let mut raw = std::fs::read(&file).unwrap();
    let at = raw.len() - 5;
    raw[at] ^= 1;
    std::fs::write(&file, raw).unwrap();
    assert!(Index::load(&g, &file).is_err());
    std::fs::remove_file(file).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
fn slab_regions_fit_one_account_for_every_session_length() {
    let c = Cfg {
        eps_q60: 1, n_layer: 40, n_embd: 2048, n_vocab: 248_320, hc: 4, hc_rank: 256, full_interval: 4,
        n_head: 16, n_kv: 2, head_dim: 256, rope_dim: 64, rope_base: 10_000_000, d_conv: 4, d_state: 128,
        k_heads: 16, v_heads: 32, n_expert: 256, n_used: 8, n_ff: 512, n_ff_sh: 512, qsa_top_k: 2048,
        qsa_block: 4, eos: 248_046, reserved: [0; 4],
    };
    assert!(c.valid());
    assert_eq!(Cfg::from_bytes(&c.to_bytes()), c);
    for prompt in 1..MAX_TOKENS as u32 {
        for new in 1..=MAX_TOKENS as u32 - prompt {
            let r = Regions::new(&c, prompt, new);
            assert!(r.bytes() <= 10 * 1024 * 1024, "{prompt} + {new} positions need {} bytes", r.bytes());
            regions_do_not_collide(&r, prompt.min(MAX_BATCH as u32));
        }
    }
    println!(
        "slab: 1 token {} bytes, 2-token prompt {} bytes, 15 positions {} bytes",
        Regions::new(&c, 1, 1).bytes(),
        Regions::new(&c, 2, 1).bytes(),
        Regions::new(&c, 14, 2).bytes()
    );
}

/// Regions that can be alive at the same time never overlap: the shared ones, each position's
/// persistent ones, and within one position each of the three layer parts (mixer, attention,
/// feed-forward) together with the persistent ones. History comes after everything else.
fn regions_do_not_collide(r: &Regions, copies: u32) {
    let disjoint = |regs: &[Reg], what: &str| {
        for (i, a) in regs.iter().enumerate() {
            for b in &regs[i + 1..] {
                assert!(a.at + a.len <= b.at || b.at + b.len <= a.at, "{what}: {a:?} overlaps {b:?}");
            }
        }
    };
    let mut live = vec![r.x, r.bs, r.aux, r.tmp, r.conv_hist, r.gdn_k, r.gdn_u, r.gdn_g, r.kv];
    for b in 0..copies {
        let p = r.pos(b);
        live.extend([p.res, p.inj, p.mix, p.blk, p.out]);
        let persistent = [p.res, p.inj, p.mix, p.blk, p.out];
        for (name, part) in [
            ("mixer", vec![p.xn, p.gate, p.lo]),
            ("attention", vec![p.proj, p.conv, p.ba, p.y]),
            ("feed-forward", vec![p.logr, p.gu, p.h]),
        ] {
            let mut all = vec![r.x, r.bs, r.aux, r.tmp, r.conv_hist, r.gdn_k, r.gdn_u, r.gdn_g, r.kv];
            all.extend(persistent);
            all.extend(&part);
            // the other positions' copies, whatever part they are in
            for o in (0..copies).filter(|&o| o != b) {
                let q = r.pos(o);
                all.push(Reg { at: q.res.at, len: r.stride });
            }
            disjoint(&all, name);
            for g in &part {
                assert!(g.at >= p.res.at && g.at + g.len <= p.res.at + r.stride, "{name} leaves its position's copy");
            }
        }
    }
    disjoint(&live, "shared and persistent");
    let end = [r.conv_hist, r.gdn_k, r.gdn_u, r.gdn_g, r.kv].iter().map(|g| g.at + g.len).max().unwrap();
    assert_eq!(end, r.words);
}

/// Plain f64 model with a dense recurrent state.
struct Dense<'a> {
    g: &'a Gguf,
    c: Cfg,
    res: Vec<Vec<f64>>,
    conv: Vec<Vec<f64>>,
    state: Vec<Vec<f64>>,
    kv: Vec<(Vec<f64>, Vec<f64>)>,
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f64) -> f64 {
    x * sig(x)
}
fn rms(x: &[f64], gamma: &[f64]) -> Vec<f64> {
    let d = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + 1e-6).sqrt();
    x.iter().zip(gamma).map(|(v, g)| v / d * g).collect()
}
fn l2(x: &[f64]) -> Vec<f64> {
    let d = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
    x.iter().map(|v| v / d).collect()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl<'a> Dense<'a> {
    fn new(g: &'a Gguf, c: &Cfg) -> Self {
        let (ds, vh) = (c.d_state as usize, c.v_heads as usize);
        Self { g, c: *c, res: vec![], conv: vec![], state: vec![vec![0.0; ds * ds]; vh], kv: vec![] }
    }
    fn w(&self, name: &str) -> Vec<f64> {
        let t = self.g.tensor(name).unwrap();
        let raw = &self.g.map[t.at as usize..(t.at + t.len) as usize];
        raw.chunks_exact(type_info(t.ty).unwrap().bytes as usize).flat_map(|b| decode(t.ty, b)).collect()
    }
    fn mul(&self, name: &str, x: &[f64]) -> Vec<f64> {
        self.w(name).chunks(x.len()).map(|r| dot(r, x)).collect()
    }
    fn embed(&mut self, tok: u32) {
        let n = self.c.n_embd as usize;
        let e = self.w("token_embd.weight")[tok as usize * n..][..n].to_vec();
        self.res = vec![e; self.c.hc as usize];
    }
    fn mix(&self, p: &str) -> (Vec<f64>, Vec<f64>) {
        let (hc, n, rank) = (self.c.hc as usize, self.c.n_embd as usize, self.c.hc_rank as usize);
        let gamma = self.w(&format!("{p}_norm.weight"));
        let xn: Vec<f64> = self.res.iter().zip(gamma.chunks(n)).flat_map(|(r, g)| rms(r, g)).collect();
        let d: Vec<f64> = self.mul(&format!("{p}_down_inject.weight"), &xn).iter().map(|v| v / hc as f64).collect();
        let lo: Vec<f64> = d[..rank].iter().map(|&v| silu(v)).collect();
        let gate = self.mul(&format!("{p}_up.weight"), &lo);
        let cur = (0..n).map(|i| (0..hc).map(|s| xn[s * n + i] * sig(gate[s * n + i])).sum::<f64>() / hc as f64).collect();
        (cur, d[rank..].to_vec())
    }
    fn add(&mut self, out: &[f64], inj: &[f64]) {
        for (r, &w) in self.res.iter_mut().zip(inj) {
            for (a, b) in r.iter_mut().zip(out) {
                *a += 2.0 * sig(w) * b;
            }
        }
    }
    fn layer(&mut self, il: u32, t: usize) {
        let b = |s: &str| format!("blk.{il}.{s}");
        let (x, inj) = self.mix(&b("hc_attn"));
        let out = if self.c.is_full(il) { self.attn(il, t, &x) } else { self.gdn(il, t, &x) };
        self.add(&out, &inj);
        let (x, inj) = self.mix(&b("hc_ffn"));
        let logits = self.mul(&b("ffn_gate_inp.weight"), &x);
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]));
        order.truncate(self.c.n_used as usize);
        let z: f64 = order.iter().map(|&e| logits[e].exp()).sum();
        let ffn = |names: [Vec<f64>; 3]| -> Vec<f64> {
            let act: Vec<f64> = names[0].chunks(x.len()).zip(names[1].chunks(x.len())).map(|(g, u)| silu(dot(g, &x)) * dot(u, &x)).collect();
            names[2].chunks(act.len()).map(|r| dot(r, &act)).collect()
        };
        let part = |s: &str, e: usize, of: usize| {
            let w = self.w(&b(s));
            w.chunks(w.len() / of).nth(e).unwrap().to_vec()
        };
        let mut sum = ffn(["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"].map(|s| part(s, 0, 1)));
        let sw = sig(self.mul(&b("ffn_gate_inp_shexp.weight"), &x)[0]);
        sum.iter_mut().for_each(|v| *v *= sw);
        for e in order {
            let o = ffn(["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].map(|s| part(s, e, self.c.n_expert as usize)));
            for (s, o) in sum.iter_mut().zip(o) {
                *s += logits[e].exp() / z * o;
            }
        }
        self.add(&sum, &inj);
    }
    fn gdn(&mut self, il: u32, t: usize, x: &[f64]) -> Vec<f64> {
        let b = |s: &str| format!("blk.{il}.{s}");
        let c = self.c;
        let (ds, kh, vh) = (c.d_state as usize, c.k_heads as usize, c.v_heads as usize);
        let proj = self.mul(&b("attn_qkv_gate.weight"), x);
        let ba = self.mul(&b("ssm_beta_alpha.weight"), x);
        let (qkv, z) = proj.split_at(c.conv_dim() as usize);
        self.conv.push(qkv.to_vec());
        let kern = self.w(&b("ssm_conv1d.weight"));
        let y: Vec<f64> = (0..qkv.len())
            .map(|i| silu((0..4).filter(|k| t + k >= 3).map(|k| kern[4 * i + k] * self.conv[t + k - 3][i]).sum()))
            .collect();
        let (a, dt, gamma) = (self.w(&b("ssm_a")), self.w(&b("ssm_dt.bias")), self.w(&b("ssm_norm.weight")));
        let mut out = Vec::new();
        for h in 0..vh {
            let q = l2(&y[(h % kh) * ds..][..ds]);
            let k = l2(&y[(kh + h % kh) * ds..][..ds]);
            let v = &y[(2 * kh + h) * ds..][..ds];
            let decay = ((ba[vh + h] + dt[h]).exp().ln_1p() * a[h]).exp();
            let s = &mut self.state[h];
            s.iter_mut().for_each(|e| *e *= decay);
            let mut o = Vec::new();
            for (j, row) in s.chunks_mut(ds).enumerate() {
                let d = (v[j] - dot(row, &k)) * sig(ba[h]);
                row.iter_mut().zip(&k).for_each(|(r, k)| *r += d * k);
                o.push(dot(row, &q) / (ds as f64).sqrt());
            }
            out.extend(rms(&o, &gamma).iter().zip(&z[h * ds..]).map(|(v, &z)| v * sig(z)));
        }
        self.mul(&b("ssm_out.weight"), &out)
    }
    fn attn(&mut self, il: u32, t: usize, x: &[f64]) -> Vec<f64> {
        let b = |s: &str| format!("blk.{il}.{s}");
        let c = self.c;
        let hd = c.head_dim as usize;
        let rot = |v: Vec<f64>| -> Vec<f64> {
            let mut o = v.clone();
            for i in 0..32 {
                let th = t as f64 * 1e7f64.powf(-(i as f64) / 32.0);
                o[i] = v[i] * th.cos() - v[i + 32] * th.sin();
                o[i + 32] = v[i] * th.sin() + v[i + 32] * th.cos();
            }
            o
        };
        let (qn, kn) = (self.w(&b("attn_q_norm.weight")), self.w(&b("attn_k_norm.weight")));
        let k: Vec<f64> = self.mul(&b("attn_k.weight"), x).chunks(hd).flat_map(|k| rot(rms(k, &kn))).collect();
        let v = self.mul(&b("attn_v.weight"), x);
        self.kv.push((k, v));
        let qg = self.mul(&b("attn_q.weight"), x);
        let mut out = Vec::new();
        for (h, qg) in qg.chunks(2 * hd).enumerate() {
            let j = h / (c.n_head / c.n_kv) as usize;
            let q = rot(rms(&qg[..hd], &qn));
            let e: Vec<f64> = self.kv.iter().map(|(k, _)| (dot(&q, &k[j * hd..][..hd]) / (hd as f64).sqrt()).exp()).collect();
            let z: f64 = e.iter().sum();
            for i in 0..hd {
                let o: f64 = e.iter().zip(&self.kv).map(|(p, (_, v))| p / z * v[j * hd + i]).sum();
                out.push(o * sig(qg[hd + i]));
            }
        }
        self.mul(&b("attn_output.weight"), &out)
    }
}
