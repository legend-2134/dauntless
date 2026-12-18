//! Synthetic miniature model with the full layer zoo, for tests.

use super::kernels::*;
use rand::{Rng, SeedableRng};

struct W {
    meta: Vec<u8>,
    n_meta: u64,
    infos: Vec<u8>,
    n_tensors: u64,
    data: Vec<u8>,
}

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

impl W {
    fn key(&mut self, k: &str, ty: u32, raw: &[u8]) {
        string(&mut self.meta, k);
        self.meta.extend_from_slice(&ty.to_le_bytes());
        self.meta.extend_from_slice(raw);
        self.n_meta += 1;
    }
    fn u(&mut self, k: &str, v: u32) {
        self.key(&format!("qwen4exp.{k}"), 4, &v.to_le_bytes());
    }
    fn f(&mut self, k: &str, v: f32) {
        self.key(&format!("qwen4exp.{k}"), 6, &v.to_le_bytes());
    }
    fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, raw: Vec<u8>) {
        string(&mut self.infos, name);
        self.infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            self.infos.extend_from_slice(&d.to_le_bytes());
        }
        self.infos.extend_from_slice(&ty.to_le_bytes());
        self.infos.extend_from_slice(&(self.data.len() as u64).to_le_bytes());
        self.data.extend_from_slice(&raw);
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        self.n_tensors += 1;
    }
}

/// Positive binary16 nearest below `v` (normal range only).
fn half(v: f32) -> [u8; 2] {
    let b = v.to_bits();
    let e = ((b >> 23) & 255) as i32 - 127 + 15;
    assert!((1..31).contains(&e));
    (((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16).to_le_bytes()
}

/// Random blocks whose decoded weights have roughly the standard deviation `std`.
fn random(rng: &mut impl Rng, ty: u32, n: u64, std: f32) -> Vec<u8> {
    let t = type_info(ty).unwrap();
    let mut out = Vec::new();
    for _ in 0..n / t.elems as u64 {
        let mut b = vec![0u8; t.bytes as usize];
        rng.fill(&mut b[..]);
        match ty {
            F32 => b = ((rng.gen::<f32>() * 2.0 - 1.0) * 1.73 * std).to_le_bytes().to_vec(),
            BF16 => {
                let v = (rng.gen::<f32>() * 2.0 - 1.0) * 1.73 * std;
                b = v.to_le_bytes()[2..].to_vec();
            }
            F16 => {
                b = half((rng.gen::<f32>() + 0.05) * 1.73 * std).to_vec();
                b[1] |= (rng.gen::<bool>() as u8) << 7;
            }
            Q8_0 => b[..2].copy_from_slice(&half(std / 74.0)),
            // random 6-bit scales average 31.5; mins are set to centre the 4/5-bit range
            Q4_K | Q5_K => {
                let mid = if ty == Q4_K { 7.5 } else { 15.5 };
                b[..2].copy_from_slice(&half(std / (31.5 * mid * 0.6)));
                b[2..4].copy_from_slice(&half(std / (31.5 * 0.6)));
            }
            _ => {
                for s in &mut b[192..208] {
                    *s = (*s as i8 / 2) as u8;
                }
                b[208..210].copy_from_slice(&half(std / (32.0 * 18.0)));
            }
        }
        out.extend_from_slice(&b);
    }
    out
}

/// Two layers (gated delta net, then sparse attention), both with 16 experts (2 routed plus
/// one shared), four residual streams, vocabulary 512 and mixed weight types.
pub fn mini_gguf(seed: u64) -> Vec<u8> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let r = &mut rng;
    let mut w = W { meta: vec![], n_meta: 0, infos: vec![], n_tensors: 0, data: vec![] };
    let mut arch = Vec::new();
    string(&mut arch, "qwen4exp");
    w.key("general.architecture", 8, &arch);
    for (k, v) in [
        ("block_count", 2),
        ("embedding_length", 64),
        ("full_attention_interval", 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 64),
        ("attention.value_length", 64),
        ("rope.dimension_count", 64),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 8),
        ("ssm.time_step_rank", 16),
        ("expert_count", 16),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 256),
        ("expert_shared_feed_forward_length", 256),
        ("attention.indexer.top_k", 2048),
    ] {
        w.u(k, v);
    }
    w.f("rope.freq_base", 1e7);
    w.f("attention.layer_norm_rms_epsilon", 1e-6);

    let gamma = |r: &mut rand::rngs::StdRng, n: usize| -> Vec<u8> {
        (0..n).flat_map(|_| (0.5 + r.gen::<f32>()).to_le_bytes()).collect()
    };
    let (n, hc, rank) = (64u64, 256u64, 256u64);
    let std = |n_in: u64| 1.0 / (n_in as f32).sqrt();
    let mat = |w: &mut W, r: &mut rand::rngs::StdRng, name: &str, i: u64, o: u64, ty: u32| {
        let raw = random(r, ty, i * o, std(i));
        w.tensor(name, &[i, o], ty, raw);
    };
    mat(&mut w, r, "output.weight", n, 512, Q8_0);
    mat(&mut w, r, "output_hc_down.weight", hc, rank, Q4_K);
    let g = gamma(r, 256);
    w.tensor("output_hc_norm.weight", &[hc], F32, g);
    mat(&mut w, r, "output_hc_up.weight", rank, hc, Q6_K);
    mat(&mut w, r, "token_embd.weight", n, 512, Q8_0);
    for il in 0..2 {
        let b = |s: &str| format!("blk.{il}.{s}");
        for (side, ty) in [("attn", Q4_K), ("ffn", Q6_K)] {
            mat(&mut w, r, &b(&format!("hc_{side}_down_inject.weight")), hc, rank + 4, ty);
            let g = gamma(r, 256);
            w.tensor(&b(&format!("hc_{side}_norm.weight")), &[hc], F32, g);
            mat(&mut w, r, &b(&format!("hc_{side}_up.weight")), rank, hc, Q4_K);
        }
        if il == 0 {
            mat(&mut w, r, &b("attn_qkv_gate.weight"), n, 768, Q8_0);
            mat(&mut w, r, &b("ssm_beta_alpha.weight"), n, 32, Q8_0);
            let raw = random(r, F32, 4 * 512, 0.5);
            w.tensor(&b("ssm_conv1d.weight"), &[4, 512], F32, raw);
            let a: Vec<u8> = (0..16).flat_map(|_| (-0.2 - r.gen::<f32>()).to_le_bytes()).collect();
            w.tensor(&b("ssm_a"), &[16], F32, a);
            let raw = random(r, F32, 16, 1.0);
            w.tensor(&b("ssm_dt.bias"), &[16], F32, raw);
            let g = gamma(r, 16);
            w.tensor(&b("ssm_norm.weight"), &[16], F32, g);
            mat(&mut w, r, &b("ssm_out.weight"), 256, n, Q4_K);
        } else {
            mat(&mut w, r, &b("attn_q.weight"), n, 512, Q8_0);
            mat(&mut w, r, &b("attn_k.weight"), n, 128, F16);
            mat(&mut w, r, &b("attn_v.weight"), n, 128, BF16);
            let g = gamma(r, 64);
            w.tensor(&b("attn_q_norm.weight"), &[64], F32, g);
            let g = gamma(r, 64);
            w.tensor(&b("attn_k_norm.weight"), &[64], F32, g);
            mat(&mut w, r, &b("attn_output.weight"), 256, n, Q5_K);
        }
        mat(&mut w, r, &b("ffn_gate_inp.weight"), n, 16, F32);
        let raw = random(r, F32, n, 0.1);
        w.tensor(&b("ffn_gate_inp_shexp.weight"), &[n], F32, raw);
        mat(&mut w, r, &b("ffn_gate_shexp.weight"), n, 256, Q8_0);
        mat(&mut w, r, &b("ffn_up_shexp.weight"), n, 256, Q8_0);
        mat(&mut w, r, &b("ffn_down_shexp.weight"), 256, n, Q6_K);
        for (name, i, o, ty) in [("gate", n, 256, Q8_0), ("up", n, 256, Q8_0), ("down", 256, n, Q4_K)] {
            let raw = random(r, ty, i * o * 16, std(i));
            w.tensor(&b(&format!("ffn_{name}_exps.weight")), &[i, o, 16], ty, raw);
        }
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&w.n_tensors.to_le_bytes());
    out.extend_from_slice(&w.n_meta.to_le_bytes());
    out.extend_from_slice(&w.meta);
    out.extend_from_slice(&w.infos);
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend_from_slice(&w.data);
    out
}
