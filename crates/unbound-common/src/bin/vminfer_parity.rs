//! Runs the integer engine on a real GGUF and compares it with float tensors dumped from
//! llama.cpp. Usage: `vminfer-parity MODEL.gguf TOK,TOK,.. N_NEW [REF_DIR]`.
//! With a reference directory the generated tokens are the model's own, as in a greedy run.

use std::{path::Path, time::Instant};
use unbound_common::vminfer::{
    arch::{Mat, Op, VecOp, LM_ROWS, MAX_BATCH},
    gguf::Gguf,
    host::HostSession,
    kernels::{acc_round, Acc},
    layout::{cast_slice, LANE_HEAD},
};

fn read(dir: &str, name: &str) -> Option<Vec<f32>> {
    let b = std::fs::read(format!("{dir}/{name}.f32")).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn cosine(a: &[i64], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa * bb).sqrt()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = Gguf::open(Path::new(&a[0]))?;
    let prompt: Vec<u32> = a[1].split(',').map(|s| s.parse()).collect::<Result<_, _>>()?;
    let n_new: u32 = a[2].parse()?;
    let dir = a.get(3).cloned();
    let c = g.cfg()?;
    let start = Instant::now();
    let mut s = HostSession::new(&g, &c, &prompt, n_new)?;
    let np = prompt.len() as u32;
    let mut logits: Vec<(i64, u32)> = Vec::new();
    let mut worst = (1.0f64, 0, 0);
    let mut experts = (0, 0);
    let n = c.n_embd as usize;
    let mut combines = std::collections::HashMap::new();
    let receipt = s.run(&mut |s, tok, stage, op| {
        let (step, pos, len) = if tok < np { (0, tok, np) } else { (tok - np + 1, 0, 1) };
        // prompt positions go through the layers in batches from position 0, generated ones alone
        let b = if tok < np { tok as usize % MAX_BATCH } else { 0 };
        // rows of a dump whose last layer keeps only the final position
        let row = |all: &[f32], w: usize| -> Option<Vec<f32>> {
            let rows = all.len() / w;
            let i = if rows == len as usize { pos as usize } else if pos + 1 == len { 0 } else { return None };
            Some(all[i * w..(i + 1) * w].to_vec())
        };
        match op {
            Op::Mat(Mat::LmHead(seg)) => {
                for (k, l) in s.lanes.iter().enumerate() {
                    let shape = c.shape(Mat::LmHead(seg), 0);
                    let per = shape.rows.div_ceil(32);
                    let rows = shape.rows.saturating_sub(k as u32 * per).min(per) as usize;
                    let acc: &[Acc] = cast_slice(&l.bytes()[LANE_HEAD..]).unwrap();
                    for (i, v) in acc[..rows].iter().enumerate() {
                        let id = seg * LM_ROWS + k as u32 * per + i as u32;
                        logits.push((acc_round(v, s.head().x_frac[0]), id));
                    }
                }
            }
            Op::Vec(VecOp::Finish) => {
                logits.sort_by_key(|&(v, id)| (-v, id));
                print!("step {step} top10:");
                for &(v, id) in &logits[..10] {
                    print!(" {id}:{:.4}:{:?}", v as f64 / 16777216.0, g.token_text(id));
                }
                println!("  [{:.1?}]", start.elapsed());
                if let Some(r) = dir.as_ref().and_then(|d| read(d, &format!("s{step}_result_output"))) {
                    let w = c.n_vocab as usize;
                    let r = &r[r.len() - w..];
                    let mut sorted = logits.clone();
                    sorted.sort_by_key(|x| x.1);
                    let mine: Vec<i64> = sorted.iter().map(|x| x.0).collect();
                    let top = (0..w).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
                    let ok = if top as u32 == logits[0].1 { "MATCH" } else { "DIFFERENT" };
                    println!("  logits cosine {:.6}, reference greedy {top}: {ok}", cosine(&mine, r));
                }
                logits.clear();
            }
            Op::Vec(VecOp::Route) => {
                let Some(r) = dir.as_ref().and_then(|d| read(d, &format!("s{step}_ffn_moe_topk-{}", stage - 1))) else { return };
                if let Some(r) = row(&r, c.n_used as usize) {
                    let sel = &s.head().selected[b][..c.n_used as usize];
                    experts.0 += sel.iter().filter(|&&e| r.contains(&(e as f32))).count();
                    experts.1 += sel.len();
                }
            }
            Op::Vec(VecOp::Combine) => {
                // the second combine of a position's layer ends it
                let seen = combines.entry((tok, stage)).or_insert(0);
                *seen += 1;
                if *seen < 2 {
                    return;
                }
                let Some(r) = dir.as_ref().and_then(|d| read(d, &format!("s{step}_l_last-{}", stage - 1))) else { return };
                if let Some(r) = row(&r, n * c.hc as usize) {
                    let cs = cosine(s.region(s.regions().pos(b as u32).res), &r);
                    if cs < worst.0 {
                        worst = (cs, tok, stage - 1);
                    }
                    if std::env::var_os("VERBOSE").is_some() {
                        println!("  pos {tok} layer {:>2} residual cosine {cs:.6}", stage - 1);
                    }
                }
            }
            _ => {}
        }
    })?;
    if dir.is_some() {
        println!("lowest residual cosine {:.6} at position {} layer {}", worst.0, worst.1, worst.2);
        println!("expert choices shared with llama.cpp: {}/{}", experts.0, experts.1);
    }
    let out = &receipt.tokens[..(np as usize + receipt.n_out as usize).min(16)];
    println!("tokens {out:?}  tiles {}  logits_sha256 {}  elapsed {:.1?}", receipt.total_tiles, hex::encode(receipt.logits_sha256), start.elapsed());
    Ok(())
}
