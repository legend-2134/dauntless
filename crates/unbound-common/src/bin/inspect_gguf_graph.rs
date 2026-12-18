//! Read-only GGUF graph inspector: metadata, tensor table and the weight bytes one token needs.
//! Only the header pages are touched. Usage: `inspect-gguf-graph MODEL.gguf [--tensors]`.

use std::path::Path;
use unbound_common::vminfer::{
    gguf::{Gguf, Value},
    index::{token_budget, type_histogram},
    kernels::*,
};

fn type_name(t: u32) -> &'static str {
    match t {
        F32 => "F32",
        F16 => "F16",
        BF16 => "BF16",
        Q8_0 => "Q8_0",
        Q4_K => "Q4_K",
        Q5_K => "Q5_K",
        Q6_K => "Q6_K",
        _ => "?",
    }
}

fn show(v: &Value) -> String {
    match v {
        Value::F32(b) => format!("{}", f32::from_bits(*b)),
        Value::F64(b) => format!("{}", f64::from_bits(*b)),
        Value::U(v) => v.to_string(),
        Value::I(v) => v.to_string(),
        Value::Bool(v) => (*v as u8).to_string(),
        Value::Str(s) if s.len() > 80 => format!("<string, {} bytes>", s.len()),
        Value::Str(s) => s.clone(),
        Value::Arr(a) if a.len() > 64 => format!("<array of {}>", a.len()),
        Value::Arr(a) => format!("[{}]", a.iter().map(show).collect::<Vec<_>>().join(",")),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().ok_or("usage: inspect-gguf-graph MODEL.gguf [--tensors]")?;
    let g = Gguf::open(Path::new(path))?;
    println!("file_bytes {}  header_bytes {}  tensors {}", g.map.len(), g.header_bytes, g.tensors.len());
    for (k, v) in &g.meta {
        println!("{k} = {}", show(v));
    }
    println!("\ntype      tensors          bytes");
    for (t, n, b) in type_histogram(&g) {
        println!("{:<6} {n:>10} {b:>14}", type_name(t));
    }
    let has = |n: &str| g.by_name.contains_key(n);
    println!("\nper_layer_token_embd present: {}", has("per_layer_token_embd.weight"));
    println!("draft (MTP) block weights present: {}", has("blk.40.hc_attn_norm.weight"));
    if args.iter().any(|a| a == "--tensors") {
        println!("\noffset         bytes        type  dims  name");
        for (n, t) in &g.tensors {
            println!("{:<14} {:<12} {:<5} {:?} {n}", t.at, t.len, type_name(t.ty), t.dims);
        }
    }
    let c = g.cfg()?;
    println!("\n{c:#?}");
    println!("phases in the weight tree: {}", c.n_phases());
    println!("\nactive weights for one token  phases      tiles          bytes");
    let (mut p, mut t, mut b) = (0, 0, 0);
    for (name, np, nt, nb) in token_budget(&g, &c)? {
        println!("{name:<28} {np:>7} {nt:>10} {nb:>14}");
        (p, t, b) = (p + np, t + nt, b + nb);
    }
    println!("{:<28} {p:>7} {t:>10} {b:>14}", "total");
    Ok(())
}
