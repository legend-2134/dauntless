//! Byte-level BPE encoder driven by the vocabulary and merges inside the GGUF.

use anyhow::{anyhow, bail, ensure, Result};
use regex::Regex;
use std::collections::HashMap;
use unbound_common::vminfer::gguf::{byte_char, Gguf, Value};

pub struct Tokenizer<'a> {
    ids: HashMap<&'a str, u32>,
    ranks: HashMap<&'a str, u32>,
    split: Regex,
}

fn strings<'a>(g: &'a Gguf, key: &str) -> Result<HashMap<&'a str, u32>> {
    let Some(Value::Arr(v)) = g.meta.get(key) else { bail!("GGUF has no {key}") };
    v.iter()
        .enumerate()
        .map(|(i, s)| match s {
            Value::Str(s) => Ok((s.as_str(), i as u32)),
            _ => bail!("{key} holds something other than strings"),
        })
        .collect()
}

impl<'a> Tokenizer<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let is = |k: &str, want: &[&str]| matches!(g.meta.get(k), Some(Value::Str(s)) if want.contains(&s.as_str()));
        ensure!(
            is("tokenizer.ggml.model", &["gpt2"]) && is("tokenizer.ggml.pre", &["qwen4", "qwen35"]),
            "unsupported tokenizer; pass --prompt-tokens instead"
        );
        // llama.cpp's rule for this vocabulary; its `\s+(?!\S)` case is handled in `pieces`
        let split = Regex::new(
            r"^(?:'(?i:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+)",
        )?;
        Ok(Self { ids: strings(g, "tokenizer.ggml.tokens")?, ranks: strings(g, "tokenizer.ggml.merges")?, split })
    }

    fn pieces<'t>(&self, mut text: &'t str) -> Result<Vec<&'t str>> {
        let mut out = Vec::new();
        while !text.is_empty() {
            let m = self.split.find(text).ok_or_else(|| anyhow!("cannot split {text:?}"))?;
            let mut end = m.end();
            let piece = m.as_str();
            let spaces = piece.chars().all(|c| c.is_whitespace()) && !piece.ends_with(['\r', '\n']);
            if spaces && end < text.len() && piece.chars().count() > 1 {
                // the last space belongs to the word that follows
                end -= piece.chars().last().map_or(0, char::len_utf8);
            }
            out.push(&text[..end]);
            text = &text[end..];
        }
        Ok(out)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        for piece in self.pieces(text)? {
            let mut sym: Vec<String> = piece.bytes().map(|b| byte_char(b).to_string()).collect();
            loop {
                let best = (1..sym.len())
                    .filter_map(|i| Some((*self.ranks.get(format!("{} {}", sym[i - 1], sym[i]).as_str())?, i)))
                    .min();
                let Some((_, i)) = best else { break };
                let right = sym.remove(i);
                sym[i - 1].push_str(&right);
            }
            for s in sym {
                out.push(*self.ids.get(s.as_str()).ok_or_else(|| anyhow!("no token for {s:?}"))?);
            }
        }
        Ok(out)
    }
}
