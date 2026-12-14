use anyhow::{anyhow, bail, Result};
use std::path::Path;
use std::process::Command;
use unbound_common::{sha256_bytes, InferenceReceipt};

#[derive(Debug, Clone)]
pub struct ReceiptAuditResult {
    pub signature_valid: bool,
    pub gguf_sha256: String,
    pub deterministic_challenge_ran: bool,
    pub challenge_output_sha256: Option<String>,
    pub challenge_matched: Option<bool>,
}

/// Verifies an `InferenceReceipt`'s canonical Ed25519 signature and optionally runs a local
/// deterministic `llama-cli --temp 0 --seed <SEED>` challenge against `--gguf`.
pub fn audit_receipt(
    receipt: &InferenceReceipt,
    gguf_path: &Path,
    prompt_text: Option<&str>,
    thinking_text: Option<&str>,
    output_text: Option<&str>,
    llama_cli_bin: Option<&str>,
    run_challenge: bool,
) -> Result<ReceiptAuditResult> {
    if let (Some(p), Some(t), Some(o)) = (prompt_text, thinking_text, output_text) {
        receipt.verify_with_content(p.as_bytes(), t.as_bytes(), o.as_bytes())?;
    } else {
        receipt.verify()?;
    }

    let gguf_bytes = std::fs::read(gguf_path)?;
    let gguf_sha256 = hex::encode(sha256_bytes(&gguf_bytes));

    if !run_challenge {
        return Ok(ReceiptAuditResult {
            signature_valid: true,
            gguf_sha256,
            deterministic_challenge_ran: false,
            challenge_output_sha256: None,
            challenge_matched: None,
        });
    }

    let prompt = prompt_text.ok_or_else(|| {
        anyhow!("--prompt is required when --challenge is enabled for deterministic llama-cli audit")
    })?;
    let bin = llama_cli_bin.unwrap_or("llama-cli");
    let out = Command::new(bin)
        .args([
            "-m",
            gguf_path
                .to_str()
                .ok_or_else(|| anyhow!("non-UTF8 gguf path"))?,
            "--temp",
            "0",
            "--seed",
            &receipt.seed.to_string(),
            "-p",
            prompt,
            "--no-display-prompt",
        ])
        .output()?;

    if !out.status.success() {
        bail!(
            "llama-cli exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let challenge_hash = hex::encode(sha256_bytes(&out.stdout));
    let matched = challenge_hash == receipt.output_sha256;
    Ok(ReceiptAuditResult {
        signature_valid: true,
        gguf_sha256,
        deterministic_challenge_ran: true,
        challenge_output_sha256: Some(challenge_hash),
        challenge_matched: Some(matched),
    })
}
