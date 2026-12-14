use crate::agent::{AgentRuntime, ChatRequest};
use crate::scheduler::{GpuScheduler, PriorityLane};
use anyhow::{anyhow, bail, ensure, Result};
use base64::Engine;
use ed25519_dalek::{Signer as DalekSigner, SigningKey};
use reqwest::Client;
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message as V1Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::collections::HashSet;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing::{info, warn};
use unbound_common::onchain::{
    OracleFulfillMessage, PromptRequestHeader, IX_ORACLE_FULFILL_INFERENCE,
    ORACLE_AUTH_SEED_PREFIX, REQUEST_DISCRIMINATOR, REQUEST_HEADER_SIZE,
};
use unbound_common::{sha256_bytes, TXV1_MAX_SIZE, TXV1_PREFIX_BYTE};

/// Native Solana Ed25519 signature verification precompile.
pub const ED25519_PROGRAM_ID: Address = Address::new_from_array([
    3, 125, 70, 214, 124, 147, 251, 190, 18, 249, 66, 143, 131, 141, 64, 255, 5, 112, 116, 73, 39,
    244, 138, 100, 252, 202, 112, 68, 128, 0, 0, 0,
]);

/// Solana Instructions sysvar.
pub const SYSVAR_INSTRUCTIONS_ID: Address = Address::new_from_array([
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
]);

#[derive(Clone, Debug)]
pub struct OracleWorkerConfig {
    pub rpc_url: String,
    pub oracle_program_id: Address,
    pub enclave_pda: Address,
    pub manifest_pda: Address,
    pub burn_vault: Address,
    pub payout_authority: Address,
    pub poll_interval: Duration,
}

#[derive(Clone, Debug)]
pub struct FulfilledRequestReceipt {
    pub request_pda: Address,
    pub tx_signature: String,
    pub wire_bytes: usize,
    pub output_bytes: usize,
    pub output_sha256: String,
}

/// Builds a canonical single-signature native Ed25519 precompile instruction
/// (`accounts: []`, `u16::MAX` self-instruction offsets).
pub fn build_ed25519_precompile_ix(
    pubkey: &[u8; 32],
    signature: &[u8; 64],
    message: &[u8],
) -> Instruction {
    let pk_off: u16 = 16;
    let sig_off: u16 = 48;
    let msg_off: u16 = 112;
    let msg_size: u16 = message.len() as u16;

    let mut data = Vec::with_capacity(112 + message.len());
    data.push(1u8);
    data.push(0u8);
    data.extend_from_slice(&sig_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&pk_off.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(&msg_off.to_le_bytes());
    data.extend_from_slice(&msg_size.to_le_bytes());
    data.extend_from_slice(&u16::MAX.to_le_bytes());
    data.extend_from_slice(pubkey);
    data.extend_from_slice(signature);
    data.extend_from_slice(message);

    Instruction {
        program_id: ED25519_PROGRAM_ID,
        accounts: vec![],
        data,
    }
}

/// Background worker that polls pending `PromptRequestPDA` accounts, runs `UNBOUND-35B`
/// deterministically (`temperature = 0.0`, `seed = req.seed`), signs the 184-byte
/// `OracleFulfillMessage`, and submits a `wincode`-encoded `txv1` (`Ed25519 + FulfillInference`)
/// over `base64` Solana JSON-RPC.
pub struct OracleWorker {
    cfg: OracleWorkerConfig,
    payer: Keypair,
    enclave_signing_key: SigningKey,
    agent: Arc<AgentRuntime>,
    scheduler: Arc<GpuScheduler>,
    client: Client,
    settled: Mutex<HashSet<Address>>,
}

/// Threshold below/at which `OracleWorker` forces `ReasoningEffort::Off` (`enable_thinking: false`)
/// so Qwen4 never exhausts `max_tokens` inside `<think>` tags before emitting the callback output.
pub const ORACLE_THINKING_MIN_MAX_TOKENS: u16 = 512;

/// Maximum post-`</think>` output bytes embedded in a `FulfillInference` `txv1` transaction.
pub const ORACLE_MAX_TXV1_OUTPUT_BYTES: usize = 3_000;

impl OracleWorker {
    pub fn new(
        cfg: OracleWorkerConfig,
        payer: Keypair,
        enclave_signing_key: SigningKey,
        agent: Arc<AgentRuntime>,
        scheduler: Arc<GpuScheduler>,
    ) -> Self {
        Self {
            cfg,
            payer,
            enclave_signing_key,
            agent,
            scheduler,
            client: Client::new(),
            settled: Mutex::new(HashSet::new()),
        }
    }

    /// Runs one polling + deterministic fulfillment pass; returns receipts for all newly settled PDAs.
    pub async fn poll_once(&self) -> Result<Vec<FulfilledRequestReceipt>> {
        let cur_slot = self.rpc_get_slot().await?;
        let pending = self.fetch_pending_requests().await?;
        let mut results = Vec::new();

        for (req_pda, raw) in pending {
            {
                let done = self.settled.lock().unwrap();
                if done.contains(&req_pda) {
                    continue;
                }
            }
            let hdr = match PromptRequestHeader::from_bytes(&raw) {
                Ok(h) => *h,
                Err(_) => continue,
            };
            if hdr.fulfilled != 0
                || cur_slot > hdr.expires_at_slot()
                || hdr.target_enclave_pda != *self.cfg.enclave_pda.as_array()
            {
                continue;
            }
            let prompt_len = hdr.prompt_len() as usize;
            if raw.len() < REQUEST_HEADER_SIZE + prompt_len {
                continue;
            }
            let prompt_bytes = &raw[REQUEST_HEADER_SIZE..REQUEST_HEADER_SIZE + prompt_len];
            let prompt_text = String::from_utf8_lossy(prompt_bytes).to_string();

            // Thinking-budget guard:
            // - max_tokens <= 512 -> ReasoningEffort::Off (enable_thinking: false)
            // - max_tokens > 512  -> ReasoningEffort::High (thinking hashed separately into thinking_sha256)
            let effort = if hdr.max_tokens() <= ORACLE_THINKING_MIN_MAX_TOKENS {
                "off"
            } else {
                "high"
            };

            // Acquire Lane 0 (highest priority) GPU slot so on-chain deadlines preempt browser traffic!
            let _gpu_permit = self
                .scheduler
                .acquire(PriorityLane::Oracle)
                .await
                .map_err(|ov| {
                    anyhow!(
                        "GPU scheduler overloaded for OracleWorker (queued={})",
                        ov.telemetry.queued_total
                    )
                })?;

            // Deterministic UNBOUND-35B inference (temp = 0.0, seed = req.seed)
            let chat_req = ChatRequest {
                prompt: prompt_text,
                system_prompt: None,
                seed: Some(hdr.seed()),
                temperature: Some(0.0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                top_k: Some(1),
                max_tokens: Some(hdr.max_tokens()),
                reasoning_effort: Some(effort.to_string()),
            };
            let turn = self.agent.run_turn(&chat_req).await?;
            drop(_gpu_permit);

            // Only post-</think> clean final output goes into output_bytes & output_sha256,
            // capped to 3,000 bytes for 4,096B txv1 wire safety.
            let mut output_bytes = turn.output.into_bytes();
            if output_bytes.len() > ORACLE_MAX_TXV1_OUTPUT_BYTES {
                output_bytes.truncate(ORACLE_MAX_TXV1_OUTPUT_BYTES);
            }
            let thinking_sha = sha256_bytes(turn.thinking.as_bytes());
            let output_sha = sha256_bytes(&output_bytes);

            let msg = OracleFulfillMessage {
                request_pda: *req_pda.as_array(),
                manifest_pda: *self.cfg.manifest_pda.as_array(),
                prompt_sha256: hdr.prompt_sha256,
                thinking_sha256: thinking_sha,
                output_sha256: output_sha,
                seed: hdr.seed(),
            }
            .encode();

            let enclave_pk = self.enclave_signing_key.verifying_key().to_bytes();
            let sig_bytes = self.enclave_signing_key.sign(&msg).to_bytes();
            let ed_ix = build_ed25519_precompile_ix(&enclave_pk, &sig_bytes, &msg);

            let (oracle_auth_pda, oracle_auth_bump) =
                Address::find_program_address(&[ORACLE_AUTH_SEED_PREFIX], &self.cfg.oracle_program_id);

            let mut ix_data = Vec::with_capacity(36 + output_bytes.len());
            ix_data.push(IX_ORACLE_FULFILL_INFERENCE);
            ix_data.push(oracle_auth_bump);
            ix_data.extend_from_slice(&thinking_sha);
            ix_data.extend_from_slice(&(output_bytes.len() as u16).to_le_bytes());
            ix_data.extend_from_slice(&output_bytes);

            let refund_to = Address::new_from_array(hdr.refund_to);
            let mut accounts = vec![
                AccountMeta::new_readonly(self.cfg.enclave_pda, false),
                AccountMeta::new(req_pda, false),
                AccountMeta::new(self.cfg.burn_vault, false),
                AccountMeta::new(self.cfg.payout_authority, false),
                AccountMeta::new(refund_to, false),
                AccountMeta::new_readonly(SYSVAR_INSTRUCTIONS_ID, false),
            ];
            if hdr.callback_program_id != [0u8; 32] {
                let cb_prog = Address::new_from_array(hdr.callback_program_id);
                accounts.push(AccountMeta::new_readonly(oracle_auth_pda, false));
                accounts.push(AccountMeta::new_readonly(cb_prog, false));
            }

            let fulfill_ix = Instruction {
                program_id: self.cfg.oracle_program_id,
                accounts,
                data: ix_data,
            };

            let bh = self.rpc_get_latest_blockhash().await?;
            let config = TransactionConfig::empty()
                .with_compute_unit_limit(120_000)
                .with_loaded_accounts_data_size_limit(128_000);
            let v1_msg = V1Message::try_compile_with_config(
                &self.payer.pubkey(),
                &[ed_ix, fulfill_ix],
                bh,
                config,
            )?;
            let tx = VersionedTransaction::try_new(VersionedMessage::V1(v1_msg), &[&self.payer])?;
            let wire = wincode::serialize(&tx)?;
            ensure!(
                wire[0] == TXV1_PREFIX_BYTE && wire.len() <= TXV1_MAX_SIZE,
                "invalid fulfill txv1 wire (prefix=0x{:02x}, len={})",
                wire[0],
                wire.len()
            );

            let tx_sig = self.rpc_send_base64(&wire).await?;
            self.settled.lock().unwrap().insert(req_pda);
            info!(
                request_pda = %req_pda,
                tx_signature = %tx_sig,
                wire_bytes = wire.len(),
                output_bytes = output_bytes.len(),
                "OracleWorker settled PromptRequestPDA via txv1"
            );
            results.push(FulfilledRequestReceipt {
                request_pda: req_pda,
                tx_signature: tx_sig,
                wire_bytes: wire.len(),
                output_bytes: output_bytes.len(),
                output_sha256: hex::encode(output_sha),
            });
        }

        Ok(results)
    }

    /// Runs the continuous background oracle polling loop.
    pub async fn run_forever(self: Arc<Self>) {
        let mut interval = tokio::time::interval(self.cfg.poll_interval);
        loop {
            interval.tick().await;
            if let Err(e) = self.poll_once().await {
                warn!(error = %e, "OracleWorker poll pass error");
            }
        }
    }

    async fn rpc_call(&self, method: &str, params: Value) -> Result<Value> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let resp: Value = self
            .client
            .post(&self.cfg.rpc_url)
            .json(&body)
            .send()
            .await?
            .json()
            .await?;
        if let Some(err) = resp.get("error") {
            bail!("RPC {} error: {}", method, err);
        }
        resp.get("result")
            .cloned()
            .ok_or_else(|| anyhow!("RPC {} missing result", method))
    }

    async fn rpc_get_slot(&self) -> Result<u64> {
        let res = self
            .rpc_call("getSlot", json!([{"commitment": "confirmed"}]))
            .await?;
        res.as_u64().ok_or_else(|| anyhow!("invalid slot response"))
    }

    async fn rpc_get_latest_blockhash(&self) -> Result<Hash> {
        let res = self
            .rpc_call("getLatestBlockhash", json!([{"commitment": "confirmed"}]))
            .await?;
        let s = res["value"]["blockhash"]
            .as_str()
            .ok_or_else(|| anyhow!("missing blockhash"))?;
        Hash::from_str(s).map_err(|e| anyhow!("invalid blockhash: {e}"))
    }

    async fn fetch_pending_requests(&self) -> Result<Vec<(Address, Vec<u8>)>> {
        let disc_b58 = bs58::encode(REQUEST_DISCRIMINATOR).into_string();
        let res = self
            .rpc_call(
                "getProgramAccounts",
                json!([
                    self.cfg.oracle_program_id.to_string(),
                    {
                        "encoding": "base64",
                        "commitment": "confirmed",
                        "filters": [
                            {"memcmp": {"offset": 0, "bytes": disc_b58}}
                        ]
                    }
                ]),
            )
            .await?;
        let arr = res
            .as_array()
            .ok_or_else(|| anyhow!("invalid getProgramAccounts response"))?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let pk_str = item["pubkey"].as_str().unwrap_or("");
            let data_b64 = item["account"]["data"][0].as_str().unwrap_or("");
            if let (Ok(pk), Ok(raw)) = (
                Address::from_str(pk_str),
                base64::engine::general_purpose::STANDARD.decode(data_b64),
            ) {
                out.push((pk, raw));
            }
        }
        Ok(out)
    }

    async fn rpc_send_base64(&self, wire: &[u8]) -> Result<String> {
        let b64 = base64::engine::general_purpose::STANDARD.encode(wire);
        let res = self
            .rpc_call(
                "sendTransaction",
                json!([b64, {"encoding": "base64", "skipPreflight": true}]),
            )
            .await?;
        res.as_str()
            .map(ToString::to_string)
            .ok_or_else(|| anyhow!("missing signature string from sendTransaction"))
    }
}
