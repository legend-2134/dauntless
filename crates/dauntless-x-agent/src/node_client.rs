use crate::config::PersonaConfig;
use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;
use unbound_common::InferenceReceipt;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct XInferSamplingInfo {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub presence_penalty: f32,
    pub seed: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct XInferResponse {
    pub thinking: String,
    pub output: String,
    pub tools_disabled: bool,
    pub lane: String,
    pub sampling: XInferSamplingInfo,
    pub receipt: InferenceReceipt,
}

#[derive(Clone)]
pub struct NodeClient {
    http: Client,
    base_url: String,
    internal_token: String,
}

impl NodeClient {
    pub fn new(base_url: String, internal_token: String) -> Result<Self> {
        let http = Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .connect_timeout(std::time::Duration::from_secs(5))
            .build()?;
        Ok(Self {
            http,
            base_url: base_url.trim_end_matches('/').to_string(),
            internal_token,
        })
    }

    /// Calls `POST /v1/internal/x-infer` on localhost `dauntless-node` with hot-reloaded `PersonaConfig`,
    /// verifies the returned `Ed25519` `InferenceReceipt` locally, and returns the result.
    pub async fn x_infer(
        &self,
        persona: &PersonaConfig,
        user_prompt: &str,
        extra_correction: Option<&str>,
    ) -> Result<XInferResponse> {
        let mut few_shot_msgs: Vec<serde_json::Value> = Vec::new();
        for pair in &persona.few_shot {
            few_shot_msgs.push(json!({"role": "user", "content": pair.user}));
            few_shot_msgs.push(json!({"role": "assistant", "content": pair.assistant}));
        }

        let effective_prompt = match extra_correction {
            Some(hint) => format!("{user_prompt}\n\n[STYLE CONSTRAINT: {hint}]"),
            None => user_prompt.to_string(),
        };

        let payload = json!({
            "prompt": effective_prompt,
            "system_prompt": persona.prompts.system_prompt,
            "messages": few_shot_msgs,
            "temperature": persona.sampling.temperature,
            "top_p": persona.sampling.top_p,
            "min_p": persona.sampling.min_p,
            "top_k": persona.sampling.top_k,
            "presence_penalty": persona.sampling.presence_penalty,
            "max_tokens": persona.sampling.max_tokens,
            "reasoning_effort": persona.sampling.reasoning_effort,
        });

        let url = format!("{}/v1/internal/x-infer", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.internal_token)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed to reach local dauntless-node at {url}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            bail!("dauntless-node /v1/internal/x-infer returned HTTP {status}: {txt}");
        }

        let parsed: XInferResponse = resp.json().await?;
        parsed
            .receipt
            .verify_with_content(
                effective_prompt.as_bytes(),
                parsed.thinking.as_bytes(),
                parsed.output.as_bytes(),
            )
            .map_err(|e| anyhow::anyhow!("local Ed25519 receipt verification failed: {e}"))?;
        Ok(parsed)
    }

    /// Calls `POST /v1/internal/x-receipts` after X returns HTTP 201 to persist the receipt.
    pub async fn store_x_receipt(
        &self,
        tweet_id: &str,
        created_at: i64,
        tweet_text: &str,
        raw_output: Option<&str>,
        receipt: &InferenceReceipt,
    ) -> Result<()> {
        let url = format!("{}/v1/internal/x-receipts", self.base_url);
        let payload = json!({
            "tweet_id": tweet_id,
            "created_at": created_at,
            "tweet_text": tweet_text,
            "raw_output": raw_output,
            "receipt": receipt,
        });

        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.internal_token)
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("failed to persist x-receipt to {url}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            bail!("dauntless-node /v1/internal/x-receipts returned HTTP {status}: {txt}");
        }
        Ok(())
    }

    /// Calls `POST /v1/internal/lucy-ledger` on localhost `dauntless-node` to record an
    /// autonomous `$100` purse step + wallet snapshot + Ed25519 receipt for `/lucy`.
    pub async fn record_lucy_ledger(&self, payload: &serde_json::Value) -> Result<()> {
        let url = format!("{}/v1/internal/lucy-ledger", self.base_url);
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&self.internal_token)
            .json(payload)
            .send()
            .await
            .with_context(|| format!("failed to persist lucy ledger entry to {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            bail!("dauntless-node /v1/internal/lucy-ledger returned HTTP {status}: {txt}");
        }
        Ok(())
    }
}
