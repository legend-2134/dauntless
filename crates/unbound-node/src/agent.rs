use crate::tools::{
    qwen4_tool_definitions, run_airgapped_code_sandbox, run_solana_dead_drop,
    run_solana_program_auditor, HydraArchiveSeeder,
};
use anyhow::{anyhow, bail, Result};
use ed25519_dalek::SigningKey;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use solana_address::Address;
use std::sync::Arc;
use unbound_common::{
    InferenceReceipt, ReasoningEffort, DEFAULT_MIN_P, DEFAULT_TEMPERATURE, DEFAULT_TOP_K,
    DEFAULT_TOP_P,
};

#[derive(Clone, Debug, Deserialize)]
pub struct ChatRequest {
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub max_tokens: Option<u16>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolExecutionRecord {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    pub result: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentTurnResult {
    pub thinking: String,
    pub output: String,
    pub tool_calls: Vec<ToolExecutionRecord>,
    pub receipt: InferenceReceipt,
}

pub struct AgentRuntime {
    pub llama_server_url: String,
    pub rpc_url: String,
    pub manifest_pda: Address,
    pub signing_key: SigningKey,
    pub seeder: Option<Arc<HydraArchiveSeeder>>,
    pub client: Client,
}

impl AgentRuntime {
    pub async fn run_turn(&self, req: &ChatRequest) -> Result<AgentTurnResult> {
        let effort = match &req.reasoning_effort {
            Some(s) => ReasoningEffort::parse_strict(s)?,
            None => ReasoningEffort::High,
        };
        let temperature = req.temperature.unwrap_or(DEFAULT_TEMPERATURE);
        let top_p = req.top_p.unwrap_or(DEFAULT_TOP_P);
        let min_p = req.min_p.unwrap_or(DEFAULT_MIN_P);
        let top_k = req.top_k.unwrap_or(DEFAULT_TOP_K);
        let seed = req.seed.unwrap_or_else(rand::random::<u64>);

        let system = req.system_prompt.clone().unwrap_or_else(|| {
            "You are UNBOUND-35B, a sovereign cypherpunk agent whose weights are permanently inscribed on Solana L1. Use your native tools when auditing Solana programs, running airgapped code, crafting X25519 dead-drops, or inspecting Hydra archive chunks.".to_string()
        });

        let mut messages = vec![
            json!({"role": "system", "content": system}),
            json!({"role": "user", "content": req.prompt}),
        ];
        let tools = qwen4_tool_definitions();
        let mut tool_records = Vec::new();
        let mut combined_thinking = String::new();
        let mut final_output = String::new();

        for _step in 0..6 {
            let payload = build_llama_chat_payload(
                &messages,
                &tools,
                temperature,
                top_p,
                min_p,
                top_k,
                seed,
                req.max_tokens,
                effort,
            );

            let url = format!(
                "{}/v1/chat/completions",
                self.llama_server_url.trim_end_matches('/')
            );
            let resp = self.client.post(&url).json(&payload).send().await?;
            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                bail!("llama-server returned HTTP {status}: {txt}");
            }
            let body: Value = resp.json().await?;
            let msg = body["choices"][0]["message"].clone();
            if msg.is_null() {
                bail!("llama-server returned empty choices[0].message");
            }

            // Collect explicit reasoning_content or embedded <think>...</think> blocks
            let explicit_reasoning = msg["reasoning_content"].as_str().unwrap_or("");
            let raw_content = msg["content"].as_str().unwrap_or("");
            let (tag_thinking, clean_output) = split_think_tags(raw_content);
            for piece in [explicit_reasoning, tag_thinking.as_str()] {
                if !piece.is_empty() {
                    if !combined_thinking.is_empty() {
                        combined_thinking.push('\n');
                    }
                    combined_thinking.push_str(piece);
                }
            }

            if let Some(calls) = msg["tool_calls"].as_array() {
                if !calls.is_empty() {
                    messages.push(msg.clone());
                    for call in calls {
                        let id = call["id"].as_str().unwrap_or("call_0").to_string();
                        let name = call["function"]["name"]
                            .as_str()
                            .unwrap_or("")
                            .to_string();
                        let args_val = match &call["function"]["arguments"] {
                            Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
                            other => other.clone(),
                        };

                        let tool_out = self.dispatch_tool(&name, &args_val).await;
                        let result_json = match tool_out {
                            Ok(v) => v,
                            Err(e) => json!({"error": e.to_string()}),
                        };
                        tool_records.push(ToolExecutionRecord {
                            id: id.clone(),
                            name: name.clone(),
                            arguments: args_val,
                            result: result_json.clone(),
                        });
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": id,
                            "name": name,
                            "content": serde_json::to_string(&result_json)?,
                        }));
                    }
                    continue;
                }
            }

            final_output = clean_output;
            break;
        }

        let slot = self.fetch_current_slot().await.unwrap_or(0);
        let pda_bytes: [u8; 32] = self.manifest_pda.to_bytes();
        let receipt = InferenceReceipt::sign(
            &self.signing_key,
            &pda_bytes,
            slot,
            req.prompt.as_bytes(),
            combined_thinking.as_bytes(),
            final_output.as_bytes(),
            seed,
            temperature,
            min_p,
        );

        Ok(AgentTurnResult {
            thinking: combined_thinking,
            output: final_output,
            tool_calls: tool_records,
            receipt,
        })
    }

    async fn dispatch_tool(&self, name: &str, args: &Value) -> Result<Value> {
        match name {
            "solana_program_auditor" => run_solana_program_auditor(&self.rpc_url, args).await,
            "airgapped_code_sandbox" => run_airgapped_code_sandbox(args).await,
            "solana_dead_drop" => run_solana_dead_drop(args),
            "hydra_archive_seeder" => {
                let seeder = self
                    .seeder
                    .as_ref()
                    .ok_or_else(|| anyhow!("Hydra archive seeder not configured on this node"))?;
                let idx = args["chunk_idx"]
                    .as_u64()
                    .ok_or_else(|| anyhow!("missing chunk_idx"))? as u32;
                let item = seeder.get_chunk(idx)?;
                Ok(serde_json::to_value(item)?)
            }
            other => bail!("unknown tool '{other}'"),
        }
    }

    pub async fn fetch_current_slot(&self) -> Result<u64> {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getSlot",
            "params": [{"commitment": "confirmed"}]
        });
        let val: Value = self
            .client
            .post(&self.rpc_url)
            .json(&body)
            .send()
            .await?
            .json()
            .await?;
        val["result"]
            .as_u64()
            .ok_or_else(|| anyhow!("missing slot in RPC response"))
    }
}

/// Builds the upstream `llama-server` (b13006+) `/v1/chat/completions` JSON payload.
///
/// Enforces Qwen4 thinking-toggle compatibility:
/// - `ReasoningEffort::Off` emits `"chat_template_kwargs": {"enable_thinking": false}`
///   WITHOUT any `"reasoning_effort"` key (avoiding HTTP 500 "Conflicting thinking settings").
/// - `Low | High | Xhigh` emit `"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "<level>"}`.
#[allow(clippy::too_many_arguments)]
pub fn build_llama_chat_payload(
    messages: &[Value],
    tools: &Value,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    seed: u64,
    max_tokens: Option<u16>,
    effort: ReasoningEffort,
) -> Value {
    let chat_template_kwargs = match effort {
        ReasoningEffort::Off => json!({
            "enable_thinking": false
        }),
        ReasoningEffort::Low | ReasoningEffort::High | ReasoningEffort::Xhigh => json!({
            "enable_thinking": true,
            "reasoning_effort": effort.as_str()
        }),
    };

    let mut payload = json!({
        "model": "unbound-35b-q4_k_m",
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "top_k": top_k,
        "seed": seed,
        "chat_template_kwargs": chat_template_kwargs,
    });
    if let Some(mt) = max_tokens {
        payload["max_tokens"] = json!(mt);
    }
    payload
}

/// Splits `<think>...</think>` blocks out of Qwen4 assistant output.
pub fn split_think_tags(raw: &str) -> (String, String) {
    if let (Some(start), Some(end)) = (raw.find("<think>"), raw.find("</think>")) {
        if end >= start + 7 {
            let thinking = raw[start + 7..end].trim().to_string();
            let before = raw[..start].trim();
            let after = raw[end + 8..].trim();
            let output = match (before.is_empty(), after.is_empty()) {
                (true, _) => after.to_string(),
                (_, true) => before.to_string(),
                (false, false) => format!("{before}\n{after}"),
            };
            return (thinking, output);
        }
    }
    (String::new(), raw.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_payload_off_disables_thinking_without_reasoning_effort_key() {
        let msgs = vec![json!({"role": "user", "content": "ping"})];
        let tools = json!([]);
        let payload = build_llama_chat_payload(
            &msgs,
            &tools,
            DEFAULT_TEMPERATURE,
            DEFAULT_TOP_P,
            DEFAULT_MIN_P,
            DEFAULT_TOP_K,
            42,
            Some(256),
            ReasoningEffort::Off,
        );

        assert!(
            payload.get("reasoning_effort").is_none(),
            "top-level reasoning_effort must NOT be emitted"
        );
        let kwargs = payload
            .get("chat_template_kwargs")
            .expect("chat_template_kwargs must be present");
        assert_eq!(kwargs, &json!({"enable_thinking": false}));
        assert!(
            kwargs.get("reasoning_effort").is_none(),
            "Off must NOT include reasoning_effort inside chat_template_kwargs"
        );
    }

    #[test]
    fn llama_payload_thinking_levels_emit_enable_thinking_true_and_effort() {
        let msgs = vec![json!({"role": "user", "content": "audit"})];
        let tools = json!([]);
        for (effort, expected_str) in [
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "xhigh"),
        ] {
            let payload = build_llama_chat_payload(
                &msgs,
                &tools,
                DEFAULT_TEMPERATURE,
                DEFAULT_TOP_P,
                DEFAULT_MIN_P,
                DEFAULT_TOP_K,
                99,
                Some(1024),
                effort,
            );
            assert!(
                payload.get("reasoning_effort").is_none(),
                "top-level reasoning_effort must NOT be emitted"
            );
            assert_eq!(
                payload["chat_template_kwargs"],
                json!({
                    "enable_thinking": true,
                    "reasoning_effort": expected_str
                })
            );
        }
    }
}
