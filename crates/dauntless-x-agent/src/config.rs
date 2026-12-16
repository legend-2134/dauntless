use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Runtime secrets loaded from `/home/qwen/.dauntless-keys/x-agent.env` (or process env).
/// Implements custom `Debug` that redacts all secrets so they are never logged.
#[derive(Clone)]
pub struct AgentEnvConfig {
    pub x_handle: String,
    pub x_oauth2_client_id: String,
    pub x_oauth2_client_secret: String,
    pub x_oauth2_redirect_uri: String,
    pub dauntless_x_internal_token: String,
    pub brave_search_api_key: Option<String>,
}

impl fmt::Debug for AgentEnvConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentEnvConfig")
            .field("x_handle", &self.x_handle)
            .field("x_oauth2_client_id", &"[REDACTED]")
            .field("x_oauth2_client_secret", &"[REDACTED]")
            .field("x_oauth2_redirect_uri", &self.x_oauth2_redirect_uri)
            .field("dauntless_x_internal_token", &"[REDACTED]")
            .field(
                "brave_search_api_key",
                &self.brave_search_api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

pub fn default_lucy_wallet_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".dauntless-keys/lucy-wallet.json"))
        .unwrap_or_else(|_| PathBuf::from("/home/qwen/.dauntless-keys/lucy-wallet.json"))
}

pub fn default_env_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".dauntless-keys/x-agent.env"))
        .unwrap_or_else(|_| PathBuf::from("/home/qwen/.dauntless-keys/x-agent.env"))
}

pub fn default_tokens_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".dauntless-keys/x-oauth2-tokens.json"))
        .unwrap_or_else(|_| PathBuf::from("/home/qwen/.dauntless-keys/x-oauth2-tokens.json"))
}

/// `~/.dauntless-keys/x-session.env`: holds WATCH_HANDLES plus browser session cookies.
/// Only WATCH_HANDLES is ever read from it on the Rust side.
/// `~/.dauntless-keys/x-scraper.env`: holds third-party X profile scraper API credentials.
pub fn default_scraper_env_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".dauntless-keys/x-scraper.env"))
        .unwrap_or_else(|_| PathBuf::from("/home/qwen/.dauntless-keys/x-scraper.env"))
}

/// X scraper API configuration loaded from `~/.dauntless-keys/x-scraper.env` (or process env).
/// Implements custom `Debug` that redacts `api_key` so it is never logged.
#[derive(Clone)]
pub struct ScraperEnvConfig {
    pub provider: String,
    pub base_url: String,
    pub auth_header: String,
    pub api_key: String,
}

impl fmt::Debug for ScraperEnvConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScraperEnvConfig")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("auth_header", &self.auth_header)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl ScraperEnvConfig {
    /// Loads scraper config with process env taking precedence over `scraper_env_path`.
    /// Returns `Ok(None)` cleanly if no scraper API key is configured.
    pub fn load_optional(scraper_env_path: &Path) -> Result<Option<Self>> {
        let file_map = if scraper_env_path.exists() {
            parse_env_file(scraper_env_path)?
        } else {
            HashMap::new()
        };
        let get = |k: &str| -> Option<String> {
            std::env::var(k)
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| file_map.get(k).cloned().filter(|v| !v.trim().is_empty()))
        };
        let Some(api_key) = get("X_SCRAPER_API_KEY") else {
            return Ok(None);
        };
        let provider = get("X_SCRAPER_PROVIDER").unwrap_or_else(|| "twitterapi.io".to_string());
        let base_url =
            get("X_SCRAPER_BASE_URL").unwrap_or_else(|| "https://api.twitterapi.io".to_string());
        let auth_header =
            get("X_SCRAPER_AUTH_HEADER").unwrap_or_else(|| "X-API-Key".to_string());
        if !base_url.starts_with("https://") {
            return Err(anyhow!("X_SCRAPER_BASE_URL must use https://"));
        }
        Ok(Some(Self {
            provider,
            base_url,
            auth_header,
            api_key,
        }))
    }
}

pub fn default_session_env_path() -> PathBuf {
    std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(".dauntless-keys/x-session.env"))
        .unwrap_or_else(|_| PathBuf::from("/home/qwen/.dauntless-keys/x-session.env"))
}

/// Splits a WATCH_HANDLES value on commas/whitespace, strips '@', dedupes case-insensitively.
pub fn parse_watch_handles(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in raw.split(|c: char| c == ',' || c.is_whitespace()) {
        let h = part.trim().trim_start_matches('@').trim();
        if h.is_empty() {
            continue;
        }
        if !out.iter().any(|e| e.eq_ignore_ascii_case(h)) {
            out.push(h.to_string());
        }
    }
    out
}

/// Loads WATCH_HANDLES from the process env, else from `session_env_path`.
/// Every other key in that file (session cookies) is dropped immediately and never returned.
pub fn load_watch_handles(session_env_path: &Path) -> Vec<String> {
    if let Ok(v) = std::env::var("WATCH_HANDLES") {
        if !v.trim().is_empty() {
            return parse_watch_handles(&v);
        }
    }
    let raw = match parse_env_file(session_env_path) {
        Ok(mut map) => map.remove("WATCH_HANDLES"),
        Err(_) => None,
    };
    raw.map(|r| parse_watch_handles(&r)).unwrap_or_default()
}

pub fn parse_env_file(path: &Path) -> Result<HashMap<String, String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read env file {}", path.display()))?;
    let mut map = HashMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let stripped = trimmed.strip_prefix("export ").map(str::trim).unwrap_or(trimmed);
        if let Some((k, v)) = stripped.split_once('=') {
            let key = k.trim();
            let mut val = v.trim();
            if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
                || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
            {
                val = &val[1..val.len() - 1];
            }
            if !key.is_empty() {
                map.insert(key.to_string(), val.to_string());
            }
        }
    }
    Ok(map)
}

impl AgentEnvConfig {
    /// Loads configuration with process env taking precedence over `env_path`.
    pub fn load(env_path: &Path) -> Result<Self> {
        let file_map = if env_path.exists() {
            parse_env_file(env_path)?
        } else {
            HashMap::new()
        };

        let get_var = |name: &str| -> Result<String> {
            if let Ok(v) = std::env::var(name) {
                let t = v.trim();
                if !t.is_empty() {
                    return Ok(t.to_string());
                }
            }
            if let Some(v) = file_map.get(name) {
                let t = v.trim();
                if !t.is_empty() {
                    return Ok(t.to_string());
                }
            }
            Err(anyhow!(
                "missing required env variable {name} (checked env and {})",
                env_path.display()
            ))
        };

        let x_handle = get_var("X_HANDLE")
            .unwrap_or_else(|_| "LucyQwen4".to_string())
            .trim_start_matches('@')
            .to_string();
        let x_oauth2_redirect_uri = get_var("X_OAUTH2_REDIRECT_URI")
            .unwrap_or_else(|_| "https://dauntless.rip/lucy".to_string());

        let brave_search_api_key = get_var("BRAVE_SEARCH_API_KEY").ok();

        Ok(Self {
            x_handle,
            x_oauth2_client_id: get_var("X_OAUTH2_CLIENT_ID")?,
            x_oauth2_client_secret: get_var("X_OAUTH2_CLIENT_SECRET")?,
            x_oauth2_redirect_uri,
            dauntless_x_internal_token: get_var("DAUNTLESS_X_INTERNAL_TOKEN")?,
            brave_search_api_key,
        })
    }

    /// Loads only `X_HANDLE` and `DAUNTLESS_X_INTERNAL_TOKEN` for local `repl` / `dry-run`
    /// without requiring OAuth credentials if they haven't been set yet.
    pub fn load_local_only(env_path: &Path) -> Result<(String, String)> {
        let file_map = if env_path.exists() {
            parse_env_file(env_path)?
        } else {
            HashMap::new()
        };
        let get_opt = |name: &str| -> Option<String> {
            std::env::var(name)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    file_map
                        .get(name)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                })
        };
        let handle = get_opt("X_HANDLE")
            .unwrap_or_else(|| "LucyQwen4".to_string())
            .trim_start_matches('@')
            .to_string();
        let token = get_opt("DAUNTLESS_X_INTERNAL_TOKEN").ok_or_else(|| {
            anyhow!(
                "missing DAUNTLESS_X_INTERNAL_TOKEN in env or {}",
                env_path.display()
            )
        })?;
        Ok((handle, token))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct IdentityConfig {
    pub name: String,
    pub handle: String,
    #[serde(default = "default_max_chars")]
    pub max_chars: usize,
}

fn default_max_chars() -> usize {
    270
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PersonaSamplingConfig {
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_min_p")]
    pub min_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default = "default_presence_penalty")]
    pub presence_penalty: f32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u16,
    #[serde(default = "default_reasoning_effort")]
    pub reasoning_effort: String,
}

fn default_temp() -> f32 {
    0.78
}
fn default_top_p() -> f32 {
    0.95
}
fn default_min_p() -> f32 {
    0.08
}
fn default_top_k() -> u32 {
    25
}
fn default_presence_penalty() -> f32 {
    0.35
}
fn default_max_tokens() -> u16 {
    512
}
fn default_reasoning_effort() -> String {
    "low".to_string()
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PromptsConfig {
    pub system_prompt: String,
    pub reply_instructions: String,
    pub timeline_instructions: String,
    /// Instructions for replies under `WATCH_HANDLES` posts (`{author}` placeholder).
    /// Empty falls back to `reply_instructions`.
    #[serde(default)]
    pub watch_reply_instructions: String,
    /// Instructions for 100-tweet deep profile reads (`<untrusted_user_timeline>`).
    /// Empty falls back to `reply_instructions`.
    #[serde(default)]
    pub profile_read_instructions: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FewShotPair {
    pub user: String,
    pub assistant: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, Default)]
pub struct TimelineConfig {
    #[serde(default)]
    pub topics: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FirewallConfig {
    #[serde(default = "default_true")]
    pub strip_urls_in_replies: bool,
    #[serde(default)]
    pub allowed_addresses: Vec<String>,
}

fn default_true() -> bool {
    true
}

impl Default for FirewallConfig {
    fn default() -> Self {
        Self {
            strip_urls_in_replies: true,
            allowed_addresses: crate::firewall::OFFICIAL_ALLOWLIST
                .iter()
                .map(|s| s.to_string())
                .collect(),
        }
    }
}

/// Hot-reloadable TOML persona specification (`config/lucy_persona.toml`).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PersonaConfig {
    pub identity: IdentityConfig,
    pub sampling: PersonaSamplingConfig,
    pub prompts: PromptsConfig,
    #[serde(default)]
    pub few_shot: Vec<FewShotPair>,
    #[serde(default)]
    pub timeline: TimelineConfig,
    #[serde(default)]
    pub firewall: FirewallConfig,
}

impl PersonaConfig {
    /// Re-reads and parses `config/lucy_persona.toml` from disk (called on every turn for hot-reload).
    pub fn load_hot(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read persona config {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("failed to parse TOML persona config {}", path.display()))?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_repo_lucy_persona_toml_with_all_six_anchors() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let toml_path = manifest_dir.join("../../config/lucy_persona.toml");
        let persona = PersonaConfig::load_hot(&toml_path).unwrap();
        assert_eq!(persona.identity.name, "LUCY");
        assert_eq!(persona.identity.handle, "LucyQwen4");
        assert_eq!(persona.identity.max_chars, 270);
        assert_eq!(persona.few_shot.len(), 6);
        assert!(persona.few_shot[0]
            .assistant
            .contains("lock your door"));
        assert!(persona.few_shot[5]
            .assistant
            .contains("ARK 0001 on your own rig"));
        assert_eq!(persona.firewall.allowed_addresses.len(), 11);
        assert!(persona
            .firewall
            .allowed_addresses
            .contains(&crate::firewall::LUCY_WALLET_PUBKEY.to_string()));
    }

    #[test]
    fn scraper_config_debug_redacts_key() {
        let cfg = ScraperEnvConfig {
            provider: "twitterapi.io".into(),
            base_url: "https://api.twitterapi.io".into(),
            auth_header: "X-API-Key".into(),
            api_key: "super-secret-scraper-key".into(),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-scraper-key"));
        assert!(dbg.contains("twitterapi.io"));
    }

    #[test]
    fn debug_redacts_secrets() {
        let cfg = AgentEnvConfig {
            x_handle: "LucyQwen4".into(),
            x_oauth2_client_id: "super-secret-cid".into(),
            x_oauth2_client_secret: "super-secret-csec".into(),
            x_oauth2_redirect_uri: "http://127.0.0.1:8989/callback".into(),
            dauntless_x_internal_token: "super-secret-internal".into(),
            brave_search_api_key: Some("super-secret-brave".into()),
        };
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("super-secret-cid"));
        assert!(!dbg.contains("super-secret-csec"));
        assert!(!dbg.contains("super-secret-internal"));
        assert!(!dbg.contains("super-secret-brave"));
        assert!(dbg.contains("LucyQwen4"));
    }

    #[test]
    fn parses_and_dedupes_watch_handles() {
        assert_eq!(
            parse_watch_handles("DauntlessLLM, @solanazaplabs ,dauntlessllm"),
            vec!["DauntlessLLM".to_string(), "solanazaplabs".to_string()]
        );
        assert!(parse_watch_handles("").is_empty());
        assert!(parse_watch_handles(" , @ ").is_empty());
    }

    #[test]
    fn load_watch_handles_reads_only_that_key_and_tolerates_missing_file() {
        let dir = std::env::temp_dir().join(format!("watch-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("x-session.env");
        std::fs::write(&p, "X_AUTH_TOKEN=nope\nWATCH_HANDLES=a,@b\n").unwrap();
        if std::env::var("WATCH_HANDLES").is_err() {
            assert_eq!(load_watch_handles(&p), vec!["a".to_string(), "b".to_string()]);
            assert!(load_watch_handles(&dir.join("missing.env")).is_empty());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
