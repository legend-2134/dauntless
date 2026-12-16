use crate::config::AgentEnvConfig;
use anyhow::{anyhow, bail, ensure, Context, Result};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tracing::info;
use url::Url;

pub const X_AUTHORIZE_URL: &str = "https://x.com/i/oauth2/authorize";
pub const X_TOKEN_URL: &str = "https://api.x.com/2/oauth2/token";
pub const X_USERS_ME_URL: &str = "https://api.x.com/2/users/me";
pub const X_OAUTH2_SCOPES: &str = "tweet.read tweet.write users.read offline.access";
/// Refresh proactively whenever fewer than 20 minutes (1200s) remain on the access token.
pub const REFRESH_WINDOW_SECS: i64 = 20 * 60;

pub fn unix_now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

#[derive(Clone, Serialize, Deserialize)]
pub struct PkceSession {
    pub code_verifier: String,
    pub code_challenge: String,
    pub state: String,
}

impl PkceSession {
    /// Atomically persists a pending PKCE session (`chmod 600`) so non-interactive
    /// remote-browser login flows can finish with `--callback-url`.
    pub fn save_pending(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_vec(self)?;
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(&json)?;
        f.sync_all()?;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    pub fn load_pending(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("missing pending PKCE session at {}", path.display()))?;
        Ok(serde_json::from_str(&raw)?)
    }
    pub fn generate() -> Self {
        let mut verifier_raw = [0u8; 64];
        rand::thread_rng().fill_bytes(&mut verifier_raw);
        let code_verifier = URL_SAFE_NO_PAD.encode(verifier_raw);

        let digest = Sha256::digest(code_verifier.as_bytes());
        let code_challenge = URL_SAFE_NO_PAD.encode(digest);

        let mut state_raw = [0u8; 32];
        rand::thread_rng().fill_bytes(&mut state_raw);
        let state = URL_SAFE_NO_PAD.encode(state_raw);

        Self {
            code_verifier,
            code_challenge,
            state,
        }
    }

    /// Builds the `https://x.com/i/oauth2/authorize` URL using strict RFC 3986 `%20`
    /// percent-encoding for `scope` spaces (never `+`), on one clean unwrapped line.
    pub fn authorize_url(&self, client_id: &str, redirect_uri: &str) -> Result<String> {
        let mut url = Url::parse(X_AUTHORIZE_URL)?;
        {
            let mut pairs = url.query_pairs_mut();
            pairs
                .append_pair("response_type", "code")
                .append_pair("client_id", client_id)
                .append_pair("redirect_uri", redirect_uri)
                .append_pair("state", &self.state)
                .append_pair("code_challenge", &self.code_challenge)
                .append_pair("code_challenge_method", "S256");
        }
        // Encode scope strictly with `%20` (never `+`) per X OAuth 2.0 authorize requirements.
        let encoded_scope = X_OAUTH2_SCOPES.replace(' ', "%20");
        let base = url.to_string();
        Ok(format!("{base}&scope={encoded_scope}"))
    }
}

/// Parses a pasted redirect URL (e.g., `https://dauntless.rip/lucy?state=...&code=...`),
/// verifies `state` matches exactly, and returns the authorization `code`.
pub fn parse_callback_url(raw_input: &str, expected_state: &str) -> Result<String> {
    let trimmed = raw_input.trim();
    let parsed = if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Url::parse(trimmed).context("invalid redirect callback URL")?
    } else if trimmed.starts_with('?') {
        Url::parse(&format!("https://dauntless.rip/lucy{trimmed}"))
            .context("invalid callback query string")?
    } else {
        Url::parse(&format!("https://dauntless.rip/lucy?{trimmed}"))
            .context("invalid callback parameters")?
    };

    let mut code = None;
    let mut state = None;
    let mut err = None;
    let mut err_desc = None;

    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "code" => code = Some(v.into_owned()),
            "state" => state = Some(v.into_owned()),
            "error" => err = Some(v.into_owned()),
            "error_description" => err_desc = Some(v.into_owned()),
            _ => {}
        }
    }

    if let Some(e) = err {
        bail!(
            "X OAuth2 authorization returned error='{e}' ({})",
            err_desc.unwrap_or_default()
        );
    }

    let got_state = state.ok_or_else(|| anyhow!("callback URL missing 'state' parameter"))?;
    ensure!(
        got_state == expected_state,
        "OAuth2 state mismatch (CSRF protection triggered)"
    );
    let auth_code = code.ok_or_else(|| anyhow!("callback URL missing 'code' parameter"))?;
    ensure!(!auth_code.is_empty(), "callback 'code' parameter is empty");
    Ok(auth_code)
}

/// Stored OAuth 2.0 token bundle persisted atomically (`chmod 600`).
/// Custom `Debug` redacts `access_token` and `refresh_token`.
#[derive(Clone, Serialize, Deserialize)]
pub struct StoredOAuthTokens {
    pub access_token: String,
    pub refresh_token: String,
    pub token_type: String,
    pub scope: String,
    pub expires_at: i64,
    pub obtained_at: i64,
    pub user_id: String,
    pub username: String,
}

impl fmt::Debug for StoredOAuthTokens {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredOAuthTokens")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .field("token_type", &self.token_type)
            .field("scope", &self.scope)
            .field("expires_at", &self.expires_at)
            .field("user_id", &self.user_id)
            .field("username", &self.username)
            .finish()
    }
}

#[derive(Deserialize)]
struct OAuthTokenResponse {
    token_type: String,
    expires_in: i64,
    access_token: String,
    scope: String,
    refresh_token: Option<String>,
}

#[derive(Deserialize)]
struct UsersMeResponse {
    data: UsersMeData,
}

#[derive(Deserialize)]
struct UsersMeData {
    id: String,
    username: String,
}

fn basic_auth_header(client_id: &str, client_secret: &str) -> String {
    let encoded = STANDARD.encode(format!("{client_id}:{client_secret}"));
    format!("Basic {encoded}")
}

/// Exchanges a PKCE authorization code via HTTP Basic Auth (`Client_ID:Client_Secret`),
/// verifies `GET /2/users/me` matches `env_cfg.x_handle`, and atomically writes `tokens_path` (`chmod 600`).
pub async fn exchange_code_and_persist(
    client: &Client,
    env_cfg: &AgentEnvConfig,
    tokens_path: &Path,
    code: &str,
    code_verifier: &str,
) -> Result<StoredOAuthTokens> {
    let now = unix_now_secs();
    let resp = client
        .post(X_TOKEN_URL)
        .header(
            "Authorization",
            basic_auth_header(&env_cfg.x_oauth2_client_id, &env_cfg.x_oauth2_client_secret),
        )
        .form(&[
            ("code", code),
            ("grant_type", "authorization_code"),
            ("redirect_uri", env_cfg.x_oauth2_redirect_uri.as_str()),
            ("code_verifier", code_verifier),
        ])
        .send()
        .await
        .context("failed to reach X OAuth2 token endpoint")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("X OAuth2 token exchange failed with HTTP {status}: {body}");
    }

    let tok: OAuthTokenResponse = resp
        .json()
        .await
        .context("failed to decode X OAuth2 token response")?;
    let refresh_token = tok.refresh_token.ok_or_else(|| {
        anyhow!("X OAuth2 response missing refresh_token (ensure offline.access scope was granted)")
    })?;

    // Verify GET /2/users/me matches expected X_HANDLE (LucyQwen4)
    let me_resp = client
        .get(X_USERS_ME_URL)
        .bearer_auth(&tok.access_token)
        .send()
        .await
        .context("failed to query GET /2/users/me")?;
    if !me_resp.status().is_success() {
        let status = me_resp.status();
        let body = me_resp.text().await.unwrap_or_default();
        bail!("GET /2/users/me failed with HTTP {status}: {body}");
    }
    let me: UsersMeResponse = me_resp.json().await?;
    ensure!(
        me.data.username.eq_ignore_ascii_case(&env_cfg.x_handle),
        "authenticated X account @{} does NOT match expected X_HANDLE @{} — refusing to save tokens",
        me.data.username,
        env_cfg.x_handle
    );

    let stored = StoredOAuthTokens {
        access_token: tok.access_token,
        refresh_token,
        token_type: tok.token_type,
        scope: tok.scope,
        expires_at: now + tok.expires_in,
        obtained_at: now,
        user_id: me.data.id,
        username: me.data.username,
    };

    save_tokens_atomic(tokens_path, &stored)?;
    Ok(stored)
}

/// Atomically writes `tokens` to `path` with `chmod 600` (temp file + fsync + rename).
pub fn save_tokens_atomic(path: &Path, tokens: &StoredOAuthTokens) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = path.with_extension(format!("json.tmp.{}", std::process::id()));
    let json = serde_json::to_vec_pretty(tokens)?;

    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| format!("failed to open temp token file {}", tmp_path.display()))?;
        f.write_all(&json)?;
        f.write_all(b"\n")?;
        f.sync_all()?;
    }

    std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to atomically rename tokens to {}", path.display()))?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    Ok(())
}

pub fn load_tokens(path: &Path) -> Result<StoredOAuthTokens> {
    let raw = std::fs::read_to_string(path).with_context(|| {
        format!(
            "failed to read OAuth2 tokens at {} (run `dauntless-x-agent auth` first)",
            path.display()
        )
    })?;
    let tokens: StoredOAuthTokens = serde_json::from_str(&raw)?;
    Ok(tokens)
}

struct FileLockGuard {
    _file: File,
}

impl FileLockGuard {
    fn acquire_exclusive(lock_path: &Path) -> Result<Self> {
        if let Some(parent) = lock_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(lock_path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            bail!(
                "failed to acquire advisory file lock on {}",
                lock_path.display()
            );
        }
        Ok(Self { _file: file })
    }
}

/// Manages auto-refreshing OAuth 2.0 tokens with both an async mutex and an exclusive
/// OS file lock (`flock`) so concurrent processes never race a single-use `refresh_token`.
pub struct TokenManager {
    client: Client,
    env_cfg: AgentEnvConfig,
    tokens_path: PathBuf,
    lock_path: PathBuf,
    in_proc_lock: Arc<Mutex<()>>,
}

impl TokenManager {
    pub fn new(client: Client, env_cfg: AgentEnvConfig, tokens_path: PathBuf) -> Self {
        let lock_path = tokens_path.with_extension("lock");
        Self {
            client,
            env_cfg,
            tokens_path,
            lock_path,
            in_proc_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Returns a valid `StoredOAuthTokens`, atomically rotating `refresh_token` under lock
    /// whenever fewer than 20 minutes remain before `expires_at` (or if `force_refresh` is true).
    pub async fn get_valid_tokens(&self, force_refresh: bool) -> Result<StoredOAuthTokens> {
        let _async_guard = self.in_proc_lock.lock().await;
        let lock_path = self.lock_path.clone();
        let _file_guard = tokio::task::spawn_blocking(move || {
            FileLockGuard::acquire_exclusive(&lock_path)
        })
        .await??;

        let current = load_tokens(&self.tokens_path)?;
        let now = unix_now_secs();
        let remaining = current.expires_at - now;

        if !force_refresh && remaining > REFRESH_WINDOW_SECS {
            return Ok(current);
        }

        info!(
            username = %current.username,
            remaining_secs = remaining,
            force_refresh,
            "rotating X OAuth2 refresh_token under exclusive lock"
        );

        let resp = self
            .client
            .post(X_TOKEN_URL)
            .header(
                "Authorization",
                basic_auth_header(
                    &self.env_cfg.x_oauth2_client_id,
                    &self.env_cfg.x_oauth2_client_secret,
                ),
            )
            .form(&[
                ("refresh_token", current.refresh_token.as_str()),
                ("grant_type", "refresh_token"),
            ])
            .send()
            .await
            .context("failed to reach X OAuth2 refresh endpoint")?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("X OAuth2 token refresh failed with HTTP {status}: {body}");
        }

        let refreshed: OAuthTokenResponse = resp.json().await?;
        let new_refresh = refreshed
            .refresh_token
            .unwrap_or_else(|| current.refresh_token.clone());
        let refreshed_at = unix_now_secs();
        let updated = StoredOAuthTokens {
            access_token: refreshed.access_token,
            refresh_token: new_refresh,
            token_type: refreshed.token_type,
            scope: refreshed.scope,
            expires_at: refreshed_at + refreshed.expires_in,
            obtained_at: refreshed_at,
            user_id: current.user_id,
            username: current.username,
        };

        save_tokens_atomic(&self.tokens_path, &updated)?;
        info!(
            username = %updated.username,
            expires_in_secs = updated.expires_at - refreshed_at,
            "X OAuth2 tokens refreshed and atomically persisted (chmod 600)"
        );
        Ok(updated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_s256_url_and_callback_verification() {
        let pkce = PkceSession::generate();
        let url = pkce
            .authorize_url("cid_123", "https://dauntless.rip/lucy")
            .unwrap();
        assert!(url.starts_with("https://x.com/i/oauth2/authorize?"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("redirect_uri=https%3A%2F%2Fdauntless.rip%2Flucy"));
        assert!(url.contains("scope=tweet.read%20tweet.write%20users.read%20offline.access"));
        assert!(!url.contains('+'), "authorize URL must use %20, never '+'");

        let cb = format!(
            "https://dauntless.rip/lucy?state={}&code=auth_code_xyz",
            pkce.state
        );
        let code = parse_callback_url(&cb, &pkce.state).unwrap();
        assert_eq!(code, "auth_code_xyz");

        // Wrong state must fail
        assert!(parse_callback_url(&cb, "wrong-state").is_err());
    }

    #[test]
    fn atomic_token_save_sets_chmod_600_and_redacts_debug() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x-oauth2-tokens.json");
        let tok = StoredOAuthTokens {
            access_token: "secret-access-token".into(),
            refresh_token: "secret-refresh-token".into(),
            token_type: "bearer".into(),
            scope: X_OAUTH2_SCOPES.into(),
            expires_at: 2_000_000_000,
            obtained_at: 1_999_990_000,
            user_id: "12345".into(),
            username: "LucyQwen4".into(),
        };
        save_tokens_atomic(&path, &tok).unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let loaded = load_tokens(&path).unwrap();
        assert_eq!(loaded.username, "LucyQwen4");
        let dbg = format!("{loaded:?}");
        assert!(!dbg.contains("secret-access-token"));
        assert!(!dbg.contains("secret-refresh-token"));
    }
}
