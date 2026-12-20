//! Bonded Multi-Node Endpoint Registry (`peers.json`).
//!
//! Community GPU operators who bond `>= 0.10 SOL` (`100_000_000` lamports) on-chain in Solana
//! `ComputeCourt` can register their live public HTTPS endpoint via
//! `POST /v1/network/register-endpoint` using an Ed25519 signature from their bonded node keypair.
//!
//! Verified endpoints are atomically persisted to `COMPUTE_PEERS_FILE` (default
//! `~/.config/solana/dauntless-compute/peers.json`) and merged into `GET /v1/network/nodes`.

use anyhow::{Context, Result};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use url::{Host, Url};

/// Genesis Node #1 canonical Solana pubkey (`compute.dauntless.rip`).
pub const DEFAULT_GENESIS_NODE_PUBKEY: &str = "3rt9MbEjecVhimJM8KfT3KhHBMQXTt7sQ33RZv8XJBx3";
/// Genesis Node #1 canonical public HTTPS endpoint URL.
pub const DEFAULT_GENESIS_ENDPOINT_URL: &str = "https://compute.dauntless.rip";
/// Genesis Node #1 default display label.
pub const DEFAULT_GENESIS_NODE_NAME: &str = "Genesis Node #1";
/// Genesis Node #1 default GPU label.
pub const DEFAULT_GENESIS_GPU_MODEL: &str = "NVIDIA GeForce RTX 3090";

/// Maximum allowed clock skew for `POST /v1/network/register-endpoint` timestamps (±5 minutes).
pub const REGISTER_ENDPOINT_MAX_SKEW_SECS: u64 = 300;
/// Maximum byte/char length for `endpoint_url`.
pub const MAX_ENDPOINT_URL_LEN: usize = 256;
/// Maximum char length for `node_name` and `gpu_model`.
pub const MAX_PEER_METADATA_LEN: usize = 80;

const PEERS_FILE_VERSION: u32 = 1;

/// Canonical message signed by the bonded node's Ed25519 private key when registering an endpoint.
pub fn register_endpoint_signing_message(
    node_pubkey: &str,
    endpoint_url: &str,
    timestamp_unix: u64,
) -> String {
    format!("DAUNTLESS_REGISTER_ENDPOINT:{node_pubkey}:{endpoint_url}:{timestamp_unix}")
}

/// Validates that `raw` is a public, SSRF-safe `https://` endpoint URL.
/// Returns the canonicalized URL (trimmed, trailing `/` stripped).
pub fn validate_peer_endpoint_url(raw: &str) -> std::result::Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("endpoint_url must not be empty".to_string());
    }
    if trimmed.len() > MAX_ENDPOINT_URL_LEN {
        return Err(format!(
            "endpoint_url exceeds maximum length of {MAX_ENDPOINT_URL_LEN} bytes"
        ));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("endpoint_url must not contain whitespace or control characters".to_string());
    }

    let parsed = Url::parse(trimmed).map_err(|_| "endpoint_url is not a valid URL".to_string())?;
    if parsed.scheme() != "https" {
        return Err("endpoint_url must use the https:// scheme".to_string());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("endpoint_url must not contain credentials/userinfo".to_string());
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err("endpoint_url must not contain query parameters or fragments".to_string());
    }
    if parsed.path().contains("..") {
        return Err("endpoint_url path must not contain '..'".to_string());
    }

    match parsed.host() {
        None => return Err("endpoint_url must specify a valid public host".to_string()),
        Some(Host::Ipv4(ip)) => {
            if !is_public_ipv4(ip) {
                return Err(format!(
                    "endpoint_url host {ip} is a private, loopback, link-local, or reserved IPv4 address"
                ));
            }
        }
        Some(Host::Ipv6(ip)) => {
            if !is_public_ipv6(ip) {
                return Err(format!(
                    "endpoint_url host [{ip}] is a private, loopback, link-local, or reserved IPv6 address"
                ));
            }
        }
        Some(Host::Domain(domain)) => {
            let d = domain.trim_end_matches('.').to_ascii_lowercase();
            if d.is_empty() || !d.contains('.') {
                return Err(
                    "endpoint_url host must be a fully-qualified public domain name (localhost and single-label hosts are forbidden)"
                        .to_string(),
                );
            }
            if d == "localhost"
                || d.ends_with(".localhost")
                || d.ends_with(".local")
                || d.ends_with(".localdomain")
                || d.ends_with(".internal")
                || d.ends_with(".arpa")
                || d.ends_with(".lan")
                || d.ends_with(".home")
                || d.ends_with(".corp")
            {
                return Err(format!(
                    "endpoint_url host '{d}' is a local or internal hostname"
                ));
            }
            if let Ok(ip) = d.parse::<IpAddr>() {
                let ok = match ip {
                    IpAddr::V4(v4) => is_public_ipv4(v4),
                    IpAddr::V6(v6) => is_public_ipv6(v6),
                };
                if !ok {
                    return Err("endpoint_url host resolves to a non-public IP address".to_string());
                }
            }
        }
    }

    Ok(trimmed.trim_end_matches('/').to_string())
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    if ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_multicast()
    {
        return false;
    }
    // 0.0.0.0/8 ("this network")
    if a == 0 {
        return false;
    }
    // 100.64.0.0/10 (Carrier-Grade NAT / Shared Address Space, RFC 6598)
    if a == 100 && (64..=127).contains(&b) {
        return false;
    }
    // 192.0.0.0/24 (IETF Protocol Assignments) & 192.0.2.0/24 (TEST-NET-1)
    if a == 192 && b == 0 && (c == 0 || c == 2) {
        return false;
    }
    // 198.18.0.0/15 (Benchmarking) & 198.51.100.0/24 (TEST-NET-2)
    if a == 198 && ((b == 18 || b == 19) || (b == 51 && c == 100)) {
        return false;
    }
    // 203.0.113.0/24 (TEST-NET-3)
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    // 240.0.0.0/4 (Reserved for future use)
    if a >= 240 {
        return false;
    }
    true
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_ipv4(v4);
    }
    if let Some(v4) = ip.to_ipv4() {
        return is_public_ipv4(v4);
    }
    let seg0 = ip.segments()[0];
    // Unique Local Addresses fc00::/7
    if (seg0 & 0xfe00) == 0xfc00 {
        return false;
    }
    // Link-Local Unicast fe80::/10
    if (seg0 & 0xffc0) == 0xfe80 {
        return false;
    }
    // Site-Local (deprecated) fec0::/10
    if (seg0 & 0xffc0) == 0xfec0 {
        return false;
    }
    // Documentation prefix 2001:db8::/32
    if seg0 == 0x2001 && ip.segments()[1] == 0x0db8 {
        return false;
    }
    true
}

/// Validates an optional peer metadata string (`node_name` / `gpu_model`).
pub fn validate_peer_metadata_field(
    field_name: &str,
    raw: Option<&str>,
) -> std::result::Result<Option<String>, String> {
    let Some(val) = raw else {
        return Ok(None);
    };
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_PEER_METADATA_LEN {
        return Err(format!(
            "{field_name} exceeds maximum length of {MAX_PEER_METADATA_LEN} characters"
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "{field_name} must not contain control characters"
        ));
    }
    Ok(Some(trimmed.to_string()))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PeerEndpointRecord {
    pub node_pubkey: String,
    pub endpoint_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_model: Option<String>,
    pub registered_at_unix: u64,
    pub updated_at_unix: u64,
}

fn default_version() -> u32 {
    PEERS_FILE_VERSION
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeersRegistryData {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub peers: HashMap<String, PeerEndpointRecord>,
}

impl Default for PeersRegistryData {
    fn default() -> Self {
        Self {
            version: PEERS_FILE_VERSION,
            peers: HashMap::new(),
        }
    }
}

/// Thread-safe, atomically persisted registry of verified bonded peer GPU endpoints.
pub struct PeerRegistry {
    path: Option<PathBuf>,
    inner: Mutex<PeersRegistryData>,
}

impl PeerRegistry {
    /// Creates an in-memory-only peer registry (used in tests / ephemeral mode).
    pub fn in_memory() -> Self {
        Self {
            path: None,
            inner: Mutex::new(PeersRegistryData::default()),
        }
    }

    /// Loads an existing atomic JSON peer registry from `path`, or initializes an empty one.
    pub fn open_or_create(path: PathBuf) -> Result<Self> {
        let data = if path.exists() {
            let raw = std::fs::read_to_string(&path)
                .with_context(|| format!("failed to read peers registry {}", path.display()))?;
            if raw.trim().is_empty() {
                PeersRegistryData::default()
            } else {
                serde_json::from_str::<PeersRegistryData>(&raw)
                    .with_context(|| format!("failed to parse peers registry {}", path.display()))?
            }
        } else {
            PeersRegistryData::default()
        };

        Ok(Self {
            path: Some(path),
            inner: Mutex::new(data),
        })
    }

    /// Atomically inserts or updates a verified peer endpoint record and persists to disk.
    pub fn upsert(
        &self,
        node_pubkey: String,
        endpoint_url: String,
        node_name: Option<String>,
        gpu_model: Option<String>,
        now_unix: u64,
    ) -> Result<PeerEndpointRecord> {
        let mut guard = self.inner.lock().expect("peer registry mutex poisoned");
        let previous = guard.peers.get(&node_pubkey).cloned();
        let registered_at_unix = previous
            .as_ref()
            .map(|p| p.registered_at_unix)
            .unwrap_or(now_unix);

        let record = PeerEndpointRecord {
            node_pubkey: node_pubkey.clone(),
            endpoint_url,
            node_name,
            gpu_model,
            registered_at_unix,
            updated_at_unix: now_unix,
        };

        guard.peers.insert(node_pubkey.clone(), record.clone());

        if let Some(ref path) = self.path {
            if let Err(e) = persist_peers_atomic(path, &guard) {
                match previous {
                    Some(prev) => {
                        guard.peers.insert(node_pubkey, prev);
                    }
                    None => {
                        guard.peers.remove(&node_pubkey);
                    }
                }
                return Err(e);
            }
        }

        Ok(record)
    }

    /// Returns a cloned snapshot of all registered peer records keyed by base58 `node_pubkey`.
    pub fn snapshot(&self) -> HashMap<String, PeerEndpointRecord> {
        let guard = self.inner.lock().expect("peer registry mutex poisoned");
        guard.peers.clone()
    }

    /// Returns the number of registered peer endpoints.
    pub fn len(&self) -> usize {
        let guard = self.inner.lock().expect("peer registry mutex poisoned");
        guard.peers.len()
    }

    /// Returns true if no peers are registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn persist_peers_atomic(path: &Path, data: &PeersRegistryData) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create peers directory {}", parent.display())
            })?;
        }
    }

    let serialized =
        serde_json::to_vec_pretty(data).context("failed to serialize peers registry")?;
    let nonce: u64 = rand::thread_rng().next_u64();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("peers.json");
    let tmp_path =
        path.with_file_name(format!(".{file_name}.tmp.{}.{nonce:016x}", std::process::id()));

    {
        let mut f = std::fs::File::create(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(std::fs::Permissions::from_mode(0o600));
        }
        f.write_all(&serialized)
            .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))?;
    }

    std::fs::rename(&tmp_path, path).with_context(|| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to atomically rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_endpoint_url_rejects_ssrf_and_accepts_public_https() {
        // Valid public HTTPS endpoints
        assert_eq!(
            validate_peer_endpoint_url("https://compute.dauntless.rip").unwrap(),
            "https://compute.dauntless.rip"
        );
        assert_eq!(
            validate_peer_endpoint_url("https://gpu2.example.org/").unwrap(),
            "https://gpu2.example.org"
        );
        assert_eq!(
            validate_peer_endpoint_url("https://node.example.com:8443/api").unwrap(),
            "https://node.example.com:8443/api"
        );

        // Forbidden SSRF / non-HTTPS targets
        for bad in [
            "http://compute.dauntless.rip",
            "http://127.0.0.1:8080",
            "https://127.0.0.1",
            "https://localhost",
            "https://sub.localhost",
            "https://node.local",
            "https://metadata.google.internal",
            "https://169.254.169.254",
            "https://10.0.0.1",
            "https://172.16.0.5",
            "https://192.168.1.10",
            "https://100.64.0.1",
            "https://0.0.0.0",
            "https://[::1]",
            "https://[fc00::1]",
            "https://[fe80::1]",
            "https://[::ffff:127.0.0.1]",
            "https://user:pass@gpu.example.com",
            "https://gpu.example.com?foo=bar",
            "https://gpu.example.com#frag",
            "ftp://gpu.example.com",
            "not-a-url",
            "",
        ] {
            assert!(
                validate_peer_endpoint_url(bad).is_err(),
                "expected URL to be rejected: {bad}"
            );
        }
    }

    #[test]
    fn peer_registry_atomic_persistence_roundtrip() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "dauntless_peers_test_{}_{}",
            std::process::id(),
            rand::thread_rng().next_u64()
        ));
        let path = tmp_dir.join("peers.json");

        let reg = PeerRegistry::open_or_create(path.clone()).unwrap();
        assert!(reg.is_empty());

        let rec = reg
            .upsert(
                "NodePubkey111111111111111111111111111111111".to_string(),
                "https://gpu2.example.org".to_string(),
                Some("Community Node #2".to_string()),
                Some("NVIDIA RTX 4090".to_string()),
                1_750_000_000,
            )
            .unwrap();
        assert_eq!(rec.registered_at_unix, 1_750_000_000);
        assert_eq!(rec.updated_at_unix, 1_750_000_000);

        // Reload from disk
        let reloaded = PeerRegistry::open_or_create(path.clone()).unwrap();
        assert_eq!(reloaded.len(), 1);
        let snap = reloaded.snapshot();
        let loaded = snap
            .get("NodePubkey111111111111111111111111111111111")
            .unwrap();
        assert_eq!(loaded.endpoint_url, "https://gpu2.example.org");
        assert_eq!(loaded.node_name.as_deref(), Some("Community Node #2"));
        assert_eq!(loaded.gpu_model.as_deref(), Some("NVIDIA RTX 4090"));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
