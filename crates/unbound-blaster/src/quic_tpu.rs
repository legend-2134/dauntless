use anyhow::{anyhow, Result};
use quinn::crypto::rustls::QuicClientConfig;
use quinn::{ClientConfig, Connection, Endpoint, TransportConfig};
use reqwest::Client;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, Error as RustlsError, SignatureScheme};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{info, warn};

const SOLANA_TPU_ALPN: &[u8] = b"solana-tpu";

#[derive(Debug)]
struct SkipServerVerification(Arc<rustls::crypto::CryptoProvider>);

impl SkipServerVerification {
    fn new() -> Arc<Self> {
        Arc::new(Self(Arc::new(rustls::crypto::ring::default_provider())))
    }
}

impl ServerCertVerifier for SkipServerVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, RustlsError> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, RustlsError> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, RustlsError> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

fn make_solana_quic_client_config() -> Result<ClientConfig> {
    let key_pair = rcgen::KeyPair::generate_for(&rcgen::PKCS_ED25519)
        .map_err(|e| anyhow!("rcgen ed25519 keygen failed: {e}"))?;
    let mut params = rcgen::CertificateParams::new(vec!["solana-tpu-client".to_string()])
        .map_err(|e| anyhow!("rcgen params failed: {e}"))?;
    params.distinguished_name = rcgen::DistinguishedName::new();
    let cert = params
        .self_signed(&key_pair)
        .map_err(|e| anyhow!("rcgen self_signed failed: {e}"))?;

    let cert_der = CertificateDer::from(cert.der().to_vec());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(key_pair.serialize_der()));

    let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| anyhow!("rustls protocol versions: {e}"))?
    .dangerous()
    .with_custom_certificate_verifier(SkipServerVerification::new())
    .with_client_auth_cert(vec![cert_der], key_der)
    .map_err(|e| anyhow!("rustls client auth cert: {e}"))?;
    tls.alpn_protocols = vec![SOLANA_TPU_ALPN.to_vec()];

    let quic_crypto = QuicClientConfig::try_from(tls)
        .map_err(|e| anyhow!("quinn crypto config: {e}"))?;
    let mut cfg = ClientConfig::new(Arc::new(quic_crypto));
    let mut transport = TransportConfig::default();
    transport.keep_alive_interval(Some(Duration::from_secs(4)));
    transport.max_idle_timeout(Some(Duration::from_secs(20).try_into().unwrap()));
    cfg.transport_config(Arc::new(transport));
    Ok(cfg)
}

/// Direct Solana Mainnet leader QUIC TPU fan-out sender (zero HTTP sendTransaction rate limits).
pub struct QuicTpuSender {
    endpoints: Vec<Endpoint>,
    rr: AtomicUsize,
    rpc_url: String,
    http: Client,
    nodes: Arc<RwLock<HashMap<String, SocketAddr>>>,
    active_leaders: Arc<RwLock<Vec<SocketAddr>>>,
    conns: Arc<RwLock<HashMap<(usize, SocketAddr), Connection>>>,
}

impl QuicTpuSender {
    pub async fn start(rpc_url: String, num_sockets: usize) -> Result<Arc<Self>> {
        let mut endpoints = Vec::with_capacity(num_sockets.max(1));
        for _ in 0..num_sockets.max(1) {
            let mut ep = Endpoint::client("0.0.0.0:0".parse()?)?;
            ep.set_default_client_config(make_solana_quic_client_config()?);
            endpoints.push(ep);
        }

        let http = Client::builder()
            .timeout(Duration::from_secs(10))
            .build()?;

        let sender = Arc::new(Self {
            endpoints,
            rr: AtomicUsize::new(0),
            rpc_url,
            http,
            nodes: Arc::new(RwLock::new(HashMap::new())),
            active_leaders: Arc::new(RwLock::new(Vec::new())),
            conns: Arc::new(RwLock::new(HashMap::new())),
        });

        for attempt in 1..=6 {
            match sender.refresh_cluster_nodes().await {
                Ok(()) => break,
                Err(e) if attempt < 6 => {
                    warn!(attempt, error = %e, "initial getClusterNodes failed; retrying in 2s");
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                Err(e) => return Err(e),
            }
        }
        for attempt in 1..=6 {
            match sender.refresh_leaders().await {
                Ok(()) => break,
                Err(e) if attempt < 6 => {
                    warn!(attempt, error = %e, "initial getSlotLeaders failed; retrying in 2s");
                    tokio::time::sleep(Duration::from_secs(2)).await;
                }
                Err(e) => return Err(e),
            }
        }

        // Background leader-schedule + cluster-nodes refresh loop (every 3s = 0.33 RPS/shard)
        let bg = Arc::clone(&sender);
        tokio::spawn(async move {
            let mut tick = 0u64;
            loop {
                tokio::time::sleep(Duration::from_secs(3)).await;
                tick += 1;
                if tick % 100 == 0 {
                    if let Err(e) = bg.refresh_cluster_nodes().await {
                        warn!(error = %e, "getClusterNodes refresh failed");
                    }
                }
                if let Err(e) = bg.refresh_leaders().await {
                    warn!(error = %e, "getSlotLeaders refresh failed");
                }
            }
        });

        Ok(sender)
    }

    async fn rpc_post(&self, method: &str, params: Value) -> Result<Value> {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        });
        let resp = self.http.post(&self.rpc_url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(anyhow!("TPU RPC {} HTTP {}: {}", method, status, text));
        }
        let val: Value = serde_json::from_str(&text)?;
        if let Some(err) = val.get("error") {
            return Err(anyhow!("TPU RPC {} error: {}", method, err));
        }
        val.get("result")
            .cloned()
            .ok_or_else(|| anyhow!("TPU RPC {} missing result", method))
    }

    async fn refresh_cluster_nodes(&self) -> Result<()> {
        let res = self.rpc_post("getClusterNodes", json!([])).await?;
        let arr = res
            .as_array()
            .ok_or_else(|| anyhow!("getClusterNodes did not return array"))?;
        let mut map = HashMap::with_capacity(arr.len());
        for node in arr {
            let Some(pk) = node["pubkey"].as_str() else {
                continue;
            };
            let tpu_str = node["tpuQuic"]
                .as_str()
                .or_else(|| node["tpuForwardsQuic"].as_str());
            if let Some(s) = tpu_str {
                if let Ok(addr) = s.parse::<SocketAddr>() {
                    map.insert(pk.to_string(), addr);
                }
            }
        }
        info!(tpu_quic_nodes = map.len(), "loaded Mainnet cluster tpuQuic map");
        *self.nodes.write().await = map;
        Ok(())
    }

    async fn refresh_leaders(&self) -> Result<()> {
        let slot = self
            .rpc_post("getSlot", json!([{"commitment": "processed"}]))
            .await?
            .as_u64()
            .ok_or_else(|| anyhow!("invalid getSlot"))?;
        let res = self.rpc_post("getSlotLeaders", json!([slot, 36])).await?;
        let arr = res
            .as_array()
            .ok_or_else(|| anyhow!("getSlotLeaders did not return array"))?;
        let nodes = self.nodes.read().await;
        let mut addrs: Vec<SocketAddr> = Vec::with_capacity(6);
        for item in arr {
            if let Some(pk) = item.as_str() {
                if let Some(&addr) = nodes.get(pk) {
                    if !addrs.contains(&addr) {
                        addrs.push(addr);
                        if addrs.len() >= 4 {
                            break;
                        }
                    }
                }
            }
        }
        drop(nodes);
        if !addrs.is_empty() {
            *self.active_leaders.write().await = addrs.clone();
            // Pre-warm QUIC connections to upcoming leaders in background
            for addr in addrs {
                let s = self.clone_handles();
                tokio::spawn(async move {
                    let _ = s.get_or_connect(0, addr).await;
                });
            }
        }
        Ok(())
    }

    fn clone_handles(&self) -> QuicConnPool {
        QuicConnPool {
            endpoints: self.endpoints.clone(),
            conns: Arc::clone(&self.conns),
        }
    }

    /// Fans out `wire` bytes concurrently over QUIC uni-streams to the current + next 2 leader validators.
    pub async fn send_wire(&self, wire: &[u8]) -> Result<()> {
        let leaders = self.active_leaders.read().await.clone();
        if leaders.is_empty() {
            return Err(anyhow!("no active Mainnet tpuQuic leaders resolved yet"));
        }
        let ep_idx = self.rr.fetch_add(1, Ordering::Relaxed) % self.endpoints.len();
        let mut js = tokio::task::JoinSet::new();
        for &addr in leaders.iter().take(4) {
            let pool = self.clone_handles();
            let buf = wire.to_vec();
            js.spawn(async move { pool.send_to(ep_idx, addr, &buf).await });
        }
        let mut sent_ok = 0usize;
        let mut last_err: Option<anyhow::Error> = None;
        while let Some(res) = js.join_next().await {
            match res {
                Ok(Ok(())) => sent_ok += 1,
                Ok(Err(e)) => last_err = Some(e),
                Err(e) => last_err = Some(anyhow!("quic task join error: {e}")),
            }
        }
        if sent_ok > 0 {
            Ok(())
        } else {
            Err(last_err.unwrap_or_else(|| anyhow!("all QUIC TPU leader sends failed")))
        }
    }
}

struct QuicConnPool {
    endpoints: Vec<Endpoint>,
    conns: Arc<RwLock<HashMap<(usize, SocketAddr), Connection>>>,
}

impl QuicConnPool {
    async fn get_or_connect(&self, ep_idx: usize, addr: SocketAddr) -> Result<Connection> {
        {
            let map = self.conns.read().await;
            if let Some(c) = map.get(&(ep_idx, addr)) {
                if c.close_reason().is_none() {
                    return Ok(c.clone());
                }
            }
        }
        let ep = &self.endpoints[ep_idx];
        let connecting = ep.connect(addr, "solana-tpu")?;
        let conn = tokio::time::timeout(Duration::from_millis(450), connecting)
            .await
            .map_err(|_| anyhow!("QUIC connect timeout to {addr}"))??;
        let mut map = self.conns.write().await;
        if map.len() > 512 {
            map.retain(|_, c| c.close_reason().is_none());
        }
        map.insert((ep_idx, addr), conn.clone());
        Ok(conn)
    }

    async fn send_to(&self, ep_idx: usize, addr: SocketAddr, wire: &[u8]) -> Result<()> {
        let conn = self.get_or_connect(ep_idx, addr).await?;
        let mut send = tokio::time::timeout(Duration::from_millis(250), conn.open_uni())
            .await
            .map_err(|_| anyhow!("QUIC open_uni timeout to {addr}"))??;
        send.write_all(wire).await?;
        send.finish()?;
        Ok(())
    }
}
