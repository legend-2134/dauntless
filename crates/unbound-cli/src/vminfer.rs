//! `dauntless vminfer`: index builder and session runner for in-VM inference.

use crate::tokenizer::Tokenizer;
use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::{Args, Subcommand};
use rayon::prelude::*;
use serde_json::{json, Value};
use solana_address::Address;
use solana_hash::Hash;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;
use unbound_blaster::{
    derive_ephemeral_wallets, fund_ephemeral_wallets, load_keypair_file, sweep_ephemeral_wallets,
    transport::{BoxFuture, TxStatus},
    TxTransport,
};
use unbound_common::{
    onchain::CANONICAL_PROTOCOL_AUTHORITY,
    vminfer::{
        arch::*,
        client::{self, Step},
        gguf::{Gguf, Source},
        host::HostSession,
        index::{lane_tree, Index, Tree},
        layout::*,
    },
};

pub const INDEX_FILE: &str = "index.vmidx";

#[derive(Subcommand)]
pub enum VminferCmd {
    /// Hash the whole GGUF into the two-tier tile index.
    BuildIndex {
        #[arg(long)]
        gguf: PathBuf,
        /// Frozen manifest account the index will be anchored to.
        #[arg(long)]
        manifest: Address,
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Rebuild the index from the GGUF and compare it with the saved one.
    VerifyIndex {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        index_dir: PathBuf,
    },
    /// Freeze the index account on chain. Needs the protocol authority's signature.
    FreezeIndex {
        #[command(flatten)]
        net: Net,
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        index_dir: PathBuf,
    },
    /// Generate tokens inside the VM and print the on-chain receipt.
    Run {
        #[command(flatten)]
        net: Net,
        #[command(flatten)]
        crank: CrankArgs,
        #[arg(long, required_unless_present = "prompt_tokens")]
        prompt: Option<String>,
        /// Token ids, instead of --prompt.
        #[arg(long, value_delimiter = ',', conflicts_with = "prompt")]
        prompt_tokens: Option<Vec<u32>>,
        #[arg(long, default_value_t = 1)]
        max_new_tokens: u32,
        /// Session number under this payer; defaults to the current time.
        #[arg(long)]
        nonce: Option<u64>,
    },
    /// Continue an interrupted session from its on-chain state, then close it.
    Resume {
        #[command(flatten)]
        net: Net,
        #[command(flatten)]
        crank: CrankArgs,
        #[arg(long)]
        session: Address,
    },
    /// Close a session in any state and reclaim all of its rent.
    CloseSession {
        #[command(flatten)]
        net: Net,
        #[arg(long)]
        session: Address,
        #[arg(long, default_value_t = 128)]
        wallets: usize,
        /// Keep a permanent 232-byte receipt account (finished sessions only).
        #[arg(long)]
        keep_receipt: bool,
    },
    /// Sweep every fee payer back to the payer wallet (after a sweep was cut short).
    SweepPayers {
        #[command(flatten)]
        net: Net,
        #[arg(long, default_value_t = 128)]
        wallets: usize,
    },
    /// Show how a prompt is split into tokens.
    Tokenize {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        prompt: String,
    },
}

#[derive(Args)]
pub struct Net {
    /// RPC endpoint, or several separated by commas.
    #[arg(long, default_value = "https://api.mainnet-beta.solana.com")]
    rpc: String,
    /// Env file with `MAINNET_RPCS=<url>,<url>,...` (or `MAINNET_RPC=<url>`). Used instead of --rpc,
    /// so API keys stay out of the process list. All endpoints share the sending.
    #[arg(long)]
    rpc_env_file: Option<PathBuf>,
    #[arg(long)]
    program_id: Option<Address>,
    /// Keypair file that pays, owns the session and gets every refund.
    #[arg(long)]
    payer: Option<PathBuf>,
    /// Plan and price the work without sending anything (the default).
    #[arg(long, conflicts_with_all = ["execute_mainnet", "execute_local"])]
    dry_run: bool,
    /// Send real transactions to the cluster behind --rpc. Spends SOL.
    #[arg(long, conflicts_with = "execute_local")]
    execute_mainnet: bool,
    /// Send transactions to a test validator on this machine.
    #[arg(long)]
    execute_local: bool,
    /// Requests per second (reads and sends) on the endpoint that the env file also names as
    /// `MAINNET_RPC`, the one live keepers use, so they are never starved. Other endpoints follow
    /// the send rate.
    #[arg(long, default_value_t = 6.0)]
    shared_rpc_rate: f64,
}

#[derive(Args)]
pub struct CrankArgs {
    #[arg(long)]
    gguf: PathBuf,
    #[arg(long)]
    index_dir: PathBuf,
    /// Lane accounts per session; fixed by the program.
    #[arg(long, default_value_t = LANES)]
    lanes: usize,
    /// Fee payers that send tiles in parallel.
    #[arg(long, default_value_t = 128)]
    wallets: usize,
    /// Tiles that may be unconfirmed at any time.
    #[arg(long, default_value_t = 4096)]
    window: usize,
    /// Run the host engine too and require the same tokens and logits hash.
    #[arg(long)]
    check: bool,
    /// Sends per second per usable RPC endpoint (Mainnet; default 10). Endpoints that rate-limit
    /// rest and ones out of credits are dropped, and the total follows.
    #[arg(long)]
    send_rate: Option<f64>,
    /// Send tiles straight to the current and next leaders over QUIC, at this many per second in
    /// total, instead of through the RPC endpoints (which still carry reads and barriers).
    #[arg(long)]
    quic_tpu_rate: Option<f64>,
    /// QUIC client sockets for --quic-tpu-rate.
    #[arg(long, default_value_t = 8)]
    quic_sockets: usize,
    /// Close without leaving the permanent receipt account (it is kept by default).
    #[arg(long)]
    no_receipt: bool,
    /// Stop (resumable) once fees actually paid exceed this. Default: the planned fees plus 0.35 SOL.
    #[arg(long)]
    max_fee_sol: Option<f64>,
    /// JSON transcript of the session's key transactions. Default: `<index-dir>/../runs/<session>.json`.
    #[arg(long)]
    transcript: Option<PathBuf>,
    /// Stop after this many phases, leaving the session open for `resume`.
    #[arg(long)]
    stop_after_phases: Option<u64>,
}

pub async fn run(cmd: VminferCmd) -> Result<()> {
    match cmd {
        VminferCmd::BuildIndex { gguf, manifest, out_dir } => build_index(&gguf, &manifest, &out_dir),
        VminferCmd::VerifyIndex { gguf, index_dir } => verify_index(&gguf, &index_dir),
        VminferCmd::FreezeIndex { net, gguf, index_dir } => freeze_index(net, &gguf, &index_dir).await,
        VminferCmd::Run { net, crank, prompt, prompt_tokens, max_new_tokens, nonce } => {
            let g = Gguf::open(&crank.gguf)?;
            let ix = Index::load(&g, &crank.index_dir.join(INDEX_FILE))?;
            let tokens = match (prompt_tokens, prompt) {
                (Some(t), _) => t,
                (_, Some(p)) => Tokenizer::new(&g)?.encode(&p)?,
                _ => bail!("no prompt"),
            };
            let total = tokens.len() + max_new_tokens as usize;
            ensure!(
                !tokens.is_empty() && max_new_tokens > 0 && total <= MAX_TOKENS,
                "prompt ({}) plus new tokens ({max_new_tokens}) must be between 2 and {MAX_TOKENS}",
                tokens.len()
            );
            ensure!(crank.lanes == LANES, "the program uses exactly {LANES} lanes");
            if net.sends() {
                generate(net, &crank, &g, ix, &tokens, max_new_tokens, nonce).await
            } else {
                dry_run(&net, &crank, &g, &ix, &tokens, max_new_tokens).await
            }
        }
        VminferCmd::Resume { net, crank, session } => {
            let g = Gguf::open(&crank.gguf)?;
            let ix = Index::load(&g, &crank.index_dir.join(INDEX_FILE))?;
            load_manifest_key(&crank.index_dir)?;
            let mut chain = Chain::connect(&net, crank.wallets, crank.send_rate).await?;
            if let (Some(rate), true) = (crank.quic_tpu_rate, net.sends()) {
                chain.enable_tpu(rate, crank.quic_sockets).await?;
            }
            let s = chain.open_session(session).await?;
            if !net.sends() {
                println!("dry run: would continue from {}", s.describe(&chain.head(&s).await?));
                return Ok(());
            }
            finish_session(&chain, &crank, &g, &ix, s).await
        }
        VminferCmd::CloseSession { net, session, wallets, keep_receipt } => {
            let chain = Chain::connect(&net, wallets, None).await?;
            let s = chain.open_session(session).await?;
            if !net.sends() {
                let locked = chain.locked(&s).await?;
                println!("dry run: closing would return {} SOL", sol(locked));
                return Ok(());
            }
            chain.close(&s, keep_receipt).await?;
            chain.sweep().await
        }
        VminferCmd::SweepPayers { net, wallets } => {
            let chain = Chain::connect(&net, wallets, None).await?;
            if !net.sends() {
                let keys: Vec<Address> = chain.payers.iter().map(|k| k.pubkey()).collect();
                let left: u64 = chain.read.accounts(&keys, Some(0)).await?.iter().flatten().map(|a| a.lamports).sum();
                println!("dry run: {} fee payers hold {} SOL", keys.len(), sol(left));
                return Ok(());
            }
            chain.sweep().await
        }
        VminferCmd::Tokenize { gguf, prompt } => {
            let g = Gguf::open(&gguf)?;
            println!("{:?}", Tokenizer::new(&g)?.encode(&prompt)?);
            Ok(())
        }
    }
}

fn hash_model(g: &Gguf) -> Result<Index> {
    let t = std::time::Instant::now();
    let ix = Index::build(g, &|done, all| {
        if done == all || done / 96 % 20 == 0 {
            eprintln!("[index] {done}/{all} phases, {:.0}s", t.elapsed().as_secs_f64());
        }
    })?;
    Ok(ix)
}

fn describe(g: &Gguf, ix: &Index) -> Result<()> {
    println!("gguf_sha256      {}", hex::encode(ix.gguf_sha256));
    println!("phases           {} (proof depth {})", ix.cfg.n_phases(), ix.depth());
    println!("max tile proof   {} nodes", ix.max_tile_depth(g)?);
    println!("phase tree root  {}", hex::encode(ix.tree.root()));
    println!("bound root       {}", hex::encode(ix.account([0; 32], 0).phase_root));
    Ok(())
}

fn build_index(gguf: &Path, manifest: &Address, out: &Path) -> Result<()> {
    let g = Gguf::open(gguf)?;
    let ix = hash_model(&g)?;
    std::fs::create_dir_all(out).with_context(|| out.display().to_string())?;
    ix.save(&out.join(INDEX_FILE))?;
    let info = serde_json::json!({
        "manifest": manifest.to_string(),
        "gguf_sha256": hex::encode(ix.gguf_sha256),
        "phases": ix.cfg.n_phases(),
        "phase_tree_root": hex::encode(ix.tree.root()),
        "bound_root": hex::encode(ix.account([0; 32], 0).phase_root),
    });
    std::fs::write(out.join("index.json"), serde_json::to_vec_pretty(&info)?)?;
    describe(&g, &ix)?;
    println!("written          {}", out.display());
    Ok(())
}

fn verify_index(gguf: &Path, dir: &Path) -> Result<()> {
    let g = Gguf::open(gguf)?;
    let saved = Index::load(&g, &dir.join(INDEX_FILE))?;
    let fresh = hash_model(&g)?;
    if let Some(p) = (0..saved.roots.len()).find(|&p| saved.roots[p] != fresh.roots[p]) {
        bail!("phase {p} differs from the model file");
    }
    ensure!(saved.gguf_sha256 == fresh.gguf_sha256, "model file hash differs");
    ensure!(saved.tree.root() == fresh.tree.root(), "phase tree differs");
    describe(&g, &saved)?;
    println!("index matches the model file");
    Ok(())
}

const SYSTEM: Address = Address::new_from_array([0; 32]);
const MAINNET_GENESIS: &str = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d";
const SIG_FEE: u64 = 5_000;
/// Every transaction of a run pays the base fee only. `compile` refuses anything else.
const PRIORITY_FEE_LAMPORTS: u64 = 0;
/// The header up to its lane roots: everything that changes while a session runs.
const SNAP: usize = std::mem::offset_of!(Header, receipt);

fn sol(l: u64) -> String {
    format!("{}.{:09}", l / 1_000_000_000, l % 1_000_000_000)
}

impl Net {
    fn rpc_urls(&self) -> Result<String> {
        let Some(p) = &self.rpc_env_file else { return Ok(self.rpc.clone()) };
        let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        let get = |k: &str| {
            text.lines()
                .filter_map(|l| l.trim().trim_start_matches("export ").trim().strip_prefix(k))
                .map(|v| v.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
                .find(|v| v.starts_with("http"))
        };
        get("MAINNET_RPCS=").or_else(|| get("MAINNET_RPC=")).with_context(|| format!("no MAINNET_RPCS= or MAINNET_RPC= line in {}", p.display()))
    }

    /// The pool, with the endpoint that live keepers share (the env file's `MAINNET_RPC`) held to
    /// `--shared-rpc-rate` requests per second.
    fn endpoints(&self) -> Result<Endpoints> {
        let mut ep = Endpoints::new(&self.rpc_urls()?)?;
        if let Some(p) = &self.rpc_env_file {
            let text = std::fs::read_to_string(p)?;
            let shared = text
                .lines()
                .filter_map(|l| l.trim().trim_start_matches("export ").trim().strip_prefix("MAINNET_RPC="))
                .map(|v| v.trim().trim_matches(|c| c == '"' || c == '\'').to_string())
                .find(|v| v.starts_with("http"));
            if let Some(u) = shared {
                if let Some(i) = ep.limit(&u, self.shared_rpc_rate) {
                    eprintln!("RPC endpoint #{} is shared with live keepers: at most {} requests/s", i + 1, self.shared_rpc_rate);
                }
            }
        }
        Ok(ep)
    }

    fn sends(&self) -> bool {
        self.execute_mainnet || self.execute_local
    }
}

struct AccountData {
    lamports: u64,
    owner: Address,
    data: Vec<u8>,
}

/// The RPC endpoints of a run, shared by reads and sends. An endpoint that rate-limits rests
/// (2 s, doubling up to 60 s); one that is out of credits or refuses its key is dropped for the
/// rest of the run, and the session goes on with the others. With none left the run stops, and
/// `resume` continues it. Endpoints carry API keys, so messages name them by position only.
struct Endpoints {
    urls: Vec<String>,
    /// Least time between two requests on an endpoint, if it has its own cap.
    gaps: Vec<Option<Duration>>,
    health: std::sync::Mutex<Vec<Health>>,
    rr: AtomicUsize,
    http: reqwest::Client,
}

#[derive(Clone, Default)]
struct Health {
    rest_until: Option<Instant>,
    /// Earliest next request under the endpoint's own cap.
    next_ok: Option<Instant>,
    strikes: u32,
    dropped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Verdict {
    /// The endpoint answered (possibly with a JSON-RPC error about the request itself).
    Good,
    /// Rate limited.
    Busy,
    /// Out of credits, or the key is refused: no use for the rest of the run.
    Dead,
    /// Network error or server error.
    Flaky,
}

/// How an endpoint answered. Helius answers 429 both for its rate limit and, with "max usage
/// reached", for exhausted credits, so the message decides. For a 2xx answer only the JSON-RPC
/// error message counts, never account data.
fn verdict(status: u16, message: &str) -> Verdict {
    let m = message.to_ascii_lowercase();
    let out_of_credits = ["max usage", "credits", "quota", "api key", "unauthorized", "forbidden"].iter().any(|w| m.contains(w));
    match status {
        401..=403 => Verdict::Dead,
        _ if out_of_credits => Verdict::Dead,
        429 => Verdict::Busy,
        200..=299 if m.contains("rate limit") || m.contains("too many requests") => Verdict::Busy,
        200..=299 => Verdict::Good,
        _ => Verdict::Flaky,
    }
}

impl Endpoints {
    fn new(rpc: &str) -> Result<Self> {
        let urls: Vec<String> = rpc.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        ensure!(!urls.is_empty(), "no RPC endpoint");
        Ok(Self {
            health: std::sync::Mutex::new(vec![Health::default(); urls.len()]),
            gaps: vec![None; urls.len()],
            urls,
            rr: AtomicUsize::new(0),
            http: reqwest::Client::builder().timeout(Duration::from_secs(20)).pool_max_idle_per_host(256).build()?,
        })
    }

    /// An endpoint without a cap of its own, for a long-lived side task.
    fn spare_url(&self) -> Option<String> {
        let hs = self.health.lock().unwrap();
        (0..self.urls.len()).rev().find(|&k| self.gaps[k].is_none() && !hs[k].dropped).map(|k| self.urls[k].clone())
    }

    /// Caps endpoint `url` at `per_sec` requests per second; its index, if it is in the pool.
    fn limit(&mut self, url: &str, per_sec: f64) -> Option<usize> {
        let i = self.urls.iter().position(|u| u == url)?;
        self.gaps[i] = Some(Duration::from_secs_f64(1.0 / per_sec.max(0.1)));
        Some(i)
    }

    /// Sends per second the usable endpoints take: `per_key` each, less on a capped one.
    fn rate(&self, per_key: f64) -> f64 {
        let now = Instant::now();
        let hs = self.health.lock().unwrap();
        let r: f64 = (0..hs.len())
            .filter(|&k| !hs[k].dropped && hs[k].rest_until.is_none_or(|t| t <= now))
            .map(|k| self.gaps[k].map_or(per_key, |g| per_key.min(1.0 / g.as_secs_f64())))
            .sum();
        r.max(per_key.min(1.0))
    }

    /// Endpoints neither dropped nor resting.
    #[cfg(test)]
    fn usable(&self) -> usize {
        let now = Instant::now();
        self.health.lock().unwrap().iter().filter(|h| !h.dropped && h.rest_until.is_none_or(|t| t <= now)).count()
    }

    /// The next endpoint in turn that may be used now; if all live ones rest, waits for the first.
    async fn ready(&self) -> Result<usize> {
        let (i, wait) = {
            let mut hs = self.health.lock().unwrap();
            let now = Instant::now();
            let n = hs.len();
            let start = self.rr.fetch_add(1, Ordering::Relaxed);
            let free = |h: &Health| h.rest_until.max(h.next_ok);
            let live: Vec<usize> = (0..n).map(|k| (start + k) % n).filter(|&k| !hs[k].dropped).collect();
            let pick = match live.iter().copied().find(|&k| free(&hs[k]).is_none_or(|t| t <= now)) {
                Some(k) => Some((k, None)),
                None => live.iter().copied().min_by_key(|&k| free(&hs[k])).map(|k| (k, free(&hs[k]))),
            };
            if let Some((k, at)) = pick {
                // a capped endpoint's next turn is booked now, so parallel callers spread out
                if let Some(g) = self.gaps[k] {
                    hs[k].next_ok = Some(at.unwrap_or(now).max(now) + g);
                }
            }
            match pick {
                Some(p) => p,
                None => bail!(
                    "all {n} RPC endpoints are dropped (out of credits or key refused). The session is safe on chain: \
                     add credits or keys, then run `resume`"
                ),
            }
        };
        if let Some(t) = wait {
            tokio::time::sleep_until(t.into()).await;
        }
        Ok(i)
    }

    fn mark(&self, i: usize, v: Verdict) {
        let mut hs = self.health.lock().unwrap();
        let h = &mut hs[i];
        match v {
            Verdict::Good => {
                h.strikes = 0;
                h.rest_until = None;
            }
            Verdict::Busy | Verdict::Flaky => {
                h.strikes = (h.strikes + 1).min(6);
                h.rest_until = Some(Instant::now() + Duration::from_secs(2 << (h.strikes - 1)).min(Duration::from_secs(60)));
            }
            Verdict::Dead if !h.dropped => {
                h.dropped = true;
                let left = hs.iter().filter(|h| !h.dropped).count();
                eprintln!("RPC endpoint #{} dropped for the rest of the run (out of credits or key refused); {left} left", i + 1);
            }
            Verdict::Dead => {}
        }
    }

    /// One request to endpoint `i`, judged and recorded.
    async fn call_on(&self, i: usize, method: &str, params: &Value) -> Result<Value> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let sent = self.http.post(&self.urls[i]).json(&body).send().await;
        let (status, text) = match sent {
            Ok(r) => (r.status().as_u16(), r.text().await.unwrap_or_default()),
            Err(e) => {
                self.mark(i, Verdict::Flaky);
                bail!("{method} on endpoint #{}: {}", i + 1, e.without_url());
            }
        };
        let v: Option<Value> = serde_json::from_str(&text).ok();
        let message = match &v {
            Some(v) if (200..300).contains(&status) => v.get("error").map(|e| e.to_string()).unwrap_or_default(),
            _ => text.chars().take(300).collect(),
        };
        let judged = verdict(status, &message);
        self.mark(i, judged);
        match (judged, v) {
            (Verdict::Good, Some(v)) if v.get("error").is_none() => Ok(v["result"].clone()),
            (Verdict::Good, Some(_)) => bail!("{method} on endpoint #{}: {}", i + 1, message.chars().take(300).collect::<String>()),
            _ => bail!("{method} on endpoint #{}: HTTP {status} {}", i + 1, message.chars().take(160).collect::<String>()),
        }
    }

    /// A read, retried over the endpoints.
    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        let n = self.urls.len();
        let mut last = anyhow!("no RPC endpoint");
        for attempt in 0..4 * n {
            let i = self.ready().await?;
            match self.call_on(i, method, &params).await {
                Ok(v) => return Ok(v),
                Err(e) => last = e,
            }
            if attempt % n == n - 1 {
                tokio::time::sleep(Duration::from_millis(150 << (attempt / n))).await;
            }
        }
        Err(last)
    }

    /// One send attempt on the next usable endpoint; callers resend what does not land.
    async fn send(&self, wire: &[u8]) -> Result<String> {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(wire);
        let i = self.ready().await?;
        let r = self.call_on(i, "sendTransaction", &json!([b64, {"encoding": "base64", "skipPreflight": true, "maxRetries": 0}])).await?;
        r.as_str().map(str::to_string).context("sendTransaction answered without a signature")
    }
}

/// Funding and sweeping the fee payers go through the same endpoints.
impl TxTransport for Endpoints {
    fn get_latest_blockhash(&self) -> BoxFuture<'_, Result<Hash>> {
        Box::pin(async move {
            let v = self.call("getLatestBlockhash", json!([{"commitment": "confirmed"}])).await?;
            Ok(v["value"]["blockhash"].as_str().context("no blockhash")?.parse()?)
        })
    }

    fn get_slot(&self) -> BoxFuture<'_, Result<u64>> {
        Box::pin(async move { self.call("getSlot", json!([{"commitment": "processed"}])).await?.as_u64().context("bad slot") })
    }

    fn get_balance(&self, key: &Address) -> BoxFuture<'_, Result<u64>> {
        let key = key.to_string();
        Box::pin(async move {
            self.call("getBalance", json!([key, {"commitment": "confirmed"}])).await?["value"].as_u64().context("bad balance")
        })
    }

    fn send_txv1_wire(&self, wire: &[u8]) -> BoxFuture<'_, Result<solana_signature::Signature>> {
        let wire = wire.to_vec();
        Box::pin(async move { Ok(self.send(&wire).await?.parse()?) })
    }

    /// Batches of 256, the most one call takes.
    fn get_signature_statuses(&self, sigs: &[solana_signature::Signature]) -> BoxFuture<'_, Result<Vec<TxStatus>>> {
        let sigs: Vec<String> = sigs.iter().map(|s| s.to_string()).collect();
        Box::pin(async move {
            let mut out = Vec::with_capacity(sigs.len());
            for part in sigs.chunks(256) {
                let v = self.call("getSignatureStatuses", json!([part, {"searchTransactionHistory": false}])).await?;
                for st in v["value"].as_array().context("bad getSignatureStatuses answer")? {
                    out.push(if st.is_null() {
                        TxStatus::Pending
                    } else if !st["err"].is_null() {
                        TxStatus::Failed
                    } else if matches!(st["confirmationStatus"].as_str(), Some("confirmed" | "finalized")) {
                        TxStatus::Confirmed { slot: st["slot"].as_u64().unwrap_or(0) }
                    } else {
                        TxStatus::Pending
                    });
                }
            }
            Ok(out)
        })
    }

    fn get_leader_schedule_slots(&self, _: &Address) -> BoxFuture<'_, Result<Option<(u64, Vec<u64>)>>> {
        Box::pin(async { Ok(None) })
    }
}

/// Account reads over the run's endpoints.
struct Reader {
    ep: Arc<Endpoints>,
}

impl Reader {
    fn new(rpc: &str) -> Result<Self> {
        Ok(Self { ep: Arc::new(Endpoints::new(rpc)?) })
    }

    async fn call(&self, method: &str, params: Value) -> Result<Value> {
        self.ep.call(method, params).await
    }

    async fn accounts(&self, keys: &[Address], len: Option<usize>) -> Result<Vec<Option<AccountData>>> {
        use base64::Engine;
        let mut out = Vec::new();
        for part in keys.chunks(100) {
            let mut opt = json!({"encoding": "base64", "commitment": "processed"});
            if let Some(n) = len {
                opt["dataSlice"] = json!({"offset": 0, "length": n});
            }
            let keys: Vec<String> = part.iter().map(|k| k.to_string()).collect();
            let v = self.call("getMultipleAccounts", json!([keys, opt])).await?;
            for a in v["value"].as_array().context("malformed getMultipleAccounts reply")? {
                out.push(if a.is_null() {
                    None
                } else {
                    Some(AccountData {
                        lamports: a["lamports"].as_u64().context("lamports")?,
                        owner: a["owner"].as_str().context("owner")?.parse()?,
                        data: base64::engine::general_purpose::STANDARD.decode(a["data"][0].as_str().context("data")?)?,
                    })
                });
            }
        }
        Ok(out)
    }

    async fn rent(&self, bytes: usize) -> Result<u64> {
        let v = self.call("getMinimumBalanceForRentExemption", json!([bytes])).await?;
        v.as_u64().context("malformed rent reply")
    }
}

/// Copies account bytes into an aligned struct; missing tail bytes read as zero.
fn view<T: Pod + Copy>(b: &[u8]) -> Result<T> {
    let size = std::mem::size_of::<T>();
    let mut w = vec![0u64; size.div_ceil(8)];
    // SAFETY: u64 memory viewed as bytes.
    let raw = unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast::<u8>(), w.len() * 8) };
    let n = b.len().min(size);
    raw[..n].copy_from_slice(&b[..n]);
    Ok(*cast::<T>(&raw[..size]).context("account layout")?)
}

struct Session {
    header: Address,
    slab: Address,
    lanes: Vec<Address>,
}

impl Session {
    fn describe(&self, h: &Header) -> String {
        format!(
            "session {} · position {}/{} · stage {}/{} · {} tiles verified",
            self.header,
            h.tok + 1,
            h.positions(),
            h.stage,
            h.cfg.n_layer + 1,
            h.total_tiles
        )
    }

    fn scratch(&self) -> Vec<Address> {
        [self.header, self.slab].into_iter().chain(self.lanes.iter().copied()).collect()
    }

    fn step_ix(&self, pid: &Address, ix: &Index, s: Step) -> Instruction {
        let mut accounts = vec![AccountMeta::new(self.header, false), AccountMeta::new(self.slab, false)];
        let data = match s {
            Step::Begin { phase, cursor } => {
                accounts.extend(self.lanes.iter().map(|l| AccountMeta::new(*l, false)));
                client::begin_phase(ix, phase, cursor)
            }
            Step::Advance { cursor, lanes } => {
                if lanes {
                    accounts.extend(self.lanes.iter().map(|l| AccountMeta::new_readonly(*l, false)));
                }
                client::advance(cursor)
            }
        };
        Instruction { program_id: *pid, accounts, data }
    }
}

#[derive(Default)]
struct Stats {
    /// Tile transactions sent; also whose turn it is to pay, so fees spread over all payers.
    tile_txs: AtomicU64,
    step_txs: AtomicU64,
    send_errors: AtomicU64,
    error_kinds: std::sync::Mutex<HashSet<String>>,
    /// One sent transaction per instruction class, to read back what the chain charged.
    samples: std::sync::Mutex<BTreeMap<String, String>>,
}

impl Stats {
    /// Counts a failed send and prints each kind of failure the first time it is seen. Error
    /// texts never contain an endpoint's address.
    fn send_failed(&self, e: &anyhow::Error) {
        self.send_errors.fetch_add(1, Ordering::Relaxed);
        let text = e.to_string();
        // the endpoint number and digits differ between repeats of one kind
        let kind: String = text.split_once(": ").map_or(&text[..], |x| x.1).chars().filter(|c| !c.is_ascii_digit()).take(120).collect();
        let mut seen = self.error_kinds.lock().unwrap();
        if seen.len() < 32 && seen.insert(kind) {
            eprintln!("send failed: {}", text.chars().take(300).collect::<String>());
        }
    }

    fn sample(&self, class: &str, sig: impl ToString) {
        let mut m = self.samples.lock().unwrap();
        if !m.contains_key(class) {
            m.insert(class.into(), sig.to_string());
        }
    }
}

struct Chain {
    read: Reader,
    pid: Address,
    payer: Keypair,
    payers: Vec<Keypair>,
    local: bool,
    /// Bytes the program itself adds to a transaction's loaded account data.
    program_bytes: u32,
    /// The latest blockhash, when it was fetched, and the last block height it is valid at.
    blockhash: tokio::sync::Mutex<Option<(Hash, Instant, u64)>>,
    stats: Arc<Stats>,
    poll: Duration,
    stall: Duration,
    /// How often tiles not yet on chain are sent again (the same signed transaction).
    resend: Duration,
    mainnet: bool,
    pace: Pace,
    /// Direct leader sender for tiles, with its own fixed pace, when --quic-tpu-rate is given.
    tpu: Option<(Arc<unbound_blaster::QuicTpuSender>, Pace)>,
    log: std::sync::Mutex<Option<(PathBuf, std::fs::File)>>,
}

/// Spreads sends evenly over time: `per_key` sends per second for each endpoint usable now, so
/// the rate follows the endpoints that rest or are dropped. RPC providers refuse sends above a
/// per-key rate (measured on the configured Helius keys: about 10-14 per second each).
struct Pace {
    per_key: f64,
    /// `None`: `per_key` is the whole rate.
    ep: Option<Arc<Endpoints>>,
    next: tokio::sync::Mutex<Instant>,
}

impl Pace {
    fn new(per_key: f64, ep: Arc<Endpoints>) -> Self {
        Self { per_key, ep: Some(ep), next: tokio::sync::Mutex::new(Instant::now()) }
    }

    fn fixed(per_sec: f64) -> Self {
        Self { per_key: per_sec, ep: None, next: tokio::sync::Mutex::new(Instant::now()) }
    }

    async fn wait(&self) {
        if self.per_key <= 0.0 {
            return;
        }
        let rate = self.ep.as_ref().map_or(self.per_key, |ep| ep.rate(self.per_key));
        let every = Duration::from_secs_f64(1.0 / rate);
        let at = {
            let mut n = self.next.lock().await;
            let at = (*n).max(Instant::now());
            *n = at + every;
            at
        };
        tokio::time::sleep_until(at.into()).await;
    }
}

struct Snapshot {
    head: Header,
    /// Tiles done and bitmap of each lane, zero for lanes of an older phase.
    lanes: Vec<(u32, [u64; 4])>,
}

impl Chain {
    async fn connect(net: &Net, wallets: usize, send_rate: Option<f64>) -> Result<Self> {
        let read = Reader { ep: Arc::new(net.endpoints()?) };
        let genesis = read.call("getGenesisHash", json!([])).await?;
        if net.execute_local {
            let host = |u: &String| {
                reqwest::Url::parse(u).ok().and_then(|u| u.host_str().map(String::from)).unwrap_or_default()
            };
            ensure!(
                read.ep.urls.iter().all(|u| ["127.0.0.1", "localhost", "[::1]"].contains(&host(u).as_str())),
                "--execute-local only talks to this machine"
            );
            ensure!(genesis != MAINNET_GENESIS, "--execute-local refuses to send to Mainnet");
        }
        let pid = net.program_id.context("--program-id is required")?;
        let payer = match &net.payer {
            Some(p) => load_keypair_file(p)?,
            None if !net.sends() => Keypair::new(),
            None => bail!("--payer is required to send transactions"),
        };
        ensure!((1..=1024).contains(&wallets), "--wallets must be between 1 and 1024");
        let prog = read.accounts(&[pid], Some(36)).await?.remove(0).context("program is not deployed")?;
        let mut program_bytes = 64 * 1024;
        if prog.data.len() == 36 && prog.data[0] == 2 {
            // upgradeable: the code lives in a second account
            let at = Address::new_from_array(prog.data[4..36].try_into()?);
            program_bytes += read.accounts(&[at], None).await?.remove(0).map_or(0, |a| a.data.len()) as u32;
        }
        program_bytes += read.accounts(&[pid], None).await?.remove(0).map_or(0, |a| a.data.len()) as u32;
        Ok(Self {
            payers: derive_ephemeral_wallets(&payer, wallets),
            pace: Pace::new(if net.execute_local { 0.0 } else { send_rate.unwrap_or(10.0) }, read.ep.clone()),
            tpu: None,
            read,
            pid,
            payer,
            local: net.execute_local,
            program_bytes,
            blockhash: Default::default(),
            stats: Default::default(),
            poll: Duration::from_millis(if net.execute_local { 40 } else { 200 }),
            stall: Duration::from_millis(if net.execute_local { 1_500 } else { 5_000 }),
            resend: Duration::from_millis(if net.execute_local { 500 } else { 2_000 }),
            mainnet: genesis == MAINNET_GENESIS,
            log: Default::default(),
        })
    }

    /// Recent blockhash, at most two seconds old.
    /// Routes tile sends straight to the leaders over QUIC. The leader schedule and cluster nodes
    /// come from an endpoint that live keepers do not share.
    async fn enable_tpu(&mut self, rate: f64, sockets: usize) -> Result<()> {
        ensure!(!self.local && rate > 0.0, "--quic-tpu-rate is for Mainnet, and must be above 0");
        let url = self.read.ep.spare_url().context("no RPC endpoint to read leaders from")?;
        let q = unbound_blaster::QuicTpuSender::start(url, sockets).await.map_err(|e| anyhow!("QUIC leader sender: {}", e.to_string().split(" for url").next().unwrap_or("failed")))?;
        eprintln!("tiles go to the leaders over QUIC at {rate} per second; reads and barriers use the RPC endpoints");
        self.tpu = Some((q, Pace::fixed(rate)));
        Ok(())
    }

    async fn blockhash(&self) -> Result<Hash> {
        Ok(self.blockhash_valid().await?.0)
    }

    /// A recent blockhash and the last block height at which a transaction using it can land.
    async fn blockhash_valid(&self) -> Result<(Hash, u64)> {
        let mut c = self.blockhash.lock().await;
        if let Some((h, at, valid)) = *c {
            if at.elapsed() < Duration::from_secs(if self.local { 1 } else { 2 }) {
                return Ok((h, valid));
            }
        }
        let got = async {
            let v = self.read.call("getLatestBlockhash", json!([{"commitment": "confirmed"}])).await?;
            let h: Hash = v["value"]["blockhash"].as_str().context("no blockhash")?.parse()?;
            Ok::<_, anyhow::Error>((h, v["value"]["lastValidBlockHeight"].as_u64().context("no lastValidBlockHeight")?))
        };
        match got.await {
            Ok((h, valid)) => {
                *c = Some((h, Instant::now(), valid));
                Ok((h, valid))
            }
            // an older hash stays valid for about a minute
            Err(e) => match *c {
                Some((h, at, valid)) if at.elapsed() < Duration::from_secs(20) => Ok((h, valid)),
                _ => Err(e),
            },
        }
    }

    /// Current block height, as the confirmed bank sees it.
    async fn block_height(&self) -> Result<u64> {
        self.read.call("getBlockHeight", json!([{"commitment": "confirmed"}])).await?.as_u64().context("bad block height")
    }

    fn compile(&self, signers: &[&Keypair], ixs: &[Instruction], cu: u32, data: u32, bh: Hash) -> Result<Vec<u8>> {
        let cfg = TransactionConfig::empty()
            .with_compute_unit_limit(client::with_margin(cu))
            .with_loaded_accounts_data_size_limit(data + self.program_bytes);
        let msg = Message::try_compile_with_config(&signers[0].pubkey(), ixs, bh, cfg)?;
        ensure!(msg.config.priority_fee.unwrap_or(0) == PRIORITY_FEE_LAMPORTS, "priority fee must stay {PRIORITY_FEE_LAMPORTS}");
        let tx = VersionedTransaction::try_new(VersionedMessage::V1(msg), signers)?;
        let wire = wincode::serialize(&tx)?;
        ensure!(wire[0] == 0x81 && wire.len() <= 4096, "transaction is {} bytes", wire.len());
        Ok(wire)
    }

    /// Why a transaction fails, according to a simulation, or `None` if it would succeed.
    async fn diagnose(&self, wire: &[u8]) -> Result<Option<String>> {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(wire);
        let opt = json!({"encoding": "base64", "commitment": "processed"});
        let v = self.read.call("simulateTransaction", json!([b64, opt])).await?;
        Ok(match &v["value"]["err"] {
            Value::Null => None,
            e => Some(format!("{e}, {} CU used", v["value"]["unitsConsumed"])),
        })
    }

    /// What the chain charged for the sampled transactions.
    async fn print_samples(&self) -> Result<()> {
        let samples = self.stats.samples.lock().unwrap().clone();
        println!("\n{:<34} {:>10} {:>8}", "landed transaction", "CU", "fee");
        for (class, sig) in samples {
            // version 1 transactions are only returned to clients that ask for them
            let opt = json!({"encoding": "base64", "commitment": "confirmed", "maxSupportedTransactionVersion": 1});
            let v = self.read.call("getTransaction", json!([sig, opt])).await?;
            let m = &v["meta"];
            match (m["computeUnitsConsumed"].as_u64(), m["fee"].as_u64()) {
                (Some(cu), Some(fee)) => println!("{class:<34} {cu:>10} {fee:>8}"),
                _ => println!("{class:<34} not in this node's history"),
            }
        }
        println!();
        Ok(())
    }

    /// Sends from the main payer, again with a fresh blockhash until `done` says it landed.
    /// Returns the signature that landed, when one of ours did (`None`: the state moved anyway).
    async fn land<F, Fut>(&self, what: &str, signers: &[&Keypair], ixs: &[Instruction], cu: u32, data: u32, done: F) -> Result<Option<String>>
    where
        F: Fn() -> Fut,
        Fut: std::future::Future<Output = Result<bool>>,
    {
        let mut tried = Vec::new();
        for _ in 0..20 {
            let wire = self.compile(signers, ixs, cu, data, self.blockhash().await?)?;
            self.pace.wait().await;
            let sent = self.read.ep.send(&wire).await;
            match &sent {
                Ok(sig) => tried.push(sig.to_string()),
                Err(e) => self.stats.send_failed(e),
            }
            self.stats.step_txs.fetch_add(1, Ordering::Relaxed);
            let t = Instant::now();
            while t.elapsed() < self.stall {
                tokio::time::sleep(self.poll).await;
                if done().await? {
                    let landed = self.landed(&tried).await;
                    if let Some(sig) = &landed {
                        self.stats.sample(&format!("{what}, {} instructions", ixs.len()), sig);
                    }
                    return Ok(landed);
                }
            }
            if let Ok(sig) = sent {
                let v = self.read.call("getSignatureStatuses", json!([[sig.to_string()]])).await?;
                let err = &v["value"][0]["err"];
                if !err.is_null() {
                    // the state may have moved between the last poll and this answer
                    if done().await? {
                        return Ok(self.landed(&tried).await);
                    }
                    bail!("{what} was rejected on chain: {err}");
                }
            }
            *self.blockhash.lock().await = None;
        }
        bail!("{what} did not land after 20 attempts")
    }

    /// The one of `sigs` that executed without error, if the node already knows it.
    async fn landed(&self, sigs: &[String]) -> Option<String> {
        for _ in 0..10 {
            let v = self.read.call("getSignatureStatuses", json!([sigs, {"searchTransactionHistory": false}])).await.ok()?;
            let found = sigs.iter().zip(v["value"].as_array()?).find(|(_, st)| !st.is_null() && st["err"].is_null());
            if let Some((sig, _)) = found {
                return Some(sig.clone());
            }
            tokio::time::sleep(self.poll).await;
        }
        None
    }

    /// Starts (or, after `resume`, continues) the transcript of a session.
    fn open_log(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let f = std::fs::OpenOptions::new().create(true).append(true).open(path.with_extension("jsonl"))?;
        *self.log.lock().unwrap() = Some((path.to_path_buf(), f));
        Ok(())
    }

    fn link(&self, kind: &str, key: &str) -> Value {
        if self.mainnet {
            json!(format!("https://solscan.io/{kind}/{key}"))
        } else {
            Value::Null
        }
    }

    /// One line per key transaction; the summary is rebuilt from these lines at the end.
    fn record(&self, kind: &str, label: &str, sig: Option<&str>, extra: Value) {
        use std::io::Write;
        let mut e = json!({
            "kind": kind, "label": label, "signature": sig,
            "solscan": sig.map(|s| self.link("tx", s)), "unix_time": std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        });
        if let (Value::Object(m), Value::Object(x)) = (&mut e, extra) {
            m.extend(x);
        }
        if let Some((_, f)) = self.log.lock().unwrap().as_mut() {
            let _ = writeln!(f, "{e}").and_then(|_| f.flush());
        }
    }

    /// Lamports held by the payer, every fee payer and the session's scratch accounts: what is
    /// left of the run's money. Moving lamports between them does not change it; fees do.
    async fn holdings(&self, s: &Session) -> Result<u64> {
        let keys: Vec<Address> = std::iter::once(self.payer.pubkey())
            .chain(self.payers.iter().map(|k| k.pubkey()))
            .chain(s.scratch())
            .collect();
        Ok(self.read.accounts(&keys, Some(0)).await?.iter().flatten().map(|a| a.lamports).sum())
    }

    async fn head(&self, s: &Session) -> Result<Header> {
        let a = self.read.accounts(&[s.header], None).await?.remove(0).context("session does not exist")?;
        view(&a.data)
    }

    async fn locked(&self, s: &Session) -> Result<u64> {
        Ok(self.read.accounts(&s.scratch(), Some(0)).await?.into_iter().flatten().map(|a| a.lamports).sum())
    }

    /// Header cursor and lane progress, all from one slot.
    async fn snapshot(&self, s: &Session) -> Result<Snapshot> {
        let keys: Vec<Address> = std::iter::once(s.header).chain(s.lanes.iter().copied()).collect();
        let a = self.read.accounts(&keys, Some(SNAP)).await?;
        let get = |i: usize| a[i].as_ref().map(|a| a.data.as_slice()).context("session account is gone");
        let head: Header = view(get(0)?)?;
        let lanes = (1..a.len())
            .map(|i| {
                let l: LaneHead = view(&get(i)?[..LANE_HEAD])?;
                Ok(if l.epoch == head.epoch { (l.completed, l.bitmap) } else { (0, [0; 4]) })
            })
            .collect::<Result<_>>()?;
        Ok(Snapshot { head, lanes })
    }

    async fn open_session(&self, header: Address) -> Result<Session> {
        let a = self.read.accounts(&[header], None).await?.remove(0).context("session does not exist")?;
        ensure!(a.owner == self.pid && a.data.len() == HEADER_SIZE, "{header} is not a session of this program");
        let h: Header = view(&a.data)?;
        ensure!(h.disc == HEADER_DISC, "{header} is not a session");
        let lanes = (0..LANES as u8)
            .map(|k| Address::find_program_address(&[LANE_SEED, header.as_ref(), &[k]], &self.pid).0)
            .collect();
        Ok(Session { header, slab: Address::new_from_array(h.slab), lanes })
    }

    async fn new_session(&self, ix: &Index, prompt: &[u32], max_new: u32, nonce: u64) -> Result<(Session, Option<String>)> {
        let me = self.payer.pubkey();
        let (header, header_bump) =
            Address::find_program_address(&[HEADER_SEED, me.as_ref(), &nonce.to_le_bytes()], &self.pid);
        let lanes: Vec<(Address, u8)> = (0..LANES as u8)
            .map(|k| Address::find_program_address(&[LANE_SEED, header.as_ref(), &[k]], &self.pid))
            .collect();
        let index = self.find_index(ix).await?;
        // derived, so nothing secret has to be written to disk
        let seed: [u8; 32] = {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            h.update(b"vminfer slab");
            h.update(&self.payer.to_bytes()[..32]);
            h.update(nonce.to_le_bytes());
            h.finalize().into()
        };
        let slab = Keypair::new_from_array(seed);
        let space = Regions::new(&ix.cfg, prompt.len() as u32, max_new).bytes();
        let rent = self.read.rent(space).await?;
        let args = client::InitArgs {
            nonce,
            header_bump,
            lane_bumps: std::array::from_fn(|k| lanes[k].1),
            prompt,
            max_new: max_new as u8,
            refund_to: me.to_bytes(),
        };
        let mut accounts = vec![
            AccountMeta::new(me, true),
            AccountMeta::new(header, false),
            AccountMeta::new(slab.pubkey(), true),
            AccountMeta::new_readonly(index, false),
            AccountMeta::new_readonly(SYSTEM, false),
        ];
        accounts.extend(lanes.iter().map(|l| AccountMeta::new(l.0, false)));
        let ixs = [
            solana_system_interface::instruction::create_account(&me, &slab.pubkey(), rent, space as u64, &self.pid),
            Instruction { program_id: self.pid, accounts, data: client::init_session(&args, &ix.cfg, &ix.tree.root()) },
            Instruction {
                program_id: self.pid,
                accounts: lanes.iter().map(|l| AccountMeta::new(l.0, false)).collect(),
                data: client::grow_lanes(),
            },
        ];
        let s = Session { header, slab: slab.pubkey(), lanes: lanes.iter().map(|l| l.0).collect() };
        let key = [header];
        let sig = self.land("InitSession", &[&self.payer, &slab], &ixs, client::INIT_CU, self.data_limit(space), || async {
            Ok(self.read.accounts(&key, Some(8)).await?[0].is_some())
        })
        .await?;
        Ok((s, sig))
    }

    fn data_limit(&self, slab: usize) -> u32 {
        (slab + HEADER_SIZE + LANES * LANE_SIZE + INDEX_SIZE + 64 * 40) as u32
    }

    /// Address of the frozen index, after checking that it commits to exactly our weights.
    async fn find_index(&self, ix: &Index) -> Result<Address> {
        let manifest = self.manifest(ix).await?;
        let (at, bump) = Address::find_program_address(&[INDEX_SEED, manifest.as_ref()], &self.pid);
        let a = self.read.accounts(&[at], None).await?.remove(0);
        let a = a.with_context(|| format!("index {at} is not frozen yet; run freeze-index"))?;
        ensure!(a.owner == self.pid, "index account has the wrong owner");
        ensure!(a.data == bytes_of(&ix.account(manifest.to_bytes(), bump)), "on-chain index commits to other weights");
        Ok(at)
    }

    /// Manifest recorded when the index was built, checked against the chain.
    async fn manifest(&self, ix: &Index) -> Result<Address> {
        let at: Address = MANIFEST.get().context("index directory has no manifest")?.parse()?;
        let a = self.read.accounts(&[at], None).await?.remove(0).context("manifest account does not exist")?;
        ensure!(a.data.len() == 144 && a.data[10] == 1, "manifest is not frozen");
        ensure!(a.data[72..104] == ix.gguf_sha256, "manifest commits to another model file");
        Ok(at)
    }

    async fn fund(&self, each: u64) -> Result<()> {
        let keys: Vec<Address> = self.payers.iter().map(|k| k.pubkey()).collect();
        for _ in 0..15 {
            let have = self.read.accounts(&keys, Some(0)).await?;
            let low: Vec<Keypair> = self
                .payers
                .iter()
                .zip(&have)
                .filter(|(_, a)| a.as_ref().map_or(0, |a| a.lamports) < each / 2)
                .map(|(k, _)| k.insecure_clone())
                .collect();
            if low.is_empty() {
                return Ok(());
            }
            fund_ephemeral_wallets(&*self.read.ep, &self.payer, &low, each).await?;
            tokio::time::sleep(self.stall).await;
        }
        bail!("could not fund all fee payers")
    }

    async fn sweep(&self) -> Result<()> {
        let keys: Vec<Address> = self.payers.iter().map(|k| k.pubkey()).collect();
        let mut back = 0;
        for _ in 0..15 {
            // late tile transactions would leave dust behind a sweep, so let them expire or land
            tokio::time::sleep(self.stall).await;
            let left: u64 = self.read.accounts(&keys, Some(0)).await?.iter().flatten().map(|a| a.lamports).sum();
            if left == 0 {
                println!("fee payers       {} swept to 0 lamports, {} SOL returned", keys.len(), sol(back));
                return Ok(());
            }
            // a rate-limited send must not abort the sweep: report it and try again next round
            match sweep_ephemeral_wallets(&*self.read.ep, &self.payers, &self.payer.pubkey()).await {
                Ok((n, _)) => back = back.max(n),
                Err(e) => eprintln!("sweep round failed ({}), retrying", e.to_string().chars().take(200).collect::<String>()),
            }
        }
        bail!("fee payers still hold lamports; run close-session or resume again to sweep")
    }

    async fn close(&self, s: &Session, keep: bool) -> Result<Option<String>> {
        let h = self.head(s).await?;
        let slab = self.read.accounts(&[s.slab], None).await?.remove(0).map_or(0, |a| a.data.len());
        let me = self.payer.pubkey();
        ensure!(h.authority == me.to_bytes(), "only the session's payer can close it");
        ensure!(!keep || h.mode == MODE_DONE, "an unfinished session has no receipt to keep");
        let locked = self.locked(s).await?;
        let mut accounts = vec![
            AccountMeta::new(me, true),
            AccountMeta::new(Address::new_from_array(h.refund_to), false),
            AccountMeta::new(s.header, false),
            AccountMeta::new(s.slab, false),
        ];
        accounts.extend(s.lanes.iter().map(|l| AccountMeta::new(*l, false)));
        let receipt = Address::find_program_address(&[RECEIPT_SEED, s.header.as_ref()], &self.pid);
        if keep {
            accounts.push(AccountMeta::new(receipt.0, false));
            accounts.push(AccountMeta::new_readonly(SYSTEM, false));
        }
        let data = client::close_session(keep.then_some(receipt.1));
        let ixs = [Instruction { program_id: self.pid, accounts, data }];
        let keys = s.scratch();
        let sig = self.land("CloseSession", &[&self.payer], &ixs, client::CLOSE_CU, self.data_limit(slab), || async {
            Ok(self.read.accounts(&keys, Some(0)).await?.iter().all(|a| a.is_none()))
        })
        .await?;
        println!("rent returned    {} SOL, all {} scratch accounts are gone", sol(locked), keys.len());
        if keep {
            println!("receipt account  {}", receipt.0);
        }
        Ok(sig)
    }
}

static MANIFEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn load_manifest_key(dir: &Path) -> Result<()> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("index.json"))?)?;
    let _ = MANIFEST.set(v["manifest"].as_str().context("index.json has no manifest")?.into());
    Ok(())
}

/// Tiles of one phase that still have to land.
struct Job<'a> {
    g: &'a Gguf,
    src: Source,
    trees: Vec<Tree>,
    /// Tiles each lane has to receive.
    want: Vec<u32>,
    only: Option<(u32, u32)>,
}

impl<'a> Job<'a> {
    fn new(g: &'a Gguf, h: &Header, mat: Mat) -> Result<Self> {
        let src = g.source(&h.cfg, h.stage.saturating_sub(1), mat, h.emb_phase())?;
        let want = (0..LANES as u32).map(|k| h.expected(&src.shape, &src.cut, k)).collect();
        let trees = (0..LANES as u32).into_par_iter().map(|k| lane_tree(g, &src, k)).collect();
        let only = (src.shape.kind == Kind::Row).then_some((h.only_lane, h.only_tile));
        Ok(Self { g, src, trees, want, only })
    }

    fn missing(&self, s: &Snapshot) -> VecDeque<(u32, u32)> {
        let lacks = |k: u32, t: u32| s.lanes[k as usize].1[t as usize / 64] >> (t % 64) & 1 == 0;
        if let Some((k, t)) = self.only {
            return [(k, t)].into_iter().filter(|&(k, t)| lacks(k, t)).collect();
        }
        // round robin over lanes, so no single lane account becomes the bottleneck
        let most = self.want.iter().copied().max().unwrap_or(0);
        (0..most)
            .flat_map(|t| (0..LANES as u32).map(move |k| (k, t)))
            .filter(|&(k, t)| t < self.want[k as usize] && lacks(k, t))
            .collect()
    }

    fn data(&self, (k, t): (u32, u32)) -> Vec<u8> {
        client::stream_tile(self.g, &self.src, &self.trees[k as usize], k, t)
    }
}

struct Progress {
    start: Instant,
    tiles: u64,
    cu: u64,
}

impl Progress {
    fn line(&self, h: &Header, done: u32, want: u32) {
        let c = &h.cfg;
        let place = match h.stage {
            0 => "Embedding".to_string(),
            s if s > c.n_layer => "LM head".into(),
            s => format!("Layer {s}/{}", c.n_layer),
        };
        let what = match h.op() {
            Op::Mat(Mat::ExpGateUp(e) | Mat::ExpDown(e)) => {
                let slot = h.union[..h.n_union as usize].iter().position(|&x| x == e).unwrap_or(0) + 1;
                format!("MoE Expert {slot}/{} (#{e})", h.n_union)
            }
            Op::Mat(m) => format!("{m:?}"),
            o => format!("{o:?}"),
        };
        let secs = self.start.elapsed().as_secs_f64();
        eprintln!(
            "[Token {}/{} · {place} · {what} · {:.1}% tiles · {} CUs/tx · {} tiles · {:.0}/s · {secs:.0}s]",
            if h.nb > 1 { format!("{}-{}", h.tok + 1, h.tok + h.nb) } else { (h.tok + 1).to_string() },
            h.positions(),
            100.0 * done as f64 / want.max(1) as f64,
            self.cu,
            self.tiles,
            self.tiles as f64 / secs
        );
    }
}

/// Matrix name without its expert or segment number.
fn step_name(m: Mat) -> String {
    format!("{m:?}").split('(').next().unwrap_or_default().to_string()
}

/// Streams everything the open phase still needs. Returns when the chain has all of it or has
/// moved on.
async fn stream_phase(chain: &Chain, g: &Gguf, s: &Session, h: &Header, mat: Mat, window: usize, p: &mut Progress) -> Result<()> {
    let job = tokio::task::block_in_place(|| Job::new(g, h, mat))?;
    let want: u32 = job.want.iter().sum();
    trace(|| format!("job ready, {want} tiles"));
    let data = (chain.slab_len(h) + HEADER_SIZE + LANE_SIZE + 64 * 5) as u32;
    let cu = client::tile_cu(mat, job.src.ty) * h.slots();
    let gate = Arc::new(Semaphore::new(256));
    let mut snap = chain.snapshot(s).await?;
    let mut queue = job.missing(&snap);
    let mut done = want - queue.len() as u32;
    let first = done;
    let mut last_progress = Instant::now();
    let mut last_line = Instant::now();
    let mut last_resend = Instant::now();
    let mut stalls = 0;
    // every tile sent and not yet seen on chain: its signed transaction and the last block height
    // at which that transaction can land. Until then it is sent again as is, so it can never be
    // paid twice; only once it has expired is the tile signed anew.
    let mut sent: HashMap<(u32, u32), (Arc<Vec<u8>>, u64)> = HashMap::new();
    let compile = |turn: usize, (k, t): (u32, u32), bh: Hash| {
        let ix = Instruction {
            program_id: chain.pid,
            accounts: vec![
                AccountMeta::new_readonly(s.header, false),
                AccountMeta::new_readonly(s.slab, false),
                AccountMeta::new(s.lanes[k as usize], false),
            ],
            data: job.data((k, t)),
        };
        chain.compile(&[&chain.payers[turn % chain.payers.len()]], &[ix], cu, data, bh)
    };
    let class = format!("StreamTile {} type {}", step_name(mat), job.src.ty);
    let send = |wire: Arc<Vec<u8>>, first: bool| {
        let (ep, stats, gate, class) = (chain.read.ep.clone(), chain.stats.clone(), gate.clone(), class.clone());
        let tpu = chain.tpu.as_ref().map(|t| t.0.clone());
        async move {
            let permit = gate.acquire_owned().await?;
            match &chain.tpu {
                Some((_, pace)) => pace.wait().await,
                None => chain.pace.wait().await,
            }
            tokio::spawn(async move {
                let sent = match tpu {
                    Some(q) => match q.send_wire(&wire).await {
                        Ok(()) => wincode::deserialize::<VersionedTransaction>(&wire)
                            .map(|t| t.signatures[0].to_string())
                            .map_err(|e| anyhow!("{e}")),
                        Err(e) => Err(anyhow!("QUIC send: {e}")),
                    },
                    None => ep.send(&wire).await,
                };
                match sent {
                    Ok(sig) if first => stats.sample(&class, sig),
                    Ok(_) => {}
                    Err(e) => stats.send_failed(&e),
                }
                drop(permit);
            });
            Ok::<_, anyhow::Error>(())
        }
    };
    loop {
        while !queue.is_empty() && sent.len() < window {
            let n = queue.len().min(384).min(window - sent.len());
            let batch: Vec<_> = queue.drain(..n).collect();
            let (bh, valid) = chain.blockhash_valid().await?;
            let turn = chain.stats.tile_txs.fetch_add(n as u64, Ordering::Relaxed) as usize;
            let wires: Vec<Vec<u8>> = tokio::task::block_in_place(|| {
                batch
                    .par_iter()
                    .enumerate()
                    .map(|(i, &at)| compile(turn + i, at, bh))
                    .collect::<Result<_>>()
            })?;
            trace(|| format!("{n} tiles signed, sending"));
            for (at, wire) in batch.into_iter().zip(wires) {
                let wire = Arc::new(wire);
                sent.insert(at, (wire.clone(), valid));
                send(wire, true).await?;
            }
            trace(|| format!("{} sent, {} errors", sent.len(), chain.stats.send_errors.load(Ordering::Relaxed)));
        }
        tokio::time::sleep(chain.poll).await;
        snap = chain.snapshot(s).await?;
        if snap.head.epoch != h.epoch || snap.head.mode != MODE_STREAM {
            return Ok(());
        }
        let now: u32 = snap.lanes.iter().map(|l| l.0).sum();
        if now > done {
            last_progress = Instant::now();
            stalls = 0;
        }
        done = now;
        if done >= want {
            p.tiles += (want - first) as u64;
            p.line(h, done, want);
            return Ok(());
        }
        if last_line.elapsed() > Duration::from_secs(5) {
            trace(|| format!("{done}/{want} on chain, {} awaiting, {} errors", sent.len(), chain.stats.send_errors.load(Ordering::Relaxed)));
            p.line(h, done, want);
            last_line = Instant::now();
        }
        if last_resend.elapsed() >= chain.resend {
            last_resend = Instant::now();
            let missing = job.missing(&snap);
            let lacking: HashSet<(u32, u32)> = missing.iter().copied().collect();
            sent.retain(|at, _| lacking.contains(at));
            let height = chain.block_height().await?;
            let queued: HashSet<(u32, u32)> = queue.iter().copied().collect();
            let mut again = Vec::new();
            for at in missing {
                match sent.get(&at) {
                    Some((wire, valid)) if height <= *valid => again.push(wire.clone()),
                    Some(_) => {
                        sent.remove(&at);
                        queue.push_back(at);
                    }
                    None if !queued.contains(&at) => queue.push_back(at),
                    None => {}
                }
            }
            for wire in again {
                send(wire, false).await?;
            }
        }
        if last_progress.elapsed() > chain.stall {
            last_progress = Instant::now();
            stalls += 1;
            // lost packets are normal, but a tile that can only fail must not be paid for forever
            if let (true, Some(&at)) = (stalls % 3 == 0, job.missing(&snap).front()) {
                let wire = compile(0, at, chain.blockhash().await?)?;
                if let Some(why) = chain.diagnose(&wire).await? {
                    bail!("tile {at:?} of {mat:?} fails on chain: {why}");
                }
            }
        }
    }
}

/// Before the experts of the current layer are chosen: router matrix, or the on-chain top-8.
fn routing(h: &Header) -> bool {
    matches!(h.op(), Op::Mat(Mat::Router) | Op::Vec(VecOp::Route))
}

impl Chain {
    fn slab_len(&self, h: &Header) -> usize {
        h.regions().bytes()
    }

    async fn barrier(&self, s: &Session, ix: &Index, h: &Header) -> Result<()> {
        let begin = 10 + 32 * LANES + 32 * ix.depth() as usize;
        let (steps, cu) = client::plan(h, begin);
        ensure!(!steps.is_empty(), "no step fits a transaction at {:?}", h.op());
        let ixs: Vec<_> = steps.iter().map(|&st| s.step_ix(&self.pid, ix, st)).collect();
        let from = (h.cursor(), h.epoch);
        let sig = self.land("barrier", &[&self.payer], &ixs, cu, self.data_limit(self.slab_len(h)), || async {
            let a = self.read.accounts(&[s.header], Some(SNAP)).await?.remove(0);
            let n: Header = view(&a.context("session is gone")?.data)?;
            Ok((n.cursor(), n.epoch) != from)
        })
        .await?;
        let place = match h.stage {
            0 => "embedding".to_string(),
            st if st > h.cfg.n_layer => "lm head".into(),
            st => format!("layer {st}"),
        };
        let after = self.head(s).await?;
        let (kind, label) = if after.mode == MODE_DONE {
            let id = after.tokens[(after.prompt_len + after.n_out - 1) as usize];
            ("token", format!("token {} chosen on chain (argmax of {} logits)", id, h.cfg.n_vocab))
        } else if routing(h) && !(routing(&after) && after.stage == h.stage && after.tok == h.tok) {
            ("router", format!("{place}: experts {:?} chosen on chain", &after.union[..after.n_union as usize]))
        } else {
            ("barrier", format!("{place}: {:?}, {} steps", h.op(), ixs.len()))
        };
        self.record(kind, &label, sig.as_deref(), json!({ "position": h.tok, "stage": h.stage, "tiles_verified": after.total_tiles }));
        Ok(())
    }
}

/// Drives a session from whatever state it is in until it is done.
async fn crank(chain: &Chain, a: &CrankArgs, g: &Gguf, ix: &Index, s: &Session) -> Result<bool> {
    let mut p = Progress { start: Instant::now(), tiles: 0, cu: 0 };
    let (mut phases, mut shown) = (0u64, 0);
    let mut topped_up = 0;
    let first = chain.head(s).await?;
    let per_payer = fund_per_payer(g, ix, &first, a.wallets)?;
    let cap = match a.max_fee_sol {
        Some(x) => (x * 1e9) as u64,
        None => planned_fees(g, ix, &first)? + FEE_MARGIN,
    };
    let held = chain.holdings(s).await?;
    loop {
        let spent = held.saturating_sub(chain.holdings(s).await?);
        ensure!(
            spent <= cap,
            "fee cap reached: {} SOL paid, cap {} SOL. Nothing is lost; continue with `resume` and a higher --max-fee-sol",
            sol(spent),
            sol(cap)
        );
        trace(|| format!("holdings read, spent {}", sol(spent)));
        let snap = chain.snapshot(s).await?;
        let h = snap.head;
        trace(|| format!("snapshot: stage {} pc {} bpos {} mode {} chunk {} op {:?}", h.stage, h.pc, h.bpos, h.mode, h.chunk, h.op()));
        ensure!(h.gguf_sha256 == ix.gguf_sha256, "session uses another model");
        while shown < h.n_out {
            let id = h.tokens[(h.prompt_len + shown) as usize];
            println!("token {:<10} {id} {:?}", shown + 1, g.token_text(id));
            shown += 1;
        }
        if h.mode == MODE_DONE {
            return Ok(true);
        }
        if let (MODE_STREAM, Op::Mat(m)) = (h.mode, h.op()) {
            let src = g.source(&h.cfg, h.stage.saturating_sub(1), m, h.emb_phase())?;
            let want: u32 = (0..LANES as u32).map(|k| h.expected(&src.shape, &src.cut, k)).sum();
            if h.chunk == 0 && snap.lanes.iter().map(|l| l.0).sum::<u32>() < want {
                if a.stop_after_phases.is_some_and(|n| phases >= n) {
                    return Ok(false);
                }
                // retries can use more fees than planned
                let used = chain.stats.tile_txs.load(Ordering::Relaxed) * SIG_FEE / a.wallets as u64;
                if used > topped_up + per_payer / 3 {
                    topped_up = used;
                    trace(|| "topping up fee payers".into());
                    chain.fund(per_payer).await?;
                }
                trace(|| format!("stream {m:?}"));
                p.cu = (client::tile_cu(m, src.ty) * h.slots()) as u64;
                stream_phase(chain, g, s, &h, m, a.window, &mut p).await?;
                phases += 1;
                continue;
            }
        }
        trace(|| "barrier".into());
        chain.barrier(s, ix, &h).await?;
    }
}

/// `VMINFER_TRACE=1` prints where the crank is, with the time since it started.
fn trace(what: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<Option<Instant>> = std::sync::OnceLock::new();
    if let Some(t0) = ON.get_or_init(|| std::env::var_os("VMINFER_TRACE").map(|_| Instant::now())) {
        eprintln!("trace {:>8.2}s {}", t0.elapsed().as_secs_f64(), what());
    }
}

/// Room above the planned fees for resent tiles, and what the wallet holds back for it.
const FEE_MARGIN: u64 = 350_000_000;

/// Tiles the session still streams, at most: a batched matrix once per batch, a routed expert
/// once for every position that may choose it, a per-position matrix once per position, and the
/// output head once at the end. Routed experts that several positions share stream once, so the
/// run usually needs fewer.
fn planned_tiles(g: &Gguf, ix: &Index, h: &Header) -> Result<u64> {
    let c = &ix.cfg;
    let sel: Vec<u32> = (0..c.n_used).collect();
    let tiles = |stage: u32, m: Mat| -> Result<u64> {
        let s = g.source(c, stage.saturating_sub(1), m, 0)?;
        Ok(match s.shape.kind {
            Kind::Row => 1,
            _ => (0..LANES as u32).map(|k| s.cut.lane_tiles(&s.shape, k) as u64).sum(),
        })
    };
    let (mut once, mut each, mut head) = (0, 0, 0);
    for stage in 0..=c.n_layer + 1 {
        for pc in 0.. {
            let m = match c.op(stage, pc, &sel) {
                Op::End => break,
                Op::Vec(_) => continue,
                Op::Mat(m) => m,
            };
            let n = tiles(stage, m)?;
            let kind = c.shape(m, 0).kind;
            match () {
                _ if stage > c.n_layer => head += n,
                _ if matches!(m, Mat::ExpGateUp(_) | Mat::ExpDown(_)) || stage == 0 || kind == Kind::Local => each += n,
                _ => once += n,
            }
        }
    }
    let (mut tok, mut sum) = (h.tok, 0);
    let mut nb = h.nb;
    while tok < h.positions() {
        sum += once + nb as u64 * each;
        tok += nb;
        nb = if tok < h.prompt_len { (h.prompt_len - tok).min(MAX_BATCH as u32) } else { 1 };
    }
    // the head runs for the last prompt position and for every generated one
    Ok(sum + head * (h.positions() - h.prompt_len.max(h.tok + 1) + 1).max(1) as u64)
}

/// Base fees of the work a session still has: one signature per tile, about 1,400 barrier
/// transactions per position, plus a fixed allowance for funding and sweeping the payers.
fn planned_fees(g: &Gguf, ix: &Index, h: &Header) -> Result<u64> {
    let left = (h.positions() - h.tok) as u64;
    Ok((planned_tiles(g, ix, h)? + 1_400 * left) * SIG_FEE + 2_000_000)
}

/// One installment per fee payer: a quarter of its share of the planned tile fees. The crank
/// refills payers from the wallet as they spend, so the wallet never parks the whole float.
fn fund_per_payer(g: &Gguf, ix: &Index, h: &Header, wallets: usize) -> Result<u64> {
    let tiles = planned_tiles(g, ix, h)?;
    // 890,880 keeps a system account rent-exempt under every rent schedule so far
    Ok(tiles.div_ceil(wallets as u64 * 4) * SIG_FEE + 890_880 + 2 * SIG_FEE)
}

fn print_receipt(g: &Gguf, h: &Header) {
    print_output(g, h);
    let r = &h.receipt;
    println!("manifest         {}", Address::new_from_array(r.manifest));
    println!("gguf sha256      {}", hex::encode(r.gguf_sha256));
    println!("tensor index     {}", Address::new_from_array(r.index));
    println!("start slot       {}", r.start_slot);
    println!("completed slot   {}", r.completed_slot);
}

fn print_output(g: &Gguf, h: &Header) {
    let r = &h.receipt;
    let n = (r.prompt_len as usize, (r.prompt_len + r.n_out) as usize);
    let text: String = r.tokens[n.0..n.1].iter().map(|&t| g.token_text(t)).collect();
    println!("input tokens     {:?}", &r.tokens[..n.0]);
    println!("output tokens    {:?}", &r.tokens[n.0..n.1]);
    println!("output text      {text:?}");
    println!("logits sha256    {}", hex::encode(r.logits_sha256));
    println!("tiles verified   {}", r.total_tiles);
}

async fn generate(net: Net, a: &CrankArgs, g: &Gguf, ix: Index, tokens: &[u32], max_new: u32, nonce: Option<u64>) -> Result<()> {
    load_manifest_key(&a.index_dir)?;
    let mut chain = Chain::connect(&net, a.wallets, a.send_rate).await?;
    if let Some(rate) = a.quic_tpu_rate {
        chain.enable_tpu(rate, a.quic_sockets).await?;
    }
    let nonce = match nonce {
        Some(n) => n,
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64,
    };
    chain.find_index(&ix).await?;
    let before = chain.read.ep.get_balance(&chain.payer.pubkey()).await?;
    // refuse before anything is created if the wallet cannot finish the job
    let plan = *HostSession::new(g, &ix.cfg, tokens, max_new)?.head();
    let slab = plan.regions().bytes();
    let rent = chain.read.rent(slab).await? + chain.read.rent(HEADER_SIZE).await? + LANES as u64 * chain.read.rent(LANE_SIZE).await?;
    let need = rent + planned_fees(g, &ix, &plan)? + FEE_MARGIN + 890_880 * a.wallets as u64;
    ensure!(before >= need, "wallet holds {} SOL but the session can need {}", sol(before), sol(need));
    let (s, init) = chain.new_session(&ix, tokens, max_new, nonce).await?;
    println!("session          {}", s.header);
    println!("prompt tokens    {tokens:?}");
    chain.open_log(&transcript_path(a, &s))?;
    chain.record("start", "InitSession: session opened", init.as_deref(), json!({ "prompt_tokens": tokens, "session": s.header.to_string() }));
    finish_session(&chain, a, g, &ix, s).await?;
    if a.stop_after_phases.is_none() {
        tokio::time::sleep(chain.stall).await;
        let after = chain.read.ep.get_balance(&chain.payer.pubkey()).await?;
        println!("net cost         {} SOL", sol(before.saturating_sub(after)));
    }
    Ok(())
}

fn transcript_path(a: &CrankArgs, s: &Session) -> PathBuf {
    a.transcript.clone().unwrap_or_else(|| {
        a.index_dir.parent().unwrap_or(Path::new(".")).join("runs").join(format!("{}.json", s.header))
    })
}

/// Writes `<transcript>.json` from the `.jsonl` lines of every attempt of the session.
fn write_summary(chain: &Chain, s: &Session, h: &Header, extra: Value) -> Result<PathBuf> {
    let path = chain.log.lock().unwrap().as_ref().map(|(p, _)| p.clone()).context("no transcript open")?;
    let lines: Vec<Value> = std::fs::read_to_string(path.with_extension("jsonl"))?
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let pick = |k: &str| lines.iter().filter(|e| e["kind"] == k).cloned().collect::<Vec<_>>();
    let receipt = Address::find_program_address(&[RECEIPT_SEED, s.header.as_ref()], &chain.pid).0;
    let r = &h.receipt;
    let n = (r.prompt_len as usize, (r.prompt_len + r.n_out) as usize);
    let mut v = json!({
        "cluster": if chain.mainnet { "mainnet-beta" } else { "local" },
        "program": chain.pid.to_string(),
        "session": s.header.to_string(),
        "receipt": { "address": receipt.to_string(), "solscan": chain.link("account", &receipt.to_string()),
            "manifest": Address::new_from_array(r.manifest).to_string(), "tensor_index": Address::new_from_array(r.index).to_string(),
            "input_tokens": &r.tokens[..n.0], "output_tokens": &r.tokens[n.0..n.1], "tiles_verified": r.total_tiles,
            "start_slot": r.start_slot, "completed_slot": r.completed_slot, "logits_sha256": hex::encode(r.logits_sha256) },
        "session_start": pick("start").into_iter().next(),
        "router_checkpoints": pick("router"),
        "final_token": pick("token").into_iter().next(),
        "close": pick("close").into_iter().next(),
        "barrier_transactions": lines.iter().filter(|e| ["barrier", "router", "token"].contains(&e["kind"].as_str().unwrap_or(""))).count(),
        "tile_transaction_samples": chain.stats.samples.lock().unwrap().iter().filter(|(k, _)| k.starts_with("StreamTile"))
            .map(|(k, sig)| json!({ "class": k, "signature": sig, "solscan": chain.link("tx", sig) })).collect::<Vec<_>>(),
    });
    if let (Value::Object(m), Value::Object(x)) = (&mut v, extra) {
        m.extend(x);
    }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(path)
}

async fn finish_session(chain: &Chain, a: &CrankArgs, g: &Gguf, ix: &Index, s: Session) -> Result<()> {
    if chain.log.lock().unwrap().is_none() {
        chain.open_log(&transcript_path(a, &s))?;
    }
    let held = chain.holdings(&s).await?;
    let h = chain.head(&s).await?;
    chain.fund(fund_per_payer(g, ix, &h, a.wallets)?).await?;
    let t = Instant::now();
    let done = crank(chain, a, g, ix, &s).await;
    let done = match done {
        Ok(d) => d,
        Err(e) => {
            eprintln!("stopped: {e:#}\ncontinue with: resume --session {}", s.header);
            return Err(e);
        }
    };
    let st = &chain.stats;
    println!(
        "transactions     {} tiles, {} barriers, {} send errors, {:.0} s",
        st.tile_txs.load(Ordering::Relaxed),
        st.step_txs.load(Ordering::Relaxed),
        st.send_errors.load(Ordering::Relaxed),
        t.elapsed().as_secs_f64()
    );
    let h = chain.head(&s).await?;
    if !done {
        println!("left open        {}", s.describe(&h));
        return Ok(());
    }
    chain.print_samples().await?;
    print_receipt(g, &h);
    let paid = held.saturating_sub(chain.holdings(&s).await?);
    let same = if a.check { Some(check_against_host(g, &h)) } else { None };
    let close_sig = chain.close(&s, !a.no_receipt).await?;
    chain.record("close", "CloseSession: rent refunded", close_sig.as_deref(), json!({}));
    chain.sweep().await?;
    let path = write_summary(chain, &s, &h, json!({ "fees_paid_lamports_this_attempt": paid, "priority_fee_lamports": PRIORITY_FEE_LAMPORTS }))?;
    println!("transcript       {}", path.display());
    match same {
        Some(r) => r,
        None => Ok(()),
    }
}

/// Repeats the session on the host engine and compares everything the receipt commits to.
fn check_against_host(g: &Gguf, h: &Header) -> Result<()> {
    let r = tokio::task::block_in_place(|| {
        let mut host = HostSession::new(g, &h.cfg, &h.tokens[..h.prompt_len as usize], h.max_new)?;
        host.run(&mut |_, _, _, _| {})
    })?;
    ensure!(
        (r.tokens, r.n_out, r.logits_sha256, r.total_tiles)
            == (h.receipt.tokens, h.receipt.n_out, h.receipt.logits_sha256, h.receipt.total_tiles),
        "chain and host disagree: host tokens {:?}, logits {}",
        r.tokens,
        hex::encode(r.logits_sha256)
    );
    println!("host check       identical tokens, logits hash and tile count");
    Ok(())
}

async fn freeze_index(net: Net, gguf: &Path, dir: &Path) -> Result<()> {
    let g = Gguf::open(gguf)?;
    let ix = Index::load(&g, &dir.join(INDEX_FILE))?;
    load_manifest_key(dir)?;
    let chain = Chain::connect(&net, 1, None).await?;
    let manifest = chain.manifest(&ix).await?;
    let (at, bump) = Address::find_program_address(&[INDEX_SEED, manifest.as_ref()], &chain.pid);
    println!("index account    {at}");
    println!("bound root       {}", hex::encode(ix.account([0; 32], 0).phase_root));
    if !net.sends() {
        println!("rent             {} SOL, permanent", sol(chain.read.rent(INDEX_SIZE).await?));
        println!("dry run: nothing sent");
        return Ok(());
    }
    let me = chain.payer.pubkey();
    ensure!(me.to_bytes() == CANONICAL_PROTOCOL_AUTHORITY, "--payer must be the protocol authority");
    let ixs = [Instruction {
        program_id: chain.pid,
        accounts: vec![
            AccountMeta::new(me, true),
            AccountMeta::new(at, false),
            AccountMeta::new_readonly(manifest, false),
            AccountMeta::new_readonly(SYSTEM, false),
        ],
        data: client::freeze_index(&ix, bump),
    }];
    chain
        .land("FreezeTensorIndex", &[&chain.payer], &ixs, client::FREEZE_CU, 4096, || async {
            Ok(chain.read.accounts(&[at], Some(0)).await?[0].is_some())
        })
        .await?;
    chain.find_index(&ix).await?;
    println!("frozen");
    Ok(())
}

#[derive(Default)]
struct Cost {
    /// Class -> transactions, compute units at their measured maximum, requested units.
    classes: BTreeMap<&'static str, (u64, u64, u64)>,
    phases: u64,
    batches: u64,
}

impl Cost {
    fn add(&mut self, class: &'static str, n: u64, cu: u32) {
        let e = self.classes.entry(class).or_default();
        e.0 += n;
        e.1 += n * cu as u64;
        e.2 += n * client::with_margin(cu) as u64;
    }

    fn tiles(&mut self, g: &Gguf, h: &Header, m: Mat) -> Result<()> {
        let src = g.source(&h.cfg, h.stage.saturating_sub(1), m, h.emb_phase())?;
        let n = match src.shape.kind {
            Kind::Row => 1,
            _ => (0..LANES as u32).map(|k| src.cut.lane_tiles(&src.shape, k) as u64).sum(),
        };
        let class = match src.ty {
            12 => "StreamTile Q4_K",
            14 => "StreamTile Q6_K",
            0 => "StreamTile F32",
            _ => "StreamTile other",
        };
        self.add(class, n, client::tile_cu(m, src.ty) * h.slots());
        self.phases += 1;
        Ok(())
    }
}

/// Plays the crank against a virtual header and prices the exact transactions it would send. The
/// host engine supplies what only the chain knows otherwise: routed experts and sampled tokens.
async fn dry_run(net: &Net, a: &CrankArgs, g: &Gguf, ix: &Index, tokens: &[u32], max_new: u32) -> Result<()> {
    println!("DRY RUN: nothing is sent");
    println!("prompt tokens    {tokens:?}");
    let begin = 10 + 32 * LANES + 32 * ix.depth() as usize;
    let t = Instant::now();
    let mut cost = Cost::default();
    cost.add("CreateSlab + InitSession", 1, client::INIT_CU);
    let mut host = HostSession::new(g, &ix.cfg, tokens, max_new)?;
    let mut v = *host.head();
    let at = |h: &Header| (h.tok, h.stage, h.pc, h.bpos);
    tokio::task::block_in_place(|| -> Result<()> {
        while v.mode != MODE_DONE {
            let (steps, cu) = client::plan(&v, begin);
            ensure!(!steps.is_empty(), "no step fits a transaction at {:?}", v.op());
            cost.add("barrier (Advance + Begin)", 1, cu);
            cost.batches += 1;
            for step in steps {
                let op = v.op();
                match (step, op) {
                    (Step::Begin { phase, .. }, Op::Mat(m)) => {
                        cost.tiles(g, &v, m)?;
                        v.mode = MODE_STREAM;
                        v.ty = ix.types[phase as usize];
                        continue;
                    }
                    (_, Op::Vec(VecOp::Route | VecOp::Finish)) => {
                        while host.head().mode != MODE_DONE && at(host.head()) <= at(&v) {
                            host.step()?;
                        }
                        if op == Op::Vec(VecOp::Finish) {
                            v = *host.head();
                            break;
                        }
                        let n = host.head();
                        (v.selected, v.union, v.n_union, v.weights, v.shared_weight) =
                            (n.selected, n.union, n.n_union, n.weights, n.shared_weight);
                    }
                    _ => {}
                }
                if v.chunk + 1 < v.chunks() {
                    v.chunk += 1;
                } else {
                    v.step_done();
                }
            }
        }
        Ok(())
    })?;
    cost.add("CloseSession", 1, client::CLOSE_CU);
    // the first installment, then a refill of every payer each time it spends about half of one
    let start = *HostSession::new(g, &ix.cfg, tokens, max_new)?.head();
    let each = fund_per_payer(g, ix, &start, a.wallets)?;
    let tile_fees: u64 = cost.classes.iter().filter(|c| c.0.starts_with("Stream")).map(|c| c.1 .0).sum::<u64>() * SIG_FEE;
    let rounds = 1 + (tile_fees / a.wallets as u64).div_ceil(each / 2);
    cost.add("fund payers", rounds * a.wallets.div_ceil(16) as u64, 24_000);
    cost.add("sweep payers", a.wallets as u64, 1_500);
    print_output(g, host.head());
    println!("host run         {:.1} s", t.elapsed().as_secs_f64());

    println!("\n{:<28} {:>10} {:>16} {:>16}", "transactions", "count", "CU", "CU requested");
    let mut sum = (0u64, 0u64, 0u64);
    for (k, c) in &cost.classes {
        println!("{k:<28} {:>10} {:>16} {:>16}", c.0, c.1, c.2);
        sum = (sum.0 + c.0, sum.1 + c.1, sum.2 + c.2);
    }
    println!("{:<28} {:>10} {:>16} {:>16}", "total", sum.0, sum.1, sum.2);
    let streamed = v.receipt.total_tiles;
    ensure!(
        streamed == cost.classes.iter().filter(|c| c.0.starts_with("Stream")).map(|c| c.1 .0).sum::<u64>(),
        "plan and engine disagree on the number of tiles"
    );
    // InitSession carries a second signature for the slab
    let gross = (sum.0 + 1) * SIG_FEE;
    println!("\nphases           {} in {} barrier transactions", cost.phases, cost.batches);
    println!("gross fees       {} SOL (5,000 lamports per signature, no priority fee)", sol(gross));
    println!("net of rebate    {} SOL if your own validator led every slot (half of each base fee is burned)", sol(gross / 2));

    let slab = v.regions().bytes();
    let read = Reader { ep: Arc::new(net.endpoints()?) };
    let mut rent = [0u64; 5];
    for (r, n) in rent.iter_mut().zip([slab, HEADER_SIZE, LANE_SIZE, INDEX_SIZE, RECEIPT_SIZE]) {
        *r = read.rent(n).await?;
    }
    println!("refundable rent  {} SOL (slab {slab} bytes, header, {LANES} lanes)", sol(rent[0] + rent[1] + LANES as u64 * rent[2]));
    println!("permanent rent   {} SOL once for the index, {} SOL per kept receipt", sol(rent[3]), sol(rent[4]));
    let need = gross + FEE_MARGIN + 890_880 * a.wallets as u64;
    println!(
        "payer float      {} SOL at most in the {} fee payers at a time ({} SOL installments, {rounds} rounds); it returns in the sweep",
        sol(each * 3 / 2 * a.wallets as u64),
        a.wallets,
        sol(each)
    );
    println!("wallet needs     {} SOL besides the rent: fees, {} SOL margin, payer reserves", sol(need), sol(FEE_MARGIN));
    println!(
        "fee cap          {} SOL: planned fees with every routed expert streamed per position, plus the margin; the run stops, resumable, above it",
        sol(planned_fees(g, ix, &start)? + FEE_MARGIN)
    );
    let v = read.call("getRecentPerformanceSamples", json!([5])).await?;
    let total = |k: &str| v.as_array().into_iter().flatten().filter_map(|s| s[k].as_f64()).sum::<f64>();
    let (secs, slots) = (total("samplePeriodSecs"), total("numSlots"));
    let slot = if slots > 0.0 { secs / slots } else { 0.4 };
    let tx = sum.0 as f64;
    println!("\nslot time        {:.0} ms now; the whole cluster lands {:.0} non-vote tx/s", slot * 1000.0, total("numNonVoteTransactions") / secs.max(1.0));
    println!("duration at a landed rate of");
    // each phase waits for its barrier and then for its last tile, about two slots together
    let wait = cost.batches as f64 * 2.0 * slot;
    for tps in [50.0, 100.0, 500.0, 1_000.0] {
        println!("  {tps:>5.0} tx/s     {:>6.0} min ({:.0} sending, {:.0} in barriers)", (tx / tps + wait) / 60.0, tx / tps / 60.0, wait / 60.0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(subcommand)]
        cmd: VminferCmd,
    }

    fn net(extra: &[&str]) -> Result<Net, clap::Error> {
        let base = ["x", "close-session", "--session", "11111111111111111111111111111111"];
        Cli::try_parse_from(base.iter().chain(extra)).map(|c| match c.cmd {
            VminferCmd::CloseSession { net, .. } => net,
            _ => unreachable!(),
        })
    }

    #[test]
    fn nothing_is_sent_unless_asked_for() {
        assert!(!net(&[]).unwrap().sends());
        assert!(!net(&["--dry-run"]).unwrap().sends());
        assert!(net(&["--execute-mainnet"]).unwrap().sends());
        for clash in [["--dry-run", "--execute-mainnet"], ["--dry-run", "--execute-local"], ["--execute-local", "--execute-mainnet"]] {
            assert!(net(&clash).is_err(), "{clash:?}");
        }
    }

    /// Any answer looks like Mainnet, and only `--execute-mainnet` may go past that.
    async fn mainnet_lookalike() -> String {
        use axum::{routing::post, Json, Router};
        let app = Router::new().route("/", post(|| async { Json(json!({"jsonrpc": "2.0", "id": 1, "result": MAINNET_GENESIS})) }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await });
        url
    }

    /// An endpoint answering every request with `status` and `body`, counting requests.
    async fn endpoint(status: u16, body: &'static str) -> (String, Arc<AtomicUsize>) {
        use axum::{http::StatusCode, routing::post, Router};
        let hits = Arc::new(AtomicUsize::new(0));
        let h = hits.clone();
        let app = Router::new().route(
            "/",
            post(move || {
                h.fetch_add(1, Ordering::Relaxed);
                async move { (StatusCode::from_u16(status).unwrap(), body) }
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l, app).await });
        (url, hits)
    }

    #[test]
    fn verdicts() {
        assert_eq!(verdict(429, r#"{"jsonrpc":"2.0","error":{"code":-32429,"message":"max usage reached"}}"#), Verdict::Dead);
        assert_eq!(verdict(429, "Too Many Requests"), Verdict::Busy);
        assert_eq!(verdict(401, "invalid api key provided"), Verdict::Dead);
        assert_eq!(verdict(403, ""), Verdict::Dead);
        assert_eq!(verdict(502, "bad gateway"), Verdict::Flaky);
        assert_eq!(verdict(200, ""), Verdict::Good);
        assert_eq!(verdict(200, r#"{"code":-32002,"message":"Transaction simulation failed"}"#), Verdict::Good);
        assert_eq!(verdict(200, r#"{"code":-32429,"message":"rate limit exceeded"}"#), Verdict::Busy);
    }

    /// Out of credits: dropped for good. Rate limited: rests. The healthy one carries on, at the
    /// rate of one endpoint. With every endpoint dropped the run stops with a resumable message.
    #[tokio::test]
    async fn endpoints_drop_and_rest_without_stopping() {
        let (dead, dead_hits) = endpoint(429, r#"{"jsonrpc":"2.0","error":{"code":-32429,"message":"max usage reached"},"id":1}"#).await;
        let (busy, busy_hits) = endpoint(429, "Too Many Requests").await;
        let (good, good_hits) = endpoint(200, r#"{"jsonrpc":"2.0","result":"5VERv8NMvzbJMEkV8xnrLkEaWRtSz9CosKDYjCJjBRnbJLgp8uirBgmQpjKhoR4tjF3ZpRzrFmBV6UjKdiSZkQUW","id":1}"#).await;
        let ep = Arc::new(Endpoints::new(&format!("{dead},{busy},{good}")).unwrap());
        for _ in 0..30 {
            ep.send(&[0x81; 80]).await.ok();
        }
        assert_eq!(dead_hits.load(Ordering::Relaxed), 1, "an endpoint out of credits is asked once");
        assert_eq!(busy_hits.load(Ordering::Relaxed), 1, "a rate-limited endpoint rests");
        assert!(good_hits.load(Ordering::Relaxed) >= 27);
        assert_eq!(ep.usable(), 1);
        let pace = Pace::new(10.0, ep.clone());
        let t = Instant::now();
        for _ in 0..6 {
            pace.wait().await;
        }
        assert!(t.elapsed() >= Duration::from_millis(450), "one usable endpoint: 10 sends per second");
        let gone = Endpoints::new(&dead).unwrap();
        let e = gone.call("getSlot", json!([])).await.unwrap_err().to_string();
        assert!(e.contains("max usage") || e.contains("dropped"), "{e}");
        let e = gone.call("getSlot", json!([])).await.unwrap_err().to_string();
        assert!(e.contains("all 1 RPC endpoints are dropped") && e.contains("resume"), "{e}");
        assert!(!e.contains("127.0.0.1"), "messages never name an endpoint's address: {e}");
    }

    /// The endpoint live keepers share gets at most its own rate, also under parallel callers,
    /// and the pace counts it at that rate; the others take the rest.
    #[tokio::test]
    async fn a_shared_endpoint_keeps_to_its_cap() {
        let ok = r#"{"jsonrpc":"2.0","result":1,"id":1}"#;
        let (shared, shared_hits) = endpoint(200, ok).await;
        let (other, other_hits) = endpoint(200, ok).await;
        let mut ep = Endpoints::new(&format!("{shared},{other}")).unwrap();
        assert_eq!(ep.limit(&shared, 6.0), Some(0));
        assert_eq!(ep.limit("http://not-in-the-pool", 6.0), None);
        let ep = Arc::new(ep);
        assert!((ep.rate(10.0) - 16.0).abs() < 1e-6);
        let t = Instant::now();
        let calls: Vec<_> = (0..40).map(|_| { let ep = ep.clone(); tokio::spawn(async move { ep.call("getSlot", json!([])).await }) }).collect();
        for c in calls {
            c.await.unwrap().unwrap();
        }
        let secs = t.elapsed().as_secs_f64();
        let n = shared_hits.load(Ordering::Relaxed) as f64;
        assert!(n <= 1.0 + 6.0 * secs, "{n} requests in {secs:.2} s on the shared endpoint");
        assert_eq!(n as usize + other_hits.load(Ordering::Relaxed), 40);
    }

    #[tokio::test]
    async fn execute_local_refuses_mainnet() {
        let url = mainnet_lookalike().await;
        let n = net(&["--execute-local", "--rpc", &url]).unwrap();
        let e = Chain::connect(&n, 1, None).await.err().unwrap().to_string();
        assert!(e.contains("refuses to send to Mainnet"), "{e}");
    }

    /// The planner must walk the whole schedule, with every transaction inside the limits.
    #[test]
    fn plans_cover_a_session_within_transaction_limits() {
        let cfg = Cfg {
            eps_q60: 1, n_layer: 40, n_embd: 2048, n_vocab: 248_320, hc: 4, hc_rank: 256, full_interval: 4,
            n_head: 16, n_kv: 2, head_dim: 256, rope_dim: 64, rope_base: 10_000_000, d_conv: 4, d_state: 128,
            k_heads: 16, v_heads: 32, n_expert: 256, n_used: 8, n_ff: 512, n_ff_sh: 512, qsa_top_k: 2048,
            qsa_block: 4, eos: 248_046, reserved: [0; 4],
        };
        let mut h = view::<Header>(&[]).unwrap();
        h.start(&cfg, &[1; 15], 1).unwrap();
        // two positions with nothing in common: the widest expert list a batch can have
        h.selected = [[3, 1, 4, 15, 92, 65, 35, 89], [2, 7, 18, 28, 182, 84, 59, 45]];
        h.union = [3, 1, 4, 15, 92, 65, 35, 89, 2, 7, 18, 28, 182, 84, 59, 45];
        h.n_union = 16;
        let (mut begins, mut finished) = (0, false);
        while !finished {
            let (steps, cu) = client::plan(&h, 10 + 32 * LANES + 32 * 15);
            assert!(!steps.is_empty() && client::with_margin(cu) < client::TX_CU);
            for s in steps {
                match s {
                    Step::Begin { cursor, .. } => {
                        assert_eq!(cursor, h.cursor());
                        begins += 1;
                        h.mode = MODE_STREAM;
                        h.ty = if matches!(h.op(), Op::Mat(Mat::HcNorm(_) | Mat::AuxGdn | Mat::AuxQsa | Mat::Conv | Mat::Router)) { 0 } else { 12 };
                    }
                    Step::Advance { cursor, lanes } => {
                        assert_eq!((cursor, lanes), (h.cursor(), h.mode == MODE_STREAM));
                        if h.op() == Op::Vec(VecOp::Finish) {
                            finished = true;
                        } else if h.chunk + 1 < h.chunks() {
                            h.chunk += 1;
                        } else {
                            h.step_done();
                        }
                    }
                }
            }
        }
        // 15 positions go in seven batches of two and one of one. Per batch: the embedding and
        // each layer's local matrices once per position (111 per position), every other layer
        // matrix once (1,730 with 16 experts a layer). The head's 34 matrices run once, at the end.
        assert_eq!(begins, 7 * (1_730 + 2 * 111) + (1_730 + 111) + 34);
    }
}
