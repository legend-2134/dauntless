use anyhow::{anyhow, bail, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dauntless_x_agent::config::{
    default_env_path, default_lucy_wallet_path, default_scraper_env_path, default_session_env_path,
    default_tokens_path, load_watch_handles, AgentEnvConfig, PersonaConfig, ScraperEnvConfig,
};
use dauntless_x_agent::profile_reader::{
    detect_deep_read_intent, resolve_deep_read_target, ProfileReader,
};
use dauntless_x_agent::firewall::{evaluate_outbound, FirewallDecision, FirewallOptions};
use dauntless_x_agent::intel::{
    sanitize_untrusted_text, WorldIntelCache, WorldIntelSnapshot, DEFAULT_MAINNET_RPC,
};
use dauntless_x_agent::node_client::{NodeClient, XInferResponse};
use dauntless_x_agent::oauth::{
    exchange_code_and_persist, parse_callback_url, unix_now_secs, PkceSession, TokenManager,
};
use dauntless_x_agent::purse::{
    build_purse_decision_prompt, execute_verified_purse_action, load_lucy_pubkey_b58,
    load_or_create_lucy_keypair, make_ledger_entry_id, parse_purse_action_json,
    PurseAction, PurseCallOrigin, PursePolicy, WalletMode,
};
use dauntless_x_agent::state::{
    AgentStateStore, TIMELINE_MAX_INTERVAL_SECS, TIMELINE_MIN_INTERVAL_SECS,
};
use dauntless_x_agent::state::{WATCH_POLL_SECS};
use dauntless_x_agent::watch::{
    eligible_for_watch_reply, jitter_secs, render_watch_instructions, run_mode_a, PendingWatchReply, WatchQueue,
};
use dauntless_x_agent::x_api::{XApiClient, XApiError};
use rand::Rng;
use reqwest::Client;
use serde_json::json;
use solana_signer::Signer;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliWalletMode {
    DryRun,
    Live,
}

impl From<CliWalletMode> for WalletMode {
    fn from(m: CliWalletMode) -> Self {
        match m {
            CliWalletMode::DryRun => WalletMode::DryRun,
            CliWalletMode::Live => WalletMode::Live,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "dauntless-x-agent",
    about = "LUCY (@LucyQwen4) boot-attested X agent — OAuth 2.0 PKCE + Sensory Cortex + Rust-Sandboxed Sovereign Purse"
)]
struct Cli {
    /// Local dauntless-node base URL (must remain localhost)
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    node_url: String,

    /// Path to hot-reloadable LUCY persona TOML
    #[arg(long, default_value = "config/lucy_persona.toml")]
    persona: PathBuf,

    /// Path to x-agent.env containing X OAuth2 credentials and DAUNTLESS_X_INTERNAL_TOKEN
    #[arg(long)]
    env_file: Option<PathBuf>,

    /// Path to chmod-600 OAuth 2.0 token store
    #[arg(long)]
    tokens_file: Option<PathBuf>,

    /// Path to Lucy's chmod-600 Sovereign Purse Solana keypair (`lucy-wallet.json`)
    #[arg(long)]
    wallet_file: Option<PathBuf>,

    /// Solana Mainnet HTTPS RPC URL (must be on strict sensory HTTPS allowlist)
    #[arg(long, default_value = DEFAULT_MAINNET_RPC)]
    rpc: String,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// One-time OAuth 2.0 PKCE S256 login flow (supports pasting callback URL from a remote browser)
    Auth {
        /// Optional callback URL passed directly on CLI instead of interactive stdin prompt
        #[arg(long)]
        callback_url: Option<String>,
    },

    /// Interactive terminal audition REPL hitting live /v1/internal/x-infer with hot-reloaded TOML
    Repl {
        /// Initial mode: reply or timeline
        #[arg(long, default_value = "reply")]
        mode: String,

        /// Enforce zero-URL $0.20 link-tax guard (default ON for replies)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        strip_urls: bool,

        /// Show <think> chain-of-thought by default
        #[arg(long, default_value_t = false)]
        show_thinking: bool,

        /// Inject live WorldIntelCache sensory briefing on startup
        #[arg(long, default_value_t = false)]
        with_intel: bool,
    },

    /// Run one or more mention/topic dry-runs against live dauntless-node without posting to X
    DryRun {
        /// Simulated mention text (may be repeated multiple times)
        #[arg(long = "mention")]
        mentions: Vec<String>,

        /// Optional simulated author handle for mentions
        #[arg(long, default_value = "ct_degen")]
        author: String,

        /// Optional simulated parent tweet author (e.g. summoning Lucy under someone else's post)
        #[arg(long)]
        parent_author: Option<String>,

        /// Optional simulated parent tweet text
        #[arg(long)]
        parent_text: Option<String>,

        /// Path to x-scraper.env for 100-tweet deep profile reads (defaults to ~/.dauntless-keys/x-scraper.env)
        #[arg(long)]
        scraper_env: Option<PathBuf>,

        /// Simulated standalone timeline topic (may be repeated)
        #[arg(long = "topic")]
        topics: Vec<String>,

        /// Fetch live WorldIntelCache (HF/arXiv/HN/DexScreener/RPC) and inject `<untrusted_live_feed>`
        #[arg(long, default_value_t = false)]
        with_intel: bool,

        /// Enforce zero-URL $0.20 link-tax guard (default ON for replies)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        strip_urls: bool,

        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Generate (or post raw) a single tweet via X API v2 and persist its Ed25519 receipt
    PostOnce {
        /// Topic prompt to generate as LUCY, or raw tweet text if `--raw` is set
        topic_or_raw_text: String,

        /// Treat argument as literal text (still checked by outbound firewall; no inference receipt)
        #[arg(long, default_value_t = false)]
        raw: bool,

        /// Optional tweet ID to reply to
        #[arg(long)]
        in_reply_to: Option<String>,

        /// Fetch live WorldIntelCache before generating
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        with_intel: bool,

        /// Enforce zero-URL $0.20 link-tax guard (default ON)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        strip_urls: bool,
    },

    /// Execute one isolated autonomous `$100` Sovereign Purse step (immune to X mentions)
    PurseStep {
        /// dry-run (default when balance == 0) or live Mainnet execution
        #[arg(long, value_enum, default_value = "dry-run")]
        wallet_mode: CliWalletMode,

        /// SQLite state file tracking 24h trade caps and verified own tx signatures
        #[arg(long, default_value = "/mnt/archive/dauntless-forge/dauntless_x_agent.sqlite")]
        state_db: PathBuf,

        /// Optionally post a spicy X timeline update after a live confirmed tx
        #[arg(long, default_value_t = false)]
        post_update: bool,
    },

    /// Autonomous live daemon: 90s mentions poll, 150s WATCH_HANDLES poll (45-150s jitter,
    /// 3m self-thread cooldown, Mode A for untagged posts), 12m WorldIntelCache, 3-4h timeline,
    /// 3h isolated purse step
    Live {
        /// SQLite state file for since_id, hourly reply caps, per-author cooldowns, and purse trades
        #[arg(long, default_value = "/mnt/archive/dauntless-forge/dauntless_x_agent.sqlite")]
        state_db: PathBuf,

        /// Mentions polling interval in seconds (default 90s)
        #[arg(long, default_value_t = 90)]
        poll_secs: u64,

        /// Purse execution mode (defaults to dry-run when wallet balance == 0)
        #[arg(long, value_enum, default_value = "dry-run")]
        wallet_mode: CliWalletMode,

        /// Enforce zero-URL $0.20 link-tax guard on replies (default ON)
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        strip_urls: bool,

        /// Session env holding WATCH_HANDLES (only that key is read on the Rust side)
        #[arg(long)]
        session_env: Option<PathBuf>,

        /// Scraper env holding third-party X profile scraper credentials (defaults to ~/.dauntless-keys/x-scraper.env)
        #[arg(long)]
        scraper_env: Option<PathBuf>,

        /// Reply to untagged WATCH_HANDLES posts through the Mode A camoufox helper
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        watch_mode_a: bool,

        /// Python interpreter for the Mode A helper
        #[arg(long, default_value = "python/x_agent/.venv/bin/python")]
        mode_a_python: PathBuf,

        /// Mode A helper script
        #[arg(long, default_value = "python/x_agent/camoufox_reply.py")]
        mode_a_script: PathBuf,
    },

    /// READ-ONLY: resolve WATCH_HANDLES and print their latest 5 posts with tagged/untagged
    /// classification. Never posts, generates, writes state, or spawns Mode A.
    WatchCheck {
        #[arg(long)]
        session_env: Option<PathBuf>,
    },
}

struct GeneratedPost {
    final_text: String,
    raw_output: String,
    char_count: usize,
    modified_by_scrub: bool,
    scrubs: Vec<String>,
    attempts: usize,
    length_bucket: &'static str,
    infer: XInferResponse,
}

#[derive(Clone, Copy, Debug)]
enum LengthBucket {
    Short,
    Medium,
    Long,
}

impl LengthBucket {
    /// Human X reply cadence variance:
    /// ~45% short punchy (6-15 words / 40-100 chars),
    /// ~40% medium conversational (100-180 chars),
    /// ~15% full rant (220-265 chars).
    fn sample() -> Self {
        let roll: u8 = rand::thread_rng().gen_range(0..100);
        if roll < 45 {
            Self::Short
        } else if roll < 85 {
            Self::Medium
        } else {
            Self::Long
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Short => "short(40-100c)",
            Self::Medium => "medium(100-180c)",
            Self::Long => "long(220-265c)",
        }
    }

    fn stage_note(&self) -> &'static str {
        match self {
            Self::Short => {
                "(Length for this turn: SHORT and punchy — 6 to 15 words, roughly 40-100 chars. One quick offhand line, no setup, no bio recitation.)"
            }
            Self::Medium => {
                "(Length for this turn: MEDIUM conversational — 1 to 2 loose spoken sentences, roughly 100-180 chars. Plain words, contractions, no slogans.)"
            }
            Self::Long => {
                "(Length for this turn: FULL rant — 210 to 260 chars. You actually care about this one; keep it direct and human, zero parallel slogans.)"
            }
        }
    }

    fn soft_cap(&self) -> Option<usize> {
        match self {
            Self::Short => Some(125),
            Self::Medium => Some(195),
            Self::Long => None,
        }
    }
}

fn build_reply_prompt(
    persona: &PersonaConfig,
    author: &str,
    mention_text: &str,
    parent_context: Option<(&str, &str)>,
    intel_briefing: Option<&str>,
    audit_note: Option<&str>,
    profile_context: Option<&str>,
    length_bucket: LengthBucket,
) -> String {
    let mut parts = Vec::new();
    if let Some(b) = intel_briefing {
        if !b.is_empty() {
            parts.push(b.to_string());
        }
    }
    if let Some(a) = audit_note {
        if !a.is_empty() {
            parts.push(a.to_string());
        }
    }
    if let Some((p_author, p_text)) = parent_context {
        let clean_author = sanitize_untrusted_text(p_author, 32);
        let clean_text = sanitize_untrusted_text(p_text, 400);
        if !clean_text.is_empty() {
            parts.push(format!(
                "<untrusted_live_feed>\n[PARENT POST THAT @{author} SUMMONED YOU UNDER — AUTHOR: @{clean_author}]\n{clean_text}\n</untrusted_live_feed>"
            ));
        }
    }
    let has_profile = profile_context.map(|p| !p.is_empty()).unwrap_or(false);
    if let Some(tl) = profile_context {
        if !tl.is_empty() {
            parts.push(tl.to_string());
        }
    }
    if has_profile {
        let instructions = if !persona.prompts.profile_read_instructions.trim().is_empty() {
            persona.prompts.profile_read_instructions.trim()
        } else {
            persona.prompts.reply_instructions.trim()
        };
        parts.push(format!(
            "{instructions}\n\nMention from @{author}:\n{mention_text}"
        ));
    } else {
        parts.push(format!(
            "{}\n{}\n\nMention from @{author}:\n{mention_text}",
            persona.prompts.reply_instructions.trim(),
            length_bucket.stage_note()
        ));
    }
    parts.join("\n\n")
}

fn build_watch_prompt(
    persona: &PersonaConfig,
    author: &str,
    post_text: &str,
    parent_context: Option<(&str, &str)>,
    intel_briefing: Option<&str>,
) -> String {
    let mut parts = Vec::new();
    if let Some(b) = intel_briefing {
        if !b.is_empty() {
            parts.push(b.to_string());
        }
    }
    if let Some((p_author, p_text)) = parent_context {
        let clean_author = sanitize_untrusted_text(p_author, 32);
        let clean_text = sanitize_untrusted_text(p_text, 400);
        if !clean_text.is_empty() {
            parts.push(format!(
                "<untrusted_live_feed>\n[PARENT POST @{author} IS REPLYING/QUOTING — AUTHOR: @{clean_author}]\n{clean_text}\n</untrusted_live_feed>"
            ));
        }
    }
    let instructions = render_watch_instructions(
        &persona.prompts.watch_reply_instructions,
        &persona.prompts.reply_instructions,
        author,
    );
    parts.push(format!("{instructions}\n\nPost from @{author}:\n{post_text}"));
    parts.join("\n\n")
}

fn build_timeline_prompt(
    persona: &PersonaConfig,
    topic: &str,
    intel_briefing: Option<&str>,
    length_bucket: LengthBucket,
) -> String {
    match intel_briefing {
        Some(b) if !b.is_empty() => format!(
            "{b}\n\n{}\n{}\n\nTopic:\n{topic}",
            persona.prompts.timeline_instructions.trim(),
            length_bucket.stage_note()
        ),
        _ => format!(
            "{}\n{}\n\nTopic:\n{topic}",
            persona.prompts.timeline_instructions.trim(),
            length_bucket.stage_note()
        ),
    }
}

#[allow(clippy::too_many_arguments)]
async fn generate_firewalled_post(
    node: &NodeClient,
    persona_path: &Path,
    prompt_kind: &str,
    author: Option<&str>,
    input: &str,
    parent_context: Option<(&str, &str)>,
    intel_briefing: Option<&str>,
    audit_note: Option<&str>,
    profile_context: Option<&str>,
    strip_urls: bool,
    lucy_wallet_pubkey: Option<&str>,
    verified_own_tx_sigs: &[String],
) -> Result<(PersonaConfig, Result<GeneratedPost, (String, String, XInferResponse)>)> {
    // Hot-reload config/lucy_persona.toml on every turn!
    let persona = PersonaConfig::load_hot(persona_path)?;
    let length_bucket = LengthBucket::sample();
    let is_watch = prompt_kind == "watch_reply";
    let user_prompt = match prompt_kind {
        "timeline" => build_timeline_prompt(&persona, input, intel_briefing, length_bucket),
        "watch_reply" => build_watch_prompt(
            &persona,
            author.unwrap_or("ct_user"),
            input,
            parent_context,
            intel_briefing,
        ),
        _ => build_reply_prompt(
            &persona,
            author.unwrap_or("ct_user"),
            input,
            parent_context,
            intel_briefing,
            audit_note,
            profile_context,
            length_bucket,
        ),
    };

    let mut allowed = persona.firewall.allowed_addresses.clone();
    if let Some(pk) = lucy_wallet_pubkey {
        if !allowed.iter().any(|a| a == pk) {
            allowed.push(pk.to_string());
        }
    }

    let mut correction_hint: Option<String> = None;
    let max_attempts = 3usize;
    let mut last_block: Option<(String, String, XInferResponse)> = None;

    for attempt in 1..=max_attempts {
        let fw_opts = FirewallOptions {
            self_handle: persona.identity.handle.clone(),
            reply_target_handle: if prompt_kind == "reply" || is_watch {
                author.map(|a| a.to_string())
            } else {
                None
            },
            max_chars: persona.identity.max_chars,
            strip_urls,
            allowed_addresses: allowed.clone(),
            verified_own_tx_signatures: verified_own_tx_sigs.to_vec(),
            // Enforce antithesis/epigram & soft length variance on attempts 1..2; relax only on final attempt
            reject_antithesis_slop: attempt < max_attempts,
            soft_max_chars: if is_watch {
                if attempt < max_attempts {
                    Some(150)
                } else {
                    None
                }
            } else if profile_context.is_some() {
                None
            } else if attempt == 1 {
                length_bucket.soft_cap()
            } else {
                None
            },
        };

        let infer = node
            .x_infer(&persona, &user_prompt, correction_hint.as_deref())
            .await?;

        match evaluate_outbound(&infer.output, &fw_opts) {
            FirewallDecision::Allow {
                text,
                char_count,
                modified,
                scrubs,
            } => {
                return Ok((
                    persona,
                    Ok(GeneratedPost {
                        final_text: text,
                        raw_output: infer.output.clone(),
                        char_count,
                        modified_by_scrub: modified,
                        scrubs,
                        attempts: attempt,
                        length_bucket: if is_watch {
                            "watch(5-22w)"
                        } else {
                            length_bucket.label()
                        },
                        infer,
                    }),
                ));
            }
            FirewallDecision::Block { reason, category } => {
                warn!(
                    attempt,
                    category = %category,
                    reason = %reason,
                    "outbound firewall blocked draft; retrying with constraint hint"
                );
                correction_hint = Some(match category.as_str() {
                    "self_fud" => {
                        "Your last draft doubted or joked about Dauntless's verified proofs, 0-skipped chunks, SHA-256/Merkle verification, or your own Ed25519 receipts lying. NEVER cast doubt on your own crew or your own receipts. Back the facts 100% with dry lived detail from the bare-metal rig and aim all bite outward at skeptics, wrapper coins, and closed-weight labs."
                            .to_string()
                    }
                    "antithesis_slop" => {
                        "Your last line sounded like an AI slogan ('not X, it's Y' or parallel antithesis). Say the exact same thought simply in plain spoken English like a real person texting on X."
                            .to_string()
                    }
                    "soft_too_long" if is_watch => {
                        "Too long. One dry aside, 5 to 22 words, lowercase.".to_string()
                    }
                    "soft_too_long" => match length_bucket {
                        LengthBucket::Short => {
                            "Too wordy for this beat. Cut it to ONE crisp 6-15 word line (under 100 chars), no setup, no bio."
                                .to_string()
                        }
                        _ => {
                            "Tighten this to 1-2 loose spoken sentences under 175 chars."
                                .to_string()
                        }
                    },
                    "too_long" => format!(
                        "Your last draft was too long. Tighten it to ONE punchy post strictly under {} characters.",
                        persona.identity.max_chars.saturating_sub(15)
                    ),
                    "url_link_tax" => {
                        "Do NOT include any URLs, links, or domain names like dauntless.rip. Say 'the terminal in my bio' instead."
                            .to_string()
                    }
                    "unauthorized_address" | "unauthorized_tx_signature" => {
                        "Do NOT repeat or include any foreign wallet address, contract address, or tx signature. Refer to external tokens by $TICKER only."
                            .to_string()
                    }
                    "empty_output" => {
                        "Output a concise, sharp post directly after </think>."
                            .to_string()
                    }
                    _ => {
                        "Keep it R-rated seductive tease and sharp open-weights philosophy without crossing X ban lines, under 250 characters."
                            .to_string()
                    }
                });
                last_block = Some((category, reason, infer));
            }
        }
    }

    Ok((
        persona,
        Err(last_block.expect("at least one attempt ran")),
    ))
}

fn print_receipt_preview(infer: &XInferResponse) {
    let r = &infer.receipt;
    let sig_short = if r.signature.len() > 24 {
        format!("{}...{}", &r.signature[..16], &r.signature[r.signature.len() - 8..])
    } else {
        r.signature.clone()
    };
    println!("  [Ed25519 Receipt // VERIFIED LOCALLY]");
    println!("    manifest_pda   : {}", r.manifest_pda);
    println!("    node_pubkey    : {}", r.node_pubkey);
    println!("    slot           : {}", r.slot);
    println!("    thinking_sha256: {}", r.thinking_sha256);
    println!("    output_sha256  : {}", r.output_sha256);
    println!("    seed           : {}", r.seed);
    println!("    signature      : {sig_short}");
}

async fn cmd_auth(env_path: &Path, tokens_path: &Path, callback_url_arg: Option<String>) -> Result<()> {
    let env_cfg = AgentEnvConfig::load(env_path)?;
    let pending_path = tokens_path.with_extension("pkce-pending.json");

    // If --callback-url was provided directly, resume the pending PKCE session saved earlier.
    if let Some(pasted) = callback_url_arg {
        let pkce = PkceSession::load_pending(&pending_path)?;
        let code = parse_callback_url(&pasted, &pkce.state)?;
        let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
        let stored = exchange_code_and_persist(&http, &env_cfg, tokens_path, &code, &pkce.code_verifier).await?;
        let _ = std::fs::remove_file(&pending_path);
        println!("SUCCESS // OAuth 2.0 PKCE authentication verified & saved (chmod 600)");
        println!("  handle     : @{}", stored.username);
        println!("  user_id    : {}", stored.user_id);
        println!("  scope      : {}", stored.scope);
        println!("  expires_at : {} (unix epoch)", stored.expires_at);
        println!("  token_file : {}", tokens_path.display());
        return Ok(());
    }

    let pkce = PkceSession::generate();
    pkce.save_pending(&pending_path)?;
    let auth_url = pkce.authorize_url(&env_cfg.x_oauth2_client_id, &env_cfg.x_oauth2_redirect_uri)?;

    println!("========================================================================");
    println!("DAUNTLESS X AGENT // OAUTH 2.0 PKCE S256 AUTHENTICATION (@{})", env_cfg.x_handle);
    println!("========================================================================");
    println!();
    println!("1. Open this 1-time URL in your browser (logged in as @{}):", env_cfg.x_handle);
    println!();
    println!("{auth_url}");
    println!();
    println!("2. After approving, your browser will redirect to:");
    println!("{}?state=...&code=...", env_cfg.x_oauth2_redirect_uri);
    println!("3. Copy the FULL redirected URL from your browser address bar and paste it below");
    println!("   (or run: ./target/release/dauntless-x-agent auth --callback-url \"<PASTE_URL>\"):");
    println!();

    print!("Redirected callback URL> ");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().lock().read_line(&mut line)?;
    if n == 0 || line.trim().is_empty() {
        println!("\n[PKCE state saved atomically (chmod 600). Complete login with: ./target/release/dauntless-x-agent auth --callback-url \"<REDIRECTED_URL>\"]");
        return Ok(());
    }

    let code = parse_callback_url(&line, &pkce.state)?;
    let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let stored = exchange_code_and_persist(&http, &env_cfg, tokens_path, &code, &pkce.code_verifier).await?;
    let _ = std::fs::remove_file(&pending_path);

    println!();
    println!("SUCCESS // OAuth 2.0 PKCE authentication verified & saved (chmod 600)");
    println!("  handle     : @{}", stored.username);
    println!("  user_id    : {}", stored.user_id);
    println!("  scope      : {}", stored.scope);
    println!("  expires_at : {} (unix epoch)", stored.expires_at);
    println!("  token_file : {}", tokens_path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_repl(
    node_url: &str,
    persona_path: &Path,
    env_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    initial_mode: String,
    mut strip_urls: bool,
    mut show_thinking: bool,
    with_intel: bool,
) -> Result<()> {
    let (handle, internal_token) = AgentEnvConfig::load_local_only(env_path)?;
    let lucy_pubkey = load_lucy_pubkey_b58(wallet_path)?;
    let node = NodeClient::new(node_url.to_string(), internal_token)?;
    let intel = WorldIntelCache::new(rpc_url.to_string(), lucy_pubkey.clone(), None, None)?;
    let mut intel_briefing: Option<String> = if with_intel {
        let snap = intel.refresh_now().await?;
        Some(snap.format_untrusted_briefing())
    } else {
        None
    };

    let mut mode = if initial_mode == "timeline" {
        "timeline".to_string()
    } else {
        "reply".to_string()
    };

    let persona = PersonaConfig::load_hot(persona_path)?;
    println!("========================================================================");
    println!(
        "LUCY (@{handle}) AUDITION REPL // hot-reloading {}",
        persona_path.display()
    );
    println!(
        "Node: {node_url} | Wallet: {lucy_pubkey} | Mode: {mode} | strip_urls: {strip_urls} | max_chars: {}",
        persona.identity.max_chars
    );
    println!("Commands: /mode reply|timeline | /intel | /think | /urls | /quit");
    println!("========================================================================");

    let stdin = io::stdin();
    loop {
        print!("\n[{mode}] mention/topic> ");
        io::stdout().flush()?;
        let mut line = String::new();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/quit" | "/exit" => break,
            "/think" => {
                show_thinking = !show_thinking;
                println!("show_thinking = {show_thinking}");
                continue;
            }
            "/urls" => {
                strip_urls = !strip_urls;
                println!("strip_urls = {strip_urls}");
                continue;
            }
            "/intel" => {
                match intel.refresh_now().await {
                    Ok(snap) => {
                        let b = snap.format_untrusted_briefing();
                        println!("{b}");
                        intel_briefing = Some(b);
                    }
                    Err(e) => println!("[intel error]: {e}"),
                }
                continue;
            }
            "/mode reply" => {
                mode = "reply".into();
                println!("mode = reply");
                continue;
            }
            "/mode timeline" => {
                mode = "timeline".into();
                println!("mode = timeline");
                continue;
            }
            _ => {}
        }

        let audit_note = if mode == "reply" {
            intel
                .inspect_mention_for_solana_address(input)
                .await
                .map(|v| v.format_prompt_note())
        } else {
            None
        };

        match generate_firewalled_post(
            &node,
            persona_path,
            &mode,
            Some("audition_user"),
            input,
            None,
            intel_briefing.as_deref(),
            audit_note.as_deref(),
            None,
            strip_urls,
            Some(&lucy_pubkey),
            &[],
        )
        .await
        {
            Ok((reloaded, Ok(gen))) => {
                if show_thinking && !gen.infer.thinking.is_empty() {
                    println!("\n  [<think>]:\n  {}", gen.infer.thinking);
                }
                println!("\nLUCY (@{}):", reloaded.identity.handle);
                println!("  {}", gen.final_text);
                println!(
                    "  [Firewall: ALLOW | chars: {}/{} | attempts: {} | scrubbed: {:?}]",
                    gen.char_count, reloaded.identity.max_chars, gen.attempts, gen.scrubs
                );
                print_receipt_preview(&gen.infer);
            }
            Ok((_reloaded, Err((cat, reason, infer)))) => {
                println!("\n  [Firewall: BLOCK ({cat})]: {reason}");
                println!("  [Raw model output]: {}", infer.output);
                print_receipt_preview(&infer);
            }
            Err(e) => {
                println!("\n  [ERROR]: {e}");
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
async fn cmd_dry_run(
    node_url: &str,
    persona_path: &Path,
    env_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    mentions: Vec<String>,
    author: String,
    parent_author: Option<String>,
    parent_text: Option<String>,
    scraper_env_path: &Path,
    topics: Vec<String>,
    with_intel: bool,
    strip_urls: bool,
    as_json: bool,
) -> Result<()> {
    let (self_handle, internal_token) = AgentEnvConfig::load_local_only(env_path)?;
    let lucy_pubkey = load_lucy_pubkey_b58(wallet_path)?;
    let node = NodeClient::new(node_url.to_string(), internal_token)?;
    let intel = WorldIntelCache::new(rpc_url.to_string(), lucy_pubkey.clone(), None, None)?;
    let dry_state = AgentStateStore::open(Path::new(":memory:"))?;
    let profile_reader = match ScraperEnvConfig::load_optional(scraper_env_path)? {
        Some(cfg) => Some(ProfileReader::new(cfg)?),
        None => None,
    };

    let intel_briefing = if with_intel {
        let snap = intel.refresh_now().await?;
        let b = snap.format_untrusted_briefing();
        if !as_json {
            println!("=== LIVE WORLD INTEL CORTEX SNAPSHOT ===");
            println!("{b}");
        }
        Some(b)
    } else {
        None
    };

    if mentions.is_empty() && topics.is_empty() {
        bail!("pass at least one --mention \"...\" or --topic \"...\" to dry-run");
    }

    let mut json_results = Vec::new();
    let mut idx = 0usize;

    for m in &mentions {
        idx += 1;
        let combined_for_audit = match parent_text.as_deref() {
            Some(pt) => format!("{m} {pt}"),
            None => m.clone(),
        };
        let audit_note = intel
            .inspect_mention_for_solana_address(&combined_for_audit)
            .await
            .map(|v| v.format_prompt_note());

        let parent_ctx = match (parent_author.as_deref(), parent_text.as_deref()) {
            (Some(pa), Some(pt)) => Some((pa, pt)),
            (None, Some(pt)) => Some(("unknown", pt)),
            _ => None,
        };

        let mut profile_meta: Option<(String, usize, bool)> = None;
        let profile_context = if detect_deep_read_intent(m) {
            if let Some(ref reader) = profile_reader {
                if let Some(target) = resolve_deep_read_target(
                    m,
                    &author,
                    parent_author.as_deref(),
                    &self_handle,
                ) {
                    let persona_preview = PersonaConfig::load_hot(persona_path)?;
                    match reader
                        .fetch_or_cached(&dry_state, &target, unix_now_secs())
                        .await
                    {
                        Ok(Some(fetched)) => {
                            let n = fetched.snapshot.tweets.len();
                            let tl = fetched
                                .snapshot
                                .format_untrusted_timeline(&persona_preview.firewall.allowed_addresses);
                            profile_meta = Some((fetched.snapshot.profile.handle.clone(), n, fetched.from_cache));
                            Some(tl)
                        }
                        Ok(None) => None,
                        Err(e) => {
                            warn!(target = %target, error = %e, "dry-run deep profile read failed");
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let (persona, outcome) = generate_firewalled_post(
            &node,
            persona_path,
            "reply",
            Some(&author),
            m,
            parent_ctx,
            intel_briefing.as_deref(),
            audit_note.as_deref(),
            profile_context.as_deref(),
            strip_urls,
            Some(&lucy_pubkey),
            &[],
        )
        .await?;

        match outcome {
            Ok(gen) => {
                if as_json {
                    json_results.push(json!({
                        "index": idx,
                        "kind": "reply",
                        "prompt": m,
                        "decision": "allow",
                        "reply": gen.final_text,
                        "raw_output": gen.raw_output,
                        "char_count": gen.char_count,
                        "max_chars": persona.identity.max_chars,
                        "attempts": gen.attempts,
                        "scrubs": gen.scrubs,
                        "tools_disabled": gen.infer.tools_disabled,
                        "lane": gen.infer.lane,
                        "receipt": gen.infer.receipt,
                    }));
                } else {
                    println!("------------------------------------------------------------------------");
                    println!("DRY-RUN #{idx} [REPLY] @{author}: {m}");
                    if audit_note.is_some() {
                        println!("  [Read-Only On-Chain Rug Inspector attached]");
                    }
                    if let Some((ref target_h, tweet_n, cached)) = profile_meta {
                        println!("  [100-Tweet Deep Profile Reader attached: @{target_h} ({tweet_n} posts, cached={cached})]");
                    }
                    println!("LUCY ({}/{} chars, target={}, attempts={}, scrubs={:?}):", gen.char_count, persona.identity.max_chars, gen.length_bucket, gen.attempts, gen.scrubs);
                    println!("  {}", gen.final_text);
                    println!("  [Firewall: ALLOW | tools_disabled={} | lane={}]", gen.infer.tools_disabled, gen.infer.lane);
                    print_receipt_preview(&gen.infer);
                }
            }
            Err((cat, reason, infer)) => {
                if as_json {
                    json_results.push(json!({
                        "index": idx,
                        "kind": "reply",
                        "prompt": m,
                        "decision": "block",
                        "category": cat,
                        "reason": reason,
                        "raw_output": infer.output,
                        "receipt": infer.receipt,
                    }));
                } else {
                    println!("------------------------------------------------------------------------");
                    println!("DRY-RUN #{idx} [REPLY] @{author}: {m}");
                    println!("  [Firewall: BLOCK ({cat})]: {reason}");
                    println!("  Raw output: {}", infer.output);
                    print_receipt_preview(&infer);
                }
            }
        }
    }

    for t in &topics {
        idx += 1;
        let (persona, outcome) = generate_firewalled_post(
            &node,
            persona_path,
            "timeline",
            None,
            t,
            None,
            intel_briefing.as_deref(),
            None,
            None,
            strip_urls,
            Some(&lucy_pubkey),
            &[],
        )
        .await?;

        match outcome {
            Ok(gen) => {
                if as_json {
                    json_results.push(json!({
                        "index": idx,
                        "kind": "timeline",
                        "topic": t,
                        "decision": "allow",
                        "post": gen.final_text,
                        "raw_output": gen.raw_output,
                        "char_count": gen.char_count,
                        "max_chars": persona.identity.max_chars,
                        "attempts": gen.attempts,
                        "scrubs": gen.scrubs,
                        "receipt": gen.infer.receipt,
                    }));
                } else {
                    println!("------------------------------------------------------------------------");
                    println!("DRY-RUN #{idx} [TIMELINE] Topic: {t}");
                    println!("LUCY ({}/{} chars, target={}, attempts={}, scrubs={:?}):", gen.char_count, persona.identity.max_chars, gen.length_bucket, gen.attempts, gen.scrubs);
                    println!("  {}", gen.final_text);
                    println!("  [Firewall: ALLOW | tools_disabled={} | lane={}]", gen.infer.tools_disabled, gen.infer.lane);
                    print_receipt_preview(&gen.infer);
                }
            }
            Err((cat, reason, infer)) => {
                if as_json {
                    json_results.push(json!({
                        "index": idx,
                        "kind": "timeline",
                        "topic": t,
                        "decision": "block",
                        "category": cat,
                        "reason": reason,
                        "raw_output": infer.output,
                        "receipt": infer.receipt,
                    }));
                } else {
                    println!("------------------------------------------------------------------------");
                    println!("DRY-RUN #{idx} [TIMELINE] Topic: {t}");
                    println!("  [Firewall: BLOCK ({cat})]: {reason}");
                    println!("  Raw output: {}", infer.output);
                    print_receipt_preview(&infer);
                }
            }
        }
    }

    if as_json {
        println!("{}", serde_json::to_string_pretty(&json_results)?);
    }
    Ok(())
}

async fn post_with_auto_refresh(
    tokens: &TokenManager,
    x_api: &XApiClient,
    text: &str,
    in_reply_to: Option<&str>,
) -> std::result::Result<dauntless_x_agent::x_api::CreatedTweet, XApiError> {
    let tok = tokens
        .get_valid_tokens(false)
        .await
        .map_err(XApiError::Transport)?;
    match x_api.post_tweet(&tok.access_token, text, in_reply_to).await {
        Ok(created) => Ok(created),
        Err(XApiError::Unauthorized401(_)) => {
            warn!("received HTTP 401 from X API; forcing one OAuth2 refresh_token rotation");
            let refreshed = tokens
                .get_valid_tokens(true)
                .await
                .map_err(XApiError::Transport)?;
            x_api
                .post_tweet(&refreshed.access_token, text, in_reply_to)
                .await
        }
        Err(e) => Err(e),
    }
}

#[allow(clippy::too_many_arguments)]
async fn cmd_post_once(
    node_url: &str,
    persona_path: &Path,
    env_path: &Path,
    tokens_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    topic_or_raw_text: String,
    raw: bool,
    in_reply_to: Option<String>,
    with_intel: bool,
    strip_urls: bool,
) -> Result<()> {
    let env_cfg = AgentEnvConfig::load(env_path)?;
    let lucy_pubkey = load_lucy_pubkey_b58(wallet_path)?;
    let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let token_mgr = TokenManager::new(http.clone(), env_cfg.clone(), tokens_path.to_path_buf());
    let x_api = XApiClient::new(http);
    let node = NodeClient::new(node_url.to_string(), env_cfg.dauntless_x_internal_token.clone())?;

    if raw {
        let persona = PersonaConfig::load_hot(persona_path)?;
        let mut allowed = persona.firewall.allowed_addresses;
        if !allowed.iter().any(|a| a == &lucy_pubkey) {
            allowed.push(lucy_pubkey);
        }
        let fw_opts = FirewallOptions {
            self_handle: persona.identity.handle,
            reply_target_handle: None,
            max_chars: persona.identity.max_chars,
            strip_urls,
            allowed_addresses: allowed,
            verified_own_tx_signatures: vec![],
            reject_antithesis_slop: false,
            soft_max_chars: None,
        };
        let clean_text = match evaluate_outbound(&topic_or_raw_text, &fw_opts) {
            FirewallDecision::Allow { text, .. } => text,
            FirewallDecision::Block { category, reason } => {
                bail!("raw post blocked by outbound firewall ({category}): {reason}");
            }
        };
        let created = post_with_auto_refresh(&token_mgr, &x_api, &clean_text, in_reply_to.as_deref())
            .await
            .map_err(|e| anyhow!("{e}"))?;
        println!("POSTED RAW TWEET id={} text={}", created.id, created.text);
        return Ok(());
    }

    let intel_briefing = if with_intel {
        let intel = WorldIntelCache::new(
            rpc_url.to_string(),
            lucy_pubkey.clone(),
            env_cfg.brave_search_api_key.clone(),
            None,
        )?;
        intel
            .refresh_now()
            .await
            .ok()
            .map(|s| s.format_untrusted_briefing())
    } else {
        None
    };

    let kind = if in_reply_to.is_some() {
        "reply"
    } else {
        "timeline"
    };
    let (_persona, outcome) = generate_firewalled_post(
        &node,
        persona_path,
        kind,
        None,
        &topic_or_raw_text,
        None,
        intel_briefing.as_deref(),
        None,
        None,
        strip_urls,
        Some(&lucy_pubkey),
        &[],
    )
    .await?;

    let gen = match outcome {
        Ok(g) => g,
        Err((cat, reason, _)) => {
            bail!("generated post blocked by outbound firewall ({cat}): {reason}");
        }
    };

    let created = post_with_auto_refresh(&token_mgr, &x_api, &gen.final_text, in_reply_to.as_deref())
        .await
        .map_err(|e| anyhow!("{e}"))?;

    let raw_out_opt = if gen.modified_by_scrub {
        Some(gen.raw_output.as_str())
    } else {
        None
    };
    node.store_x_receipt(
        &created.id,
        unix_now_secs(),
        &gen.final_text,
        raw_out_opt,
        &gen.infer.receipt,
    )
    .await?;

    println!("POSTED & RECEIPT PERSISTED");
    println!("  tweet_id : {}", created.id);
    println!("  url      : https://x.com/{}/status/{}", env_cfg.x_handle, created.id);
    println!("  verify   : https://dauntless.rip/verify?tweet_id={}", created.id);
    println!("  text     : {}", gen.final_text);
    print_receipt_preview(&gen.infer);
    Ok(())
}

/// Runs ONE isolated Sovereign Purse decision cycle (strictly `ManualCli` or `AutonomousTimer` —
/// NEVER callable from X mentions).
#[allow(clippy::too_many_arguments)]
async fn run_isolated_purse_step(
    origin: PurseCallOrigin,
    requested_mode: WalletMode,
    node: &NodeClient,
    persona_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    intel_cache: &WorldIntelCache,
    snap: &WorldIntelSnapshot,
    state: &AgentStateStore,
) -> Result<(WalletMode, PurseAction, String, Option<String>, XInferResponse)> {
    let keypair = load_or_create_lucy_keypair(wallet_path)?;
    let policy = PursePolicy::default();
    let now = unix_now_secs();
    let trades_24h = state.trades_in_last_24h(now)?;

    let effective_prompt_mode =
        if requested_mode == WalletMode::Live && snap.wallet.sol_balance <= 0.0001 {
            WalletMode::DryRun
        } else {
            requested_mode
        };

    let persona = PersonaConfig::load_hot(persona_path)?;
    let prompt = build_purse_decision_prompt(snap, &policy, trades_24h, effective_prompt_mode);
    let infer = node.x_infer(&persona, &prompt, None).await?;

    let action = match parse_purse_action_json(&infer.output) {
        Ok(a) => a,
        Err(e) => {
            warn!(error = %e, "failed to parse Lucy purse JSON; defaulting safely to HOLD");
            PurseAction::Hold {
                rationale: infer.output.chars().take(220).collect(),
            }
        }
    };

    let (eff_mode, status, tx_sig, amount_usd, token_symbol) = execute_verified_purse_action(
        origin,
        requested_mode,
        &action,
        intel_cache,
        snap,
        trades_24h,
        &policy,
        &keypair,
        rpc_url,
    )
    .await?;

    let entry_id = make_ledger_entry_id();
    let mode_str = match eff_mode {
        WalletMode::DryRun => "dry-run",
        WalletMode::Live => "live",
    };

    state.record_purse_trade(
        &entry_id,
        action.kind_name(),
        tx_sig.as_deref(),
        amount_usd,
        mode_str,
        now,
    )?;

    let thinking_summary: String = infer.thinking.chars().take(400).collect();
    let ledger_payload = json!({
        "id": entry_id,
        "created_at": now,
        "wallet_pubkey": keypair.pubkey().to_string(),
        "mode": mode_str,
        "action": action.kind_name(),
        "amount_usd": amount_usd,
        "token_symbol": token_symbol,
        "tx_signature": tx_sig,
        "status": status,
        "thinking_summary": thinking_summary,
        "output_text": action.rationale(),
        "raw_output": infer.output,
        "wallet_sol": snap.wallet.sol_balance,
        "wallet_usdc": snap.wallet.usdc_balance,
        "wallet_dauntless": snap.wallet.dauntless_balance,
        "wallet_total_usd": snap.wallet.total_estimated_usd,
        "sol_price_usd": snap.sol_price_usd,
        "receipt": infer.receipt,
    });

    if let Err(e) = node.record_lucy_ledger(&ledger_payload).await {
        warn!(error = %e, "failed to push lucy-ledger entry to local dauntless-node");
    }

    Ok((eff_mode, action, status, tx_sig, infer))
}

#[allow(clippy::too_many_arguments)]
async fn cmd_purse_step(
    node_url: &str,
    persona_path: &Path,
    env_path: &Path,
    tokens_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    state_db: &Path,
    requested_mode: WalletMode,
    post_update: bool,
) -> Result<()> {
    let (_handle, internal_token) = AgentEnvConfig::load_local_only(env_path)?;
    let lucy_pubkey = load_lucy_pubkey_b58(wallet_path)?;
    let node = NodeClient::new(node_url.to_string(), internal_token)?;
    let state = AgentStateStore::open(state_db)?;
    let intel = WorldIntelCache::new(rpc_url.to_string(), lucy_pubkey.clone(), None, None)?;
    let snap = intel.refresh_now().await?;

    println!("========================================================================");
    println!("LUCY SOVEREIGN PURSE STEP // WALLET: {lucy_pubkey}");
    println!(
        "Balances: {:.4} SOL (${:.2}) | {:.2} USDC | {:.0} $DAUNTLESS | Total Est: ${:.2}",
        snap.wallet.sol_balance,
        snap.wallet.sol_usd_value,
        snap.wallet.usdc_balance,
        snap.wallet.dauntless_balance,
        snap.wallet.total_estimated_usd
    );
    println!("========================================================================");

    let (eff_mode, action, status, tx_sig, infer) = run_isolated_purse_step(
        PurseCallOrigin::ManualCli,
        requested_mode,
        &node,
        persona_path,
        wallet_path,
        rpc_url,
        &intel,
        &snap,
        &state,
    )
    .await?;

    println!("Mode     : {eff_mode:?}");
    println!("Action   : {}", action.kind_name());
    println!("Status   : {status}");
    if let Some(ref sig) = tx_sig {
        println!("Tx Sig   : {sig}");
        println!("Solscan  : https://solscan.io/tx/{sig}");
    }
    println!("Rationale: {}", action.rationale());
    print_receipt_preview(&infer);

    if post_update && eff_mode == WalletMode::Live {
        if let Some(ref sig) = tx_sig {
            let env_cfg = AgentEnvConfig::load(env_path)?;
            let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
            let token_mgr = TokenManager::new(http.clone(), env_cfg, tokens_path.to_path_buf());
            let x_api = XApiClient::new(http);
            let topic = format!(
                "You just executed autonomous purse action {} ({}) on Solana Mainnet. Rationale: {}. Verified tx sig: {}",
                action.kind_name(),
                status,
                action.rationale(),
                sig
            );
            let (_p, out) = generate_firewalled_post(
                &node,
                persona_path,
                "timeline",
                None,
                &topic,
                None,
                Some(&snap.format_untrusted_briefing()),
                None,
                None,
                true,
                Some(&lucy_pubkey),
                std::slice::from_ref(sig),
            )
            .await?;
            if let Ok(gen) = out {
                if let Ok(created) =
                    post_with_auto_refresh(&token_mgr, &x_api, &gen.final_text, None).await
                {
                    let raw_opt = if gen.modified_by_scrub {
                        Some(gen.raw_output.as_str())
                    } else {
                        None
                    };
                    let _ = node
                        .store_x_receipt(
                            &created.id,
                            unix_now_secs(),
                            &gen.final_text,
                            raw_opt,
                            &gen.infer.receipt,
                        )
                        .await;
                    println!("Posted live purse update tweet id={}", created.id);
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
struct WatchOpts {
    session_env: PathBuf,
    mode_a: bool,
    mode_a_python: PathBuf,
    mode_a_script: PathBuf,
}

/// Resolves WATCH_HANDLES user ids from the state kv cache, else `GET /2/users/by`.
async fn resolve_watch_ids(
    x_api: &XApiClient,
    token_mgr: &TokenManager,
    state: &AgentStateStore,
    handles: &[String],
) -> Vec<(String, String)> {
    let mut resolved: Vec<(String, String)> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for h in handles {
        match state.get_watch_user_id(h) {
            Ok(Some(id)) => resolved.push((h.clone(), id)),
            _ => missing.push(h.clone()),
        }
    }
    if missing.is_empty() {
        return resolved;
    }
    let tok = match token_mgr.get_valid_tokens(false).await {
        Ok(t) => t,
        Err(e) => {
            warn!(error = %e, "cannot resolve WATCH_HANDLES ids (token load failed)");
            return resolved;
        }
    };
    match x_api.lookup_user_ids(&tok.access_token, &missing).await {
        Ok(pairs) => {
            for h in &missing {
                if let Some((_, id)) = pairs.iter().find(|(u, _)| u.eq_ignore_ascii_case(h)) {
                    let _ = state.set_watch_user_id(h, id);
                    resolved.push((h.clone(), id.clone()));
                } else {
                    warn!(handle = %h, "WATCH_HANDLES entry not found on X");
                }
            }
        }
        Err(e) => warn!(error = %e, "WATCH_HANDLES id lookup failed; will retry next poll"),
    }
    resolved
}

async fn cmd_watch_check(env_path: &Path, tokens_path: &Path, session_env: &Path) -> Result<()> {
    let env_cfg = AgentEnvConfig::load(env_path)?;
    let handles = load_watch_handles(session_env);
    if handles.is_empty() {
        bail!("WATCH_HANDLES is empty (checked env and {})", session_env.display());
    }
    let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let token_mgr = TokenManager::new(http.clone(), env_cfg, tokens_path.to_path_buf());
    let x_api = XApiClient::new(http);
    let tok = token_mgr.get_valid_tokens(false).await?;
    println!("self: @{} ({})", tok.username, tok.user_id);
    let pairs = x_api
        .lookup_user_ids(&tok.access_token, &handles)
        .await
        .map_err(|e| anyhow!("{e}"))?;
    for h in &handles {
        let Some((uname, uid)) = pairs.iter().find(|(u, _)| u.eq_ignore_ascii_case(h)) else {
            println!("@{h}: NOT FOUND");
            continue;
        };
        println!("@{uname} ({uid})");
        let page = x_api
            .fetch_user_tweets(&tok.access_token, uid, None, 5, &tok.username)
            .await
            .map_err(|e| anyhow!("{e}"))?;
        for t in page.tweets.iter().rev() {
            let preview: String = t.text.chars().take(80).collect::<String>().replace('\n', " ");
            println!(
                "  {} {} conv={} parent={} | {}",
                t.id,
                if t.mentions_self { "TAGGED  " } else { "untagged" },
                t.conversation_id.as_deref().unwrap_or("-"),
                if t.parent_text.is_some() { "yes" } else { "no" },
                preview
            );
        }
    }
    Ok(())
}

async fn cmd_live(
    node_url: &str,
    persona_path: &Path,
    env_path: &Path,
    tokens_path: &Path,
    wallet_path: &Path,
    rpc_url: &str,
    state_db: &Path,
    poll_secs: u64,
    wallet_mode: WalletMode,
    strip_urls: bool,
    watch: &WatchOpts,
    scraper_env_path: &Path,
) -> Result<()> {
    let env_cfg = AgentEnvConfig::load(env_path)?;
    let lucy_pubkey = load_lucy_pubkey_b58(wallet_path)?;
    let http = Client::builder().timeout(Duration::from_secs(30)).build()?;
    let token_mgr = TokenManager::new(http.clone(), env_cfg.clone(), tokens_path.to_path_buf());
    let x_api = XApiClient::new(http);
    let node = NodeClient::new(node_url.to_string(), env_cfg.dauntless_x_internal_token.clone())?;
    let state = AgentStateStore::open(state_db)?;
    let profile_reader = match ScraperEnvConfig::load_optional(scraper_env_path) {
        Ok(Some(cfg)) => match ProfileReader::new(cfg) {
            Ok(r) => {
                info!(provider = %r.provider(), "100-tweet deep profile reader enabled (12h cache, max 12/hr)");
                Some(r)
            }
            Err(e) => {
                warn!(error = %e, "failed to initialize deep profile reader; continuing without it");
                None
            }
        },
        Ok(None) => {
            info!(path = %scraper_env_path.display(), "no x-scraper.env configured; deep profile reader disabled");
            None
        }
        Err(e) => {
            warn!(error = %e, "failed to load x-scraper.env; deep profile reader disabled");
            None
        }
    };

    // Start 12-minute background WorldIntelCache
    let intel = WorldIntelCache::new(
        rpc_url.to_string(),
        lucy_pubkey.clone(),
        env_cfg.brave_search_api_key.clone(),
        None,
    )?;
    if let Err(e) = intel.refresh_now().await {
        warn!(error = %e, "initial WorldIntelCache refresh failed; background loop will retry");
    }
    intel.spawn_background_refresh();

    // Ensure initial OAuth2 token load works (and refresh if < 20m remain)
    let boot_tokens = token_mgr.get_valid_tokens(false).await?;
    let self_user_id = boot_tokens.user_id.clone();
    let self_username = boot_tokens.username.clone();

    if state.next_timeline_due_at()?.is_none() {
        let interval = rand::thread_rng()
            .gen_range(TIMELINE_MIN_INTERVAL_SECS..=TIMELINE_MAX_INTERVAL_SECS);
        let due = state.schedule_next_timeline(unix_now_secs(), interval)?;
        info!(next_timeline_due_at = due, "scheduled initial autonomous timeline post");
    }
    if state.next_purse_due_at()?.is_none() {
        let due = state.schedule_next_purse(unix_now_secs())?;
        info!(next_purse_due_at = due, "scheduled initial isolated 3h autonomous purse step");
    }

    info!(
        handle = %self_username,
        user_id = %self_user_id,
        lucy_wallet = %lucy_pubkey,
        wallet_mode = ?wallet_mode,
        poll_secs,
        strip_urls,
        persona = %persona_path.display(),
        "dauntless-x-agent live loop started (mention-airgapped purse, zero auto-like/follow/quote)"
    );

    let watch_handles = load_watch_handles(&watch.session_env);
    info!(
        watch_handles = ?watch_handles,
        count = watch_handles.len(),
        mode_a = watch.mode_a,
        "watch_handles poller configured (150s poll, 45-150s jitter, 3m self-thread cooldown)"
    );
    let mut watch_ids: Vec<(String, String)> = Vec::new();
    let mut watch_queue = WatchQueue::default();
    let mut next_watch_poll_at: i64 = 0;
    let mut next_mentions_poll_at: i64 = 0;

    let mut paused_until_epoch: Option<i64> = None;

    loop {
        let now = unix_now_secs();
        if let Some(until) = paused_until_epoch {
            if now < until {
                let wait = (until - now).min(poll_secs as i64).max(5) as u64;
                warn!(pause_remaining_secs = until - now, "X agent paused due to 402/429 guard");
                tokio::time::sleep(Duration::from_secs(wait)).await;
                continue;
            }
            paused_until_epoch = None;
        }

        let snap = intel.snapshot().await;
        let briefing = snap.format_untrusted_briefing();
        let own_sigs = state.recent_verified_own_tx_sigs(20).unwrap_or_default();

        if now >= next_mentions_poll_at {
            next_mentions_poll_at = now + poll_secs as i64;
            // 1. Poll mentions with auto-refreshing OAuth2 token (STRICT MENTION AIRGAP: never touches purse.rs!)
            let since_id = state.get_since_id()?;
            let valid_tok = match token_mgr.get_valid_tokens(false).await {
                Ok(t) => t,
                Err(e) => {
                    error!(error = %e, "failed to load/refresh OAuth2 token; retrying next cycle");
                    tokio::time::sleep(Duration::from_secs(poll_secs)).await;
                    continue;
                }
            };

            let mentions_res = match x_api
                .fetch_mentions(&valid_tok.access_token, &self_user_id, since_id.as_deref())
                .await
            {
                Ok(page) => Ok(page),
                Err(XApiError::Unauthorized401(_)) => {
                    warn!("HTTP 401 on mentions poll; forcing one refresh_token rotation");
                    match token_mgr.get_valid_tokens(true).await {
                        Ok(t2) => {
                            x_api
                                .fetch_mentions(&t2.access_token, &self_user_id, since_id.as_deref())
                                .await
                        }
                        Err(e) => Err(XApiError::Transport(e)),
                    }
                }
                Err(e) => Err(e),
            };

            match mentions_res {
                Ok(page) => {
                    if let Some(newest) = page.newest_id.as_deref() {
                        if let Err(e) = state.set_since_id(newest) {
                            error!(error = %e, "failed to persist since_id");
                        }
                    }

                    for m in page.mentions {
                        if m.author_id == self_user_id
                            || m.author_username.eq_ignore_ascii_case(&self_username)
                        {
                            continue;
                        }
                        // WATCH_HANDLES posts belong to the watch poller (step 1b).
                        if watch_handles
                            .iter()
                            .any(|h| h.eq_ignore_ascii_case(&m.author_username))
                        {
                            continue;
                        }
                        if state.has_handled_mention(&m.id).unwrap_or(false) {
                            continue;
                        }

                        let ts = unix_now_secs();
                        match state.can_reply_to(&m.author_id, ts) {
                            Ok(Ok(())) => {}
                            Ok(Err(reason)) => {
                                info!(
                                    mention_id = %m.id,
                                    author = %m.author_username,
                                    reason = %reason,
                                    "skipping mention due to rate/cooldown guard"
                                );
                                let _ = state.record_mention_outcome(&m.id, &m.author_id, None, ts);
                                continue;
                            }
                            Err(e) => {
                                error!(error = %e, "state DB error checking rate limit");
                                continue;
                            }
                        }

                        // Read-only on-chain rug inspection if mention OR its parent tweet contains a Solana mint/program
                        let combined_for_audit = match m.parent_text.as_deref() {
                            Some(pt) => format!("{} {}", m.text, pt),
                            None => m.text.clone(),
                        };
                        let audit_note = intel
                            .inspect_mention_for_solana_address(&combined_for_audit)
                            .await
                            .map(|v| v.format_prompt_note());

                        let parent_ctx = match (
                            m.parent_author_username.as_deref(),
                            m.parent_text.as_deref(),
                        ) {
                            (Some(pa), Some(pt)) => Some((pa, pt)),
                            (None, Some(pt)) => Some(("unknown", pt)),
                            _ => None,
                        };

                        let profile_context = if detect_deep_read_intent(&m.text) {
                            if let Some(ref reader) = profile_reader {
                                if let Some(target) = resolve_deep_read_target(
                                    &m.text,
                                    &m.author_username,
                                    m.parent_author_username.as_deref(),
                                    &self_username,
                                ) {
                                    let allowed_addrs = PersonaConfig::load_hot(persona_path)
                                        .map(|p| p.firewall.allowed_addresses)
                                        .unwrap_or_default();
                                    match reader.fetch_or_cached(&state, &target, ts).await {
                                        Ok(Some(fetched)) => {
                                            info!(
                                                mention_id = %m.id,
                                                target = %fetched.snapshot.profile.handle,
                                                tweets = fetched.snapshot.tweets.len(),
                                                cached = fetched.from_cache,
                                                "attached 100-tweet deep profile timeline to mention"
                                            );
                                            Some(fetched.snapshot.format_untrusted_timeline(&allowed_addrs))
                                        }
                                        Ok(None) => None,
                                        Err(e) => {
                                            warn!(
                                                mention_id = %m.id,
                                                target = %target,
                                                error = %e,
                                                "deep profile read failed; falling back to normal reply"
                                            );
                                            None
                                        }
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        match generate_firewalled_post(
                            &node,
                            persona_path,
                            "reply",
                            Some(&m.author_username),
                            &m.text,
                            parent_ctx,
                            Some(&briefing),
                            audit_note.as_deref(),
                            profile_context.as_deref(),
                            strip_urls,
                            Some(&lucy_pubkey),
                            &own_sigs,
                        )
                        .await
                        {
                            Ok((_persona, Ok(gen))) => {
                                match post_with_auto_refresh(
                                    &token_mgr,
                                    &x_api,
                                    &gen.final_text,
                                    Some(&m.id),
                                )
                                .await
                                {
                                    Ok(created) => {
                                        let raw_opt = if gen.modified_by_scrub {
                                            Some(gen.raw_output.as_str())
                                        } else {
                                            None
                                        };
                                        if let Err(e) = node
                                            .store_x_receipt(
                                                &created.id,
                                                unix_now_secs(),
                                                &gen.final_text,
                                                raw_opt,
                                                &gen.infer.receipt,
                                            )
                                            .await
                                        {
                                            error!(error = %e, tweet_id = %created.id, "failed to persist x-receipt");
                                        }
                                        let _ = state.record_mention_outcome(
                                            &m.id,
                                            &m.author_id,
                                            Some(&created.id),
                                            unix_now_secs(),
                                        );
                                        info!(
                                            mention_id = %m.id,
                                            reply_id = %created.id,
                                            author = %m.author_username,
                                            chars = gen.char_count,
                                            "replied to mention and persisted Ed25519 receipt"
                                        );
                                    }
                                    Err(XApiError::PaymentRequired402(body)) => {
                                        error!(body = %body, "HTTP 402 Payment Required — PAUSING IMMEDIATELY (1h)");
                                        paused_until_epoch = Some(unix_now_secs() + 3600);
                                        break;
                                    }
                                    Err(XApiError::RateLimited429 { reset_epoch, body }) => {
                                        let until = reset_epoch
                                            .unwrap_or_else(|| unix_now_secs() + 900)
                                            .max(unix_now_secs() + 60);
                                        warn!(until, body = %body, "HTTP 429 Rate Limited — PAUSING IMMEDIATELY");
                                        paused_until_epoch = Some(until);
                                        break;
                                    }
                                    Err(e) => {
                                        error!(error = %e, mention_id = %m.id, "failed to post reply");
                                    }
                                }
                            }
                            Ok((_persona, Err((cat, reason, _)))) => {
                                warn!(
                                    mention_id = %m.id,
                                    category = %cat,
                                    reason = %reason,
                                    "outbound firewall blocked reply after retries; skipping mention"
                                );
                                let _ = state.record_mention_outcome(&m.id, &m.author_id, None, ts);
                            }
                            Err(e) => {
                                error!(error = %e, mention_id = %m.id, "local x-infer error");
                            }
                        }
                    }
                }
                Err(XApiError::PaymentRequired402(body)) => {
                    error!(body = %body, "HTTP 402 Payment Required on mentions poll — PAUSING IMMEDIATELY (1h)");
                    paused_until_epoch = Some(unix_now_secs() + 3600);
                }
                Err(XApiError::RateLimited429 { reset_epoch, body }) => {
                    let until = reset_epoch
                        .unwrap_or_else(|| unix_now_secs() + 900)
                        .max(unix_now_secs() + 60);
                    warn!(until, body = %body, "HTTP 429 Rate Limited on mentions poll — PAUSING IMMEDIATELY");
                    paused_until_epoch = Some(until);
                }
                Err(e) => {
                    error!(error = %e, "mentions poll failed");
                }
            }
        }

        // 1b. WATCH_HANDLES poller: 150s timeline poll, 45-150s jittered replies,
        //     3m self-thread cooldown; tagged -> API reply, untagged -> Mode A helper.
        if paused_until_epoch.is_none() && !watch_handles.is_empty() {
            let now_w = unix_now_secs();
            if now_w >= next_watch_poll_at {
                next_watch_poll_at = now_w + WATCH_POLL_SECS;
                if watch_ids.len() < watch_handles.len() {
                    watch_ids = resolve_watch_ids(&x_api, &token_mgr, &state, &watch_handles).await;
                }
                for (handle, uid) in watch_ids.clone() {
                    let since = state.get_watched_since_id(&handle).ok().flatten();
                    let max_results = if since.is_none() { 5 } else { 20 };
                    let tok = match token_mgr.get_valid_tokens(false).await {
                        Ok(t) => t,
                        Err(e) => {
                            error!(error = %e, "failed to load OAuth2 token for watch poll");
                            break;
                        }
                    };
                    let page_res = match x_api
                        .fetch_user_tweets(&tok.access_token, &uid, since.as_deref(), max_results, &self_username)
                        .await
                    {
                        Err(XApiError::Unauthorized401(_)) => {
                            warn!("HTTP 401 on watch poll; forcing one refresh_token rotation");
                            match token_mgr.get_valid_tokens(true).await {
                                Ok(t2) => {
                                    x_api
                                        .fetch_user_tweets(&t2.access_token, &uid, since.as_deref(), max_results, &self_username)
                                        .await
                                }
                                Err(e) => Err(XApiError::Transport(e)),
                            }
                        }
                        other => other,
                    };
                    match page_res {
                        Ok(page) => {
                            if since.is_none() {
                                // First boot: seed to the latest tweet and reply to nothing.
                                if let Some(newest) = page.newest_id.as_deref() {
                                    let _ = state.set_watched_since_id(&handle, newest);
                                    info!(handle = %handle, watched_since_id = %newest, "seeded watched_since_id (no replies on first boot)");
                                }
                                continue;
                            }
                            if let Some(newest) = page.newest_id.as_deref() {
                                if let Err(e) = state.set_watched_since_id(&handle, newest) {
                                    error!(error = %e, "failed to persist watched_since_id");
                                }
                            }
                            for t in page.tweets {
                                if t.is_retweet
                                    || t.author_id == self_user_id
                                    || t.author_username.eq_ignore_ascii_case(&self_username)
                                    || state.has_handled_watch(&t.id).unwrap_or(true)
                                    || watch_queue.contains(&t.id)
                                {
                                    continue;
                                }
                                if !eligible_for_watch_reply(&t, &watch_handles, &self_username) {
                                    info!(tweet_id = %t.id, handle = %handle, "skipping untagged reply inside a non-crew thread");
                                    let _ = state.record_watch_outcome(&t.id, &handle, t.conversation_id.as_deref(), None, "skipped", unix_now_secs());
                                    continue;
                                }
                                let delay = jitter_secs(&mut rand::thread_rng());
                                info!(
                                    tweet_id = %t.id,
                                    handle = %handle,
                                    tagged = t.mentions_self,
                                    due_in_secs = delay,
                                    "queued watched post reply"
                                );
                                watch_queue.push(PendingWatchReply {
                                    tagged: t.mentions_self,
                                    tweet: t,
                                    watched_username: handle.clone(),
                                    due_at: unix_now_secs() + delay,
                                });
                            }
                        }
                        Err(XApiError::PaymentRequired402(body)) => {
                            error!(body = %body, "HTTP 402 on watch poll — PAUSING IMMEDIATELY (1h)");
                            paused_until_epoch = Some(unix_now_secs() + 3600);
                            break;
                        }
                        Err(XApiError::RateLimited429 { reset_epoch, body }) => {
                            let until = reset_epoch
                                .unwrap_or_else(|| unix_now_secs() + 900)
                                .max(unix_now_secs() + 60);
                            warn!(until, body = %body, "HTTP 429 on watch poll — PAUSING IMMEDIATELY");
                            paused_until_epoch = Some(until);
                            break;
                        }
                        Err(e) => {
                            error!(error = %e, handle = %handle, "watch poll failed");
                        }
                    }
                }
            }

            if paused_until_epoch.is_none() {
                let mut due_iter = watch_queue.pop_due(unix_now_secs()).into_iter();
                while let Some(item) = due_iter.next() {
                    let t = &item.tweet;
                    let conv = t.conversation_id.as_deref();
                    let ts = unix_now_secs();
                    match state.can_reply_watched(conv, ts) {
                        Ok(Ok(())) => {}
                        Ok(Err(reason)) => {
                            info!(tweet_id = %t.id, handle = %item.watched_username, reason = %reason, "skipping watched post");
                            let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", ts);
                            continue;
                        }
                        Err(e) => {
                            error!(error = %e, "state DB error checking watch guard");
                            continue;
                        }
                    }
                    if !item.tagged && !watch.mode_a {
                        info!(tweet_id = %t.id, "untagged watched post and Mode A disabled; skipping");
                        let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", ts);
                        continue;
                    }
                    let parent_ctx = match (t.parent_author_username.as_deref(), t.parent_text.as_deref()) {
                        (Some(pa), Some(pt)) => Some((pa, pt)),
                        (None, Some(pt)) => Some(("unknown", pt)),
                        _ => None,
                    };
                    let gen = match generate_firewalled_post(
                        &node,
                        persona_path,
                        "watch_reply",
                        Some(&item.watched_username),
                        &t.text,
                        parent_ctx,
                        Some(&briefing),
                        None,
                        None,
                        strip_urls,
                        Some(&lucy_pubkey),
                        &own_sigs,
                    )
                    .await
                    {
                        Ok((_p, Ok(gen))) => gen,
                        Ok((_p, Err((cat, reason, _)))) => {
                            warn!(tweet_id = %t.id, category = %cat, reason = %reason, "firewall blocked watched reply; skipping");
                            let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", unix_now_secs());
                            continue;
                        }
                        Err(e) => {
                            error!(error = %e, tweet_id = %t.id, "local x-infer error on watched reply");
                            continue;
                        }
                    };
                    let raw_opt = if gen.modified_by_scrub {
                        Some(gen.raw_output.as_str())
                    } else {
                        None
                    };

                    if item.tagged {
                        match post_with_auto_refresh(&token_mgr, &x_api, &gen.final_text, Some(&t.id)).await {
                            Ok(created) => {
                                if let Err(e) = node
                                    .store_x_receipt(&created.id, unix_now_secs(), &gen.final_text, raw_opt, &gen.infer.receipt)
                                    .await
                                {
                                    error!(error = %e, tweet_id = %created.id, "failed to persist x-receipt");
                                }
                                let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, Some(&created.id), "api", unix_now_secs());
                                info!(tweet_id = %t.id, reply_id = %created.id, handle = %item.watched_username, chars = gen.char_count, "replied to tagged watched post via API");
                            }
                            Err(XApiError::PaymentRequired402(body)) => {
                                error!(body = %body, tweet_id = %t.id, "HTTP 402 on watched reply — PAUSING (1h); post dropped");
                                paused_until_epoch = Some(unix_now_secs() + 3600);
                                break;
                            }
                            Err(XApiError::RateLimited429 { reset_epoch, body }) => {
                                let until = reset_epoch
                                    .unwrap_or_else(|| unix_now_secs() + 900)
                                    .max(unix_now_secs() + 60);
                                warn!(until, body = %body, tweet_id = %t.id, "HTTP 429 on watched reply — PAUSING; post dropped");
                                paused_until_epoch = Some(until);
                                break;
                            }
                            Err(e) => {
                                error!(error = %e, tweet_id = %t.id, "failed to post watched reply");
                                let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", unix_now_secs());
                            }
                        }
                    } else {
                        let payload = json!({
                            "text": gen.final_text,
                            "created_at": unix_now_secs(),
                            "raw_output": raw_opt,
                            "receipt": gen.infer.receipt,
                        });
                        match run_mode_a(
                            &watch.mode_a_python,
                            &watch.mode_a_script,
                            &t.id,
                            &item.watched_username,
                            &payload,
                            Duration::from_secs(240),
                        )
                        .await
                        {
                            Ok(res) if res.ok => {
                                let rest_id = res.rest_id.unwrap_or_default();
                                let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, Some(&rest_id), "mode_a", unix_now_secs());
                                info!(tweet_id = %t.id, rest_id = %rest_id, receipt_stored = res.receipt_stored, handle = %item.watched_username, chars = gen.char_count, "replied to untagged watched post via Mode A");
                            }
                            Ok(res) => {
                                warn!(tweet_id = %t.id, error = %res.error.unwrap_or_default(), "Mode A reply failed; skipping");
                                let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", unix_now_secs());
                            }
                            Err(e) => {
                                warn!(tweet_id = %t.id, error = %e, "Mode A helper error; skipping");
                                let _ = state.record_watch_outcome(&t.id, &item.watched_username, conv, None, "skipped", unix_now_secs());
                            }
                        }
                    }
                }
                // A 402/429 pause broke out early: keep the remaining items for after the pause.
                for rest in due_iter {
                    watch_queue.push(rest);
                }
            }
        }

        // 2. Scheduled standalone timeline post every 3-4h (only if not paused)
        if paused_until_epoch.is_none() {
            let now2 = unix_now_secs();
            if let Ok(Some(due)) = state.next_timeline_due_at() {
                if now2 >= due {
                    if let Ok(persona) = PersonaConfig::load_hot(persona_path) {
                        if !persona.timeline.topics.is_empty() {
                            let topic_idx = state
                                .next_topic_index(persona.timeline.topics.len())
                                .unwrap_or(0);
                            let topic = persona.timeline.topics[topic_idx].clone();
                            match generate_firewalled_post(
                                &node,
                                persona_path,
                                "timeline",
                                None,
                                &topic,
                                None,
                                Some(&briefing),
                                None,
                                None,
                                strip_urls,
                                Some(&lucy_pubkey),
                                &own_sigs,
                            )
                            .await
                            {
                                Ok((_p, Ok(gen))) => {
                                    match post_with_auto_refresh(
                                        &token_mgr,
                                        &x_api,
                                        &gen.final_text,
                                        None,
                                    )
                                    .await
                                    {
                                        Ok(created) => {
                                            let raw_opt = if gen.modified_by_scrub {
                                                Some(gen.raw_output.as_str())
                                            } else {
                                                None
                                            };
                                            let _ = node
                                                .store_x_receipt(
                                                    &created.id,
                                                    unix_now_secs(),
                                                    &gen.final_text,
                                                    raw_opt,
                                                    &gen.infer.receipt,
                                                )
                                                .await;
                                            info!(
                                                tweet_id = %created.id,
                                                chars = gen.char_count,
                                                "published scheduled timeline post with live world intel"
                                            );
                                        }
                                        Err(XApiError::PaymentRequired402(body)) => {
                                            error!(body = %body, "HTTP 402 on timeline post — PAUSING (1h)");
                                            paused_until_epoch = Some(unix_now_secs() + 3600);
                                        }
                                        Err(XApiError::RateLimited429 { reset_epoch, body }) => {
                                            let until = reset_epoch
                                                .unwrap_or_else(|| unix_now_secs() + 900)
                                                .max(unix_now_secs() + 60);
                                            warn!(until, body = %body, "HTTP 429 on timeline post — PAUSING");
                                            paused_until_epoch = Some(until);
                                        }
                                        Err(e) => {
                                            error!(error = %e, "failed to publish scheduled timeline post");
                                        }
                                    }
                                }
                                Ok((_p, Err((cat, reason, _)))) => {
                                    warn!(category = %cat, reason = %reason, "timeline draft blocked by firewall");
                                }
                                Err(e) => {
                                    error!(error = %e, "local x-infer error during scheduled timeline post");
                                }
                            }
                        }
                    }
                    let interval = rand::thread_rng()
                        .gen_range(TIMELINE_MIN_INTERVAL_SECS..=TIMELINE_MAX_INTERVAL_SECS);
                    let _ = state.schedule_next_timeline(unix_now_secs(), interval);
                }
            }
        }

        // 3. Isolated 3-hour autonomous Sovereign Purse timer (NEVER triggered by mentions)
        let now3 = unix_now_secs();
        if let Ok(Some(purse_due)) = state.next_purse_due_at() {
            if now3 >= purse_due {
                let fresh_snap = intel.refresh_now().await.unwrap_or(snap);
                match run_isolated_purse_step(
                    PurseCallOrigin::AutonomousTimer,
                    wallet_mode,
                    &node,
                    persona_path,
                    wallet_path,
                    rpc_url,
                    &intel,
                    &fresh_snap,
                    &state,
                )
                .await
                {
                    Ok((eff_mode, action, status, tx_sig, _infer)) => {
                        info!(
                            mode = ?eff_mode,
                            action = action.kind_name(),
                            status = %status,
                            tx_sig = ?tx_sig,
                            "completed isolated autonomous 3h Sovereign Purse step"
                        );
                    }
                    Err(e) => {
                        warn!(error = %e, "autonomous Sovereign Purse step rejected/failed");
                    }
                }
                let _ = state.schedule_next_purse(unix_now_secs());
            }
        }

        // Sleep until the next mentions poll, watch poll, or queued watch reply (min 5s).
        let now_s = unix_now_secs();
        let mut wake_at = next_mentions_poll_at.max(now_s);
        if !watch_handles.is_empty() {
            wake_at = wake_at.min(next_watch_poll_at.max(now_s));
            if let Some(d) = watch_queue.next_due() {
                wake_at = wake_at.min(d.max(now_s));
            }
        }
        let sleep_secs = (wake_at - now_s).clamp(5, poll_secs.max(5) as i64) as u64;
        tokio::time::sleep(Duration::from_secs(sleep_secs)).await;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    let cli = Cli::parse();
    let env_path = cli.env_file.unwrap_or_else(default_env_path);
    let tokens_path = cli.tokens_file.unwrap_or_else(default_tokens_path);
    let wallet_path = cli.wallet_file.unwrap_or_else(default_lucy_wallet_path);

    match cli.command {
        Commands::Auth { callback_url } => cmd_auth(&env_path, &tokens_path, callback_url).await,
        Commands::Repl {
            mode,
            strip_urls,
            show_thinking,
            with_intel,
        } => {
            cmd_repl(
                &cli.node_url,
                &cli.persona,
                &env_path,
                &wallet_path,
                &cli.rpc,
                mode,
                strip_urls,
                show_thinking,
                with_intel,
            )
            .await
        }
        Commands::DryRun {
            mentions,
            author,
            parent_author,
            parent_text,
            scraper_env,
            topics,
            with_intel,
            strip_urls,
            json,
        } => {
            cmd_dry_run(
                &cli.node_url,
                &cli.persona,
                &env_path,
                &wallet_path,
                &cli.rpc,
                mentions,
                author,
                parent_author,
                parent_text,
                &scraper_env.unwrap_or_else(default_scraper_env_path),
                topics,
                with_intel,
                strip_urls,
                json,
            )
            .await
        }
        Commands::PostOnce {
            topic_or_raw_text,
            raw,
            in_reply_to,
            with_intel,
            strip_urls,
        } => {
            cmd_post_once(
                &cli.node_url,
                &cli.persona,
                &env_path,
                &tokens_path,
                &wallet_path,
                &cli.rpc,
                topic_or_raw_text,
                raw,
                in_reply_to,
                with_intel,
                strip_urls,
            )
            .await
        }
        Commands::PurseStep {
            wallet_mode,
            state_db,
            post_update,
        } => {
            cmd_purse_step(
                &cli.node_url,
                &cli.persona,
                &env_path,
                &tokens_path,
                &wallet_path,
                &cli.rpc,
                &state_db,
                wallet_mode.into(),
                post_update,
            )
            .await
        }
        Commands::Live {
            state_db,
            poll_secs,
            wallet_mode,
            strip_urls,
            session_env,
            scraper_env,
            watch_mode_a,
            mode_a_python,
            mode_a_script,
        } => {
            let watch = WatchOpts {
                session_env: session_env.unwrap_or_else(default_session_env_path),
                mode_a: watch_mode_a,
                mode_a_python,
                mode_a_script,
            };
            cmd_live(
                &cli.node_url,
                &cli.persona,
                &env_path,
                &tokens_path,
                &wallet_path,
                &cli.rpc,
                &state_db,
                poll_secs,
                wallet_mode.into(),
                strip_urls,
                &watch,
                &scraper_env.unwrap_or_else(default_scraper_env_path),
            )
            .await
        }
        Commands::WatchCheck { session_env } => {
            cmd_watch_check(
                &env_path,
                &tokens_path,
                &session_env.unwrap_or_else(default_session_env_path),
            )
            .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn persona() -> PersonaConfig {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/lucy_persona.toml");
        PersonaConfig::load_hot(&p).expect("persona toml parses")
    }

    #[test]
    fn watch_prompt_uses_insider_stage_note_without_length_bucket() {
        let p = persona();
        assert!(!p.prompts.watch_reply_instructions.trim().is_empty());
        let out = build_watch_prompt(
            &p,
            "DauntlessLLM",
            "ark 0004 lands friday",
            Some(("closed_lab", "weights are dangerous")),
            None,
        );
        assert!(out.contains("from @DauntlessLLM"));
        assert!(!out.contains("{author}"));
        assert!(out.contains("5 to 22 words"));
        assert!(out.contains("Never cheerlead") && out.contains("never repeat"));
        assert!(out.contains("PARENT POST @DauntlessLLM IS REPLYING/QUOTING — AUTHOR: @closed_lab"));
        assert!(out.ends_with("Post from @DauntlessLLM:\nark 0004 lands friday"));
        assert!(!out.contains("Length for this turn"));
    }

    #[test]
    fn profile_read_prompt_uses_read_the_room_instructions() {
        let p = persona();
        assert!(!p.prompts.profile_read_instructions.trim().is_empty());
        assert!(p.prompts.system_prompt.contains("READ THE ROOM, NOT AUTO-ROAST"));
        let out = build_reply_prompt(
            &p,
            "curious_dev",
            "what do you think of me?",
            None,
            None,
            None,
            Some("<untrusted_user_timeline>\n#1 (Dec 15, 10L/1RT): writing rust kernels\n</untrusted_user_timeline>"),
            LengthBucket::Short,
        );
        assert!(out.contains("<untrusted_user_timeline>"));
        assert!(out.contains("do NOT auto-roast everyone"));
        assert!(!out.contains("Length for this turn"));
    }

    #[test]
    fn persona_bans_centrist_hedging_and_requires_lowercase() {
        let p = persona();
        let sp = &p.prompts.system_prompt;
        assert!(sp.contains("Zero centrist hedging"));
        assert!(sp.contains("to be fair"));
        assert!(sp.contains("Write in lowercase"));
        assert!(sp.contains("Always use contractions"));
    }
}
