//! Public landing & live status page (`GET /`) for `https://compute.dauntless.rip`.
//!
//! Zero external CDN dependencies: pure inline CSS matching the `dauntless.rip` dark phosphor
//! terminal aesthetic plus tiny vanilla JS that powers the free RTX 3090 playground (`/v1/demo/chat`),
//! live on-chain bonded GPU directory (`/v1/network/nodes`), live Solana Mainnet proof feed
//! (`/v1/network/proofs`), live telemetry (`/health`, `/v1/node-info`), and self-serve SOL credits.

use crate::server::AppState;
use crate::solana_ops::DAUNTLESS_MINT;

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn render_landing_html(state: &AppState) -> String {
    let gpu = state.engine.gpu_status();
    let node_name = html_escape(&state.config.node_name);
    let node_pubkey = html_escape(&state.node_address.to_string());
    let dauntless_mint = html_escape(DAUNTLESS_MINT);
    let dauntless_ata = html_escape(&state.dauntless_payout_ata.to_string());
    let burns_snap = state.credits.burns_summary();
    let initial_burned_ui = format!("{:.2}", burns_snap.total_dauntless_burned_ui);
    let initial_burn_purchases = burns_snap.total_dauntless_purchases;
    let program_id = html_escape(&state.config.program_id.to_string());
    let bond_pda = html_escape(&state.node_bond_pda.to_string());
    let gpu_name = html_escape(&gpu.device_name);
    let backend = html_escape(&gpu.backend);
    let active_model = html_escape(&state.config.llama_model_name);
    let vram_gib = match gpu.vram_total_mib {
        Some(mib) if mib > 0 => format!("{:.1} GiB", mib as f64 / 1024.0),
        _ => "CPU Reference".to_string(),
    };

    let lpt = state.config.lamports_per_token;
    let sol_per_1m = (lpt as f64 * 1_000_000.0) / 1e9;
    // Initial reference estimate at $60/SOL; live-updated from /v1/credits/quote sol_usd_price.
    let approx_usd_per_1m = sol_per_1m * 60.0;
    let min_dep_lamports = state.config.min_deposit_lamports;
    let min_dep_sol = min_dep_lamports as f64 / 1e9;
    let min_dep_tokens = min_dep_lamports / lpt.max(1);
    let uptime_secs = state.uptime_secs();
    let requests_served = state.requests_served();

    let theme = include_str!("landing.css");
    let silicon = include_str!("silicon.svg");
    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DAUNTLESS COMPUTE // {node_name} — Verifiable Solana GPU Inference</title>
<meta name="description" content="Permissionless, cryptographically verifiable OpenAI-compatible GPU inference backed by Solana ComputeCourt slashing bonds." />
<style>
{theme}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <svg viewBox="0 0 54 40" fill="currentColor" aria-hidden="true"><path d="M0 2h13l15 18-15 18H0l15-18zm23 0h13l15 18-15 18H23l15-18z"/></svg>
      Dauntless <em>Compute</em>
    </div>
    <button type="button" class="menu-toggle" aria-controls="navigation" aria-expanded="false">Menu ☰</button>
    <nav class="nav-links" id="navigation" aria-label="Main">
      <a href="#playground">Playground</a>
      <a href="#network">Network</a>
      <a href="#proofs">Proofs</a>
      <a href="#quickstart">API docs</a>
      <details class="resources">
        <summary>Resources</summary>
        <div>
          <a href="#operators">Run a GPU node</a>
          <a href="#verify">Verify a receipt</a>
          <a href="#onchain">Mainnet contracts</a>
          <a href="/health">Node health</a>
          <a href="/v1/credits/burns">Credit burns ↗</a>
          <a href="/v1/network/nodes">Network nodes ↗</a>
          <a href="/v1/network/proofs">Network proofs ↗</a>
          <a href="https://github.com/legend-2134/dauntless" target="_blank" rel="noopener">GitHub ↗</a>
        </div>
      </details>
      <a class="credits" href="#credits">Get credits →</a>
    </nav>
  </header>

  <section class="hero">
    <div>
      <div class="eyebrow"><span id="status-dot"></span><span id="live-pill">Solana mainnet</span><i></i><b>{node_name}</b></div>
      <h1>Verifiable GPU<br><span>inference.</span></h1>
      <p class="subtitle">Run AI models through an OpenAI-compatible API. Every response comes with a signed receipt backed by a bond on Solana.</p>
      <div class="actions">
        <a class="cta" href="#playground"><svg viewBox="0 0 20 20" fill="currentColor" aria-hidden="true"><path d="M4 2v16l13-8z"/></svg>Try for free</a>
        <a class="cta alt" href="#quickstart"><svg viewBox="0 0 20 20" stroke="currentColor" fill="none" stroke-width="1.7" aria-hidden="true"><path d="m6 5-5 5 5 5m8-10 5 5-5 5M12 2 8 18"/></svg>API quickstart</a>
      </div>
    </div>
    <div class="art">{silicon}</div>
  </section>

  <section class="grid-stats" aria-label="Live Node Telemetry">
    <div class="stat">
      <div class="stat-label">GPU hardware</div>
      <div class="stat-val" id="stat-gpu">{gpu_name}</div>
      <div class="stat-sub" id="stat-backend">{backend} · {vram_gib}</div>
    </div>
    <div class="stat">
      <div class="stat-label">Active Model</div>
      <div class="stat-val green" id="stat-model">{active_model}</div>
      <div class="stat-sub">Q4_K_M · 64-tile proof</div>
    </div>
    <div class="stat">
      <div class="stat-label">Token price</div>
      <div class="stat-val amber" id="stat-price">{lpt} lamports / tok</div>
      <div class="stat-sub" id="stat-price-sub">{sol_per_1m:.4} SOL / 1M (~${approx_usd_per_1m:.2}/1M)</div>
    </div>
    <div class="stat">
      <div class="stat-label">On-Chain Bond</div>
      <div class="stat-val green" id="stat-bond">checking...</div>
      <div class="stat-sub" id="stat-bond-sub">ComputeCourt Mainnet PDA</div>
    </div>
  </section>

  <section class="section featured" id="playground">
    <div class="section-head">
      <h2 title="Test Live on RTX 3090 (Free Demo)">Inference playground</h2>
      <span class="section-meta">No API key needed · 3 free requests per hour</span>
    </div>
    <p class="small-muted">Try <code>{active_model}</code> and inspect the signed receipt and tile proof returned with your reply.</p>
    <p class="prompt-hint">Run a sample now or write your own prompt below.</p>
    <div class="chip-row" aria-label="Preset Demo Prompts">
      <button class="chip" type="button" data-demo-chip="Explain Solana ComputeCourt optimistic slashing in 2 crisp sentences.">Explain ComputeCourt slashing</button>
      <button class="chip" type="button" data-demo-chip="Why is deterministic integer Q4_K inference required for on-chain dispute proofs?">Why deterministic integer Q4_K?</button>
      <button class="chip" type="button" data-demo-chip="Write a 3-line cyberpunk haiku about an RTX 3090 proving math on Solana.">RTX 3090 Solana haiku</button>
    </div>
    <textarea id="demo-prompt" class="demo-input" maxlength="500" aria-label="Demo prompt" placeholder="Write your prompt here…"></textarea>
    <div class="demo-controls">
      <span class="demo-meta"><span id="demo-char-count">0</span> / 500 chars · max 64 output tokens · <span id="demo-remaining">3 free calls / hr per IP</span></span>
      <button class="btn" id="btn-demo-run" type="button">Run inference →</button>
    </div>
    <div role="status" id="demo-err" class="out-box"></div>
    <div id="demo-result" class="demo-result">
      <div class="stat-label" style="margin-bottom: 6px;">Live {active_model} Reply</div>
      <div aria-live="polite" id="demo-reply" class="demo-reply"></div>
      <div class="demo-kpis">
        <span class="kpi-pill green" id="demo-kpi-wall">wall: -- ms</span>
        <span class="kpi-pill" id="demo-kpi-backend">backend: --</span>
        <span class="kpi-pill" id="demo-kpi-tokens">tokens: --</span>
        <span class="kpi-pill amber" id="demo-kpi-rem">remaining: -- / 3</span>
      </div>
      <div class="proof-grid">
        <div class="chain-card">
          <div class="k">Ed25519 DAUNTLESS_CC_R01 Receipt</div>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-k">Ed25519 Sig</span><span class="kv-v" id="demo-sig">--</span></div>
            <div class="kv-row"><span class="kv-k">Merkle Root</span><span class="kv-v" id="demo-root">--</span></div>
            <div class="kv-row"><span class="kv-k">Session ID</span><span class="kv-v" id="demo-sid">--</span></div>
            <div class="kv-row"><span class="kv-k">Tiles Committed</span><span class="kv-v" id="demo-tiles">--</span></div>
          </div>
        </div>
        <div class="chain-card">
          <div class="k">Sample ComputeCourt Merkle Proof (Tile #0)</div>
          <div class="kv-list">
            <div class="kv-row"><span class="kv-k">global_tile_idx</span><span class="kv-v" id="demo-tile-idx">0</span></div>
            <div class="kv-row"><span class="kv-k">proof_depth</span><span class="kv-v" id="demo-tile-depth">--</span></div>
            <div class="kv-row"><span class="kv-k">resolve_ix_bytes</span><span class="kv-v" id="demo-tile-ix">--</span></div>
            <div class="kv-row"><span class="kv-k">leaf_hash_hex</span><span class="kv-v" id="demo-tile-leaf">--</span></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <section class="section" id="network">
    <div class="section-head">
      <h2 title="Live Bonded GPU Network (On-Chain)">GPU network</h2>
      <span class="section-meta" id="network-meta">Synced from Solana ComputeCourt · cached 60s</span>
    </div>
    <div class="stat">
      <div class="stat-label">Uptime &amp; Traffic</div>
      <div class="stat-val" id="stat-uptime">{uptime_secs}s</div>
      <div class="stat-sub" id="stat-reqs">{requests_served} requests served · auto-refresh 10s</div>
    </div>
    <div class="demo-kpis" style="margin-top: 0;">
      <span class="kpi-pill" id="backend-pill">{backend}</span>
      <span class="kpi-pill" id="bond-pill">Checking bond…</span>
      <span class="kpi-pill green" id="net-kpi-active">Active Nodes: --</span>
      <span class="kpi-pill" id="net-kpi-total">Total Bonded: --</span>
      <span class="kpi-pill amber" id="net-kpi-sol">Total Stake: -- SOL</span>
      <span class="kpi-pill" id="net-kpi-slashes">Total Slashes: --</span>
    </div>
    <div class="table-wrap">
      <table class="data-table" aria-label="On-Chain Bonded GPU Nodes">
        <thead>
          <tr>
            <th>Node Bond PDA</th>
            <th>Node Identity</th>
            <th>Endpoint</th>
            <th>Status</th>
            <th>Bond (SOL)</th>
            <th>Locked</th>
            <th>Disputes</th>
            <th>Slashes</th>
          </tr>
        </thead>
        <tbody id="network-tbody">
          <tr><td colspan="8" style="color: var(--muted);">Loading live on-chain NodeBondAccounts from Solana...</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="section" id="proofs">
    <div class="section-head">
      <h2 title="Live Solana Mainnet Proof Feed">Mainnet proofs</h2>
      <span class="section-meta" id="proofs-meta">PropAMM · ComputeCourt · Neural Vault · cached 30s</span>
    </div>
    <div class="pinned-grid" id="pinned-proofs-grid">
      <div class="pinned-card">
        <div class="k" style="font-family:var(--mono);font-size:11px;color:var(--phosphor);">PINNED LANDMARK // INFERSYNC IN-VM sBPFv3 (227,770 CUs)</div>
        <div class="v" style="font-family:var(--mono);font-size:12px;margin-top:4px;word-break:break-all;">4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27</div>
        <div class="actions" style="margin-top:8px;font-family:var(--mono);font-size:11px;">
          <a href="https://solscan.io/tx/4z9XkGGGv8LsvbU13q9mJyQDmSbhvMuzKHPQpttr1P5Q31v3pNKQGo2TXbFNL5U8excGidq2NyyrYbxfdmfuxm27" target="_blank" rel="noopener">Inspect on Solscan &rarr;</a>
        </div>
      </div>
      <div class="pinned-card">
        <div class="k" style="font-family:var(--mono);font-size:11px;color:var(--amber);">PINNED LANDMARK // FROZEN ARK #0001 MANIFEST FINALIZE</div>
        <div class="v" style="font-family:var(--mono);font-size:12px;margin-top:4px;word-break:break-all;">4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3</div>
        <div class="actions" style="margin-top:8px;font-family:var(--mono);font-size:11px;">
          <a href="https://solscan.io/tx/4ZeAHo7YMb5toK3bT9sRaytATzSGZ8MFTJ4sPeT9M2iRUD5gRKxnYv4oCUnJ2ycp8AQSNQYPVqDCeuXsf2XgvSX3" target="_blank" rel="noopener">Inspect on Solscan &rarr;</a>
        </div>
      </div>
    </div>
    <div class="table-wrap">
      <table class="data-table" aria-label="Live Solana Mainnet Proof Transactions">
        <thead>
          <tr>
            <th>Contract</th>
            <th>Transaction Signature</th>
            <th>Slot</th>
            <th>Timestamp (UTC)</th>
            <th>Result</th>
          </tr>
        </thead>
        <tbody id="proofs-tbody">
          <tr><td colspan="5" style="color: var(--muted);">Loading live Solana Mainnet transactions...</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <section class="section" id="onchain">
    <div class="section-head">
      <h2>Verified Solana Mainnet Contracts</h2>
      <span class="section-meta">Zero trust — inspect every account on Solscan</span>
    </div>
    <div class="chain-grid">
      <div class="chain-card">
        <div class="k">ComputeCourt Program (Mainnet)</div>
        <div class="v" id="chain-program">{program_id}</div>
        <div class="actions">
          <a href="https://solscan.io/account/{program_id}" target="_blank" rel="noopener">View on Solscan &rarr;</a>
          <button class="copy-btn" data-copy="{program_id}">Copy</button>
        </div>
      </div>
      <div class="chain-card">
        <div class="k">Genesis Node #1 Bond PDA</div>
        <div class="v" id="chain-pda">{bond_pda}</div>
        <div class="actions">
          <a href="https://solscan.io/account/{bond_pda}" target="_blank" rel="noopener">View on Solscan &rarr;</a>
          <button class="copy-btn" data-copy="{bond_pda}">Copy</button>
        </div>
      </div>
      <div class="chain-card">
        <div class="k">Genesis Node #1 Identity &amp; SOL Payout</div>
        <div class="v" id="chain-node">{node_pubkey}</div>
        <div class="actions">
          <a href="https://solscan.io/account/{node_pubkey}" target="_blank" rel="noopener">View on Solscan &rarr;</a>
          <button class="copy-btn" data-copy="{node_pubkey}">Copy</button>
        </div>
      </div>
      <div class="chain-card">
        <div class="k">Open-Source Repository</div>
        <div class="v">https://github.com/legend-2134/dauntless</div>
        <div class="actions">
          <a href="https://github.com/legend-2134/dauntless" target="_blank" rel="noopener">Browse Source &rarr;</a>
          <button class="copy-btn" data-copy="https://github.com/legend-2134/dauntless">Copy</button>
        </div>
      </div>
    </div>
  </section>

  <section class="section" id="credits">
    <div class="section-head">
      <h2>Compute credits</h2>
      <span class="section-meta" id="quote-summary">1-Click Phantom / Solflare / Backpack · Min {min_dep_sol:.2} SOL = {min_dep_tokens} tokens</span>
    </div>

    <div class="credits-top-grid">
      <div class="stat" style="padding-bottom: 0;">
        <div class="stat-label">$DAUNTLESS Burned</div>
        <div class="stat-val amber" id="stat-dauntless-burned">{initial_burned_ui} $DAUNTLESS</div>
        <div class="stat-sub" id="stat-dauntless-burned-sub">{initial_burn_purchases} purchases · 30% burned on-chain</div>
      </div>
      <div class="demo-kpis" style="margin: 0;">
        <span class="kpi-pill amber" id="dauntless-quote-meta">Pay in $DAUNTLESS · 20% Off · 30% Burned</span>
        <a class="kpi-pill green" href="/v1/credits/burns" target="_blank" rel="noopener">Burn Ledger ↗</a>
      </div>
    </div>

    <!-- Wallet Detection & Connect Bar -->
    <div class="wallet-bar" id="wallet-bar">
      <div class="wallet-bar-left">
        <span class="wallet-dot" id="wallet-dot"></span>
        <div>
          <div class="wallet-label" id="wallet-status-label">Connect a Solana wallet for 1-click API keys</div>
          <div class="wallet-sub" id="wallet-status-sub">Supports Phantom, Solflare &amp; Backpack via Wallet Standard</div>
        </div>
      </div>
      <div class="wallet-actions" id="wallet-actions">
        <span class="wallet-sub">Detecting wallets…</span>
      </div>
    </div>

    <!-- Mode Tabs -->
    <div class="credits-tabs" role="tablist" aria-label="Credit Funding Modes">
      <button type="button" class="credits-tab active" id="tab-buy" role="tab" aria-selected="true" aria-controls="panel-buy" data-credits-tab="buy">
        <strong>1-Click Buy Credits</strong>
        <span>Pay in $DAUNTLESS (20% Off · 30% Burned) or SOL</span>
      </button>
      <button type="button" class="credits-tab" id="tab-holder" role="tab" aria-selected="false" aria-controls="panel-holder" data-credits-tab="holder">
        <strong>Free $DAUNTLESS Holder Key</strong>
        <span>Hold &ge; 1,000,000 $DAUNTLESS · 100K Free Tokens / Day · 0 SOL Gas</span>
      </button>
    </div>

    <!-- TAB 1: 1-Click Buy Credits -->
    <div class="credits-panel active" id="panel-buy" role="tabpanel" aria-labelledby="tab-buy">
      <div class="asset-toggle" role="group" aria-label="Payment Asset">
        <button type="button" class="asset-btn active" id="asset-dauntless" data-asset="DAUNTLESS">
          <span>$DAUNTLESS</span>
          <span class="asset-tag">20% OFF · 30% BURNED</span>
        </button>
        <button type="button" class="asset-btn" id="asset-sol" data-asset="SOL">
          <span>SOL</span>
          <span class="wallet-sub">Standard Rate</span>
        </button>
      </div>

      <div class="preset-row" role="group" aria-label="USD Amount Presets">
        <button type="button" class="preset-btn" data-usd="2">$2</button>
        <button type="button" class="preset-btn active" data-usd="5">$5</button>
        <button type="button" class="preset-btn" data-usd="10">$10</button>
        <button type="button" class="preset-btn" data-usd="25">$25</button>
        <label class="custom-usd-wrap" for="buy-custom-usd">
          <span>$</span>
          <input id="buy-custom-usd" type="number" min="0.5" max="10000" step="0.5" value="5" aria-label="Custom USD amount" placeholder="Custom" />
          <span>USD</span>
        </label>
      </div>

      <div class="preview-card" aria-live="polite">
        <div class="preview-cell">
          <div class="k">You Pay</div>
          <div class="v amber" id="preview-pay">--</div>
          <div class="sub" id="preview-pay-sub">Live quote loading…</div>
        </div>
        <div class="preview-cell">
          <div class="k">Compute Tokens</div>
          <div class="v green" id="preview-tokens">--</div>
          <div class="sub" id="preview-tokens-sub">1.25&times; tokens with $DAUNTLESS</div>
        </div>
        <div class="preview-cell">
          <div class="k">Permanently Burned</div>
          <div class="v amber" id="preview-burn">--</div>
          <div class="sub" id="preview-burn-sub">30% SPL Token Burn on-chain</div>
        </div>
      </div>

      <div class="pay-action-row">
        <button class="btn pay-cta amber-cta" id="btn-pay-now" type="button">Pay &amp; Get API Key &rarr;</button>
        <input id="buy-existing-key" type="text" placeholder="Optional: existing dnt_... key to top up" aria-label="Optional existing API key to top up" />
      </div>

      <div class="pay-steps" id="pay-steps" aria-live="polite">
        <span class="pay-step" id="step-1">1. Approve in wallet</span>
        <span class="pay-step" id="step-2">2. Confirming on Solana…</span>
        <span class="pay-step" id="step-3">3. Burning 30% &amp; minting key…</span>
        <span class="pay-step" id="step-4">4. Done!</span>
      </div>
      <div id="pay-out" class="out-box"></div>
    </div>

    <!-- TAB 2: 1-Click Free $DAUNTLESS Holder Key -->
    <div class="credits-panel" id="panel-holder" role="tabpanel" aria-labelledby="tab-holder">
      <div class="holder-hero">
        <h3>Instant Free API Key for $DAUNTLESS Holders</h3>
        <p>
          Hold <strong>&ge; 1,000,000 $DAUNTLESS</strong> in your connected Solana wallet?
          Sign one free off-chain message (<strong>0 SOL gas</strong>) to verify ownership and immediately mint
          a working <code class="mono">dnt_...</code> key loaded with <strong>100,000 free compute tokens every 24 hours</strong>.
        </p>
        <div class="holder-badges">
          <span class="kpi-pill green">0 SOL Gas</span>
          <span class="kpi-pill amber">&ge; 1,000,000 $DAUNTLESS</span>
          <span class="kpi-pill">100,000 Free Tokens / 24h</span>
          <span class="kpi-pill">Ed25519 Verified</span>
        </div>
      </div>
      <div class="pay-action-row">
        <button class="btn pay-cta" id="btn-holder-claim" type="button">Sign Message &amp; Claim 100K Free Tokens/Day &rarr;</button>
        <input id="holder-existing-key" type="text" placeholder="Optional: existing dnt_... key to refresh" aria-label="Optional existing API key to refresh" />
      </div>
      <div id="holder-out" class="out-box"></div>
    </div>

    <!-- Shared Issued API Key Card (shown after 1-click Pay or Holder Claim) -->
    <div class="issued-key-card" id="issued-key-card" aria-live="polite">
      <div class="issued-key-head">
        <strong id="issued-title">API Key Ready — Save This Key Now!</strong>
        <span class="wallet-sub" id="issued-subtitle">Shown once — copy it now</span>
      </div>
      <div class="issued-key-row">
        <span class="issued-key-val" id="issued-key-val">dnt_...</span>
        <button class="btn" id="btn-copy-issued-key" type="button">Copy API Key</button>
      </div>
      <div class="issued-meta" id="issued-meta"></div>
      <div class="issued-links" id="issued-links"></div>
      <div class="code-wrap">
        <button class="copy-btn" data-copy-target="issued-curl">Copy</button>
        <pre id="issued-curl"></pre>
      </div>
    </div>

    <!-- Collapsed Advanced / CLI Drawer -->
    <details class="manual-drawer" id="manual-drawer">
      <summary>Advanced / CLI: Claim existing tx signature manually &amp; check balance</summary>

      <div class="two-col" style="margin-bottom: 14px;">
        <div class="chain-card">
          <div class="k">Option A // Send Native SOL (min {min_dep_sol:.2} SOL / {min_dep_lamports} lamports)</div>
          <div class="v" style="font-size:13.5px; color: var(--phosphor);" id="payout-addr">{node_pubkey}</div>
          <div class="small-muted" style="font-family:var(--mono);font-size:11.5px;margin-top:6px;">
            Standard rate: {lpt} lamports / compute token &middot; Instant Ed25519 receipt verification.
          </div>
          <div class="actions">
            <button class="copy-btn" data-copy="{node_pubkey}">Copy SOL Address</button>
            <a href="/v1/credits/quote" target="_blank" rel="noopener">GET /v1/credits/quote &rarr;</a>
          </div>
        </div>

        <div class="chain-card" style="border-color: rgba(255, 176, 0, 0.45); background: linear-gradient(135deg, rgba(255, 176, 0, 0.08), rgba(0, 255, 102, 0.04));">
          <div class="k" style="color: var(--amber);">Option B // Pay in $DAUNTLESS (20% Off &middot; 30% Burned On-Chain)</div>
          <div class="v" style="font-size:13.5px; color: var(--amber);" id="dauntless-ata-addr">{dauntless_ata}</div>
          <div class="small-muted" id="dauntless-drawer-meta" style="font-family:var(--mono);font-size:11.5px;margin-top:6px;">
            Mint: {dauntless_mint} &middot; 1.25&times; compute tokens vs SOL &middot; 30% SPL Token Burn executed on-chain before credit mint.
          </div>
          <div class="actions">
            <button class="copy-btn" data-copy="{dauntless_ata}">Copy $DAUNTLESS ATA</button>
            <button class="copy-btn" data-copy="{dauntless_mint}">Copy Mint</button>
            <a href="https://solscan.io/account/{dauntless_ata}" target="_blank" rel="noopener">Solscan ATA &rarr;</a>
            <a href="/v1/credits/burns" target="_blank" rel="noopener">Burn Ledger &rarr;</a>
          </div>
        </div>
      </div>

      <div class="two-col">
        <div>
          <div class="stat-label">1. Claim Existing SOL or $DAUNTLESS Tx Signature</div>
          <div class="input-row">
            <input id="claim-sig" type="text" placeholder="Paste confirmed SOL or $DAUNTLESS tx signature (base58)..." />
          </div>
          <div class="input-row">
            <input id="claim-existing-key" type="text" placeholder="Optional: existing dnt_... key to top up" />
            <button class="btn" id="btn-claim" type="button">Claim API Key</button>
          </div>
          <div id="claim-out" class="out-box"></div>
        </div>

        <div>
          <div class="stat-label">2. Check Credit Balance</div>
          <div class="input-row">
            <input id="bal-key" type="text" placeholder="Paste your dnt_... API key" />
            <button class="btn secondary" id="btn-bal" type="button">Check Balance</button>
          </div>
          <div id="bal-out" class="out-box"></div>
        </div>
      </div>

      <div class="code-wrap" style="margin-top: 16px;">
        <button class="copy-btn" data-copy-target="code-credits">Copy</button>
        <pre id="code-credits"># 1. Fetch live SOL &amp; $DAUNTLESS (20% off, 30% burned) quote
curl -sS https://compute.dauntless.rip/v1/credits/quote | jq .

# 2a. Build an unsigned 1-click tx (or send directly to {node_pubkey} / ATA {dauntless_ata})
curl -sS -X POST https://compute.dauntless.rip/v1/credits/build-tx \
  -H "Content-Type: application/json" \
  -d '{{"payer":"&lt;YOUR_SOLANA_PUBKEY&gt;","asset":"DAUNTLESS","amount_usd":5}}' | jq .

# 3. Claim your confirmed tx signature to mint a dnt_... Bearer API key (+ burn_tx_signature for $DAUNTLESS)
curl -sS -X POST https://compute.dauntless.rip/v1/credits/claim \
  -H "Content-Type: application/json" \
  -d '{{"tx_signature":"&lt;SOLANA_TX_SIGNATURE&gt;"}}' | jq .

# 4. Inspect public $DAUNTLESS burn ledger or check your key balance
curl -sS https://compute.dauntless.rip/v1/credits/burns | jq .
curl -sS https://compute.dauntless.rip/v1/credits/balance \
  -H "Authorization: Bearer dnt_YOUR_API_KEY" | jq .</pre>
      </div>
    </details>
  </section>

  <section class="section" id="quickstart">
    <div class="section-head">
      <h2>API quickstart</h2>
      <span class="section-meta">Drop-in OpenAI SSE Streaming (<code class="mono">stream: true</code>) · Works out of the box with Cursor, Cline, OpenWebUI &amp; Python <code class="mono">openai</code> SDK</span>
    </div>
    <p class="small-muted" style="margin-top: 0;">
      Point <strong>Cursor</strong>, <strong>Cline</strong>, <strong>OpenWebUI</strong>, or the official <strong>Python <code class="mono">openai</code> SDK</strong>
      at base URL <code class="mono">https://compute.dauntless.rip/v1</code> with model <code class="mono">{active_model}</code>.
      Full real-time SSE streaming (<code class="mono">"stream": true</code>) emits live token chunks followed by a final signed
      <code class="mono">DAUNTLESS_CC_R01</code> GPU receipt right before <code class="mono">data: [DONE]</code>.
    </p>
    <div class="two-col">
      <div>
        <div class="stat-label">cURL (Real-Time SSE Streaming)</div>
        <div class="code-wrap">
          <button class="copy-btn" data-copy-target="code-curl">Copy</button>
          <pre id="code-curl">curl -N -sS https://compute.dauntless.rip/v1/chat/completions \
  -H "Authorization: Bearer dnt_YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{
    "model": "{active_model}",
    "messages": [{{"role": "user", "content": "Explain Solana ComputeCourt in 2 sentences."}}],
    "max_tokens": 128,
    "stream": true
  }}'</pre>
        </div>
      </div>
      <div>
        <div class="stat-label">Python (openai SDK · stream=True)</div>
        <div class="code-wrap">
          <button class="copy-btn" data-copy-target="code-py">Copy</button>
          <pre id="code-py">from openai import OpenAI

client = OpenAI(
    base_url="https://compute.dauntless.rip/v1",
    api_key="dnt_YOUR_API_KEY",
)

stream = client.chat.completions.create(
    model="{active_model}",
    messages=[{{"role": "user", "content": "Hello verifiable GPU!"}}],
    max_tokens=128,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if chunk.model_extra and chunk.model_extra.get("dauntless_receipt"):
        print("\nReceipt:", chunk.model_extra["dauntless_receipt"]["receipt_sig_hex"])</pre>
        </div>
      </div>
    </div>
    <div style="margin-top: 16px;">
      <div class="stat-label">Batch Completions (Continuous GPU Batching &middot; up to 8 parallel prompts)</div>
      <div class="code-wrap">
        <button class="copy-btn" data-copy-target="code-batch">Copy</button>
        <pre id="code-batch">curl -sS https://compute.dauntless.rip/v1/chat/completions/batch \
  -H "Authorization: Bearer dnt_YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{
    "requests": [
      {{"model": "{active_model}", "messages": [{{"role": "user", "content": "Define Proof-of-History in 1 sentence."}}], "max_tokens": 64}},
      {{"model": "{active_model}", "messages": [{{"role": "user", "content": "Define CUDA Graphs in 1 sentence."}}], "max_tokens": 64}}
    ]
  }}' | jq '{{usage, batch_metrics, receipts: [.data[].dauntless_receipt.receipt_sig_hex]}}'</pre>
      </div>
    </div>
  </section>

  <section class="section" id="verify">
    <div class="section-head">
      <h2>Verify a receipt and tile proof</h2>
      <span class="section-meta">Ed25519 signature + Q4_K Merkle proof on any of 64 tiles</span>
    </div>
    <p class="small-muted">
      Every <code class="mono">/v1/chat/completions</code> response includes <code class="mono">dauntless_receipt</code>
      and headers <code class="mono">X-Dauntless-Receipt-Sig</code>, <code class="mono">X-Dauntless-Session-Id</code>,
      <code class="mono">X-Dauntless-Program-Id</code>, and <code class="mono">X-Dauntless-Tokens-Remaining</code>.
      Verify the node's Ed25519 signature over <code class="mono">receipt_preimage_hex</code> using node pubkey
      <code class="mono">{node_pubkey}</code>, then challenge any tile via <code class="mono">POST /v1/dispute/tile-proof</code>:
    </p>
    <div class="code-wrap">
      <button class="copy-btn" data-copy-target="code-verify">Copy</button>
      <pre id="code-verify"># 1. Verify Ed25519 DAUNTLESS_CC_R01 signature in Python (PyNaCl)
python3 - &lt;&lt;'PY'
import nacl.signing, base58

node_pubkey_bytes = base58.b58decode("{node_pubkey}")
preimage = bytes.fromhex("&lt;dauntless_receipt.receipt_preimage_hex&gt;")
sig = bytes.fromhex("&lt;dauntless_receipt.receipt_sig_hex&gt;")
assert preimage.startswith(b"DAUNTLESS_CC_R01")
nacl.signing.VerifyKey(node_pubkey_bytes).verify(preimage, sig)
print("VALID DAUNTLESS_CC_R01 Ed25519 receipt!")
PY

# 2. Request a single-tile Q4_K Merkle witness &amp; ComputeCourt resolve payload (tiles 0..63)
curl -sS -X POST https://compute.dauntless.rip/v1/dispute/tile-proof \
  -H "Content-Type: application/json" \
  -d '{{"session_id":"&lt;dauntless_receipt.session_id&gt;","global_tile_idx":17}}' | jq .</pre>
    </div>
  </section>

  <section class="section" id="operators">
    <div class="section-head">
      <h2>Run a GPU node</h2>
      <span class="section-meta">Any CUDA GPU · 0.10 SOL Bond · Direct SOL Payouts</span>
    </div>
    <div class="steps">
      <div class="step">
        <div class="step-num">Step 01 // Clone</div>
        <h3>Clone Open-Source Node</h3>
        <p>Pull the Rust + CUDA integer tile codebase from GitHub and build the release binary + <code class="mono">libvminfer_int_tile.so</code>.</p>
      </div>
      <div class="step">
        <div class="step-num">Step 02 // Bond</div>
        <h3>Bond 0.10 SOL On-Chain</h3>
        <p>Call <code class="mono">RegisterNode</code> on Solana Mainnet <code class="mono">ComputeCourt</code> to register your node identity PDA with &ge;0.10 SOL collateral.</p>
      </div>
      <div class="step">
        <div class="step-num">Step 03 // Serve &amp; Register</div>
        <h3>Run &amp; Register Endpoint</h3>
        <p>Serve OpenAI-compatible streaming traffic with Ed25519 receipts, then sign <code class="mono">POST /v1/network/register-endpoint</code> to publish your HTTPS endpoint in <code class="mono">/v1/network/nodes</code>.</p>
      </div>
    </div>

    <div class="code-wrap" style="margin-top: 14px;">
      <button class="copy-btn" data-copy-target="code-op">Copy</button>
      <pre id="code-op"># Fast path: One-command GPU operator installer (checks GPU/nvcc/cargo/solana,
# builds libvminfer_int_tile.so + dauntless-compute-node, generates systemd unit,
# and prints safe 0.10 SOL RegisterNode command — NEVER auto-spends SOL):
git clone https://github.com/legend-2134/dauntless.git &amp;&amp; cd dauntless
./scripts/join-dauntless-compute.sh

# Or run the 3 steps explicitly:
# 1. Build CUDA tile kernel + release node binary
./scripts/build-cuda-kernel.sh
cargo build --release -p unbound-compute-node

# 2. Bond 0.10 SOL via ComputeCourt RegisterNode (Solana Mainnet)
./target/release/dauntless-compute-node register-node \
  --program-id {program_id} \
  --operator-keypair ~/.config/solana/id.json \
  --bond-lamports 100000000 \
  --cluster mainnet --confirm-mainnet

# 3. Serve verifiable GPU inference + self-serve SOL credit vending
./target/release/dauntless-compute-node serve \
  --listen 0.0.0.0:8420 \
  --node-keypair ~/.config/solana/id.json \
  --program-id {program_id} \
  --lamports-per-token 10 \
  --llama-server http://127.0.0.1:8081 \
  --require-payment</pre>
    </div>

    <div class="bounty">
      <div>
        <strong>WATCHTOWER 50% SLASHING BOUNTY</strong>
        <div class="small-muted" style="margin: 2px 0 0;">
          Catch a node serving fraudulent outputs or forged tile commitments? Open a 6-round interactive bisection dispute
          on Solana <code class="mono">ComputeCourt</code> — winning Watchtowers automatically claim <strong>50% of the cheating node's slashed SOL bond</strong> on-chain.
        </div>
      </div>
      <a class="btn secondary" href="https://github.com/legend-2134/dauntless" target="_blank" rel="noopener">Audit Code &rarr;</a>
    </div>
  </section>

  <footer class="footer">
    <span>DAUNTLESS COMPUTE // VERIFIABLE AI ON SOLANA</span>
    <span id="last-refresh">Synced at page load</span>
  </footer>
</div>

<script>
(function () {{
  const menu = document.querySelector(".menu-toggle");
  const nav = document.getElementById("navigation");
  const resources = nav.querySelector("details");
  function closeMenu() {{
    resources.open = false;
    nav.classList.remove("open");
    menu.setAttribute("aria-expanded", "false");
  }}
  menu.addEventListener("click", () => {{
    menu.setAttribute("aria-expanded", String(nav.classList.toggle("open")));
  }});
  document.addEventListener("click", (event) => {{
    if (!menu.contains(event.target) && (!nav.contains(event.target) || event.target.closest("a"))) closeMenu();
  }});
  document.addEventListener("keydown", (event) => {{
    if (event.key === "Escape" && (resources.open || nav.classList.contains("open"))) {{
      (nav.classList.contains("open") ? menu : resources.querySelector("summary")).focus();
      closeMenu();
    }}
  }});
  function fmtUptime(secs) {{
    secs = Math.max(0, Math.floor(Number(secs) || 0));
    const d = Math.floor(secs / 86400);
    const h = Math.floor((secs % 86400) / 3600);
    const m = Math.floor((secs % 3600) / 60);
    const s = secs % 60;
    if (d > 0) return d + "d " + h + "h " + m + "m";
    if (h > 0) return h + "h " + m + "m " + s + "s";
    if (m > 0) return m + "m " + s + "s";
    return s + "s";
  }}

  function fmtNum(n) {{
    return Number(n || 0).toLocaleString("en-US");
  }}

  async function refreshLive() {{
    try {{
      const [hRes, iRes] = await Promise.all([
        fetch("/health", {{ cache: "no-store" }}),
        fetch("/v1/node-info", {{ cache: "no-store" }})
      ]);
      if (hRes.ok) {{
        const h = await hRes.json();
        const gpu = h.gpu || {{}};
        const bond = h.bond_status || {{}};
        document.getElementById("stat-gpu").textContent = gpu.device_name || "Unknown GPU";
        const vram = gpu.vram_total_mib ? (gpu.vram_total_mib / 1024).toFixed(1) + " GiB" : "CPU Ref";
        document.getElementById("stat-backend").textContent = (gpu.backend || "unknown") + " · " + vram;
        document.getElementById("backend-pill").textContent = gpu.backend || "unknown";
        if (h.active_model) {{
          document.getElementById("stat-model").textContent = h.active_model;
        }}
        if (typeof h.uptime_secs === "number") {{
          document.getElementById("stat-uptime").textContent = fmtUptime(h.uptime_secs);
        }}
        if (typeof h.requests_served === "number") {{
          document.getElementById("stat-reqs").textContent =
            fmtNum(h.requests_served) + " requests served · " + fmtNum(h.active_sessions) + " cached traces";
        }}
        const bondEl = document.getElementById("stat-bond");
        const bondSub = document.getElementById("stat-bond-sub");
        const bondPill = document.getElementById("bond-pill");
        if (bond.registered) {{
          const sol = (Number(bond.bond_lamports || 0) / 1e9).toFixed(2);
          bondEl.textContent = (bond.status || "active").toUpperCase() + " · " + sol + " SOL";
          bondSub.textContent = "Disputes: " + (bond.active_disputes || 0) + " · Slashes: " + (bond.slashed_count || 0);
          bondPill.textContent = "BOND " + sol + " SOL (" + (bond.status || "active").toUpperCase() + ")";
        }} else {{
          bondEl.textContent = (bond.status || "unconfigured").toUpperCase();
          bondPill.textContent = bondEl.textContent;
          bondSub.textContent = "Source: " + (bond.source || "unknown");
        }}
      }}
      if (iRes.ok) {{
        const info = await iRes.json();
        const lpt = Number((info.pricing && info.pricing.lamports_per_token) || 0);
        if (lpt > 0) {{
          const sol1m = (lpt * 1000000) / 1e9;
          const liveSolUsd = Math.max(1, Number((typeof quoteState !== "undefined" && quoteState.solUsd) || 60));
          const usd1m = sol1m * liveSolUsd;
          const usdDauntless1m = usd1m * 0.8;
          document.getElementById("stat-price").textContent = fmtNum(lpt) + (lpt === 1 ? " lamport / tok" : " lamports / tok");
          document.getElementById("stat-price-sub").textContent =
            sol1m.toFixed(4) + " SOL / 1M (~$" + usd1m.toFixed(2) + "/1M · ~$" + usdDauntless1m.toFixed(2) + " in $DAUNTLESS)";
        }}
      }}
      document.getElementById("last-refresh").textContent =
        "Live synced · " + new Date().toISOString().replace("T", " ").slice(0, 19) + " UTC";
    }} catch (err) {{
      document.getElementById("last-refresh").textContent = "Sync retrying...";
    }}
  }}

  document.querySelectorAll("[data-copy]").forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      const txt = btn.getAttribute("data-copy");
      if (navigator.clipboard && txt) {{
        navigator.clipboard.writeText(txt).then(function () {{
          const prev = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(function () {{ btn.textContent = prev; }}, 1400);
        }});
      }}
    }});
  }});

  document.querySelectorAll("[data-copy-target]").forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      const target = document.getElementById(btn.getAttribute("data-copy-target"));
      if (navigator.clipboard && target) {{
        navigator.clipboard.writeText(target.textContent).then(function () {{
          const prev = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(function () {{ btn.textContent = prev; }}, 1400);
        }});
      }}
    }});
  }});

  document.getElementById("btn-claim").addEventListener("click", async function () {{
    const sig = document.getElementById("claim-sig").value.trim();
    const existing = document.getElementById("claim-existing-key").value.trim();
    const out = document.getElementById("claim-out");
    if (!sig) {{
      out.className = "out-box err";
      out.textContent = "Enter a confirmed Solana transaction signature first.";
      return;
    }}
    out.className = "out-box ok";
    out.textContent = "Verifying transaction on Solana RPC...";
    try {{
      const payload = existing ? {{ tx_signature: sig, api_key: existing }} : {{ tx_signature: sig }};
      const res = await fetch("/v1/credits/claim", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const data = await res.json();
      if (!res.ok) {{
        out.className = "out-box err";
        out.textContent = "Error (" + res.status + "): " + (data.error || JSON.stringify(data));
      }} else {{
        out.className = "out-box ok";
        out.textContent = "";
        const lines = [];
        lines.push("API Key: " + data.api_key);
        lines.push("Payment Asset: " + (data.payment_asset || "SOL"));
        lines.push("Tokens Added: " + fmtNum(data.tokens_added));
        lines.push("Tokens Remaining: " + fmtNum(data.tokens_remaining));
        if (data.payment_asset === "DAUNTLESS") {{
          lines.push("$DAUNTLESS Received: " + Number(data.dauntless_received_ui || 0).toLocaleString("en-US", {{ maximumFractionDigits: 6 }}) + " $DAUNTLESS (20% off = 1.25x tokens)");
          lines.push("$DAUNTLESS Burned On-Chain (30%): " + Number(data.dauntless_burned_ui || 0).toLocaleString("en-US", {{ maximumFractionDigits: 6 }}) + " $DAUNTLESS");
        }} else {{
          lines.push("Lamports Received: " + fmtNum(data.lamports_received));
        }}
        lines.push("Save your API key — it is only shown once!");
        out.appendChild(document.createTextNode(lines.join("\n")));
        if (data.burn_tx_signature) {{
          out.appendChild(document.createTextNode("\nBurn Tx Proof: "));
          out.appendChild(makeLink(
            "https://solscan.io/tx/" + encodeURIComponent(data.burn_tx_signature),
            data.burn_tx_signature + " (View on Solscan →)"
          ));
          refreshCreditsMeta();
        }}
      }}
    }} catch (e) {{
      out.className = "out-box err";
      out.textContent = "Network error while claiming credits.";
    }}
  }});

  document.getElementById("btn-bal").addEventListener("click", async function () {{
    const key = document.getElementById("bal-key").value.trim();
    const out = document.getElementById("bal-out");
    if (!key) {{
      out.className = "out-box err";
      out.textContent = "Enter a dnt_... API key first.";
      return;
    }}
    out.className = "out-box ok";
    out.textContent = "Checking balance...";
    try {{
      const res = await fetch("/v1/credits/balance", {{
        headers: {{ "Authorization": "Bearer " + key }}
      }});
      const data = await res.json();
      if (!res.ok) {{
        out.className = "out-box err";
        out.textContent = "Error (" + res.status + "): " + (data.error || JSON.stringify(data));
      }} else {{
        out.className = "out-box ok";
        out.textContent =
          "Tokens Remaining: " + fmtNum(data.tokens_remaining) + "\n" +
          "Total Tokens Used: " + fmtNum(data.total_tokens_used) + "\n" +
          "Total Requests: " + fmtNum(data.total_requests);
      }}
    }} catch (e) {{
      out.className = "out-box err";
      out.textContent = "Network error while checking balance.";
    }}
  }});

  function shortKey(s, head, tail) {{
    s = String(s || "");
    head = head || 8;
    tail = tail || 6;
    if (s.length <= head + tail + 3) return s;
    return s.slice(0, head) + "..." + s.slice(-tail);
  }}

  function fmtSol(lamports) {{
    return (Number(lamports || 0) / 1e9).toFixed(4);
  }}

  function fmtUtc(unixSecs) {{
    if (!unixSecs) return "--";
    return new Date(Number(unixSecs) * 1000).toISOString().replace("T", " ").slice(0, 19) + "Z";
  }}

  function makeLink(href, text) {{
    const a = document.createElement("a");
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener";
    a.textContent = text;
    return a;
  }}

  async function runDemoPlayground(customPrompt) {{
    const input = document.getElementById("demo-prompt");
    const btn = document.getElementById("btn-demo-run");
    if (btn.disabled) return;
    const errBox = document.getElementById("demo-err");
    const resultBox = document.getElementById("demo-result");
    const prompt = (typeof customPrompt === "string" ? customPrompt : input.value).trim();
    if (!prompt) {{
      errBox.className = "out-box err";
      errBox.textContent = "Enter a prompt (1-500 chars) or click one of the preset chips above.";
      return;
    }}
    if (prompt.length > 500) {{
      errBox.className = "out-box err";
      errBox.textContent = "Prompt must be 500 characters or fewer.";
      return;
    }}
    errBox.className = "out-box ok";
    errBox.textContent = "Running live on RTX 3090 + generating 64-tile CUDA Graph DAUNTLESS_CC_R01 receipt & Tile-0 Merkle proof...";
    btn.disabled = true;
    document.querySelectorAll("[data-demo-chip]").forEach(el => el.disabled = true);
    btn.textContent = "Running…";
    try {{
      const res = await fetch("/v1/demo/chat", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ prompt: prompt }})
      }});
      const data = await res.json();
      if (!res.ok) {{
        errBox.className = "out-box err";
        if (res.status === 429 && data.retry_after_secs) {{
          errBox.textContent = "Rate limit reached (3 free calls/hr). Retry in " + fmtUptime(data.retry_after_secs) + " or mint an instant SOL API key below.";
        }} else {{
          errBox.textContent = "Demo error (" + res.status + "): " + (data.error || JSON.stringify(data));
        }}
        return;
      }}
      errBox.className = "out-box";
      errBox.textContent = "";
      resultBox.className = "demo-result visible";

      const receipt = data.dauntless_receipt || {{}};
      const proof = data.sample_tile_proof || {{}};
      const usage = data.usage || {{}};

      document.getElementById("demo-reply").textContent = data.reply || "(empty reply)";
      document.getElementById("demo-kpi-wall").textContent = "wall: " + fmtNum(data.wall_ms) + " ms";
      document.getElementById("demo-kpi-backend").textContent = "backend: " + (receipt.backend || "unknown");
      document.getElementById("demo-kpi-tokens").textContent =
        "tokens: " + fmtNum(usage.completion_tokens || 0) + " out (" + fmtNum(usage.total_tokens || 0) + " total)";
      document.getElementById("demo-kpi-rem").textContent =
        "remaining: " + (typeof data.remaining_demo_calls === "number" ? data.remaining_demo_calls : "?") + " / 3 this hr";
      document.getElementById("demo-remaining").textContent =
        (typeof data.remaining_demo_calls === "number" ? data.remaining_demo_calls : "?") + " / 3 free calls remaining this hour";

      document.getElementById("demo-sig").textContent = shortKey(receipt.receipt_sig_hex || "--", 18, 12);
      document.getElementById("demo-sig").title = receipt.receipt_sig_hex || "";
      document.getElementById("demo-root").textContent = shortKey(receipt.layer_merkle_root || "--", 18, 12);
      document.getElementById("demo-root").title = receipt.layer_merkle_root || "";
      document.getElementById("demo-sid").textContent = shortKey(receipt.session_id || "--", 18, 12);
      document.getElementById("demo-sid").title = receipt.session_id || "";
      document.getElementById("demo-tiles").textContent = String(receipt.verified_tiles || 64) + " Q4_K tiles";

      document.getElementById("demo-tile-idx").textContent = String(proof.global_tile_idx ?? 0);
      document.getElementById("demo-tile-depth").textContent = String(proof.proof_depth ?? 6) + " (64-tile binary Merkle tree)";
      document.getElementById("demo-tile-ix").textContent = fmtNum(proof.resolve_ix_bytes || 0) + " bytes";
      document.getElementById("demo-tile-leaf").textContent = shortKey(proof.leaf_hash_hex || "--", 18, 12);
      document.getElementById("demo-tile-leaf").title = proof.leaf_hash_hex || "";
    }} catch (e) {{
      errBox.className = "out-box err";
      errBox.textContent = "Network error while calling /v1/demo/chat.";
    }} finally {{
      btn.disabled = false;
      document.querySelectorAll("[data-demo-chip]").forEach(el => el.disabled = false);
      btn.textContent = "Run inference →";
    }}
  }}

  async function refreshNetworkNodes() {{
    const tbody = document.getElementById("network-tbody");
    try {{
      const res = await fetch("/v1/network/nodes", {{ cache: "no-store" }});
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      document.getElementById("net-kpi-active").textContent = "Active Nodes: " + fmtNum(data.active_nodes);
      document.getElementById("net-kpi-total").textContent = "Total Bonded: " + fmtNum(data.total_nodes);
      document.getElementById("net-kpi-sol").textContent = "Total Stake: " + fmtSol(data.total_bonded_lamports) + " SOL";
      document.getElementById("net-kpi-slashes").textContent = "Total Slashes: " + fmtNum(data.total_slashed_count);
      document.getElementById("network-meta").textContent =
        "Program " + shortKey(data.program_id, 6, 4) + " · cached " + fmtUtc(data.cached_at_unix);

      tbody.textContent = "";
      const nodes = data.nodes || [];
      if (!nodes.length) {{
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 8;
        td.style.color = "var(--muted)";
        td.textContent = "No bonded NodeBondAccounts found yet for this program.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }}
      nodes.forEach(function (n) {{
        const tr = document.createElement("tr");

        const tdPda = document.createElement("td");
        tdPda.appendChild(makeLink("https://solscan.io/account/" + encodeURIComponent(n.pda), shortKey(n.pda, 8, 6)));
        tdPda.title = n.pda;
        tr.appendChild(tdPda);

        const tdNode = document.createElement("td");
        tdNode.appendChild(makeLink("https://solscan.io/account/" + encodeURIComponent(n.node_pubkey), shortKey(n.node_pubkey, 8, 6)));
        tdNode.title = n.node_pubkey;
        tr.appendChild(tdNode);

        const tdEp = document.createElement("td");
        if (n.endpoint_url && String(n.endpoint_url).startsWith("https://")) {{
          const label = n.node_name ? (n.node_name + " · " + n.endpoint_url.replace(/^https:\/\//, "")) : n.endpoint_url.replace(/^https:\/\//, "");
          tdEp.appendChild(makeLink(n.endpoint_url, label));
          tdEp.title = [n.endpoint_url, n.gpu_model].filter(Boolean).join(" — ");
        }} else {{
          tdEp.style.color = "var(--muted)";
          tdEp.textContent = "--";
        }}
        tr.appendChild(tdEp);

        const tdSt = document.createElement("td");
        const st = String(n.status || "unknown").toLowerCase();
        const pill = document.createElement("span");
        pill.className = "status-pill " + (["active", "unbonding", "slashed"].includes(st) ? st : "inactive");
        pill.textContent = st;
        tdSt.appendChild(pill);
        tr.appendChild(tdSt);

        const tdBond = document.createElement("td");
        tdBond.textContent = fmtSol(n.bond_lamports) + " SOL";
        tdBond.title = fmtNum(n.bond_lamports) + " lamports";
        tr.appendChild(tdBond);

        const tdLocked = document.createElement("td");
        tdLocked.textContent = fmtSol(n.locked_bond_lamports) + " SOL";
        tr.appendChild(tdLocked);

        const tdDisp = document.createElement("td");
        tdDisp.textContent = fmtNum(n.active_disputes);
        tr.appendChild(tdDisp);

        const tdSlash = document.createElement("td");
        tdSlash.textContent = fmtNum(n.slashed_count);
        tr.appendChild(tdSlash);

        tbody.appendChild(tr);
      }});
    }} catch (e) {{
      tbody.textContent = "";
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.style.color = "var(--muted)";
      td.textContent = "Unable to load on-chain bonded GPU directory right now; retrying automatically.";
      tr.appendChild(td);
      tbody.appendChild(tr);
    }}
  }}

  async function refreshNetworkProofs() {{
    const tbody = document.getElementById("proofs-tbody");
    try {{
      const res = await fetch("/v1/network/proofs", {{ cache: "no-store" }});
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      document.getElementById("proofs-meta").textContent =
        "PropAMM · ComputeCourt · Neural Vault · synced " + fmtUtc(data.cached_at_unix);

      tbody.textContent = "";
      const txs = data.recent_transactions || [];
      if (!txs.length) {{
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 5;
        td.style.color = "var(--muted)";
        td.textContent = "Waiting for recent Solana Mainnet signatures (pinned landmark proofs above remain verifiable 24/7).";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }}
      txs.forEach(function (tx) {{
        const tr = document.createElement("tr");

        const tdFeed = document.createElement("td");
        const tag = document.createElement("span");
        tag.className = "feed-tag";
        tag.textContent = tx.feed_label || tx.feed_id;
        tdFeed.appendChild(tag);
        tr.appendChild(tdFeed);

        const tdSig = document.createElement("td");
        tdSig.appendChild(makeLink(tx.solscan_url || ("https://solscan.io/tx/" + encodeURIComponent(tx.signature)), shortKey(tx.signature, 12, 8)));
        tdSig.title = tx.signature;
        tr.appendChild(tdSig);

        const tdSlot = document.createElement("td");
        tdSlot.textContent = fmtNum(tx.slot);
        tr.appendChild(tdSlot);

        const tdTime = document.createElement("td");
        tdTime.textContent = fmtUtc(tx.block_time);
        tr.appendChild(tdTime);

        const tdOk = document.createElement("td");
        const pill = document.createElement("span");
        pill.className = "status-pill " + (tx.ok ? "active" : "slashed");
        pill.textContent = tx.ok ? "OK" : "ERR";
        tdOk.appendChild(pill);
        tr.appendChild(tdOk);

        tbody.appendChild(tr);
      }});
    }} catch (e) {{
      tbody.textContent = "";
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.style.color = "var(--muted)";
      td.textContent = "Unable to refresh live Mainnet proof feed right now; retrying automatically.";
      tr.appendChild(td);
      tbody.appendChild(tr);
    }}
  }}

  const demoInput = document.getElementById("demo-prompt");
  const demoCounter = document.getElementById("demo-char-count");
  if (demoInput && demoCounter) {{
    demoInput.addEventListener("input", function () {{
      demoCounter.textContent = String(demoInput.value.length);
    }});
    demoInput.addEventListener("keydown", function (ev) {{
      if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") {{
        runDemoPlayground();
      }}
    }});
  }}

  document.querySelectorAll("[data-demo-chip]").forEach(function (chip) {{
    chip.addEventListener("click", function () {{
      const txt = chip.getAttribute("data-demo-chip") || "";
      if (demoInput) {{
        demoInput.value = txt;
        if (demoCounter) demoCounter.textContent = String(txt.length);
      }}
      runDemoPlayground(txt);
    }});
  }});

  const demoBtn = document.getElementById("btn-demo-run");
  if (demoBtn) {{
    demoBtn.addEventListener("click", function () {{ runDemoPlayground(); }});
  }}

  const ACTIVE_MODEL = "{active_model}";
  const B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

  function base64ToBytes(b64) {{
    const bin = atob(String(b64 || "").trim());
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }}

  function bytesToBase64(bytes) {{
    let s = "";
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return btoa(s);
  }}

  function bytesToBase58(bytes) {{
    if (!bytes || !bytes.length) return "";
    const digits = [0];
    for (let i = 0; i < bytes.length; i++) {{
      let carry = bytes[i];
      for (let j = 0; j < digits.length; j++) {{
        carry += digits[j] << 8;
        digits[j] = carry % 58;
        carry = (carry / 58) | 0;
      }}
      while (carry > 0) {{
        digits.push(carry % 58);
        carry = (carry / 58) | 0;
      }}
    }}
    let out = "";
    for (let k = 0; k < bytes.length && bytes[k] === 0; k++) out += "1";
    for (let q = digits.length - 1; q >= 0; q--) out += B58_ALPHABET[digits[q]];
    return out;
  }}

  // Live quote state (hydrated from /v1/credits/quote)
  const quoteState = {{
    solUsd: 60.0,
    priceLamportsPerToken: {lpt},
    minDepositLamports: {min_dep_lamports},
    lamportsPerDauntless: 600,
    burnBps: 3000,
    discountBps: 2000,
    minDepositDauntlessUi: 0
  }};

  let selectedAsset = "DAUNTLESS";
  let selectedUsd = 5.0;

  function updatePayPreview() {{
    const payEl = document.getElementById("preview-pay");
    const paySubEl = document.getElementById("preview-pay-sub");
    const tokEl = document.getElementById("preview-tokens");
    const tokSubEl = document.getElementById("preview-tokens-sub");
    const burnEl = document.getElementById("preview-burn");
    const burnSubEl = document.getElementById("preview-burn-sub");
    const payBtn = document.getElementById("btn-pay-now");
    if (!payEl) return;

    const usd = Number(selectedUsd);
    if (!isFinite(usd) || usd <= 0) {{
      payEl.textContent = "--";
      tokEl.textContent = "--";
      burnEl.textContent = "--";
      return;
    }}

    const solUsd = Math.max(1, Number(quoteState.solUsd || 60));
    const lpt = Math.max(1, Number(quoteState.priceLamportsPerToken || 10));
    const lpd = Math.max(1, Number(quoteState.lamportsPerDauntless || 600));
    const minLamports = Number(quoteState.minDepositLamports || 10000000);
    const usdLamports = Math.round((usd / solUsd) * 1e9);

    if (selectedAsset === "DAUNTLESS") {{
      const dntUi = usdLamports / lpd;
      const burnUi = dntUi * (Number(quoteState.burnBps || 3000) / 10000);
      const discMult = 10000 / Math.max(1, 10000 - Number(quoteState.discountBps || 2000));
      const estTokens = Math.floor((usdLamports / lpt) * discMult);
      const minDntUi = minLamports / lpd;

      payEl.className = "v amber";
      payEl.textContent = dntUi.toLocaleString("en-US", {{ maximumFractionDigits: 2 }}) + " $DAUNTLESS";
      paySubEl.textContent =
        usdLamports < minLamports
          ? "Below min (~" + minDntUi.toLocaleString("en-US", {{ maximumFractionDigits: 0 }}) + " $DAUNTLESS)"
          : "~$" + usd.toFixed(2) + " @ $" + solUsd.toFixed(2) + "/SOL";
      tokEl.textContent = fmtNum(estTokens) + " tokens";
      tokSubEl.textContent = "Includes 20% $DAUNTLESS discount (1.25x tokens)";
      burnEl.className = "v amber";
      burnEl.textContent = burnUi.toLocaleString("en-US", {{ maximumFractionDigits: 2 }}) + " $DAUNTLESS";
      burnSubEl.textContent = "30% permanently burned on-chain";
      if (payBtn) payBtn.className = "btn pay-cta amber-cta";
    }} else {{
      const solUi = usdLamports / 1e9;
      const estTokens = Math.floor(usdLamports / lpt);
      const minSolUi = minLamports / 1e9;

      payEl.className = "v green";
      payEl.textContent = solUi.toFixed(4) + " SOL";
      paySubEl.textContent =
        usdLamports < minLamports
          ? "Below minimum deposit (" + minSolUi.toFixed(4) + " SOL)"
          : "~$" + usd.toFixed(2) + " @ $" + solUsd.toFixed(2) + "/SOL";
      tokEl.textContent = fmtNum(estTokens) + " tokens";
      tokSubEl.textContent = fmtNum(lpt) + " lamports / token (standard SOL rate)";
      burnEl.className = "v";
      burnEl.textContent = "0 $DAUNTLESS";
      burnSubEl.textContent = "Switch to $DAUNTLESS for 20% off + 30% burn";
      if (payBtn) payBtn.className = "btn pay-cta";
    }}
  }}

  // Mode tabs
  document.querySelectorAll("[data-credits-tab]").forEach(function (tabBtn) {{
    tabBtn.addEventListener("click", function () {{
      const mode = tabBtn.getAttribute("data-credits-tab");
      document.querySelectorAll("[data-credits-tab]").forEach(function (b) {{
        const on = b.getAttribute("data-credits-tab") === mode;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", String(on));
      }});
      document.getElementById("panel-buy").classList.toggle("active", mode === "buy");
      document.getElementById("panel-holder").classList.toggle("active", mode === "holder");
    }});
  }});

  // Asset toggle
  document.querySelectorAll("[data-asset]").forEach(function (assetBtn) {{
    assetBtn.addEventListener("click", function () {{
      selectedAsset = assetBtn.getAttribute("data-asset") || "DAUNTLESS";
      document.querySelectorAll("[data-asset]").forEach(function (b) {{
        b.classList.toggle("active", b.getAttribute("data-asset") === selectedAsset);
      }});
      const step3 = document.getElementById("step-3");
      if (step3) {{
        step3.textContent = selectedAsset === "DAUNTLESS"
          ? "3. Burning 30% & minting key…"
          : "3. Verifying & minting key…";
      }}
      updatePayPreview();
    }});
  }});

  // USD presets & custom input
  const customUsdInput = document.getElementById("buy-custom-usd");
  document.querySelectorAll("[data-usd]").forEach(function (presetBtn) {{
    presetBtn.addEventListener("click", function () {{
      const val = Number(presetBtn.getAttribute("data-usd") || 5);
      selectedUsd = val;
      if (customUsdInput) customUsdInput.value = String(val);
      document.querySelectorAll("[data-usd]").forEach(function (b) {{
        b.classList.toggle("active", b === presetBtn);
      }});
      updatePayPreview();
    }});
  }});
  if (customUsdInput) {{
    customUsdInput.addEventListener("input", function () {{
      const val = Number(customUsdInput.value);
      selectedUsd = val;
      document.querySelectorAll("[data-usd]").forEach(function (b) {{
        b.classList.toggle("active", Number(b.getAttribute("data-usd")) === val);
      }});
      updatePayPreview();
    }});
  }}

  // =========================================================================
  // Solana Wallet Discovery (Wallet Standard + Legacy Phantom/Solflare/Backpack)
  // =========================================================================
  const stdWallets = [];
  let activeWallet = null; // {{ kind: "standard"|"legacy", name, address, wallet?, account?, provider? }}

  function registerStandardWallet(wallet) {{
    if (!wallet || !wallet.features || !wallet.features["standard:connect"]) return;
    const chains = Array.isArray(wallet.chains) ? wallet.chains : [];
    const hasSolana =
      chains.some(function (c) {{ return String(c).startsWith("solana:"); }}) ||
      Boolean(wallet.features["solana:signAndSendTransaction"] || wallet.features["solana:signMessage"]);
    if (!hasSolana) return;
    const name = String(wallet.name || "Solana Wallet");
    if (!stdWallets.some(function (w) {{ return w.name === name; }})) {{
      stdWallets.push(wallet);
      renderWalletBar();
    }}
  }}

  function initWalletStandardDiscovery() {{
    const api = {{ register: registerStandardWallet }};
    window.addEventListener("wallet-standard:register-wallet", function (ev) {{
      if (ev && typeof ev.detail === "function") {{
        try {{ ev.detail(api); }} catch (_) {{}}
      }}
    }});
    try {{
      window.dispatchEvent(new CustomEvent("wallet-standard:app-ready", {{ detail: api }}));
    }} catch (_) {{}}
    try {{
      if (Array.isArray(navigator.wallets)) {{
        navigator.wallets.forEach(function (cb) {{
          if (typeof cb === "function") {{
            try {{ cb(api); }} catch (_) {{}}
          }}
        }});
      }}
    }} catch (_) {{}}
  }}

  function getAvailableWallets() {{
    const list = [];
    const seen = new Set();
    stdWallets.forEach(function (w) {{
      const key = String(w.name || "Wallet").toLowerCase();
      if (!seen.has(key)) {{
        seen.add(key);
        list.push({{ kind: "standard", name: String(w.name || "Solana Wallet"), wallet: w }});
      }}
    }});
    const legacyCandidates = [
      {{ name: "Phantom", provider: window.phantom && window.phantom.solana }},
      {{ name: "Solflare", provider: window.solflare }},
      {{ name: "Backpack", provider: (window.backpack && window.backpack.solana) || window.backpack }},
      {{ name: "Solana Wallet", provider: window.solana }}
    ];
    legacyCandidates.forEach(function (c) {{
      const p = c.provider;
      if (!p || typeof p.connect !== "function") return;
      const inferredName = p.isPhantom ? "Phantom" : (p.isSolflare ? "Solflare" : (p.isBackpack ? "Backpack" : c.name));
      const key = inferredName.toLowerCase();
      if (!seen.has(key)) {{
        seen.add(key);
        list.push({{ kind: "legacy", name: inferredName, provider: p }});
      }}
    }});
    return list;
  }}

  async function connectWalletEntry(entry) {{
    if (entry.kind === "standard") {{
      const res = await entry.wallet.features["standard:connect"].connect();
      const account = (res && res.accounts && res.accounts[0]) || (entry.wallet.accounts && entry.wallet.accounts[0]);
      if (!account || !account.address) {{
        throw new Error("Wallet connected but returned no Solana account.");
      }}
      activeWallet = {{
        kind: "standard",
        name: entry.name,
        address: String(account.address),
        wallet: entry.wallet,
        account: account
      }};
    }} else {{
      const res = await entry.provider.connect();
      const pk = (res && res.publicKey) || entry.provider.publicKey;
      if (!pk) {{
        throw new Error("Wallet connected but returned no publicKey.");
      }}
      activeWallet = {{
        kind: "legacy",
        name: entry.name,
        address: typeof pk.toBase58 === "function" ? pk.toBase58() : String(pk),
        provider: entry.provider
      }};
    }}
    renderWalletBar();
    return activeWallet;
  }}

  async function disconnectActiveWallet() {{
    const cur = activeWallet;
    activeWallet = null;
    if (cur) {{
      try {{
        if (cur.kind === "standard" && cur.wallet && cur.wallet.features["standard:disconnect"]) {{
          await cur.wallet.features["standard:disconnect"].disconnect();
        }} else if (cur.kind === "legacy" && cur.provider && typeof cur.provider.disconnect === "function") {{
          await cur.provider.disconnect();
        }}
      }} catch (_) {{}}
    }}
    renderWalletBar();
  }}

  function renderWalletBar() {{
    const dot = document.getElementById("wallet-dot");
    const label = document.getElementById("wallet-status-label");
    const sub = document.getElementById("wallet-status-sub");
    const actions = document.getElementById("wallet-actions");
    if (!actions) return;
    actions.textContent = "";

    if (activeWallet) {{
      dot.className = "wallet-dot connected";
      label.textContent = shortKey(activeWallet.address, 4, 4) + " · " + activeWallet.name;
      label.title = activeWallet.address;
      sub.textContent = "Connected on Solana Mainnet · Ready for 1-click sign & pay";
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "wallet-btn";
      copyBtn.textContent = "Copy Pubkey";
      copyBtn.addEventListener("click", function () {{
        if (navigator.clipboard) {{
          navigator.clipboard.writeText(activeWallet.address);
          copyBtn.textContent = "Copied!";
          setTimeout(function () {{ copyBtn.textContent = "Copy Pubkey"; }}, 1200);
        }}
      }});
      const discBtn = document.createElement("button");
      discBtn.type = "button";
      discBtn.className = "wallet-btn";
      discBtn.textContent = "Disconnect";
      discBtn.addEventListener("click", function () {{ disconnectActiveWallet(); }});
      actions.appendChild(copyBtn);
      actions.appendChild(discBtn);
      return;
    }}

    dot.className = "wallet-dot";
    const wallets = getAvailableWallets();
    if (wallets.length > 0) {{
      label.textContent = "Connect Solana wallet for 1-click API keys";
      sub.textContent = wallets.length + " Solana wallet" + (wallets.length === 1 ? "" : "s") + " detected in your browser";
      wallets.forEach(function (entry, idx) {{
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "wallet-btn" + (idx === 0 ? " primary" : "");
        btn.textContent = "Connect " + entry.name;
        btn.addEventListener("click", async function () {{
          btn.disabled = true;
          try {{
            await connectWalletEntry(entry);
          }} catch (err) {{
            sub.textContent = "Connect cancelled: " + (err && err.message ? err.message : String(err));
          }} finally {{
            btn.disabled = false;
          }}
        }});
        actions.appendChild(btn);
      }});
    }} else {{
      label.textContent = "No Solana wallet extension detected";
      sub.textContent = "Install Phantom, Solflare, or Backpack — or use the CLI drawer below";
      const links = document.createElement("div");
      links.className = "wallet-install-links";
      links.appendChild(makeLink("https://phantom.app/", "Install Phantom ↗"));
      links.appendChild(makeLink("https://solflare.com/", "Install Solflare ↗"));
      links.appendChild(makeLink("https://backpack.app/", "Install Backpack ↗"));
      actions.appendChild(links);
    }}
  }}

  async function ensureConnectedWallet() {{
    if (activeWallet) return activeWallet;
    const wallets = getAvailableWallets();
    if (!wallets.length) {{
      throw new Error("No Solana wallet extension detected. Install Phantom, Solflare, or Backpack (or use the Advanced / CLI drawer below).");
    }}
    return await connectWalletEntry(wallets[0]);
  }}

  async function signAndSendTxWithWallet(walletState, txBase64, messageBase64, blockhash) {{
    const txBytes = base64ToBytes(txBase64);
    const msgBytes = base64ToBytes(messageBase64);

    if (walletState.kind === "standard") {{
      const feat = walletState.wallet.features["solana:signAndSendTransaction"];
      if (!feat || typeof feat.signAndSendTransaction !== "function") {{
        throw new Error(walletState.name + " does not expose solana:signAndSendTransaction.");
      }}
      const res = await feat.signAndSendTransaction({{
        transaction: txBytes,
        account: walletState.account,
        chain: "solana:mainnet"
      }});
      const first = Array.isArray(res) ? res[0] : res;
      const sig = first && first.signature;
      if (!sig) throw new Error("Wallet did not return a transaction signature.");
      return typeof sig === "string" ? sig : bytesToBase58(new Uint8Array(sig));
    }}

    // Legacy provider fallback (Phantom provider.request or provider.signAndSendTransaction)
    const provider = walletState.provider;
    if (provider && typeof provider.request === "function") {{
      try {{
        const r = await provider.request({{
          method: "signAndSendTransaction",
          params: {{ message: bytesToBase58(msgBytes) }}
        }});
        const sig = r && (r.signature || r);
        if (typeof sig === "string" && sig.length > 30) return sig;
      }} catch (reqErr) {{
        // If user explicitly rejected, surface immediately
        if (reqErr && (reqErr.code === 4001 || /reject|cancel/i.test(String(reqErr.message || "")))) {{
          throw reqErr;
        }}
      }}
    }}

    if (provider && typeof provider.signAndSendTransaction === "function") {{
      const txShim = {{
        serialize: function () {{ return txBytes; }},
        serializeMessage: function () {{ return msgBytes; }},
        recentBlockhash: blockhash,
        signatures: []
      }};
      const r = await provider.signAndSendTransaction(txShim);
      const sig = r && (r.signature || r);
      if (typeof sig === "string") return sig;
      if (sig instanceof Uint8Array) return bytesToBase58(sig);
    }}

    throw new Error("This wallet provider could not sign raw Solana transactions. Please update Phantom / Solflare / Backpack to enable Wallet Standard.");
  }}

  async function signMessageWithWallet(walletState, messageStr) {{
    const msgBytes = new TextEncoder().encode(messageStr);
    if (walletState.kind === "standard") {{
      const feat = walletState.wallet.features["solana:signMessage"];
      if (!feat || typeof feat.signMessage !== "function") {{
        throw new Error(walletState.name + " does not support solana:signMessage.");
      }}
      const res = await feat.signMessage({{
        message: msgBytes,
        account: walletState.account
      }});
      const first = Array.isArray(res) ? res[0] : res;
      const sig = first && first.signature;
      if (!sig) throw new Error("Wallet did not return a message signature.");
      return bytesToBase64(new Uint8Array(sig));
    }}

    const provider = walletState.provider;
    if (!provider || typeof provider.signMessage !== "function") {{
      throw new Error(walletState.name + " does not support off-chain message signing.");
    }}
    const res = await provider.signMessage(msgBytes, "utf8");
    const sig = res instanceof Uint8Array ? res : (res && res.signature);
    if (!sig) throw new Error("Wallet did not return a message signature.");
    return bytesToBase64(new Uint8Array(sig));
  }}

  function setPayStepState(stepIndex, status) {{
    const container = document.getElementById("pay-steps");
    if (container) container.classList.add("visible");
    for (let i = 1; i <= 4; i++) {{
      const el = document.getElementById("step-" + i);
      if (!el) continue;
      if (i < stepIndex) {{
        el.className = "pay-step done";
      }} else if (i === stepIndex) {{
        el.className = "pay-step " + status;
      }} else {{
        el.className = "pay-step";
      }}
    }}
  }}

  function showIssuedKeyCard(opts) {{
    const card = document.getElementById("issued-key-card");
    const titleEl = document.getElementById("issued-title");
    const subEl = document.getElementById("issued-subtitle");
    const keyEl = document.getElementById("issued-key-val");
    const metaEl = document.getElementById("issued-meta");
    const linksEl = document.getElementById("issued-links");
    const curlEl = document.getElementById("issued-curl");
    if (!card) return;

    titleEl.textContent = opts.title || "API Key Ready — Save This Key Now!";
    subEl.textContent = opts.subtitle || "Shown once — copy it now";
    keyEl.textContent = opts.apiKey;
    metaEl.textContent = "";
    (opts.pills || []).forEach(function (p) {{
      const span = document.createElement("span");
      span.className = "kpi-pill" + (p.cls ? " " + p.cls : "");
      span.textContent = p.text;
      metaEl.appendChild(span);
    }});

    linksEl.textContent = "";
    (opts.links || []).forEach(function (lk) {{
      linksEl.appendChild(makeLink(lk.href, lk.label));
    }});

    curlEl.textContent =
      'curl -sS https://compute.dauntless.rip/v1/chat/completions \\\n' +
      '  -H "Authorization: Bearer ' + opts.apiKey + '" \\\n' +
      '  -H "Content-Type: application/json" \\\n' +
      '  -d \'{{"model":"' + ACTIVE_MODEL + '","messages":[{{"role":"user","content":"Hello verifiable GPU!"}}],"max_tokens":128}}\'';

    card.classList.add("visible");
    card.scrollIntoView({{ behavior: "smooth", block: "nearest" }});
  }}

  const copyIssuedBtn = document.getElementById("btn-copy-issued-key");
  if (copyIssuedBtn) {{
    copyIssuedBtn.addEventListener("click", function () {{
      const val = document.getElementById("issued-key-val").textContent.trim();
      if (navigator.clipboard && val) {{
        navigator.clipboard.writeText(val).then(function () {{
          copyIssuedBtn.textContent = "Copied!";
          setTimeout(function () {{ copyIssuedBtn.textContent = "Copy API Key"; }}, 1500);
        }});
      }}
    }});
  }}

  // 1-Click Pay & Get API Key flow
  const payNowBtn = document.getElementById("btn-pay-now");
  if (payNowBtn) {{
    payNowBtn.addEventListener("click", async function () {{
      const out = document.getElementById("pay-out");
      const existingKey = (document.getElementById("buy-existing-key").value || "").trim();
      out.className = "out-box";
      out.textContent = "";

      const usd = Number(selectedUsd);
      if (!isFinite(usd) || usd <= 0) {{
        out.className = "out-box err";
        out.textContent = "Select a USD preset ($2 / $5 / $10 / $25) or enter a valid custom amount.";
        return;
      }}

      payNowBtn.disabled = true;
      const prevBtnText = payNowBtn.textContent;
      let txSig = null;

      try {{
        setPayStepState(1, "active");
        payNowBtn.textContent = "Building transaction…";
        const walletState = await ensureConnectedWallet();

        const buildRes = await fetch("/v1/credits/build-tx", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{
            payer: walletState.address,
            asset: selectedAsset,
            amount_usd: usd
          }})
        }});
        const built = await buildRes.json();
        if (!buildRes.ok) {{
          throw new Error(built.error || ("Build failed (HTTP " + buildRes.status + ")"));
        }}

        payNowBtn.textContent = "Approve in " + walletState.name + "…";
        txSig = await signAndSendTxWithWallet(
          walletState,
          built.tx_base64,
          built.message_base64,
          built.blockhash
        );

        // Step 2 & 3: Poll /v1/credits/claim every 1.5s up to 35s
        setPayStepState(2, "active");
        payNowBtn.textContent = "Confirming on Solana…";
        const deadline = Date.now() + 35000;
        let claimed = null;
        let lastErr = "Transaction still confirming on Solana.";
        let attempt = 0;

        while (Date.now() < deadline) {{
          attempt++;
          if (attempt >= 2) {{
            setPayStepState(3, "active");
            payNowBtn.textContent = selectedAsset === "DAUNTLESS"
              ? "Burning 30% & minting key…"
              : "Minting API key…";
          }}
          const claimPayload = existingKey
            ? {{ tx_signature: txSig, api_key: existingKey }}
            : {{ tx_signature: txSig }};
          const cRes = await fetch("/v1/credits/claim", {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify(claimPayload)
          }});
          const cData = await cRes.json();
          if (cRes.ok) {{
            claimed = cData;
            break;
          }}
          lastErr = cData.error || ("HTTP " + cRes.status);
          // 404 = not yet confirmed on Solana; 502 = transient RPC/burn retryable
          if (cRes.status !== 404 && cRes.status !== 502) {{
            throw new Error(lastErr);
          }}
          await new Promise(function (r) {{ setTimeout(r, 1500); }});
        }}

        if (!claimed) {{
          // Pre-fill manual drawer so user never loses their tx signature
          const manualSig = document.getElementById("claim-sig");
          const drawer = document.getElementById("manual-drawer");
          if (manualSig) manualSig.value = txSig;
          if (drawer) drawer.open = true;
          throw new Error(
            "Payment broadcast (" + txSig + ") is still confirming on Solana (" + lastErr +
            "). Your tx signature has been pre-filled in the Advanced / CLI drawer below — click Claim API Key in a few seconds!"
          );
        }}

        setPayStepState(4, "done");
        const pills = [
          {{ text: "+" + fmtNum(claimed.tokens_added) + " tokens added", cls: "green" }},
          {{ text: "Balance: " + fmtNum(claimed.tokens_remaining) + " tokens", cls: "" }},
          {{ text: "Asset: " + (claimed.payment_asset || selectedAsset), cls: "amber" }}
        ];
        if (claimed.payment_asset === "DAUNTLESS" && claimed.dauntless_burned_ui) {{
          pills.push({{
            text: "Burned: " + Number(claimed.dauntless_burned_ui).toLocaleString("en-US", {{ maximumFractionDigits: 2 }}) + " $DAUNTLESS (30%)",
            cls: "amber"
          }});
        }}
        const links = [
          {{ href: "https://solscan.io/tx/" + encodeURIComponent(claimed.tx_signature), label: "Payment Tx on Solscan ↗" }}
        ];
        if (claimed.burn_tx_signature) {{
          links.push({{
            href: "https://solscan.io/tx/" + encodeURIComponent(claimed.burn_tx_signature),
            label: "30% On-Chain Burn Tx on Solscan ↗"
          }});
        }}

        showIssuedKeyCard({{
          title: claimed.payment_asset === "DAUNTLESS"
            ? "$DAUNTLESS Payment Confirmed & 30% Burned!"
            : "SOL Payment Confirmed — API Key Ready!",
          subtitle: "Save your dnt_... key — shown once",
          apiKey: claimed.api_key,
          pills: pills,
          links: links
        }});
        refreshCreditsMeta();
      }} catch (err) {{
        setPayStepState(txSig ? 3 : 1, "error");
        out.className = "out-box err";
        out.textContent = (err && err.message) ? err.message : String(err);
      }} finally {{
        payNowBtn.disabled = false;
        payNowBtn.textContent = prevBtnText;
      }}
    }});
  }}

  // 1-Click Free $DAUNTLESS Holder Key flow
  const holderClaimBtn = document.getElementById("btn-holder-claim");
  if (holderClaimBtn) {{
    holderClaimBtn.addEventListener("click", async function () {{
      const out = document.getElementById("holder-out");
      const existingKey = (document.getElementById("holder-existing-key").value || "").trim();
      out.className = "out-box";
      out.textContent = "";

      holderClaimBtn.disabled = true;
      const prevText = holderClaimBtn.textContent;
      try {{
        holderClaimBtn.textContent = "Connecting wallet…";
        const walletState = await ensureConnectedWallet();

        holderClaimBtn.textContent = "Fetching challenge…";
        const chRes = await fetch("/v1/credits/holder-challenge", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ wallet: walletState.address }})
        }});
        const ch = await chRes.json();
        if (!chRes.ok) {{
          throw new Error(ch.error || ("Challenge failed (HTTP " + chRes.status + ")"));
        }}

        holderClaimBtn.textContent = "Sign free message in " + walletState.name + "…";
        const sigB64 = await signMessageWithWallet(walletState, ch.message);

        holderClaimBtn.textContent = "Verifying $DAUNTLESS balance…";
        const claimBody = {{
          wallet: walletState.address,
          nonce: ch.nonce,
          signature_base64: sigB64
        }};
        if (existingKey) claimBody.api_key = existingKey;

        const clRes = await fetch("/v1/credits/holder-claim", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(claimBody)
        }});
        const cl = await clRes.json();
        if (!clRes.ok) {{
          if (clRes.status === 429 && cl.retry_after_secs) {{
            throw new Error("Daily free allowance already claimed. Next refresh in " + fmtUptime(cl.retry_after_secs) + ".");
          }}
          throw new Error(cl.error || ("Holder claim failed (HTTP " + clRes.status + ")"));
        }}

        showIssuedKeyCard({{
          title: "$DAUNTLESS Holder Verified — 100K Free Tokens Ready!",
          subtitle: "Next 24h refresh: " + fmtUtc(cl.next_refresh_unix),
          apiKey: cl.api_key,
          pills: [
            {{ text: "+" + fmtNum(cl.tokens_added) + " free tokens", cls: "green" }},
            {{ text: "Balance: " + fmtNum(cl.tokens_remaining) + " tokens", cls: "" }},
            {{ text: "Verified Holding: " + Number(cl.dauntless_balance_ui || 0).toLocaleString("en-US", {{ maximumFractionDigits: 0 }}) + " $DAUNTLESS", cls: "amber" }}
          ],
          links: [
            {{ href: "https://solscan.io/account/" + encodeURIComponent(cl.wallet), label: "Verified Wallet on Solscan ↗" }}
          ]
        }});
      }} catch (err) {{
        out.className = "out-box err";
        out.textContent = (err && err.message) ? err.message : String(err);
      }} finally {{
        holderClaimBtn.disabled = false;
        holderClaimBtn.textContent = prevText;
      }}
    }});
  }}

  async function refreshCreditsMeta() {{
    try {{
      const [bRes, qRes] = await Promise.all([
        fetch("/v1/credits/burns", {{ cache: "no-store" }}),
        fetch("/v1/credits/quote", {{ cache: "no-store" }})
      ]);
      if (bRes.ok) {{
        const b = await bRes.json();
        const burnedUi = Number(b.total_dauntless_burned_ui || 0);
        const purchases = Number(b.total_dauntless_purchases || 0);
        const burnedEl = document.getElementById("stat-dauntless-burned");
        const burnedSub = document.getElementById("stat-dauntless-burned-sub");
        if (burnedEl) {{
          burnedEl.textContent = burnedUi.toLocaleString("en-US", {{ maximumFractionDigits: 2 }}) + " $DAUNTLESS";
        }}
        if (burnedSub) {{
          burnedSub.textContent = fmtNum(purchases) + " purchases · " + (Number(b.burn_bps || 3000) / 100).toFixed(0) + "% burned on-chain";
        }}
      }}
      if (qRes.ok) {{
        const q = await qRes.json();
        if (typeof q.sol_usd_price === "number" && q.sol_usd_price > 0) {{
          quoteState.solUsd = q.sol_usd_price;
        }}
        if (typeof q.price_lamports_per_token === "number" && q.price_lamports_per_token > 0) {{
          quoteState.priceLamportsPerToken = q.price_lamports_per_token;
          const sol1m = (q.price_lamports_per_token * 1000000) / 1e9;
          const usd1m = sol1m * Math.max(1, Number(quoteState.solUsd || 60));
          const usdD1m = usd1m * 0.8;
          const sp = document.getElementById("stat-price");
          const sps = document.getElementById("stat-price-sub");
          if (sp) sp.textContent = fmtNum(q.price_lamports_per_token) + (q.price_lamports_per_token === 1 ? " lamport / tok" : " lamports / tok");
          if (sps) sps.textContent = sol1m.toFixed(4) + " SOL / 1M (~$" + usd1m.toFixed(2) + "/1M · ~$" + usdD1m.toFixed(2) + " in $DAUNTLESS)";
        }}
        if (typeof q.min_deposit_lamports === "number" && q.min_deposit_lamports > 0) {{
          quoteState.minDepositLamports = q.min_deposit_lamports;
        }}
        const d = q.dauntless;
        if (d) {{
          if (typeof d.lamports_per_dauntless === "number" && d.lamports_per_dauntless > 0) {{
            quoteState.lamportsPerDauntless = d.lamports_per_dauntless;
          }}
          if (typeof d.burn_bps === "number") quoteState.burnBps = d.burn_bps;
          if (typeof d.discount_bps === "number") quoteState.discountBps = d.discount_bps;
          if (typeof d.min_deposit_dauntless_ui === "number") quoteState.minDepositDauntlessUi = d.min_deposit_dauntless_ui;

          const metaText =
            "Pay in $DAUNTLESS · " + fmtNum(d.lamports_per_dauntless) + " lamports/$DAUNTLESS · 1,000 = " +
            fmtNum(d.tokens_per_1000_dauntless) + " tokens · 30% burned";
          const metaEl = document.getElementById("dauntless-quote-meta");
          if (metaEl) metaEl.textContent = metaText;
          const drawerMeta = document.getElementById("dauntless-drawer-meta");
          if (drawerMeta) {{
            drawerMeta.textContent =
              "Live quote: " + fmtNum(d.lamports_per_dauntless) + " lamports/$DAUNTLESS (" + (d.price_source || "live") +
              ") · min " + Number(d.min_deposit_dauntless_ui || 0).toLocaleString("en-US", {{ maximumFractionDigits: 2 }}) +
              " $DAUNTLESS · 30% burned on-chain";
          }}
        }}
        updatePayPreview();
      }}
    }} catch (e) {{
      // Keep previous rendered values on transient error
    }}
  }}

  initWalletStandardDiscovery();
  renderWalletBar();
  setTimeout(renderWalletBar, 350);
  setTimeout(renderWalletBar, 1200);
  updatePayPreview();

  refreshLive();
  refreshCreditsMeta();
  refreshNetworkNodes();
  refreshNetworkProofs();
  setInterval(refreshLive, 10000);
  setInterval(refreshCreditsMeta, 30000);
  setInterval(refreshNetworkNodes, 60000);
  setInterval(refreshNetworkProofs, 30000);
}})();
</script>
</body>
</html>
"##
    )
}
