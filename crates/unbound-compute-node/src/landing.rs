//! Public landing & live status page (`GET /`) for `https://compute.dauntless.rip`.
//!
//! Zero external CDN dependencies: pure inline CSS matching the `dauntless.rip` dark phosphor
//! terminal aesthetic plus tiny vanilla JS that auto-refreshes live stats from `/health`,
//! `/v1/node-info`, and `/v1/credits/quote`, and powers interactive self-serve SOL credit claims.

use crate::server::AppState;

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
    // Reference estimate at $150/SOL; clearly labeled as approximate.
    let approx_usd_per_1m = sol_per_1m * 150.0;
    let min_dep_lamports = state.config.min_deposit_lamports;
    let min_dep_sol = min_dep_lamports as f64 / 1e9;
    let min_dep_tokens = min_dep_lamports / lpt.max(1);
    let uptime_secs = state.uptime_secs();
    let requests_served = state.requests_served();

    format!(
        r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DAUNTLESS COMPUTE // {node_name} — Verifiable Solana GPU Inference</title>
<meta name="description" content="Permissionless, cryptographically verifiable OpenAI-compatible GPU inference backed by Solana ComputeCourt slashing bonds." />
<style>
  :root {{
    --bg: #030309;
    --surface: #0b0d10;
    --surface-2: #11151b;
    --border: #1e2630;
    --border-hi: #2b3847;
    --phosphor: #00ff66;
    --phosphor-dim: rgba(0, 255, 102, 0.14);
    --amber: #ffb000;
    --amber-dim: rgba(255, 176, 0, 0.14);
    --danger: #ff3b5c;
    --text: #f2f5f9;
    --muted: #7f8d9c;
    --mono: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background:
      radial-gradient(900px 420px at 15% -10%, rgba(0, 255, 102, 0.08), transparent 60%),
      radial-gradient(700px 360px at 85% 0%, rgba(255, 176, 0, 0.06), transparent 60%),
      var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.55;
    min-height: 100vh;
  }}
  a {{ color: var(--phosphor); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code, pre, .mono {{ font-family: var(--mono); }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px 18px 64px; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 26px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; font-family: var(--mono); font-weight: 700; letter-spacing: 0.06em; font-size: 15px; }}
  .pulse {{
    width: 10px; height: 10px; border-radius: 50%; background: var(--phosphor);
    box-shadow: 0 0 12px var(--phosphor);
    animation: pulse 2s infinite;
  }}
  @keyframes pulse {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50% {{ opacity: 0.45; transform: scale(0.86); }}
  }}
  .nav-links {{ display: flex; flex-wrap: wrap; gap: 14px; font-family: var(--mono); font-size: 12px; }}
  .nav-links a {{ color: var(--muted); }}
  .nav-links a:hover {{ color: var(--phosphor); }}
  .hero {{ margin-bottom: 26px; }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 6px;
    font-family: var(--mono); font-size: 11px; letter-spacing: 0.05em; text-transform: uppercase;
    padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border-hi);
    background: var(--surface-2); color: var(--muted);
  }}
  .badge.ok {{ border-color: rgba(0, 255, 102, 0.45); background: var(--phosphor-dim); color: var(--phosphor); }}
  .badge.amber {{ border-color: rgba(255, 176, 0, 0.45); background: var(--amber-dim); color: var(--amber); }}
  h1 {{ margin: 0 0 10px; font-size: clamp(26px, 4vw, 38px); line-height: 1.15; letter-spacing: -0.02em; }}
  .subtitle {{ margin: 0; color: var(--muted); max-width: 780px; font-size: 15px; }}
  .grid-stats {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin: 22px 0 28px;
  }}
  .stat {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px;
  }}
  .stat-label {{ font-family: var(--mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); }}
  .stat-val {{ font-family: var(--mono); font-size: 17px; font-weight: 700; margin-top: 4px; color: var(--text); word-break: break-word; }}
  .stat-val.green {{ color: var(--phosphor); }}
  .stat-val.amber {{ color: var(--amber); }}
  .stat-sub {{ font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 3px; }}
  .section {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; margin-bottom: 20px;
  }}
  .section-head {{
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between;
    gap: 8px; margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px;
  }}
  .section h2 {{
    margin: 0; font-family: var(--mono); font-size: 15px; letter-spacing: 0.04em;
    text-transform: uppercase; color: var(--phosphor);
  }}
  .section-meta {{ font-family: var(--mono); font-size: 12px; color: var(--muted); }}
  .chain-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }}
  .chain-card {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 12px 14px;
  }}
  .chain-card .k {{ font-family: var(--mono); font-size: 11px; color: var(--muted); text-transform: uppercase; }}
  .chain-card .v {{ font-family: var(--mono); font-size: 12.5px; margin-top: 4px; word-break: break-all; color: var(--text); }}
  .chain-card .actions {{ margin-top: 8px; display: flex; gap: 10px; align-items: center; font-family: var(--mono); font-size: 11px; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  .code-wrap {{ position: relative; margin-top: 10px; }}
  pre {{
    margin: 0; background: #05070b; border: 1px solid var(--border); border-radius: 8px;
    padding: 14px; overflow-x: auto; font-size: 12.5px; line-height: 1.5; color: #d8e6f2;
  }}
  .copy-btn {{
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border-hi);
    border-radius: 6px; padding: 4px 9px; font-family: var(--mono); font-size: 11px;
    cursor: pointer; transition: border-color 0.15s, color 0.15s;
  }}
  .copy-btn:hover {{ border-color: var(--phosphor); color: var(--phosphor); }}
  .code-wrap .copy-btn {{ position: absolute; top: 8px; right: 8px; }}
  .input-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  input[type="text"] {{
    flex: 1 1 260px; background: #05070b; color: var(--text); border: 1px solid var(--border-hi);
    border-radius: 7px; padding: 9px 11px; font-family: var(--mono); font-size: 12.5px;
  }}
  input[type="text"]:focus {{ outline: none; border-color: var(--phosphor); }}
  .btn {{
    background: var(--phosphor); color: #031107; border: none; border-radius: 7px;
    padding: 9px 14px; font-family: var(--mono); font-size: 12.5px; font-weight: 700;
    cursor: pointer; letter-spacing: 0.03em;
  }}
  .btn:hover {{ filter: brightness(1.08); }}
  .btn.secondary {{ background: var(--surface-2); color: var(--text); border: 1px solid var(--border-hi); }}
  .btn.secondary:hover {{ border-color: var(--amber); color: var(--amber); }}
  .out-box {{
    margin-top: 10px; padding: 11px 13px; border-radius: 8px; font-family: var(--mono);
    font-size: 12px; display: none; word-break: break-all; white-space: pre-wrap;
  }}
  .out-box.ok {{ display: block; background: rgba(0, 255, 102, 0.08); border: 1px solid rgba(0, 255, 102, 0.4); color: var(--phosphor); }}
  .out-box.err {{ display: block; background: rgba(255, 59, 92, 0.1); border: 1px solid rgba(255, 59, 92, 0.45); color: #ff8095; }}
  .steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .step {{
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 14px;
  }}
  .step-num {{ font-family: var(--mono); font-size: 11px; color: var(--amber); text-transform: uppercase; letter-spacing: 0.08em; }}
  .step h3 {{ margin: 4px 0 6px; font-size: 15px; }}
  .step p {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .bounty {{
    margin-top: 16px; padding: 14px 16px; border-radius: 9px;
    background: linear-gradient(120deg, rgba(255, 176, 0, 0.1), rgba(0, 255, 102, 0.06));
    border: 1px solid rgba(255, 176, 0, 0.35);
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
  }}
  .bounty strong {{ color: var(--amber); font-family: var(--mono); }}
  .footer {{
    margin-top: 28px; padding-top: 16px; border-top: 1px solid var(--border);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
    font-family: var(--mono); font-size: 11.5px; color: var(--muted);
  }}
  .small-muted {{ font-size: 13px; color: var(--muted); margin: 4px 0 8px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <span class="pulse" id="status-dot"></span>
      <span>DAUNTLESS // COMPUTE</span>
    </div>
    <nav class="nav-links">
      <a href="#credits">Pay With SOL</a>
      <a href="#quickstart">API Quickstart</a>
      <a href="#verify">Verify Receipts</a>
      <a href="#operators">Run a GPU Node</a>
      <a href="/health">/health</a>
      <a href="/v1/node-info">/v1/node-info</a>
      <a href="/v1/credits/quote">/v1/credits/quote</a>
      <a href="https://github.com/legend-2134/dauntless" target="_blank" rel="noopener">GitHub</a>
    </nav>
  </header>

  <section class="hero">
    <div class="badge-row">
      <span class="badge ok" id="live-pill">LIVE // SOLANA MAINNET</span>
      <span class="badge" id="backend-pill">{backend}</span>
      <span class="badge amber" id="bond-pill">BONDED ON-CHAIN</span>
    </div>
    <h1>{node_name}: Verifiable OpenAI GPU Inference</h1>
    <p class="subtitle">
      Every completion returns an Ed25519-signed <code class="mono">DAUNTLESS_CC_R01</code> commitment receipt
      backed by deterministic Q4_K_M integer tile commitments and a live Solana Mainnet
      <code class="mono">ComputeCourt</code> slashing bond. Pay native SOL to mint an API key in seconds.
    </p>
  </section>

  <section class="grid-stats" aria-label="Live Node Telemetry">
    <div class="stat">
      <div class="stat-label">Hardware / Backend</div>
      <div class="stat-val" id="stat-gpu">{gpu_name}</div>
      <div class="stat-sub" id="stat-backend">{backend} · {vram_gib}</div>
    </div>
    <div class="stat">
      <div class="stat-label">Active Model</div>
      <div class="stat-val green" id="stat-model">{active_model}</div>
      <div class="stat-sub">ARK #0001 · Q4_K_M · 64-Tile Court</div>
    </div>
    <div class="stat">
      <div class="stat-label">Live Token Price</div>
      <div class="stat-val amber" id="stat-price">{lpt} lamports / tok</div>
      <div class="stat-sub" id="stat-price-sub">{sol_per_1m:.4} SOL / 1M (~${approx_usd_per_1m:.2}/1M @ $150 SOL)</div>
    </div>
    <div class="stat">
      <div class="stat-label">On-Chain Bond</div>
      <div class="stat-val green" id="stat-bond">checking...</div>
      <div class="stat-sub" id="stat-bond-sub">ComputeCourt Mainnet PDA</div>
    </div>
    <div class="stat">
      <div class="stat-label">Uptime &amp; Traffic</div>
      <div class="stat-val" id="stat-uptime">{uptime_secs}s</div>
      <div class="stat-sub" id="stat-reqs">{requests_served} requests served · auto-refresh 10s</div>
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
      <h2>Self-Serve SOL Credits (Instant API Key)</h2>
      <span class="section-meta" id="quote-summary">Min {min_dep_sol:.2} SOL = {min_dep_tokens} tokens · Replay-protected</span>
    </div>
    <p class="small-muted">
      No sign-up, no email, no DMs. Send native SOL on Solana Mainnet to the node payout address below,
      then submit the confirmed transaction signature to <code class="mono">POST /v1/credits/claim</code>
      to immediately mint a <code class="mono">dnt_...</code> Bearer API key (or top up an existing key).
    </p>
    <div class="chain-card" style="margin-bottom: 14px;">
      <div class="k">Send Native SOL (min {min_dep_sol:.2} SOL / {min_dep_lamports} lamports) to Payout Address</div>
      <div class="v" style="font-size:14px; color: var(--phosphor);" id="payout-addr">{node_pubkey}</div>
      <div class="actions">
        <button class="copy-btn" data-copy="{node_pubkey}">Copy Payout Pubkey</button>
        <a href="/v1/credits/quote" target="_blank" rel="noopener">GET /v1/credits/quote &rarr;</a>
      </div>
    </div>

    <div class="two-col">
      <div>
        <div class="stat-label">1. Claim Transaction Signature &rarr; Mint / Top-Up Key</div>
        <div class="input-row">
          <input id="claim-sig" type="text" placeholder="Paste Solana tx signature (base58)..." />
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
      <pre id="code-credits"># 1. Fetch live payout pubkey &amp; pricing
curl -sS https://compute.dauntless.rip/v1/credits/quote | jq .

# 2. Send >= {min_dep_sol:.2} SOL on Solana Mainnet to {node_pubkey}
# 3. Claim your confirmed tx signature to mint a dnt_... Bearer API key
curl -sS -X POST https://compute.dauntless.rip/v1/credits/claim \
  -H "Content-Type: application/json" \
  -d '{{"tx_signature":"&lt;SOLANA_TX_SIGNATURE&gt;"}}' | jq .

# 4. Check remaining credits anytime
curl -sS https://compute.dauntless.rip/v1/credits/balance \
  -H "Authorization: Bearer dnt_YOUR_API_KEY" | jq .</pre>
    </div>
  </section>

  <section class="section" id="quickstart">
    <div class="section-head">
      <h2>API Quickstart (OpenAI-Compatible)</h2>
      <span class="section-meta">Base URL: https://compute.dauntless.rip/v1</span>
    </div>
    <div class="two-col">
      <div>
        <div class="stat-label">cURL</div>
        <div class="code-wrap">
          <button class="copy-btn" data-copy-target="code-curl">Copy</button>
          <pre id="code-curl">curl -sS -D - https://compute.dauntless.rip/v1/chat/completions \
  -H "Authorization: Bearer dnt_YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{
    "model": "{active_model}",
    "messages": [{{"role": "user", "content": "Explain Solana ComputeCourt in 2 sentences."}}],
    "max_tokens": 128,
    "stream": false
  }}'</pre>
        </div>
      </div>
      <div>
        <div class="stat-label">Python (openai SDK)</div>
        <div class="code-wrap">
          <button class="copy-btn" data-copy-target="code-py">Copy</button>
          <pre id="code-py">from openai import OpenAI

client = OpenAI(
    base_url="https://compute.dauntless.rip/v1",
    api_key="dnt_YOUR_API_KEY",
)

resp = client.chat.completions.create(
    model="{active_model}",
    messages=[{{"role": "user", "content": "Hello verifiable GPU!"}}],
    max_tokens=128,
)
print(resp.choices[0].message.content)
print("Receipt:", resp.model_extra.get("dauntless_receipt"))</pre>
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
      <h2>Verify DAUNTLESS_CC_R01 Receipt &amp; Single-Tile Proof</h2>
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
      <h2>Permissionless GPU Operator Onboarding (3 Steps)</h2>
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
        <div class="step-num">Step 03 // Serve</div>
        <h3>Run <code class="mono">dauntless-compute-node</code></h3>
        <p>Serve OpenAI-compatible traffic with automatic Ed25519 receipts, self-serve SOL credit vending, and live bisection defense.</p>
      </div>
    </div>

    <div class="code-wrap" style="margin-top: 14px;">
      <button class="copy-btn" data-copy-target="code-op">Copy</button>
      <pre id="code-op"># 1. Clone &amp; build
git clone https://github.com/legend-2134/dauntless.git &amp;&amp; cd dauntless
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
          bondSub.textContent = "Source: " + (bond.source || "unknown");
        }}
      }}
      if (iRes.ok) {{
        const info = await iRes.json();
        const lpt = Number((info.pricing && info.pricing.lamports_per_token) || 0);
        if (lpt > 0) {{
          const sol1m = (lpt * 1000000) / 1e9;
          const usd1m = sol1m * 150;
          document.getElementById("stat-price").textContent = fmtNum(lpt) + " lamports / tok";
          document.getElementById("stat-price-sub").textContent =
            sol1m.toFixed(4) + " SOL / 1M (~$" + usd1m.toFixed(2) + "/1M @ $150 SOL)";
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
        out.textContent =
          "API Key: " + data.api_key + "\n" +
          "Tokens Added: " + fmtNum(data.tokens_added) + "\n" +
          "Tokens Remaining: " + fmtNum(data.tokens_remaining) + "\n" +
          "Lamports Received: " + fmtNum(data.lamports_received) + "\n" +
          "Save your API key — it is only shown once!";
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

  refreshLive();
  setInterval(refreshLive, 10000);
}})();
</script>
</body>
</html>
"##
    )
}
