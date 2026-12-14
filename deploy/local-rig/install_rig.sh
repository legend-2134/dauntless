#!/usr/bin/env bash
# Hardened installer for UNBOUND-L1 local multi-GPU rig (`systemd` + outbound Cloudflare Tunnel).
# Zero open router ports required: llama-server binds 127.0.0.1:8081, unbound-node binds 127.0.0.1:8080.

set -euo pipefail

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Please run as root (e.g. sudo $0)" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "[1/5] Ensuring dedicated 'unbound' service account and directories..."
if ! id -u unbound >/dev/null 2>&1; then
  useradd --system --home-dir /var/lib/unbound-l1 --shell /usr/sbin/nologin --groups video,render unbound || \
    useradd --system --home-dir /var/lib/unbound-l1 --shell /usr/sbin/nologin unbound
fi
mkdir -p /etc/unbound-l1 /var/lib/unbound-l1 /usr/local/lib/unbound-l1/scripts /etc/cloudflared
chown -R unbound:unbound /var/lib/unbound-l1

echo "[2/5] Installing binaries and auto-tuned multi-GPU launcher..."
if [[ -x "${REPO_ROOT}/target/release/unbound-node" ]]; then
  install -m 0755 "${REPO_ROOT}/target/release/unbound-node" /usr/local/bin/unbound-node
else
  echo "  -> WARNING: ${REPO_ROOT}/target/release/unbound-node not built yet; run 'cargo build --release -p unbound-node' before starting."
fi
install -m 0755 "${REPO_ROOT}/scripts/start_local_gpu_rig.sh" /usr/local/lib/unbound-l1/scripts/start_local_gpu_rig.sh

echo "[3/5] Installing default /etc/unbound-l1/rig.env (preserving existing if present)..."
if [[ ! -f /etc/unbound-l1/rig.env ]]; then
  cat > /etc/unbound-l1/rig.env <<'EOF'
GGUF_PATH=/var/lib/unbound-l1/unbound-35b-q4_k_m.gguf
MANIFEST_PDA=REPLACE_WITH_FROZEN_MANIFEST_PDA
SOLANA_RPC=https://api.mainnet-beta.solana.com
LLAMA_SERVER_BIN=/usr/local/bin/llama-server
MAX_GPU_SLOTS=4
MAX_QUEUE_DEPTH=128
SPL_TOKEN_MINT=So11111111111111111111111111111111111111112
MIN_HOLD_AMOUNT=1000000
X402_BURN_VAULT=1nc1nerator11111111111111111111111111111111
X402_OPERATOR_VAULT=REPLACE_WITH_OPERATOR_WALLET
# Uncomment to enable Lane-0 on-chain OracleWorker:
# ORACLE_WORKER_FLAGS="--enable-oracle-worker --oracle-program-id <PROG> --oracle-enclave-pda <ENCLAVE> --oracle-payer-keypair /etc/unbound-l1/oracle-payer.json"
ORACLE_WORKER_FLAGS=
EOF
  chmod 0640 /etc/unbound-l1/rig.env
  chown root:unbound /etc/unbound-l1/rig.env
fi

echo "[4/5] Installing hardened systemd units & Cloudflare Tunnel template..."
install -m 0644 "${SCRIPT_DIR}/unbound-llama.service" /etc/systemd/system/unbound-llama.service
install -m 0644 "${SCRIPT_DIR}/unbound-node.service" /etc/systemd/system/unbound-node.service
if [[ ! -f /etc/cloudflared/config.yml ]]; then
  install -m 0644 "${SCRIPT_DIR}/cloudflared-config.yml.example" /etc/cloudflared/config.yml.example
fi

if command -v systemctl >/dev/null 2>&1; then
  systemctl daemon-reload
fi

echo "[5/5] Installation complete!"
cat <<'NEXT'
Next steps:
  1. Pull verified GGUF weights from Solana L1:
       unbound pull --manifest <MANIFEST_PDA> --rpc <RPC> --out /var/lib/unbound-l1/unbound-35b-q4_k_m.gguf
  2. Edit /etc/unbound-l1/rig.env with your frozen MANIFEST_PDA, operator wallet, and optional ORACLE_WORKER_FLAGS.
  3. Enable and start both localhost-bound services:
       sudo systemctl enable --now unbound-llama.service unbound-node.service
  4. Configure zero-port-forward outbound Cloudflare Tunnel:
       cloudflared tunnel login
       cloudflared tunnel create unbound-l1-rig
       cloudflared tunnel route dns unbound-l1-rig api.<your-domain>
       sudo cp /etc/cloudflared/config.yml.example /etc/cloudflared/config.yml
       # Update <TUNNEL_UUID> and <DOMAIN>, then:
       sudo cloudflared service install && sudo systemctl enable --now cloudflared
NEXT
