#!/usr/bin/env bash
# One-command GPU Operator Join Script for Dauntless Compute (Solana Mainnet ComputeCourt).
#
# What this script does:
#   1. Checks NVIDIA GPU (`nvidia-smi`), CUDA compiler (`nvcc`), Rust (`cargo`), and `solana` CLI.
#   2. Builds the deterministic integer Q4_K_M tile kernel (`target/cuda/libvminfer_int_tile.so`)
#      and the release `dauntless-compute-node` binary.
#   3. Generates a ready-to-run systemd user unit (`dauntless-compute-node.service`).
#   4. Prints exact `RegisterNode` (0.10 SOL minimum bond) instructions for Solana Mainnet.
#
# Safety guarantees:
#   - NEVER auto-spends SOL unless `--confirm-bond` is explicitly passed.
#   - NEVER prints or logs RPC URLs, API keys, private keys, or seed phrases.
#   - NEVER overwrites an active `~/.config/systemd/user/dauntless-compute-node.service` unless
#     `--install-systemd` is explicitly passed.
#
# Usage:
#   ./scripts/join-dauntless-compute.sh [OPTIONS]
#
# Options:
#   --program-id PUBKEY       ComputeCourt program ID (default: 7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL)
#   --keypair PATH            Solana operator/node keypair path (default: ~/.config/solana/id.json)
#   --rpc-env-file PATH       Env file containing MAINNET_RPC or SOLANA_RPC (never printed)
#   --listen ADDR             HTTP listen address for systemd unit (default: 127.0.0.1:8420)
#   --llama-server URL        Local llama-server base URL (default: http://127.0.0.1:8081)
#   --node-name NAME          Public node label (default: "Dauntless GPU Node")
#   --bond-lamports N         Bond amount in lamports (default: 100000000 = 0.10 SOL)
#   --cuda-arch ARCH          Override CUDA arch (e.g. sm_86, sm_89, sm_90; auto-detected by default)
#   --cpu-only                Skip CUDA kernel compilation and configure `--force-cpu`
#   --skip-build              Skip compiling CUDA kernel and Rust binary
#   --unit-out PATH           Path for generated systemd unit (default: ./deploy/dauntless-compute-node.service.generated)
#   --install-systemd         Also install unit to ~/.config/systemd/user/dauntless-compute-node.service (backs up existing)
#   --confirm-bond            EXPLICITLY submit 0x00 RegisterNode on Solana Mainnet (spends bond + tx fee)
#   -h, --help                Show this help text
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:/usr/local/cuda/bin:${PATH}"

PROGRAM_ID="7FTuSaLcSUWbKgiBvW3G9gJWMfXEfF16RyWh5GTQa5XL"
KEYPAIR="${HOME}/.config/solana/id.json"
RPC_ENV_FILE=""
LISTEN="127.0.0.1:8420"
LLAMA_SERVER="http://127.0.0.1:8081"
NODE_NAME="Dauntless GPU Node"
BOND_LAMPORTS="100000000"
CUDA_ARCH="${CUDA_ARCH:-}"
CPU_ONLY=0
SKIP_BUILD=0
INSTALL_SYSTEMD=0
CONFIRM_BOND=0
UNIT_OUT="${ROOT}/deploy/dauntless-compute-node.service.generated"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --program-id) PROGRAM_ID="$2"; shift 2 ;;
    --keypair) KEYPAIR="$2"; shift 2 ;;
    --rpc-env-file) RPC_ENV_FILE="$2"; shift 2 ;;
    --listen) LISTEN="$2"; shift 2 ;;
    --llama-server) LLAMA_SERVER="$2"; shift 2 ;;
    --node-name) NODE_NAME="$2"; shift 2 ;;
    --bond-lamports) BOND_LAMPORTS="$2"; shift 2 ;;
    --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
    --cpu-only) CPU_ONLY=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --unit-out) UNIT_OUT="$2"; shift 2 ;;
    --install-systemd) INSTALL_SYSTEMD=1; shift ;;
    --confirm-bond) CONFIRM_BOND=1; shift ;;
    -h|--help)
      sed -n '2,37p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

echo "========================================================================="
echo " Dauntless Compute — Permissionless GPU Operator Setup"
echo " ComputeCourt Program: ${PROGRAM_ID}"
echo "========================================================================="
echo

# ---------------------------------------------------------------------------
# 1. Prerequisite Checks (NVIDIA GPU, nvcc, cargo, solana CLI)
# ---------------------------------------------------------------------------
echo "[1/4] Checking environment prerequisites..."

GPU_NAME="none"
GPU_VRAM="0"
DETECTED_ARCH=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [[ -n "${GPU_LINE}" ]]; then
    IFS=',' read -r GPU_NAME GPU_VRAM GPU_CC <<<"${GPU_LINE}"
    GPU_NAME="$(echo "${GPU_NAME}" | xargs)"
    GPU_VRAM="$(echo "${GPU_VRAM}" | xargs)"
    GPU_CC="$(echo "${GPU_CC}" | xargs)"
    if [[ "${GPU_CC}" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
      DETECTED_ARCH="sm_${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
    fi
    echo "  [OK] NVIDIA GPU : ${GPU_NAME} (${GPU_VRAM}, CC ${GPU_CC} -> ${DETECTED_ARCH:-unknown})"
  else
    echo "  [WARN] nvidia-smi found, but no active NVIDIA GPU was reported."
  fi
else
  echo "  [WARN] nvidia-smi not found (use --cpu-only if testing on CPU reference backend)."
fi

if [[ -z "${CUDA_ARCH}" ]]; then
  CUDA_ARCH="${DETECTED_ARCH:-sm_86}"
fi

NVCC_BIN="${NVCC:-}"
if [[ -z "${NVCC_BIN}" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    NVCC_BIN="$(command -v nvcc)"
  elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
    NVCC_BIN="/usr/local/cuda/bin/nvcc"
  elif [[ -x "${HOME}/miniforge3/envs/trellis2/bin/nvcc" ]]; then
    NVCC_BIN="${HOME}/miniforge3/envs/trellis2/bin/nvcc"
  fi
fi

if [[ "${CPU_ONLY}" -eq 1 ]]; then
  echo "  [INFO] --cpu-only selected: skipping CUDA kernel build."
elif [[ -n "${NVCC_BIN}" && -x "${NVCC_BIN}" ]]; then
  NVCC_VER="$("${NVCC_BIN}" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 || echo "detected")"
  echo "  [OK] nvcc       : ${NVCC_BIN} (${NVCC_VER}, target ${CUDA_ARCH})"
else
  echo "  [WARN] nvcc not found; CUDA tile kernel will not be built (install CUDA toolkit or pass --cpu-only)."
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "  [FAIL] cargo not found. Install Rust first: https://rustup.rs" >&2
  exit 1
fi
echo "  [OK] cargo      : $(cargo --version)"

if command -v solana >/dev/null 2>&1; then
  echo "  [OK] solana CLI : $(solana --version)"
else
  echo "  [WARN] solana CLI not found (optional for funding wallets; dauntless-compute-node has built-in register-node)."
fi

if [[ -f "${KEYPAIR}" ]]; then
  if command -v solana-keygen >/dev/null 2>&1; then
    NODE_PUBKEY="$(solana-keygen pubkey "${KEYPAIR}" 2>/dev/null || echo "<unreadable>")"
    echo "  [OK] keypair    : ${KEYPAIR} (pubkey: ${NODE_PUBKEY})"
  else
    echo "  [OK] keypair    : ${KEYPAIR}"
  fi
else
  echo "  [WARN] keypair not found at ${KEYPAIR}. Generate one with:"
  echo "         solana-keygen new -o ${KEYPAIR}"
fi
echo

# ---------------------------------------------------------------------------
# 2. Build Deterministic CUDA Tile Kernel + Release Node Binary
# ---------------------------------------------------------------------------
CUDA_LIB="${ROOT}/target/cuda/libvminfer_int_tile.so"
NODE_BIN="${ROOT}/target/release/dauntless-compute-node"

if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo "[2/4] Building Dauntless Compute artifacts..."
  if [[ "${CPU_ONLY}" -eq 0 && -n "${NVCC_BIN}" && -x "${NVCC_BIN}" ]]; then
    echo "  -> Compiling libvminfer_int_tile.so (${CUDA_ARCH})..."
    CCBIN_ARG="${CCBIN:-$(command -v g++ || echo "/usr/bin/g++")}"
    NVCC_DIR="$(dirname "${NVCC_BIN}")"
    if [[ -x "${NVCC_DIR}/g++" ]]; then
      CCBIN_ARG="${NVCC_DIR}/g++"
    fi
    NVCC="${NVCC_BIN}" CCBIN="${CCBIN_ARG}" CUDA_ARCH="${CUDA_ARCH}" \
      "${ROOT}/scripts/build-cuda-kernel.sh"
  else
    echo "  -> Skipping libvminfer_int_tile.so (CPU reference fallback will be used)."
  fi

  echo "  -> Building release dauntless-compute-node binary..."
  BUILD_THREADS="${RAYON_NUM_THREADS:-6}"
  (
    cd "${ROOT}"
    CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS="${BUILD_THREADS}" nice -n 15 \
      cargo build --release -p unbound-compute-node
  )
  echo "  [OK] Binary ready: ${NODE_BIN}"
else
  echo "[2/4] Skipping build (--skip-build)."
fi
echo

# ---------------------------------------------------------------------------
# 3. Generate Ready Systemd User Unit
# ---------------------------------------------------------------------------
echo "[3/4] Generating systemd user unit..."
mkdir -p "$(dirname "${UNIT_OUT}")"

EXTRA_ARGS=""
if [[ "${CPU_ONLY}" -eq 1 ]]; then
  EXTRA_ARGS="  --force-cpu \\"$'\n'
fi
RPC_LINE=""
if [[ -n "${RPC_ENV_FILE}" ]]; then
  RPC_LINE="  --rpc-env-file ${RPC_ENV_FILE} \\"$'\n'
fi

cat > "${UNIT_OUT}" <<EOF
[Unit]
Description=Dauntless Compute GPU Node (Verifiable OpenAI API & ComputeCourt Defender)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${ROOT}
ExecStart=${NODE_BIN} serve \\
  --listen ${LISTEN} \\
  --node-keypair ${KEYPAIR} \\
  --program-id ${PROGRAM_ID} \\
  --node-name "${NODE_NAME}" \\
  --cuda-lib ${CUDA_LIB} \\
  --lamports-per-token 10 \\
  --llama-server ${LLAMA_SERVER} \\
  --require-payment \\
${RPC_LINE}${EXTRA_ARGS}  --max-concurrent-chat 6
Restart=on-failure
RestartSec=3
Environment=RUST_LOG=info

[Install]
WantedBy=default.target
EOF

echo "  [OK] Generated unit: ${UNIT_OUT}"

if [[ "${INSTALL_SYSTEMD}" -eq 1 ]]; then
  USER_UNIT_DIR="${HOME}/.config/systemd/user"
  USER_UNIT_PATH="${USER_UNIT_DIR}/dauntless-compute-node.service"
  mkdir -p "${USER_UNIT_DIR}"
  if [[ -f "${USER_UNIT_PATH}" ]]; then
    BACKUP="${USER_UNIT_PATH}.bak.$(date +%Y%m%d%H%M%S)"
    cp "${USER_UNIT_PATH}" "${BACKUP}"
    echo "  [INFO] Backed up existing systemd unit to ${BACKUP}"
  fi
  cp "${UNIT_OUT}" "${USER_UNIT_PATH}"
  echo "  [OK] Installed systemd user unit to ${USER_UNIT_PATH}"
  echo "       Enable & start with:"
  echo "         systemctl --user daemon-reload"
  echo "         systemctl --user enable --now dauntless-compute-node.service"
else
  echo "  [INFO] To install as a systemd user service:"
  echo "         mkdir -p ~/.config/systemd/user"
  echo "         cp \"${UNIT_OUT}\" ~/.config/systemd/user/dauntless-compute-node.service"
  echo "         systemctl --user daemon-reload && systemctl --user enable --now dauntless-compute-node.service"
fi
echo

# ---------------------------------------------------------------------------
# 4. On-Chain ComputeCourt Bond Registration (0.10 SOL Minimum — Safe by Default)
# ---------------------------------------------------------------------------
echo "[4/4] ComputeCourt Bond Registration (min 0.10 SOL = 100000000 lamports)"

REGISTER_CMD=(
  "${NODE_BIN}" register-node
  --program-id "${PROGRAM_ID}"
  --operator-keypair "${KEYPAIR}"
  --bond-lamports "${BOND_LAMPORTS}"
  --cluster mainnet
)
if [[ -n "${RPC_ENV_FILE}" ]]; then
  REGISTER_CMD+=(--rpc-env-file "${RPC_ENV_FILE}")
fi

if [[ "${CONFIRM_BOND}" -eq 1 ]]; then
  if [[ ! -x "${NODE_BIN}" ]]; then
    echo "  [FAIL] ${NODE_BIN} not found; build first without --skip-build." >&2
    exit 1
  fi
  if [[ ! -f "${KEYPAIR}" ]]; then
    echo "  [FAIL] Operator keypair not found at ${KEYPAIR}." >&2
    exit 1
  fi
  if [[ -z "${RPC_ENV_FILE}" && -z "${DAUNTLESS_SOLANA_RPC_URL:-}" ]]; then
    echo "  [FAIL] Mainnet registration requires --rpc-env-file <PATH> or DAUNTLESS_SOLANA_RPC_URL env var." >&2
    exit 1
  fi
  echo "  -> --confirm-bond supplied: submitting RegisterNode (${BOND_LAMPORTS} lamports) to Solana Mainnet..."
  "${REGISTER_CMD[@]}" --confirm-mainnet
else
  echo "  [SAFE MODE] No SOL was spent (pass --confirm-bond to execute on-chain registration)."
  echo
  echo "  Step A — Dry-run PDA & bond check (0 SOL spent):"
  echo "    ${NODE_BIN} register-node \\"
  echo "      --program-id ${PROGRAM_ID} \\"
  echo "      --operator-keypair ${KEYPAIR} \\"
  echo "      --bond-lamports ${BOND_LAMPORTS} \\"
  echo "      --cluster mainnet \\"
  echo "      --rpc-env-file /path/to/mainnet-rpc.env \\"
  echo "      --dry-run"
  echo
  echo "  Step B — Submit 0.10 SOL bond on Solana Mainnet (requires funded keypair):"
  echo "    ${NODE_BIN} register-node \\"
  echo "      --program-id ${PROGRAM_ID} \\"
  echo "      --operator-keypair ${KEYPAIR} \\"
  echo "      --bond-lamports ${BOND_LAMPORTS} \\"
  echo "      --cluster mainnet \\"
  echo "      --rpc-env-file /path/to/mainnet-rpc.env \\"
  echo "      --confirm-mainnet"
  echo
  echo "  Once registered, your node automatically appears in the live on-chain directory:"
  echo "    https://compute.dauntless.rip/v1/network/nodes"
fi
echo
echo "Done."
