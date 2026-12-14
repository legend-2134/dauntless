#!/usr/bin/env bash
# Auto-tuned Local Multi-GPU Rig Launcher for DAUNTLESS-35B (`19.61 GiB` Q4_K_M GGUF).
#
# Queries NVIDIA GPUs via nvidia-smi, calculates safe proportional --tensor-split,
# --split-mode layer, --parallel, -c context, --flash-attn syntax, and --n-cpu-moe
# fallback when total free VRAM < 23 GiB. Starts llama-server on 127.0.0.1:8081,
# waits for /health readiness, then starts boot-attested dauntless-node on 127.0.0.1:8080.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGUF_PATH="${GGUF_PATH:-/var/lib/unbound-l1/unbound-35b-q4_k_m.gguf}"
MANIFEST_PDA="${MANIFEST_PDA:-}"
SOLANA_RPC="${SOLANA_RPC:-https://api.mainnet-beta.solana.com}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"
UNBOUND_NODE_BIN="${DAUNTLESS_NODE_BIN:-${UNBOUND_NODE_BIN:-${REPO_ROOT}/target/release/dauntless-node}}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
NODE_PORT="${NODE_PORT:-8080}"
MAX_QUEUE_DEPTH="${MAX_QUEUE_DEPTH:-128}"
CHUNKS_DIR="${CHUNKS_DIR:-}"
LEDGER_DB="${LEDGER_DB:-/var/lib/unbound-l1/unbound_x402.sqlite}"
ORACLE_PROGRAM_ID="${ORACLE_PROGRAM_ID:-}"
ORACLE_ENCLAVE_PDA="${ORACLE_ENCLAVE_PDA:-}"
ORACLE_PAYER_KEYPAIR="${ORACLE_PAYER_KEYPAIR:-}"
SPL_TOKEN_MINT="${SPL_TOKEN_MINT:-So11111111111111111111111111111111111111112}"
MIN_HOLD_AMOUNT="${MIN_HOLD_AMOUNT:-1000000}"

LLAMA_ONLY=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gguf) GGUF_PATH="$2"; shift 2 ;;
    --manifest-pda) MANIFEST_PDA="$2"; shift 2 ;;
    --rpc) SOLANA_RPC="$2"; shift 2 ;;
    --llama-server-bin) LLAMA_SERVER_BIN="$2"; shift 2 ;;
    --dauntless-node-bin|--unbound-node-bin) UNBOUND_NODE_BIN="$2"; shift 2 ;;
    --max-queue-depth) MAX_QUEUE_DEPTH="$2"; shift 2 ;;
    --llama-only) LLAMA_ONLY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 --gguf PATH [--manifest-pda PDA] [--rpc URL] [--llama-only] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

# 1. Inspect local NVIDIA GPUs (allow MOCK_NVIDIA_SMI_CSV for dry-run CI verification)
if [[ -n "${MOCK_NVIDIA_SMI_CSV:-}" ]]; then
  GPU_CSV="${MOCK_NVIDIA_SMI_CSV}"
else
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found; NVIDIA GPU driver required for local GPU rig." >&2
    exit 1
  fi
  GPU_CSV="$(nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits)"
fi

if [[ -z "${GPU_CSV// }" ]]; then
  echo "ERROR: No NVIDIA GPUs detected by nvidia-smi." >&2
  exit 1
fi

NUM_GPUS=0
TOTAL_VRAM_MIB=0
TOTAL_FREE_MIB=0
FREE_LIST=()

echo "[UNBOUND-RIG] Detected GPUs:"
while IFS=',' read -r idx name tot free; do
  [[ -z "${idx// }" ]] && continue
  idx="${idx// /}"
  name="$(echo "${name}" | sed 's/^ *//;s/ *$//')"
  tot="${tot// /}"
  free="${free// /}"
  echo "  -> GPU ${idx}: ${name} (${free} MiB free / ${tot} MiB total)"
  NUM_GPUS=$((NUM_GPUS + 1))
  TOTAL_VRAM_MIB=$((TOTAL_VRAM_MIB + tot))
  TOTAL_FREE_MIB=$((TOTAL_FREE_MIB + free))
  FREE_LIST+=("${free}")
done <<< "${GPU_CSV}"

# 2. Scale --parallel, -c context, and --n-cpu-moe offload strictly from aggregate free VRAM
#    Target model: UNBOUND-35B Q4_K_M (~19.61 GiB = 20,081 MiB weights + KV cache)
N_CPU_MOE=0
if (( TOTAL_FREE_MIB >= 32768 )); then
  PARALLEL=4
  CTX_SIZE=131072
elif (( TOTAL_FREE_MIB >= 23552 )); then
  PARALLEL=2
  CTX_SIZE=32768
else
  PARALLEL=2
  CTX_SIZE=16384
  # Calculate required MoE CPU-offload layers (~420 MiB freed per layer) with 2.4 GiB safety margin
  DEFICIT_MIB=$((22528 - TOTAL_FREE_MIB))
  if (( DEFICIT_MIB < 420 )); then
    DEFICIT_MIB=420
  fi
  N_CPU_MOE=$(( (DEFICIT_MIB + 419) / 420 ))
  if (( N_CPU_MOE > 48 )); then
    N_CPU_MOE=48
  fi
fi

# 3. Dynamically detect --flash-attn syntax (`--flash-attn on` on b13006+ vs legacy `--flash-attn`)
FLASH_ARGS=(--flash-attn on)
if command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  HELP_OUT="$("${LLAMA_SERVER_BIN}" --help 2>&1 || true)"
  if echo "${HELP_OUT}" | grep -qE -- '--flash-attn[[:space:]]+(\[|on|auto)'; then
    FLASH_ARGS=(--flash-attn on)
  elif echo "${HELP_OUT}" | grep -qE -- '--flash-attn'; then
    FLASH_ARGS=(--flash-attn)
  fi
fi

# 4. Assemble hardened localhost-only llama-server command
LLAMA_CMD=(
  "${LLAMA_SERVER_BIN}"
  -m "${GGUF_PATH}"
  --host 127.0.0.1
  --port "${LLAMA_PORT}"
  --jinja
  -ngl 999
  -ctk q8_0
  -ctv q8_0
  --cache-reuse 256
  "${FLASH_ARGS[@]}"
  --parallel "${PARALLEL}"
  -c "${CTX_SIZE}"
)

if (( NUM_GPUS > 1 )); then
  TENSOR_SPLIT="$(python3 - "${FREE_LIST[@]}" <<'PY'
import sys
vals = [max(1, int(x)) for x in sys.argv[1:]]
tot = sum(vals)
print(",".join(f"{v / tot:.3f}" for v in vals))
PY
)"
  LLAMA_CMD+=(--split-mode layer --tensor-split "${TENSOR_SPLIT}")
fi

if (( N_CPU_MOE > 0 )); then
  LLAMA_CMD+=(--n-cpu-moe "${N_CPU_MOE}")
fi

echo "[DAUNTLESS-RIG] Auto-tuned profile: GPUs=${NUM_GPUS} | FreeVRAM=${TOTAL_FREE_MIB} MiB | --parallel ${PARALLEL} | -c ${CTX_SIZE} | --n-cpu-moe ${N_CPU_MOE}"
echo "[DAUNTLESS-RIG] llama-server cmd: ${LLAMA_CMD[*]}"

if (( LLAMA_ONLY == 1 )); then
  if (( DRY_RUN == 1 )); then
    exit 0
  fi
  exec "${LLAMA_CMD[@]}"
fi

if [[ -z "${MANIFEST_PDA}" ]]; then
  echo "ERROR: --manifest-pda (or MANIFEST_PDA env) is required to boot unbound-node." >&2
  exit 2
fi

NODE_CMD=(
  "${UNBOUND_NODE_BIN}"
  --gguf "${GGUF_PATH}"
  --manifest-pda "${MANIFEST_PDA}"
  --rpc "${SOLANA_RPC}"
  --llama-server "http://127.0.0.1:${LLAMA_PORT}"
  --listen "127.0.0.1:${NODE_PORT}"
  --max-gpu-slots "${PARALLEL}"
  --max-queue-depth "${MAX_QUEUE_DEPTH}"
  --ledger-db "${LEDGER_DB}"
  --spl-token-mint "${SPL_TOKEN_MINT}"
  --min-hold-amount "${MIN_HOLD_AMOUNT}"
)

if [[ -n "${CHUNKS_DIR}" ]]; then
  NODE_CMD+=(--chunks-dir "${CHUNKS_DIR}")
fi
if [[ -n "${ORACLE_PROGRAM_ID}" && -n "${ORACLE_ENCLAVE_PDA}" && -n "${ORACLE_PAYER_KEYPAIR}" ]]; then
  NODE_CMD+=(
    --enable-oracle-worker
    --oracle-program-id "${ORACLE_PROGRAM_ID}"
    --oracle-enclave-pda "${ORACLE_ENCLAVE_PDA}"
    --oracle-payer-keypair "${ORACLE_PAYER_KEYPAIR}"
  )
fi

echo "[DAUNTLESS-RIG] dauntless-node cmd: ${NODE_CMD[*]}"
if (( DRY_RUN == 1 )); then
  exit 0
fi

# Start llama-server in background and ensure clean shutdown on exit
"${LLAMA_CMD[@]}" &
LLAMA_PID=$!
trap 'kill "${LLAMA_PID}" 2>/dev/null || true' EXIT INT TERM

echo "[DAUNTLESS-RIG] Waiting for llama-server http://127.0.0.1:${LLAMA_PORT}/health ..."
READY=0
for _ in $(seq 1 180); do
  if curl -fsS "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "${LLAMA_PID}" 2>/dev/null; then
    echo "ERROR: llama-server exited prematurely during startup!" >&2
    exit 1
  fi
  sleep 1
done

if (( READY == 0 )); then
  echo "ERROR: llama-server failed to become healthy within 180s." >&2
  exit 1
fi

echo "[DAUNTLESS-RIG] llama-server healthy; launching boot-attested dauntless-node on 127.0.0.1:${NODE_PORT}..."
exec "${NODE_CMD[@]}"
