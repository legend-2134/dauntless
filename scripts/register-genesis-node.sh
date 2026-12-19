#!/usr/bin/env bash
# Register Genesis Node #1 in ComputeCourt (`0x00 RegisterNode`, 0.10 SOL minimum bond).
#
# Usage:
#   scripts/register-genesis-node.sh --cluster devnet --operator-keypair PATH [--node-keypair PATH]
#       [--program-id PUBKEY] [--bond-lamports 100000000] [--dry-run] [--confirm-mainnet]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT}/deploy/compute-court-manifest.json"
BIN="${DAUNTLESS_COMPUTE_NODE_BIN:-${ROOT}/target/release/dauntless-compute-node}"
if [[ ! -x "${BIN}" && -x "${ROOT}/target/debug/dauntless-compute-node" ]]; then
  BIN="${ROOT}/target/debug/dauntless-compute-node"
fi

CLUSTER="devnet"
PROGRAM_ID=""
ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cluster) CLUSTER="$2"; ARGS+=("$1" "$2"); shift 2 ;;
    --program-id) PROGRAM_ID="$2"; ARGS+=("$1" "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "${PROGRAM_ID}" && -f "${MANIFEST}" ]]; then
  PROGRAM_ID="$(python3 -I - "${MANIFEST}" "${CLUSTER}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(data.get(sys.argv[2], {}).get("program_id", ""))
PY
)"
  if [[ -n "${PROGRAM_ID}" ]]; then
    ARGS+=("--program-id" "${PROGRAM_ID}")
  fi
fi

if [[ ! -x "${BIN}" ]]; then
  echo "Building dauntless-compute-node binary..." >&2
  (cd "${ROOT}" && CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS=6 nice -n 15 cargo build --bin dauntless-compute-node)
  BIN="${ROOT}/target/debug/dauntless-compute-node"
fi

exec "${BIN}" register-node "${ARGS[@]}"
