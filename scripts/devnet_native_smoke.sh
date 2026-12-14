#!/usr/bin/env bash
# Hardened Solana Public Devnet Native Dual-Brain Drill (`M10.4`):
#   - REFUSES to run unless `--allow-public-devnet` is explicitly passed (use
#     `scripts/local_validator_smoke.sh` for 100% offline zero-leak drills).
#   - Generates isolated `/tmp` ephemeral burner deployer & program keypairs for all 3 programs.
#   - Verifies sBPFv3 ELF Flags 0x3 + zero-string OpSec scrub before deploying.
#   - Runs local Reflex BitNet parity (`--cu-limit 280000`) & submits `txv1` `oracle-ask`
#     with sanitized noise prompt.
#   - Registers a `trap` cleanup executing `solana program close --bypass-warning` on all
#     temporary programs deployed during the run to wipe `.so` accounts from Devnet immediately.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_URL="${DEVNET_RPC:-https://api.devnet.solana.com}"
ALLOW_PUBLIC_DEVNET=0
FUND_FROM=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-public-devnet) ALLOW_PUBLIC_DEVNET=1; shift ;;
    --rpc) RPC_URL="$2"; shift 2 ;;
    --fund-from) FUND_FROM="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --allow-public-devnet [--rpc URL] [--fund-from KEYPAIR]"
      echo "Note: For 100% offline drills with zero public traffic, run scripts/local_validator_smoke.sh instead."
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

if [[ "${ALLOW_PUBLIC_DEVNET}" -ne 1 ]]; then
  echo "OPSEC GUARD: Refusing to broadcast to public Devnet without explicit --allow-public-devnet flag." >&2
  echo "Use ./scripts/local_validator_smoke.sh for 100% offline zero-leak verification." >&2
  exit 1
fi

WORK_DIR="$(mktemp -d -t unbound-native-burner-XXXXXX)"
DEPLOYER_KP="${WORK_DIR}/burner_deployer.json"
MANIFEST_PROG_KP="${WORK_DIR}/burner_manifest_prog.json"
REFLEX_PROG_KP="${WORK_DIR}/burner_reflex_prog.json"
ORACLE_PROG_KP="${WORK_DIR}/burner_oracle_prog.json"
DEPLOYED_PROGRAMS=()
RECIPIENT_PUBKEY=""

cleanup() {
  local rc=$?
  if [[ ${#DEPLOYED_PROGRAMS[@]} -gt 0 && -f "${DEPLOYER_KP}" ]]; then
    echo "[cleanup] Wiping temporary Devnet program accounts via solana program close --bypass-warning..."
    for pid in "${DEPLOYED_PROGRAMS[@]}"; do
      solana program close "${pid}" \
        --bypass-warning \
        --url "${RPC_URL}" \
        --keypair "${DEPLOYER_KP}" \
        --recipient "${RECIPIENT_PUBKEY}" || true
    done
  fi
  rm -rf "${WORK_DIR}"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[1/6] Generating isolated /tmp burner deployer & program keypairs..."
solana-keygen new --no-bip39-passphrase --silent --outfile "${DEPLOYER_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${MANIFEST_PROG_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${REFLEX_PROG_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${ORACLE_PROG_KP}"
DEPLOYER="$(solana-keygen pubkey "${DEPLOYER_KP}")"
RECIPIENT_PUBKEY="${DEPLOYER}"
if [[ -n "${FUND_FROM}" ]]; then
  RECIPIENT_PUBKEY="$(solana-keygen pubkey "${FUND_FROM}")"
  solana transfer "${DEPLOYER}" 1.5 --allow-unfunded-recipient --url "${RPC_URL}" --keypair "${FUND_FROM}"
else
  solana airdrop 2 "${DEPLOYER}" --url "${RPC_URL}" || true
fi
echo "  -> RPC=${RPC_URL} | BurnerDeployer=${DEPLOYER}"

echo "[2/6] Building all three sBPFv3 programs (--arch v3) and verifying ELF Flags 0x3 + OpSec scrub..."
(cd "${REPO_ROOT}" && cargo build-sbf --manifest-path crates/unbound-manifest-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3)
(cd "${REPO_ROOT}" && cargo build-sbf --manifest-path crates/unbound-reflex-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3)
(cd "${REPO_ROOT}" && cargo build-sbf --manifest-path crates/unbound-oracle-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3)

for so in unbound_manifest_prog.so unbound_reflex_prog.so unbound_oracle_prog.so; do
  SO_PATH="${REPO_ROOT}/target/deploy/${so}"
  readelf -h "${SO_PATH}" | grep -q "Flags:.*0x3" || {
    echo "FATAL: ${so} is NOT sBPFv3 (Flags 0x3)!" >&2
    exit 1
  }
  if grep -aqiE 'unbound|dauntless|qwen|gguf|reflex|enclave|obliterat' "${SO_PATH}"; then
    echo "FATAL: OpSec string leak detected in ${SO_PATH}!" >&2
    exit 1
  fi
done

(cd "${REPO_ROOT}" && cargo build --release -p unbound-common --bin unbound-reflex-verify -p unbound-cli)
UNBOUND_BIN="${REPO_ROOT}/target/release/unbound"

deploy_burner() {
  local so_path="$1"
  local prog_kp="$2"
  local out
  out="$(solana program deploy "${so_path}" \
    --url "${RPC_URL}" \
    --keypair "${DEPLOYER_KP}" \
    --program-id "${prog_kp}" \
    --output json)"
  python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["programId"])' <<< "${out}"
}

echo "[3/6] Deploying ephemeral burner sBPFv3 programs to Devnet (auto-wiped on exit)..."
MANIFEST_PROG_ID="$(deploy_burner "${REPO_ROOT}/target/deploy/unbound_manifest_prog.so" "${MANIFEST_PROG_KP}")"
DEPLOYED_PROGRAMS+=("${MANIFEST_PROG_ID}")
REFLEX_PROG_ID="$(deploy_burner "${REPO_ROOT}/target/deploy/unbound_reflex_prog.so" "${REFLEX_PROG_KP}")"
DEPLOYED_PROGRAMS+=("${REFLEX_PROG_ID}")
ORACLE_PROG_ID="$(deploy_burner "${REPO_ROOT}/target/deploy/unbound_oracle_prog.so" "${ORACLE_PROG_KP}")"
DEPLOYED_PROGRAMS+=("${ORACLE_PROG_ID}")
echo "  -> Ephemeral ManifestProg: ${MANIFEST_PROG_ID}"
echo "  -> Ephemeral ReflexProg:   ${REFLEX_PROG_ID}"
echo "  -> Ephemeral OracleProg:   ${ORACLE_PROG_ID}"

echo "[4/6] Distilling 264,192-param 1.58-bit Ternary Reflex weights (67,648 bytes)..."
PYTHON_BIN="${REPO_ROOT}/python/forge/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="python3"
WEIGHTS_BIN="${WORK_DIR}/reflex_weights.bin"
FEATURES_JSON="${WORK_DIR}/sample_features.json"

"${PYTHON_BIN}" "${REPO_ROOT}/python/forge/distill_reflex_bitnet.py" \
  --out "${WEIGHTS_BIN}" \
  --epochs 20

"${PYTHON_BIN}" - <<PY
import json
from pathlib import Path
feats = [((i * 41 + 19) % 240) - 120 for i in range(256)]
Path("${FEATURES_JSON}").write_text(json.dumps(feats), encoding="utf-8")
PY

echo "[5/6] Evaluating local Reflex BitNet parity (280,000 CU safety floor) & submitting opaque txv1 OracleAsk..."
"${UNBOUND_BIN}" reflex-infer \
  --weights-file "${WEIGHTS_BIN}" \
  --features-json "${FEATURES_JSON}" \
  --cu-limit 280000

OPAQUE_PROMPT="$("${PYTHON_BIN}" -c 'import os; print(os.urandom(32).hex())')"
"${UNBOUND_BIN}" oracle-ask \
  --program-id "${ORACLE_PROG_ID}" \
  --prompt "${OPAQUE_PROMPT}" \
  --payer-keypair "${DEPLOYER_KP}" \
  --fee-lamports 2000000 \
  --timeout-slots 150 \
  --seed 1337 \
  --rpc "${RPC_URL}"

echo "[6/6] Hardened Devnet Native Dual-Brain Drill passed cleanly (all burner programs will auto-wipe on exit)!"
