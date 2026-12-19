#!/usr/bin/env bash
# Deploy `unbound_compute_court_prog.so` (ComputeCourt Pinocchio sBPFv3 program)
# to Solana Devnet or Mainnet at 1x minimum rent (`--max-len = ELF bytes`).
#
# Usage:
#   scripts/deploy-compute-court.sh --cluster devnet [--dry-run] [--so PATH]
#       [--program-keypair PATH] [--deployer PATH] [--rpc-env-file PATH] [--manifest-out PATH]
#
#   scripts/deploy-compute-court.sh --cluster mainnet --dry-run ...
#   scripts/deploy-compute-court.sh --cluster mainnet --confirm-mainnet ...
#
# Safety:
#   - Mainnet deployment is REFUSED unless `--confirm-mainnet` is explicitly passed.
#   - RPC URLs, private keys, and seed phrases are NEVER printed or logged.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"

CLUSTER="devnet"
CONFIRM_MAINNET=0
DRY_RUN=0
SO="${ROOT}/target/deploy/unbound_compute_court_prog.so"
PROGRAM_KEY=""
DEPLOYER=""
RPC_ENV_FILE=""
MANIFEST_OUT="${ROOT}/deploy/compute-court-manifest.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cluster) CLUSTER="$2"; shift 2 ;;
    --confirm-mainnet) CONFIRM_MAINNET=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --so) SO="$2"; shift 2 ;;
    --program-keypair) PROGRAM_KEY="$2"; shift 2 ;;
    --deployer) DEPLOYER="$2"; shift 2 ;;
    --rpc-env-file) RPC_ENV_FILE="$2"; shift 2 ;;
    --manifest-out) MANIFEST_OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "${CLUSTER}" in
  devnet|mainnet) ;;
  *) echo "FATAL: --cluster must be 'devnet' or 'mainnet' (got '${CLUSTER}')" >&2; exit 2 ;;
esac

if [[ "${CLUSTER}" == "mainnet" && "${CONFIRM_MAINNET}" != 1 && "${DRY_RUN}" != 1 ]]; then
  echo "SAFETY GATE: Mainnet deployment requires explicit --confirm-mainnet (or pass --dry-run)." >&2
  exit 1
fi

[[ -f "${SO}" ]] || { echo "FATAL: missing program ELF at ${SO}" >&2; exit 1; }
readelf -h "${SO}" | grep -q "Flags:.*0x3" || { echo "FATAL: ${SO} is not an sBPFv3 ELF (Flags: 0x3)" >&2; exit 1; }

if [[ -z "${PROGRAM_KEY}" ]]; then
  if [[ "${CLUSTER}" == "mainnet" && -f "${HOME}/.dauntless-keys/unbound_compute_court_prog-keypair.json" ]]; then
    PROGRAM_KEY="${HOME}/.dauntless-keys/unbound_compute_court_prog-keypair.json"
  else
    PROGRAM_KEY="${ROOT}/target/deploy/unbound_compute_court_prog-keypair.json"
  fi
fi

if [[ -z "${DEPLOYER}" ]]; then
  if [[ "${CLUSTER}" == "mainnet" ]]; then
    DEPLOYER="${HOME}/.dauntless-keys/mainnet-deployer.json"
  else
    DEPLOYER="${HOME}/.config/solana/id.json"
  fi
fi

if [[ -z "${RPC_ENV_FILE}" && "${CLUSTER}" == "mainnet" && -f "${HOME}/.dauntless-keys/mainnet-rpc.env" ]]; then
  RPC_ENV_FILE="${HOME}/.dauntless-keys/mainnet-rpc.env"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
chmod 700 "${TMP}"

RPC=""
if [[ -n "${RPC_ENV_FILE}" && -f "${RPC_ENV_FILE}" ]]; then
  if [[ "${CLUSTER}" == "mainnet" ]]; then
    RPC="$(set -a; . "${RPC_ENV_FILE}"; printf '%s' "${MAINNET_RPC:-${SOLANA_RPC:-${CROSS_DEX_RPC_URL:-}}}")"
  else
    RPC="$(set -a; . "${RPC_ENV_FILE}"; printf '%s' "${DEVNET_RPC:-${SOLANA_RPC:-}}")"
  fi
fi
if [[ -z "${RPC}" ]]; then
  if [[ "${CLUSTER}" == "devnet" ]]; then
    RPC="https://api.devnet.solana.com"
  else
    RPC="https://api.mainnet-beta.solana.com"
  fi
fi

CONFIG="${TMP}/config.yml"
if [[ -f "${DEPLOYER}" ]]; then
  printf 'json_rpc_url: "%s"\nkeypair_path: "%s"\ncommitment: confirmed\n' "${RPC}" "${DEPLOYER}" > "${CONFIG}"
else
  printf 'json_rpc_url: "%s"\ncommitment: confirmed\n' "${RPC}" > "${CONFIG}"
fi
printf 'url = "%s"\n' "${RPC}" > "${TMP}/curl.cfg"
chmod 600 "${CONFIG}" "${TMP}/curl.cfg"
unset RPC

rpc() {
  curl -sS --max-time 20 -K "${TMP}/curl.cfg" -H 'Content-Type: application/json' -d "$1"
}
rent_for_bytes() {
  rpc "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"getMinimumBalanceForRentExemption\",\"params\":[$1]}" |
    python3 -I -c 'import json,sys; print(json.load(sys.stdin)["result"])'
}
sol_fmt() {
  python3 -I -c "print(f'{$1/1e9:.9f}')"
}

LEN="$(stat -c %s "${SO}")"
ELF_SHA256="$(sha256sum "${SO}" | awk '{print $1}')"
DATA_RENT="$(rent_for_bytes $((LEN + 45)))"
ACCOUNT_RENT="$(rent_for_bytes 36)"
BUFFER_RENT="$(rent_for_bytes $((LEN + 37)))"
WRITES=$(( (LEN + 1012) / 1013 ))
FEES=$(( (WRITES + 4) * 5000 ))
PERMANENT_COST=$(( DATA_RENT + ACCOUNT_RENT + FEES ))
PEAK_COST=$(( BUFFER_RENT + DATA_RENT + ACCOUNT_RENT + FEES ))

PROGRAM_ID="(not generated yet)"
if [[ -f "${PROGRAM_KEY}" ]]; then
  PROGRAM_ID="$(solana-keygen pubkey "${PROGRAM_KEY}")"
fi

PAYER="(none)"
BAL=0
if [[ -f "${DEPLOYER}" ]]; then
  PAYER="$(solana-keygen pubkey "${DEPLOYER}")"
  BAL="$(solana -C "${CONFIG}" balance "${PAYER}" --lamports 2>/dev/null | awk '{print $1}' || echo 0)"
fi

echo "=== ComputeCourt Deploy Plan (${CLUSTER}) ==="
echo "cluster          ${CLUSTER}"
echo "program_id       ${PROGRAM_ID}"
echo "deployer         ${PAYER} (balance $(sol_fmt "${BAL}") SOL)"
echo "ELF              ${LEN} bytes, sha256 ${ELF_SHA256}"
echo "max-len          ${LEN} (1x minimum ProgramData rent)"
echo "ProgramData rent $(sol_fmt "${DATA_RENT}") SOL ($((LEN + 45)) bytes)"
echo "Program account  $(sol_fmt "${ACCOUNT_RENT}") SOL (36 bytes)"
echo "Deploy buffer    $(sol_fmt "${BUFFER_RENT}") SOL (refunded after deploy)"
echo "Estimated fees   $(sol_fmt "${FEES}") SOL (~${WRITES} chunk writes)"
echo "Permanent cost   $(sol_fmt "${PERMANENT_COST}") SOL"
echo "Peak SOL needed  $(sol_fmt "${PEAK_COST}") SOL"

if [[ "${DRY_RUN}" == 1 ]]; then
  echo "DRY RUN: no transaction sent."
  exit 0
fi

[[ -f "${PROGRAM_KEY}" ]] || { echo "FATAL: missing program keypair ${PROGRAM_KEY}" >&2; exit 1; }
[[ -f "${DEPLOYER}" ]] || { echo "FATAL: missing deployer keypair ${DEPLOYER}" >&2; exit 1; }

if (( BAL < PEAK_COST )); then
  echo "FATAL: deployer balance $(sol_fmt "${BAL}") SOL is below required $(sol_fmt "${PEAK_COST}") SOL" >&2
  exit 1
fi

echo "Deploying ComputeCourt to ${CLUSTER}..."
solana-keygen new --no-bip39-passphrase --silent --outfile "${TMP}/buffer.json" >/dev/null 2>&1
solana -C "${CONFIG}" program deploy "${SO}" \
  --program-id "${PROGRAM_KEY}" \
  --max-len "${LEN}" \
  --buffer "${TMP}/buffer.json" \
  --upgrade-authority "${DEPLOYER}" \
  --fee-payer "${DEPLOYER}" \
  --with-compute-unit-price 0 |
  grep -viE "seed phrase|^[a-z]+( [a-z]+){11}$"

solana -C "${CONFIG}" program dump "${PROGRAM_ID}" "${TMP}/onchain.so" >/dev/null
head -c "${LEN}" "${TMP}/onchain.so" | cmp - "${SO}"
echo "Verified: on-chain ELF matches ${SO} byte-for-byte."

BAL_AFTER="$(solana -C "${CONFIG}" balance "${PAYER}" --lamports 2>/dev/null | awk '{print $1}' || echo 0)"
echo "deployer after   $(sol_fmt "${BAL_AFTER}") SOL"

mkdir -p "$(dirname "${MANIFEST_OUT}")"
DEPLOYED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
python3 -I - "${MANIFEST_OUT}" "${CLUSTER}" "${PROGRAM_ID}" "${PAYER}" "${LEN}" "${ELF_SHA256}" "${PERMANENT_COST}" "${DEPLOYED_AT}" <<'PY'
import json, sys, pathlib
out_path, cluster, program_id, deployer, elf_bytes, elf_sha256, perm_lamports, deployed_at = sys.argv[1:]
p = pathlib.Path(out_path)
data = {}
if p.exists():
    try:
        data = json.loads(p.read_text())
    except Exception:
        data = {}
data[cluster] = {
    "program_id": program_id,
    "upgrade_authority": deployer,
    "elf_bytes": int(elf_bytes),
    "elf_sha256": elf_sha256,
    "permanent_rent_and_fees_lamports": int(perm_lamports),
    "deployed_at_utc": deployed_at,
}
p.write_text(json.dumps(data, indent=2) + "\n")
print(f"Wrote deployment manifest to {p}")
PY
