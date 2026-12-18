#!/usr/bin/env bash
# Deploys unbound_vminfer_prog.so to Solana Mainnet at exactly its own size (--max-len = ELF bytes),
# so ProgramData rent is the 1x minimum. DEFAULT IS A DRY RUN: it prints the plan and the rent and
# sends nothing. Only `--execute-mainnet` deploys.
#
#   scripts/vminfer_mainnet_deploy.sh [--execute-mainnet] [--so PATH] [--program-keypair PATH]
#       [--deployer PATH] [--rpc-env-file PATH]
#
# The RPC URL comes from MAINNET_RPC in the env file and goes to the solana CLI through a private
# temporary config file, never on a command line or in the output. The upgrade authority stays the
# deployer (not --final), and the priority fee is 0.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"
KEYS="${HOME}/.dauntless-keys"
SO="${ROOT}/target/deploy/unbound_vminfer_prog.so"
PROGRAM_KEY="${KEYS}/unbound_vminfer_prog-keypair.json"
DEPLOYER="${KEYS}/mainnet-deployer.json"
ENV_FILE="${KEYS}/mainnet-rpc.env"
EXECUTE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute-mainnet) EXECUTE=1; shift ;;
    --dry-run) EXECUTE=0; shift ;;
    --so) SO="$2"; shift 2 ;;
    --program-keypair) PROGRAM_KEY="$2"; shift 2 ;;
    --deployer) DEPLOYER="$2"; shift 2 ;;
    --rpc-env-file) ENV_FILE="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

for f in "${SO}" "${PROGRAM_KEY}" "${DEPLOYER}" "${ENV_FILE}"; do
  [[ -f "${f}" ]] || { echo "FATAL: missing ${f}" >&2; exit 1; }
done
readelf -h "${SO}" | grep -q "Flags:.*0x3" || { echo "FATAL: ${SO} is not sBPFv3" >&2; exit 1; }

RPC="$(set -a; . "${ENV_FILE}"; printf '%s' "${MAINNET_RPC:-}")"
[[ -n "${RPC}" ]] || { echo "FATAL: MAINNET_RPC is not set in the env file" >&2; exit 1; }
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
chmod 700 "${TMP}"
CONFIG="${TMP}/config.yml"
printf 'json_rpc_url: "%s"\nkeypair_path: "%s"\ncommitment: confirmed\n' "${RPC}" "${DEPLOYER}" > "${CONFIG}"
printf 'url = "%s"\n' "${RPC}" > "${TMP}/curl.cfg"
chmod 600 "${CONFIG}" "${TMP}/curl.cfg"
unset RPC

rpc() {
  curl -s --max-time 20 -K "${TMP}/curl.cfg" -H 'Content-Type: application/json' -d "$1"
}
rent() {
  rpc "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"getMinimumBalanceForRentExemption\",\"params\":[$1]}" |
    python3 -I -c 'import json,sys; print(json.load(sys.stdin)["result"])'
}
sol() { python3 -I -c "print(f'{$1/1e9:.9f}')"; }

LEN="$(stat -c %s "${SO}")"
PROGRAM="$(solana-keygen pubkey "${PROGRAM_KEY}")"
PAYER="$(solana-keygen pubkey "${DEPLOYER}")"
DATA_RENT="$(rent $((LEN + 45)))"
ACCOUNT_RENT="$(rent 36)"
BUFFER_RENT="$(rent $((LEN + 37)))"
WRITES=$(( (LEN + 1012) / 1013 ))
FEES=$(( (WRITES + 4) * 5000 ))
BAL="$(solana -C "${CONFIG}" balance "${PAYER}" --lamports | awk '{print $1}')"
EXISTING="$(solana -C "${CONFIG}" account "${PROGRAM}" >/dev/null 2>&1 && echo yes || echo no)"

echo "program          ${PROGRAM}"
echo "deployer         ${PAYER} (upgrade authority), balance $(sol "${BAL}") SOL"
echo "ELF              ${LEN} bytes, sha256 $(sha256sum "${SO}" | cut -d' ' -f1)"
echo "max-len          ${LEN} (1x, no headroom: a larger upgrade needs 'solana program extend' first)"
echo "ProgramData rent $(sol "${DATA_RENT}") SOL ($((LEN + 45)) bytes)"
echo "program account  $(sol "${ACCOUNT_RENT}") SOL (36 bytes)"
echo "deploy buffer    $(sol "${BUFFER_RENT}") SOL while writing; the deploy returns it to the deployer"
echo "fees             about $(sol "${FEES}") SOL (${WRITES} writes, priority fee 0)"
echo "permanent cost   $(sol $((DATA_RENT + ACCOUNT_RENT + FEES))) SOL"
[[ "${EXISTING}" == no ]] || { echo "FATAL: ${PROGRAM} already exists on Mainnet" >&2; exit 1; }
PEAK=$(( (BUFFER_RENT > DATA_RENT ? BUFFER_RENT : DATA_RENT) + ACCOUNT_RENT + FEES ))
(( BAL >= PEAK )) || { echo "FATAL: deployer balance $(sol "${BAL}") SOL is below the $(sol "${PEAK}") SOL needed" >&2; exit 1; }

if [[ "${EXECUTE}" != 1 ]]; then
  echo "DRY RUN: nothing sent. Pass --execute-mainnet to deploy."
  exit 0
fi
echo "Deploying to Mainnet..."
# our own buffer keypair, so the CLI never prints a recovery phrase for an ephemeral one; it
# lives in the private temporary folder, and the deploy closes the buffer
solana-keygen new --no-bip39-passphrase --silent --outfile "${TMP}/buffer.json" >/dev/null 2>&1
solana -C "${CONFIG}" program deploy "${SO}" --program-id "${PROGRAM_KEY}" --max-len "${LEN}" \
  --buffer "${TMP}/buffer.json" --upgrade-authority "${DEPLOYER}" --fee-payer "${DEPLOYER}" --with-compute-unit-price 0 |
  grep -viE "seed phrase|^[a-z]+( [a-z]+){11}$"
solana -C "${CONFIG}" program dump "${PROGRAM}" "${TMP}/onchain.so" >/dev/null
head -c "${LEN}" "${TMP}/onchain.so" | cmp - "${SO}" && echo "on-chain ELF matches ${SO}"
echo "deployer after   $(sol "$(solana -C "${CONFIG}" balance "${PAYER}" --lamports | awk '{print $1}')") SOL"
