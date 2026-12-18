#!/usr/bin/env bash
# One complete token of ARK #0001 (40 layers + lm_head) inside the VM of an offline local
# solana-test-validator, checked bit for bit against the host engine.
#
#   - Binds to 127.0.0.1 only, uses ephemeral keys, never touches a GPU.
#   - The frozen Mainnet manifest bytes are loaded as they are. The index account is produced by
#     running FreezeTensorIndex in LiteSVM, because only the protocol authority may sign it.
#   - The session is interrupted once and finished with `resume`.
#   - Ledger and keys live under /mnt/archive/dauntless-vminfer and are deleted on exit.
#
# Usage: scripts/local_ark0001_vminfer_proof.sh [--mini] [--prompt-tokens 760] [--max-new-tokens 1]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="" RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-6}" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
BASE="${VMINFER_BASE:-/mnt/archive/dauntless-vminfer}"
GGUF="${VMINFER_GGUF:-/mnt/archive/dauntless-forge/unbound-forge/unbound-35b-q4_k_m.gguf}"
PORT="${VMINFER_RPC_PORT:-18799}"
RPC="http://127.0.0.1:${PORT}"
SO="${ROOT}/target/deploy/unbound_vminfer_prog.so"
MANIFEST="${ROOT}/crates/unbound-vminfer-prog/tests/fixtures/ark0001_manifest.json"
INDEX="${BASE}/ark0001-index"
TOKENS=760; NEW=1; MINI=0; STOP=25
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mini) MINI=1; shift ;;
    --prompt-tokens) TOKENS="$2"; shift 2 ;;
    --max-new-tokens) NEW="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

[[ "$(df --output=avail -BG "${BASE}" | tail -1 | tr -dc 0-9)" -ge 100 ]] || { echo "FATAL: under 100 GB free at ${BASE}" >&2; exit 1; }
if curl -s -m 2 "${RPC}/health" >/dev/null 2>&1; then echo "FATAL: ${RPC} is in use; set VMINFER_RPC_PORT" >&2; exit 1; fi

LEDGER="${BASE}/test-ledger"
KEYS="$(mktemp -d "${BASE}/proof-XXXXXX")"
VPID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n "${VPID}" ]]; then kill "${VPID}" 2>/dev/null || true; wait "${VPID}" 2>/dev/null || true; fi
  if [[ ${rc} -ne 0 && -f "${LEDGER}/validator.log" ]]; then tail -c 200000 "${LEDGER}/validator.log" > "${BASE}/last-failure-validator.log"; fi
  rm -rf "${LEDGER}" "${KEYS}"
  exit "${rc}"
}
trap cleanup EXIT INT TERM
rm -rf "${LEDGER}"; mkdir -p "${LEDGER}"; chattr +C "${LEDGER}" 2>/dev/null || true

echo "[1/5] Program and tools"
[[ -f "${SO}" ]] || "${ROOT}/scripts/build_all_sbf.sh"
readelf -h "${SO}" | grep -q "Flags:.*0x3" || { echo "FATAL: ${SO} is not sBPFv3" >&2; exit 1; }
(cd "${ROOT}" && nice cargo build --release -q -p unbound-cli --bin dauntless && nice cargo build --release -q -p unbound-vminfer-prog --example local_fixture) 2>&1 | grep -E "^error" && exit 1
CLI="${ROOT}/target/release/dauntless"
FIXTURE="${ROOT}/target/release/examples/local_fixture"
echo "  program sha256 $(sha256sum "${SO}" | cut -d' ' -f1)"

echo "[2/5] Accounts"
solana-keygen new --no-bip39-passphrase --silent --outfile "${KEYS}/payer.json" >/dev/null 2>&1
solana-keygen new --no-bip39-passphrase --silent --outfile "${KEYS}/program.json" >/dev/null 2>&1
PID_KEY="$(solana-keygen pubkey "${KEYS}/program.json")"
PAYER="$(solana-keygen pubkey "${KEYS}/payer.json")"
if [[ "${MINI}" == 1 ]]; then
  GGUF="${KEYS}/mini.gguf"; MANIFEST="${KEYS}/manifest.json"; INDEX="${KEYS}/index"
  KEY="$("${FIXTURE}" mini "${GGUF}" "${MANIFEST}")"
  "${CLI}" vminfer build-index --gguf "${GGUF}" --manifest "${KEY}" --out-dir "${INDEX}" >/dev/null 2>&1
fi
MANIFEST_KEY="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pubkey"])' "${MANIFEST}")"
INDEX_KEY="$("${FIXTURE}" freeze "${PID_KEY}" "${SO}" "${GGUF}" "${INDEX}" "${MANIFEST}" "${KEYS}/index.json")"
echo "  manifest ${MANIFEST_KEY}"
echo "  index    ${INDEX_KEY}"

echo "[3/5] Offline validator on ${RPC}"
nice -n 5 solana-test-validator --bind-address 127.0.0.1 --rpc-port "${PORT}" --faucet-port "$((PORT + 10))" \
  --gossip-port "$((PORT + 11))" --dynamic-port-range "$((PORT + 20))-$((PORT + 80))" \
  --ledger "${LEDGER}" --limit-ledger-size 50000000 --ticks-per-slot "${VMINFER_TICKS:-8}" --reset --quiet \
  --bpf-program "${PID_KEY}" "${SO}" --account "${MANIFEST_KEY}" "${MANIFEST}" --account "${INDEX_KEY}" "${KEYS}/index.json" \
  --mint "${PAYER}" >"${KEYS}/validator.out" 2>&1 &
VPID=$!
for i in $(seq 1 90); do
  kill -0 "${VPID}" 2>/dev/null || { cat "${KEYS}/validator.out" >&2; exit 1; }
  if [[ "$(curl -s -m 2 "${RPC}/health" || true)" == "ok" ]]; then echo "  ready after ${i} s"; break; fi
  sleep 1
done

echo "[4/5] Session: start, interrupt after ${STOP} phases, resume, close"
ARGS=(--rpc "${RPC}" --program-id "${PID_KEY}" --payer "${KEYS}/payer.json" --execute-local --gguf "${GGUF}" --index-dir "${INDEX}" --wallets 128)
T0=$(date +%s)
"${CLI}" vminfer run "${ARGS[@]}" --prompt-tokens "${TOKENS}" --max-new-tokens "${NEW}" --stop-after-phases "${STOP}" | tee "${KEYS}/first.txt"
SESSION="$(awk '$1=="session"{print $2}' "${KEYS}/first.txt")"
"${CLI}" vminfer resume "${ARGS[@]}" --session "${SESSION}" --check | tee "${KEYS}/second.txt"
echo "  wall time $(( $(date +%s) - T0 )) s"

echo "  abandoned session: start, then close-session"
"${CLI}" vminfer run "${ARGS[@]}" --prompt-tokens "${TOKENS}" --max-new-tokens 1 --stop-after-phases 3 > "${KEYS}/third.txt"
"${CLI}" vminfer close-session --rpc "${RPC}" --program-id "${PID_KEY}" --payer "${KEYS}/payer.json" --execute-local \
  --session "$(awk '$1=="session"{print $2}' "${KEYS}/third.txt")" | tee "${KEYS}/fourth.txt"
grep -q "swept to 0 lamports" "${KEYS}/fourth.txt"

echo "[5/5] Checks"
grep -q "^host check       identical" "${KEYS}/second.txt"
grep -q "^rent returned" "${KEYS}/second.txt"
grep -q "swept to 0 lamports" "${KEYS}/second.txt"
LEFT="$(solana program show "${PID_KEY}" --url "${RPC}" >/dev/null 2>&1; curl -s "${RPC}" -H 'Content-Type: application/json' -d "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"getProgramAccounts\",\"params\":[\"${PID_KEY}\",{\"encoding\":\"base64\",\"dataSlice\":{\"offset\":0,\"length\":0},\"commitment\":\"confirmed\"}]}" | python3 -c 'import json,sys; r=json.load(sys.stdin)["result"]; print(sorted(a["account"]["space"] for a in r))')"
[[ "${LEFT}" == "[128, 232]" ]] || { echo "FATAL: program still owns accounts of sizes ${LEFT}" >&2; exit 1; }
echo "  program owns only the frozen index (128 bytes) and the kept receipt (232 bytes)"
TRANSCRIPT="$(awk '$1=="transcript"{print $2}' "${KEYS}/second.txt")"
# tiles the host engine streams for the prompt, and one router checkpoint per layer of each batch
# of up to two prompt positions and of each generated position
python3 -I - "${TRANSCRIPT}" "${EXPECT_TILES:-661813}" "${EXPECT_ROUTERS:-40}" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))
tiles, routers = int(sys.argv[2]), int(sys.argv[3])
r = t["receipt"]
assert len(t["router_checkpoints"]) == routers, len(t["router_checkpoints"])
assert all(e["signature"] for e in t["router_checkpoints"] + [t["final_token"], t["close"]]), "missing signature"
assert t["session_start"] and t["session_start"]["signature"], "the first attempt's InitSession is missing"
assert r["manifest"] == "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66" and r["tiles_verified"] == tiles, r
assert 0 < r["start_slot"] <= r["completed_slot"] and t["priority_fee_lamports"] == 0, r
print(f"  transcript: start, {len(t['router_checkpoints'])} router checkpoints, final token {r['output_tokens']}, close; "
      f"{t['barrier_transactions']} barrier transactions logged; receipt slots {r['start_slot']}..{r['completed_slot']}")
PY
echo "PASS"
