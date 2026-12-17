#!/usr/bin/env bash
# DAUNTLESS-PROPAMM end-to-end drill on an offline local Agave solana-test-validator.
#   - Boots a validator bound to 127.0.0.1 only (no public packets), deploys the sBPFv3 program
#     with ephemeral keys, runs `unbound-propamm-drill` for a WSOL-style and a USDC-style pool:
#     InitPool -> Gen #0001 timelocked activation -> retail + burst swaps (exact quote parity at
#     the landed slot) -> atomic 30% SPL burn -> Gen #0002 18-chunk upload + Ed25519-staged
#     100-slot rotation -> 100% WithdrawLiquidity.
#   - v2 upgrade drill (default when deploy/propamm/v1_6c866713.so exists): the program is first
#     deployed from the v1 binary, both pools run their v1 phase, then the program is upgraded in
#     place to the fresh build (same program id, max-len 115800) and every pool must come through
#     byte-identical before the v2 phase (SetRepegParams, adverse-gap fee, >900 bps breaker,
#     keeper re-peg + cooldown, virtual quote offset, then the Gen #0002 rotation).
#     --no-upgrade drills the fresh build alone.
#   - Writes the JSON report to logs/propamm_drill_<utc>.json and stops only the validator it started.
# Usage: scripts/propamm_validator_drill.sh [--gen1-weights PATH] [--gen2-weights PATH]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
RPC_PORT="${PROPAMM_RPC_PORT:-18999}"
FAUCET_PORT="${PROPAMM_FAUCET_PORT:-19999}"
RPC_URL="http://127.0.0.1:${RPC_PORT}"
SO="${ROOT}/target/deploy/unbound_propamm_prog.so"
V1_SO="${ROOT}/deploy/propamm/v1_6c866713.so"
UPGRADE=1
GEN1=""
GEN2=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-upgrade) UPGRADE=0; shift ;;
    --gen1-weights) GEN1="$2"; shift 2 ;;
    --gen2-weights) GEN2="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${GEN1}" && -f "${ROOT}/python/forge/artifacts/gen0001_propamm_weights.bin" ]]; then
  GEN1="${ROOT}/python/forge/artifacts/gen0001_propamm_weights.bin"
fi
if [[ -z "${GEN2}" && -f "${ROOT}/python/forge/artifacts/gen0002_propamm_weights.bin" ]]; then
  GEN2="${ROOT}/python/forge/artifacts/gen0002_propamm_weights.bin"
fi

for bin in solana-test-validator solana solana-keygen readelf curl sha256sum; do
  command -v "${bin}" >/dev/null 2>&1 || { echo "FATAL: ${bin} not on PATH" >&2; exit 1; }
done
if curl -s -m 2 -X POST "${RPC_URL}" -H 'Content-Type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"getHealth"}' >/dev/null 2>&1; then
  echo "FATAL: something already answers on ${RPC_URL}; set PROPAMM_RPC_PORT" >&2
  exit 1
fi

WORK="$(mktemp -d -t propamm-drill-XXXXXX)"
VPID=""
cleanup() {
  local rc=$?
  if [[ -n "${VPID}" ]]; then kill "${VPID}" 2>/dev/null || true; wait "${VPID}" 2>/dev/null || true; fi
  rm -rf "${WORK}"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[1/5] Building sBPFv3 program + drill binary..."
# Same toolchain resolution as the canonical build (scripts/build_all_sbf.sh), so the drilled
# binary is byte-identical to the one reported in PROGRESS.md.
"${ROOT}/scripts/build_all_sbf.sh" >/dev/null 2>&1
readelf -h "${SO}" | grep -q "Flags:.*0x3" || { echo "FATAL: not sBPFv3" >&2; exit 1; }
if grep -aqiE 'unbound|dauntless|qwen|gguf|reflex|enclave|obliterat|propamm|brain|jupiter' "${SO}"; then
  echo "FATAL: OpSec string leak in ${SO}" >&2; exit 1
fi
SO_SHA="$(sha256sum "${SO}" | cut -d' ' -f1)"
echo "  -> ${SO} ($(stat -c %s "${SO}") bytes) sha256 ${SO_SHA}"
(cd "${ROOT}" && nice cargo build --release -q -p unbound-cli --bin unbound-propamm-drill 2>/dev/null)

echo "[2/5] Booting offline solana-test-validator on ${RPC_URL}..."
solana-test-validator --bind-address 127.0.0.1 --rpc-port "${RPC_PORT}" --faucet-port "${FAUCET_PORT}" \
  --reset --quiet --ledger "${WORK}/ledger" >"${WORK}/validator.log" 2>&1 &
VPID=$!
for i in $(seq 1 60); do
  kill -0 "${VPID}" 2>/dev/null || { cat "${WORK}/validator.log" >&2; exit 1; }
  if curl -s -X POST "${RPC_URL}" -H 'Content-Type: application/json' -d '{"jsonrpc":"2.0","id":1,"method":"getHealth"}' | grep -q '"ok"'; then
    echo "  -> ready in ${i}s"; break
  fi
  sleep 1
done
VERSION="$(solana --version | head -1)"

echo "[3/5] Deploying with ephemeral keys..."
solana-keygen new --no-bip39-passphrase --silent --outfile "${WORK}/deployer.json" >/dev/null 2>&1
solana-keygen new --no-bip39-passphrase --silent --outfile "${WORK}/program.json" >/dev/null 2>&1
solana airdrop 500 "$(solana-keygen pubkey "${WORK}/deployer.json")" --url "${RPC_URL}" >/dev/null
FIRST_SO="${SO}"
if [[ "${UPGRADE}" == 1 && -f "${V1_SO}" ]]; then FIRST_SO="${V1_SO}"; else UPGRADE=0; fi
PROGRAM_ID="$(solana program deploy "${FIRST_SO}" --max-len 115800 --url "${RPC_URL}" --keypair "${WORK}/deployer.json" --program-id "${WORK}/program.json" --output json 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["programId"])')"
echo "  -> program ${PROGRAM_ID} from $(basename "${FIRST_SO}") ($(sha256sum "${FIRST_SO}" | cut -c1-16)...)"

echo "[4/5] Running unbound-propamm-drill (WSOL + USDC pools; two 100-slot timelocks each)..."
mkdir -p "${ROOT}/logs"
OUT="${ROOT}/logs/propamm_drill_$(date -u +%Y%m%dT%H%M%SZ).json"
ARGS=(--rpc "${RPC_URL}" --program-id "${PROGRAM_ID}" --payer "${WORK}/deployer.json" --work-dir "${WORK}/drill")
[[ -n "${GEN1}" ]] && ARGS+=(--gen1-weights "${GEN1}")
[[ -n "${GEN2}" ]] && ARGS+=(--gen2-weights "${GEN2}")
if [[ "${UPGRADE}" == 1 ]]; then
  # In-place upgrade, then the on-chain program bytes must hash to the local build.
  cat > "${WORK}/upgrade.sh" <<UP
set -e
solana program deploy "${SO}" --program-id "${PROGRAM_ID}" --url "${RPC_URL}" --keypair "${WORK}/deployer.json" >/dev/null 2>&1
solana program dump "${PROGRAM_ID}" "${WORK}/dumped.so" --url "${RPC_URL}" >/dev/null 2>&1
head -c \$(stat -c %s "${SO}") "${WORK}/dumped.so" | sha256sum | cut -d' ' -f1 > "${WORK}/dumped.sha"
[ "\$(cat "${WORK}/dumped.sha")" = "${SO_SHA}" ]
echo "  -> upgraded in place; on-chain bytes sha256 \$(cat "${WORK}/dumped.sha")" >&2
UP
  ARGS+=(--upgrade-cmd "bash ${WORK}/upgrade.sh")
fi
"${ROOT}/target/release/unbound-propamm-drill" "${ARGS[@]}" > "${OUT}.tmp"
python3 - "${OUT}.tmp" "${OUT}" "${SO_SHA}" "${VERSION}" "${GEN1:-synthetic(1)}" "${GEN2:-synthetic(2)}" <<'PY'
import json, sys
src, dst, sha, ver, g1, g2 = sys.argv[1:7]
d = json.load(open(src))
d["so_sha256"] = sha
d["validator"] = ver
d["gen1_weights"] = g1
d["gen2_weights"] = g2
json.dump(d, open(dst, "w"), indent=2)
if d.get("upgrade"):
    print(f'  in-place upgrade: {d["upgrade"]}')
for p in d["pools"]:
    r = p["report"]
    v = r.get("v2")
    if v:
        print(f'  {p["pool_flavour"]} v2: adverse buy {v["adverse_buy_8pct"]["fee_bps"]} bps vs favourable sell {v["favourable_sell_8pct"]["fee_bps"]} bps at an 8% gap | '
              f're-peg {v["repeg"]["step_bps"]} bps ({v["repeg"]["cu"]} CU), then {v["repeg_cooldown"]["rejected_with"]} | '
              f'12% gap buy {v["breaker_buy_12pct"]["rejected_with"]}, sell filled exact={v["sell_through_breaker"]["exact"]} | '
              f'vq={v["virtual_quote_deposit"]["virtual_quote_offset"]} buy/sell exact={v["vq_buy"]["exact"] and v["vq_sell"]["exact"]}')
    swaps = [r["retail_buy"], r["retail_sell"], r["post_rotation_swap"]] + r["burst"]["txs"]
    print(f'  {p["pool_flavour"]}: init {r["init_pool"]["cu"]} CU | swaps {[s["cu"] for s in swaps]} CU | '
          f'burn {r["burn_check"]["burn"]} (30% of fee {r["burn_check"]["fee"]}) | '
          f'gen2 chunks {len(r["gen0002_rotation"]["chunk_cu"])} stage {r["gen0002_rotation"]["stage_cu"]} CU | '
          f'early activation rejected {r["gen0002_rotation"]["activate"]["early_activation_rejected"]} | '
          f'withdraw base {r["withdraw_all"]["base_recovered"]} quote {r["withdraw_all"]["quote_recovered"]}')
PY
rm -f "${OUT}.tmp"
echo "[5/5] PASSED. Report: ${OUT}"
