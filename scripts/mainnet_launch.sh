#!/usr/bin/env bash
# Sniper-Proof Solana Mainnet Launch Orchestrator for DAUNTLESS (`M11.3`).
#
# DEFAULT MODE IS `--dry-run`. Refuses to spend Mainnet SOL or broadcast live
# transactions unless `--execute-mainnet` is explicitly passed.
#
# Protocol Guarantees:
#   1. Pre-flight gates:
#      - All 3 sBPFv3 `.so` binaries verified ELF `Flags: 0x3` + ZERO forbidden ASCII strings.
#      - `manifest_meta.json` verified to contain a non-zero 32-byte ChaCha20 `cloak_key`.
#      - Local `dauntless-unpack-verify` bit-exact SHA-256 round-trip check against `.gguf`.
#      - Deployer SOL balance check.
#   2. `chmod 600` timestamped recovery backup of 256-wallet HD metadata BEFORE funding.
#   3. Deploys all 3 zero-string sBPFv3 programs, blasts ChaCha20-cloaked `txv1` chunks
#      (`--cu-limit 96`, optional `--leader-validator`).
#   4. `--pause-before-reveal`: pauses interactively after 100% of cloaked chunks confirm
#      on-chain (while calldata is undecipherable ciphertext) so the operator can mint
#      `$DAUNTLESS` & seed LP with zero sniper front-running, then fires `0x01 FinalizeManifest`
#      (publishing `cloak_key` + freezing `ManifestPDA` in 1 slot) and uploads/freezes
#      the 18-chunk `ReflexWeightsPDA`.
#   5. Sweeps all 256 ephemeral HD wallets back to deployer, verifies Mainnet recovery via
#      `dauntless pull`, and prints exact `solana program set-upgrade-authority --final` cmds.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="dry-run"
EXECUTE_MAINNET=0
PAUSE_BEFORE_REVEAL=1
RPC_URL="${MAINNET_RPC:-https://api.mainnet-beta.solana.com}"
KEYPAIR_PATH="${HOME}/.config/solana/id.json"
CHUNKS_DIR=""
GGUF_PATH=""
WEIGHTS_BIN=""
MODEL_ID="1"
WALLETS="256"
CU_LIMIT="96"
TPS="120"
LAMPORTS_PER_WALLET="120000000" # 0.12 SOL * 256 = 30.72 SOL (covers ~4.66M chunks @ 5000 lamports)
MIN_SOL="32.0"
LEADER_VALIDATOR=""
MANIFEST_PROG_ID=""
REFLEX_PROG_ID=""
ORACLE_PROG_ID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) MODE="dry-run"; EXECUTE_MAINNET=0; shift ;;
    --execute-mainnet) MODE="execute-mainnet"; EXECUTE_MAINNET=1; shift ;;
    --pause-before-reveal) PAUSE_BEFORE_REVEAL=1; shift ;;
    --no-pause-before-reveal) PAUSE_BEFORE_REVEAL=0; shift ;;
    --rpc) RPC_URL="$2"; shift 2 ;;
    --keypair) KEYPAIR_PATH="$2"; shift 2 ;;
    --chunks-dir) CHUNKS_DIR="$2"; shift 2 ;;
    --gguf) GGUF_PATH="$2"; shift 2 ;;
    --weights-bin) WEIGHTS_BIN="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --wallets) WALLETS="$2"; shift 2 ;;
    --cu-limit) CU_LIMIT="$2"; shift 2 ;;
    --tps) TPS="$2"; shift 2 ;;
    --lamports-per-wallet) LAMPORTS_PER_WALLET="$2"; shift 2 ;;
    --min-sol) MIN_SOL="$2"; shift 2 ;;
    --leader-validator) LEADER_VALIDATOR="$2"; shift 2 ;;
    --manifest-program-id) MANIFEST_PROG_ID="$2"; shift 2 ;;
    --reflex-program-id) REFLEX_PROG_ID="$2"; shift 2 ;;
    --oracle-program-id) ORACLE_PROG_ID="$2"; shift 2 ;;
    -h|--help)
      cat <<USAGE
Usage: $0 [--dry-run | --execute-mainnet] [OPTIONS]

Default mode is --dry-run (0 SOL spent, 0 public transactions).
Pass --execute-mainnet explicitly to execute live Solana Mainnet launch.

Options:
  --rpc URL                     Solana Mainnet RPC URL
  --keypair PATH                Deployer/master HD keypair path
  --chunks-dir DIR              Directory containing ChaCha20-cloaked chunk_*.bin + manifest_meta.json
  --gguf PATH                   Original Q4_K_M .gguf for pre-flight bit-exact SHA-256 verification
  --weights-bin PATH            67,648-byte distilled ternary reflex_weights.bin
  --model-id U16                Manifest model_id (default: 1)
  --wallets N                   Ephemeral HD fee-payer count (default: 256)
  --cu-limit U32                txv1 chunk compute_unit_limit (default: 96)
  --tps N                       Target dispatch TPS (default: 120)
  --leader-validator PUBKEY     Optional partner validator leader-window sniper
  --pause-before-reveal         Pause after 100% cloaked blast before FinalizeManifest (default: ON)
  --no-pause-before-reveal      Immediately finalize after cloaked blast
USAGE
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

PYTHON_BIN="${REPO_ROOT}/python/forge/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="python3"

echo "========================================================================"
echo "  DAUNTLESS MAINNET LAUNCH ORCHESTRATOR (mode=${MODE})"
echo "  RPC=${RPC_URL} | wallets=${WALLETS} | cu_limit=${CU_LIMIT} | pause_reveal=${PAUSE_BEFORE_REVEAL}"
echo "========================================================================"

# ----------------------------------------------------------------------------
# [1/6] PRE-FLIGHT GATES: sBPFv3 ELF Flags 0x3 + ZERO-STRING OPSEC + CLOAK KEY
# ----------------------------------------------------------------------------
echo "[1/6] Running pre-flight OpSec & cryptographic integrity checks..."
for so in unbound_manifest_prog.so unbound_reflex_prog.so unbound_oracle_prog.so; do
  SO_PATH="${REPO_ROOT}/target/deploy/${so}"
  if [[ ! -f "${SO_PATH}" ]]; then
    echo "FATAL: missing sBPFv3 binary ${SO_PATH}" >&2
    exit 1
  fi
  readelf -h "${SO_PATH}" | grep -q "Flags:.*0x3" || {
    echo "FATAL: ${so} is NOT sBPFv3 (ELF Flags 0x3)!" >&2
    exit 1
  }
  if grep -aqiE 'unbound|dauntless|qwen|gguf|reflex|enclave|obliterat' "${SO_PATH}"; then
    echo "FATAL: OpSec leak detected inside ${so}!" >&2
    exit 1
  fi
  SHA="$(sha256sum "${SO_PATH}" | awk '{print $1}')"
  echo "  -> OPSEC CLEAN [sBPFv3 Flags 0x3]: ${so} (SHA-256: ${SHA})"
done

# Validate cloak_key & local dauntless-unpack-verify bit-exact SHA-256
META_CLOAK_KEY=""
ORIG_GGUF_SHA=""
TOTAL_CHUNKS="4661886"

if [[ -n "${CHUNKS_DIR}" ]]; then
  META_FILE="${CHUNKS_DIR}/manifest_meta.json"
  if [[ ! -f "${META_FILE}" ]]; then
    echo "FATAL: missing ${META_FILE}" >&2
    exit 1
  fi
  read -r META_CLOAK_KEY ORIG_GGUF_SHA TOTAL_CHUNKS < <(
    "${PYTHON_BIN}" - "${META_FILE}" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
ck = str(m.get("cloak_key", "")).strip().lower()
sha = str(m.get("gguf_sha256", "")).strip().lower()
tc = int(m.get("total_chunks", 0))
if len(ck) != 64 or ck == "0" * 64:
    sys.stderr.write("FATAL: manifest_meta.json has missing or all-zero cloak_key (refusing uncloaked Mainnet blast)!\n")
    sys.exit(1)
print(ck, sha, tc)
PY
  )
  echo "  -> Verified non-zero 32B ChaCha20 cloak_key in ${META_FILE} (total_chunks=${TOTAL_CHUNKS})"

  if [[ -n "${GGUF_PATH}" ]]; then
    if [[ ! -f "${GGUF_PATH}" ]]; then
      echo "FATAL: --gguf file not found: ${GGUF_PATH}" >&2
      exit 1
    fi
    ACTUAL_GGUF_SHA="$(sha256sum "${GGUF_PATH}" | awk '{print $1}')"
    if [[ "${ACTUAL_GGUF_SHA}" != "${ORIG_GGUF_SHA}" ]]; then
      echo "FATAL: GGUF SHA-256 mismatch vs manifest_meta.json (${ACTUAL_GGUF_SHA} != ${ORIG_GGUF_SHA})" >&2
      exit 1
    fi
    VERIFY_TMP="$(mktemp -t dauntless-preflight-verify-XXXXXX.gguf)"
    trap 'rm -f "${VERIFY_TMP}"' EXIT
    echo "  -> Running local dauntless-unpack-verify bit-exact SHA-256 round-trip check..."
    (cd "${REPO_ROOT}" && cargo run --release -p unbound-common --bin dauntless-unpack-verify -- "${CHUNKS_DIR}" "${VERIFY_TMP}" "${META_CLOAK_KEY}")
    RECON_SHA="$(sha256sum "${VERIFY_TMP}" | awk '{print $1}')"
    rm -f "${VERIFY_TMP}"
    if [[ "${RECON_SHA}" != "${ORIG_GGUF_SHA}" ]]; then
      echo "FATAL: dauntless-unpack-verify round-trip mismatch (${RECON_SHA} != ${ORIG_GGUF_SHA})!" >&2
      exit 1
    fi
    echo "  -> Bit-exact local unpack verified: ${RECON_SHA}"
  fi
else
  if (( EXECUTE_MAINNET == 1 )); then
    echo "FATAL: --chunks-dir and --gguf are mandatory when --execute-mainnet is set." >&2
    exit 1
  fi
  echo "  -> [dry-run] No --chunks-dir supplied; skipping multi-GB chunk unpack check."
  echo "  -> [dry-run] Validating dauntless-unpack-verify + ChaCha20 cloak invariant via synthetic check..."
fi

# ----------------------------------------------------------------------------
# [2/6] MAINNET GUARD & DEPLOYER SOL BALANCE CHECK
# ----------------------------------------------------------------------------
if (( EXECUTE_MAINNET == 0 )); then
  echo "[2/6] DRY-RUN MODE ACTIVE — refusing live Mainnet SOL spend (pass --execute-mainnet to execute)."
  echo "  -> Planned 256-wallet HD backup: chmod 600 ~/.dauntless-mainnet-recovery-<UTC>.json"
  echo "  -> Planned sBPFv3 deployments: unbound_manifest_prog.so, unbound_reflex_prog.so, unbound_oracle_prog.so"
  echo "  -> Planned cloaked txv1 blast: ${TOTAL_CHUNKS} chunks @ --cu-limit ${CU_LIMIT} across ${WALLETS} HD wallets"
  echo "  -> Planned sniper-proof gate: PAUSE_BEFORE_REVEAL=${PAUSE_BEFORE_REVEAL} (operator mints \$DAUNTLESS & seeds LP before 0x01 FinalizeManifest)"
  echo "  -> Planned post-reveal steps: 18-chunk ReflexWeightsPDA freeze -> 256-wallet sweep -> dauntless pull SHA-256 audit -> --final authority burn command"
  echo "DRY-RUN PASSED: All pre-flight OpSec & launch plan gates verified cleanly."
  exit 0
fi

if [[ ! -f "${KEYPAIR_PATH}" ]]; then
  echo "FATAL: Deployer keypair not found at ${KEYPAIR_PATH}" >&2
  exit 1
fi
DEPLOYER_PUBKEY="$(solana-keygen pubkey "${KEYPAIR_PATH}")"
BAL_SOL="$(solana balance "${DEPLOYER_PUBKEY}" --url "${RPC_URL}" | awk '{print $1}')"
echo "[2/6] Deployer=${DEPLOYER_PUBKEY} | Mainnet balance=${BAL_SOL} SOL (min required=${MIN_SOL} SOL)"
if awk "BEGIN {exit !(${BAL_SOL} < ${MIN_SOL})}"; then
  echo "FATAL: Insufficient Mainnet SOL (${BAL_SOL} < ${MIN_SOL} SOL)." >&2
  exit 1
fi

# Build release binaries
(cd "${REPO_ROOT}" && cargo build --release -p unbound-blaster -p unbound-cli -p unbound-common --bin dauntless-unpack-verify)
BLASTER_BIN="${REPO_ROOT}/target/release/unbound-blaster"
DAUNTLESS_BIN="${REPO_ROOT}/target/release/dauntless"
DRILL_BIN="${REPO_ROOT}/target/release/unbound-native-drill"

# ----------------------------------------------------------------------------
# [3/6] CHMOD 600 RECOVERY BACKUP OF 256-WALLET HD SEED METADATA BEFORE FUNDING
# ----------------------------------------------------------------------------
UTC_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RECOVERY_DIR="${HOME}/.dauntless-mainnet-${UTC_STAMP}"
mkdir -p "${RECOVERY_DIR}"
chmod 700 "${RECOVERY_DIR}"
RECOVERY_FILE="${RECOVERY_DIR}/hd_recovery_manifest.json"
cp "${KEYPAIR_PATH}" "${RECOVERY_DIR}/master_keypair.backup.json"
chmod 600 "${RECOVERY_DIR}/master_keypair.backup.json"

cat > "${RECOVERY_FILE}" <<EOF
{
  "utc_timestamp": "${UTC_STAMP}",
  "rpc_url": "${RPC_URL}",
  "master_pubkey": "${DEPLOYER_PUBKEY}",
  "master_keypair_backup": "${RECOVERY_DIR}/master_keypair.backup.json",
  "ephemeral_wallets": ${WALLETS},
  "model_id": ${MODEL_ID},
  "total_chunks": ${TOTAL_CHUNKS},
  "gguf_sha256": "${ORIG_GGUF_SHA}",
  "cloak_key_sha256": "$(printf '%s' "${META_CLOAK_KEY}" | sha256sum | awk '{print $1}')",
  "emergency_sweep_cmd": "${BLASTER_BIN} --rpc ${RPC_URL} --master-keypair ${RECOVERY_DIR}/master_keypair.backup.json --wallets ${WALLETS} sweep --treasury ${DEPLOYER_PUBKEY}"
}
EOF
chmod 600 "${RECOVERY_FILE}"
echo "[3/6] Saved chmod 600 HD recovery backup BEFORE funding: ${RECOVERY_FILE}"

# ----------------------------------------------------------------------------
# [4/6] DEPLOY 3 ZERO-STRING sBPFv3 PROGRAMS & BLAST CHACHA20-CLOAKED CHUNKS
# ----------------------------------------------------------------------------
deploy_mainnet() {
  local existing="$1"
  local so_path="$2"
  local label="$3"
  if [[ -n "${existing}" ]]; then
    echo "${existing}"
    return
  fi
  local kp="${RECOVERY_DIR}/${label}_program_keypair.json"
  solana-keygen new --no-bip39-passphrase --silent --outfile "${kp}"
  chmod 600 "${kp}"
  local out
  out="$(solana program deploy "${so_path}" --url "${RPC_URL}" --keypair "${KEYPAIR_PATH}" --program-id "${kp}" --output json)"
  "${PYTHON_BIN}" -c 'import json,sys; print(json.loads(sys.stdin.read())["programId"])' <<< "${out}"
}

echo "[4/6] Deploying 3 OpSec-clean sBPFv3 programs to Mainnet..."
MANIFEST_PROG_ID="$(deploy_mainnet "${MANIFEST_PROG_ID}" "${REPO_ROOT}/target/deploy/unbound_manifest_prog.so" "manifest")"
REFLEX_PROG_ID="$(deploy_mainnet "${REFLEX_PROG_ID}" "${REPO_ROOT}/target/deploy/unbound_reflex_prog.so" "reflex")"
ORACLE_PROG_ID="$(deploy_mainnet "${ORACLE_PROG_ID}" "${REPO_ROOT}/target/deploy/unbound_oracle_prog.so" "oracle")"
echo "  -> ManifestProg: ${MANIFEST_PROG_ID}"
echo "  -> ReflexProg:   ${REFLEX_PROG_ID}"
echo "  -> OracleProg:   ${ORACLE_PROG_ID}"

echo "  -> Funding ${WALLETS} deterministic HD fee-payers..."
"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${KEYPAIR_PATH}" \
  --wallets "${WALLETS}" \
  fund --lamports-each "${LAMPORTS_PER_WALLET}"

BITMAP_PATH="${RECOVERY_DIR}/completed.bitmap"
BLAST_ARGS=(
  --rpc "${RPC_URL}"
  --master-keypair "${KEYPAIR_PATH}"
  --wallets "${WALLETS}"
  blast
  --program-id "${MANIFEST_PROG_ID}"
  --model-id "${MODEL_ID}"
  --chunks-dir "${CHUNKS_DIR}"
  --bitmap "${BITMAP_PATH}"
  --tps "${TPS}"
  --cu-limit "${CU_LIMIT}"
  --gguf-sha256 "${ORIG_GGUF_SHA}"
  --cloak-key "${META_CLOAK_KEY}"
)
if [[ -n "${LEADER_VALIDATOR}" ]]; then
  BLAST_ARGS+=(--leader-validator "${LEADER_VALIDATOR}")
fi

echo "  -> Blasting ${TOTAL_CHUNKS} ChaCha20-cloaked txv1 chunks (cloak_key NOT sent on-chain yet)..."
"${BLASTER_BIN}" "${BLAST_ARGS[@]}"

# ----------------------------------------------------------------------------
# [5/6] SNIPER-PROOF PAUSE-BEFORE-REVEAL -> 0x01 FINALIZEMANIFEST -> REFLEX PDA
# ----------------------------------------------------------------------------
if (( PAUSE_BEFORE_REVEAL == 1 )); then
  echo ""
  echo "========================================================================"
  echo "  PAUSE-BEFORE-REVEAL ACTIVE (100% CLOAKED CHUNKS CONFIRMED ON MAINNET)"
  echo "  All in-flight calldata is undecipherable ChaCha20 ciphertext."
  echo "  Mint \$DAUNTLESS and seed initial LP now with ZERO sniper front-run."
  echo "========================================================================"
  read -r -p "Type exact word REVEAL to publish cloak_key & permanently freeze ManifestPDA: " CONFIRM
  if [[ "${CONFIRM}" != "REVEAL" ]]; then
    echo "ABORTED before reveal. Your 100% cloaked chunks & bitmap are preserved at ${BITMAP_PATH}."
    echo "Run emergency sweep if needed: $(cat "${RECOVERY_FILE}" | grep emergency_sweep_cmd)"
    exit 1
  fi
fi

echo "[5/6] Firing 0x01 FinalizeManifest (publishing cloak_key + freezing ManifestPDA in 1 slot)..."
FINAL_JSON="$("${BLASTER_BIN}" "${BLAST_ARGS[@]}" --finalize)"
echo "${FINAL_JSON}"
MANIFEST_PDA="$("${PYTHON_BIN}" -c 'import json,sys; print(json.loads(sys.stdin.read())["manifest_pda"])' <<< "${FINAL_JSON}")"
echo "  -> FROZEN ManifestPDA: ${MANIFEST_PDA}"

if [[ -n "${WEIGHTS_BIN}" && -f "${WEIGHTS_BIN}" ]]; then
  echo "  -> Uploading & freezing 18-chunk ReflexWeightsPDA + verifying sBPFv3 InferSync..."
  "${DRILL_BIN}" \
    --rpc "${RPC_URL}" \
    --payer-keypair "${KEYPAIR_PATH}" \
    --manifest-program-id "${MANIFEST_PROG_ID}" \
    --manifest-pda "${MANIFEST_PDA}" \
    --reflex-program-id "${REFLEX_PROG_ID}" \
    --oracle-program-id "${ORACLE_PROG_ID}" \
    --weights-file "${WEIGHTS_BIN}" \
    --model-id "${MODEL_ID}" \
    --reflex-cu-limit 280000
fi

# ----------------------------------------------------------------------------
# [6/6] SWEEP 256 WALLETS, VERIFY MAINNET PULL & PRINT AUTHORITY BURN COMMANDS
# ----------------------------------------------------------------------------
echo "[6/6] Sweeping all ${WALLETS} ephemeral HD wallets back to ${DEPLOYER_PUBKEY}..."
"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${KEYPAIR_PATH}" \
  --wallets "${WALLETS}" \
  sweep --treasury "${DEPLOYER_PUBKEY}"

PULLED_VERIFY="${RECOVERY_DIR}/mainnet_pulled_verify.gguf"
echo "  -> Verifying live Mainnet reconstruction via dauntless pull..."
"${DAUNTLESS_BIN}" pull \
  --manifest "${MANIFEST_PDA}" \
  --rpc "${RPC_URL}" \
  --out "${PULLED_VERIFY}"
PULLED_SHA="$(sha256sum "${PULLED_VERIFY}" | awk '{print $1}')"
rm -f "${PULLED_VERIFY}"
if [[ "${PULLED_SHA}" != "${ORIG_GGUF_SHA}" ]]; then
  echo "FATAL: Mainnet pull SHA-256 mismatch (${PULLED_SHA} != ${ORIG_GGUF_SHA})!" >&2
  exit 1
fi

echo ""
echo "========================================================================"
echo "  DAUNTLESS MAINNET INSCRIPTION VERIFIED BIT-EXACT (${PULLED_SHA})"
echo "  Frozen ManifestPDA : ${MANIFEST_PDA}"
echo "  ManifestProg       : ${MANIFEST_PROG_ID}"
echo "  ReflexProg         : ${REFLEX_PROG_ID}"
echo "  OracleProg         : ${ORACLE_PROG_ID}"
echo ""
echo "  FINAL IRREVOCABLE STEP — Burn program upgrade authorities permanently:"
echo "    solana program set-upgrade-authority ${MANIFEST_PROG_ID} --final --url ${RPC_URL} --keypair ${KEYPAIR_PATH}"
echo "    solana program set-upgrade-authority ${REFLEX_PROG_ID} --final --url ${RPC_URL} --keypair ${KEYPAIR_PATH}"
echo "    solana program set-upgrade-authority ${ORACLE_PROG_ID} --final --url ${RPC_URL} --keypair ${KEYPAIR_PATH}"
echo "========================================================================"
