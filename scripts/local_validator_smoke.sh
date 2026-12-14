#!/usr/bin/env bash
# 100% Offline Local `solana-test-validator` Wire Drill (`M10.3`):
#   - Boots an isolated `solana-test-validator` bound STRICTLY to 127.0.0.1 (0 public internet packets).
#   - Verifies sBPFv3 ELF Flags 0x3 + zero-string OpSec binary scrub across all 3 `.so` programs.
#   - Deploys `unbound_manifest_prog.so`, `unbound_reflex_prog.so`, and `unbound_oracle_prog.so`.
#   - Blasts a 64+ chunk ChaCha20-cloaked synthetic GGUF via `base64` `txv1` (`--cu-limit 96`),
#     finalizes `ManifestPDA` (publishing `cloak_key` on-chain), sweeps ephemeral wallets, and runs
#     `unbound pull --rpc http://127.0.0.1:18899` (`maxSupportedTransactionVersion: 1`) asserting
#     bit-exact GGUF SHA-256 recovery.
#   - Runs `unbound-native-drill` executing live `unbound_reflex_prog` (18-chunk upload + freeze +
#     `InferSync` @ 280,000 CUs with bit-exact returnData check) and `unbound_oracle_prog`
#     (`RegisterEnclave` + `RequestInference` + 2-ix `Ed25519 + FulfillInference` verifying 50/50
#     fee split + 100% rent refund).
#   - Kills the local validator process cleanly on exit.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_PORT="${LOCAL_RPC_PORT:-18899}"
FAUCET_PORT="${LOCAL_FAUCET_PORT:-19900}"
RPC_URL="http://127.0.0.1:${RPC_PORT}"
MODEL_ID="${MODEL_ID:-1001}"
WALLETS="${WALLETS:-8}"
CU_LIMIT="${CU_LIMIT:-96}"
TPS="${TPS:-120}"

for bin in solana-test-validator solana solana-keygen readelf curl; do
  if ! command -v "${bin}" >/dev/null 2>&1; then
    echo "FATAL: required binary '${bin}' not found on PATH" >&2
    exit 1
  fi
done

WORK_DIR="$(mktemp -d -t unbound-local-drill-XXXXXX)"
VALIDATOR_PID=""

cleanup() {
  local rc=$?
  if [[ -n "${VALIDATOR_PID}" ]]; then
    kill "${VALIDATOR_PID}" 2>/dev/null || true
    wait "${VALIDATOR_PID}" 2>/dev/null || true
  fi
  rm -rf "${WORK_DIR}"
  exit "${rc}"
}
trap cleanup EXIT INT TERM

echo "[1/8] Verifying sBPFv3 binaries (ELF Flags 0x3 + zero-string OpSec check) and building CLI/blaster..."
for so in unbound_manifest_prog.so unbound_reflex_prog.so unbound_oracle_prog.so; do
  SO_PATH="${REPO_ROOT}/target/deploy/${so}"
  if [[ ! -f "${SO_PATH}" ]]; then
    echo "FATAL: missing ${SO_PATH}; run cargo build-sbf --arch v3 first" >&2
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
done
echo "  -> All 3 sBPFv3 .so binaries verified clean (Flags 0x3, zero forbidden ASCII substrings)."

(cd "${REPO_ROOT}" && cargo build --release -p unbound-blaster -p unbound-cli)
BLASTER_BIN="${REPO_ROOT}/target/release/unbound-blaster"
UNBOUND_BIN="${REPO_ROOT}/target/release/unbound"
DRILL_BIN="${REPO_ROOT}/target/release/unbound-native-drill"

PYTHON_BIN="${REPO_ROOT}/python/forge/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="python3"

echo "[2/8] Booting offline solana-test-validator on 127.0.0.1:${RPC_PORT} (0 public internet packets)..."
solana-test-validator \
  --bind-address 127.0.0.1 \
  --rpc-port "${RPC_PORT}" \
  --faucet-port "${FAUCET_PORT}" \
  --reset \
  --quiet \
  --ledger "${WORK_DIR}/ledger" >"${WORK_DIR}/validator.log" 2>&1 &
VALIDATOR_PID=$!

READY=0
for i in $(seq 1 45); do
  if ! kill -0 "${VALIDATOR_PID}" 2>/dev/null; then
    echo "FATAL: solana-test-validator exited prematurely:" >&2
    cat "${WORK_DIR}/validator.log" >&2
    exit 1
  fi
  if curl -s -X POST "${RPC_URL}" -H 'Content-Type: application/json' \
    -d '{"jsonrpc":"2.0","id":1,"method":"getHealth"}' | grep -q '"ok"'; then
    READY=1
    echo "  -> Validator ready in ${i}s (PID=${VALIDATOR_PID})"
    break
  fi
  sleep 1
done
if [[ "${READY}" -ne 1 ]]; then
  echo "FATAL: solana-test-validator failed to reach healthy state" >&2
  cat "${WORK_DIR}/validator.log" >&2
  exit 1
fi

echo "[3/8] Creating ephemeral local deployer & program keypairs and airdropping local SOL..."
DEPLOYER_KP="${WORK_DIR}/deployer.json"
MANIFEST_PROG_KP="${WORK_DIR}/manifest_prog.json"
REFLEX_PROG_KP="${WORK_DIR}/reflex_prog.json"
ORACLE_PROG_KP="${WORK_DIR}/oracle_prog.json"
solana-keygen new --no-bip39-passphrase --silent --outfile "${DEPLOYER_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${MANIFEST_PROG_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${REFLEX_PROG_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${ORACLE_PROG_KP}"
DEPLOYER_PUBKEY="$(solana-keygen pubkey "${DEPLOYER_KP}")"

solana airdrop 100 "${DEPLOYER_PUBKEY}" --url "${RPC_URL}" >/dev/null
echo "  -> Deployer ${DEPLOYER_PUBKEY} funded: $(solana balance "${DEPLOYER_PUBKEY}" --url "${RPC_URL}")"

echo "[4/8] Deploying all 3 sBPFv3 programs locally..."
deploy_local() {
  local so_path="$1"
  local prog_kp="$2"
  local out
  out="$(solana program deploy "${so_path}" \
    --url "${RPC_URL}" \
    --keypair "${DEPLOYER_KP}" \
    --program-id "${prog_kp}" \
    --output json)"
  "${PYTHON_BIN}" -c 'import json,sys; print(json.loads(sys.stdin.read())["programId"])' <<< "${out}"
}

MANIFEST_PROG_ID="$(deploy_local "${REPO_ROOT}/target/deploy/unbound_manifest_prog.so" "${MANIFEST_PROG_KP}")"
REFLEX_PROG_ID="$(deploy_local "${REPO_ROOT}/target/deploy/unbound_reflex_prog.so" "${REFLEX_PROG_KP}")"
ORACLE_PROG_ID="$(deploy_local "${REPO_ROOT}/target/deploy/unbound_oracle_prog.so" "${ORACLE_PROG_KP}")"
echo "  -> ManifestProg: ${MANIFEST_PROG_ID}"
echo "  -> ReflexProg:   ${REFLEX_PROG_ID}"
echo "  -> OracleProg:   ${ORACLE_PROG_ID}"

echo "[5/8] Packing 64+ chunk ChaCha20-cloaked synthetic GGUF (verifying wire ciphertext hides magics)..."
SYNTH_GGUF="${WORK_DIR}/synthetic_local.gguf"
CHUNKS_DIR="${WORK_DIR}/chunks"

"${PYTHON_BIN}" - <<PY
import struct, json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, "${REPO_ROOT}/python/forge")
from gguf_q4k_pack import (
    GGML_LAYOUT, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F32, GGML_TYPE_BF16,
    ARCHIVE_MAGIC, pack_gguf_file, DEFAULT_CHUNK_SIZE
)

rng = np.random.default_rng(202612)
buf = bytearray(b"GGUF" + struct.pack("<I", 3))
specs = [
    ("blk.0.attn_q.weight", (256, 1024), GGML_TYPE_Q4_K),
    ("blk.0.ffn_down.weight", (256, 512), GGML_TYPE_Q6_K),
    ("blk.0.attn_norm.weight", (4096,), GGML_TYPE_F32),
    ("blk.0.ffn_norm.weight", (4096,), GGML_TYPE_BF16),
]
buf.extend(struct.pack("<QQ", len(specs), 1))
def wstr(s: str):
    b = s.encode()
    buf.extend(struct.pack("<Q", len(b)) + b)
wstr("general.alignment")
buf.extend(struct.pack("<II", 4, 32))

rel = 0
payloads = []
for name, dims, gtype in specs:
    elems = 1
    for d in dims:
        elems *= d
    be, bb = GGML_LAYOUT[gtype]
    nb = (elems // be) * bb
    wstr(name)
    buf.extend(struct.pack("<I", len(dims)))
    for d in dims:
        buf.extend(struct.pack("<Q", d))
    buf.extend(struct.pack("<IQ", gtype, rel))
    payloads.append((rel, rng.integers(0, 256, size=nb, dtype=np.uint8).tobytes()))
    nxt = rel + nb
    rel = nxt if nxt % 32 == 0 else nxt + (32 - nxt % 32)
if len(buf) % 32:
    buf.extend(b"\x00" * (32 - len(buf) % 32))
data_start = len(buf)
for r, raw in payloads:
    if len(buf) < data_start + r:
        buf.extend(b"\x00" * (data_start + r - len(buf)))
    buf.extend(raw)

out_gguf = Path("${SYNTH_GGUF}")
out_gguf.write_bytes(bytes(buf))
meta = pack_gguf_file(out_gguf, Path("${CHUNKS_DIR}"), segment_size=32768, zstd_level=3, chunk_size=DEFAULT_CHUNK_SIZE)
assert meta["total_chunks"] >= 64, f"expected >= 64 chunks, got {meta['total_chunks']}"
chunk0 = (Path("${CHUNKS_DIR}") / "chunk_00000000.bin").read_bytes()
assert not chunk0.startswith(ARCHIVE_MAGIC), "chunk 0 MUST be ChaCha20 cloaked!"
assert b"GGUF" not in chunk0, "chunk 0 MUST NOT leak GGUF ASCII!"
print(json.dumps(meta))
PY

ORIG_SHA="$(sha256sum "${SYNTH_GGUF}" | awk '{print $1}')"
echo "  -> Synthetic GGUF SHA-256: ${ORIG_SHA}"

echo "[6/8] Blasting 64+ cloaked base64 txv1 chunks (--cu-limit ${CU_LIMIT}), finalizing ManifestPDA, and sweeping..."
"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  fund --lamports-each 2000000 >/dev/null

sleep 1

BLAST_JSON="$("${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  blast \
  --program-id "${MANIFEST_PROG_ID}" \
  --model-id "${MODEL_ID}" \
  --chunks-dir "${CHUNKS_DIR}" \
  --bitmap "${WORK_DIR}/completed.bitmap" \
  --tps "${TPS}" \
  --cu-limit "${CU_LIMIT}" \
  --gguf-sha256 "${ORIG_SHA}" \
  --finalize)"
echo "${BLAST_JSON}"

MANIFEST_PDA="$("${PYTHON_BIN}" -c 'import json,sys; print(json.loads(sys.stdin.read())["manifest_pda"])' <<< "${BLAST_JSON}")"

"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  sweep --treasury "${DEPLOYER_PUBKEY}" >/dev/null

echo "[7/8] Pulling cloaked chunks back via unbound pull (maxSupportedTransactionVersion: 1) & asserting SHA-256..."
PULLED_GGUF="${WORK_DIR}/pulled_local.gguf"
"${UNBOUND_BIN}" pull \
  --manifest "${MANIFEST_PDA}" \
  --rpc "${RPC_URL}" \
  --out "${PULLED_GGUF}"

PULLED_SHA="$(sha256sum "${PULLED_GGUF}" | awk '{print $1}')"
if [[ "${ORIG_SHA}" != "${PULLED_SHA}" ]]; then
  echo "FATAL: Local validator pull SHA-256 mismatch! orig=${ORIG_SHA} pulled=${PULLED_SHA}" >&2
  exit 1
fi
echo "  -> Bit-exact pull verified: ${PULLED_SHA}"

echo "[8/8] Running live Reflex sBPFv3 (InferSync) + Oracle (Ed25519 + FulfillInference) wire drill..."
WEIGHTS_BIN="${WORK_DIR}/reflex_weights.bin"
"${PYTHON_BIN}" "${REPO_ROOT}/python/forge/distill_reflex_bitnet.py" \
  --out "${WEIGHTS_BIN}" \
  --epochs 10 >/dev/null

"${DRILL_BIN}" \
  --rpc "${RPC_URL}" \
  --payer-keypair "${DEPLOYER_KP}" \
  --manifest-program-id "${MANIFEST_PROG_ID}" \
  --manifest-pda "${MANIFEST_PDA}" \
  --reflex-program-id "${REFLEX_PROG_ID}" \
  --oracle-program-id "${ORACLE_PROG_ID}" \
  --weights-file "${WEIGHTS_BIN}" \
  --model-id "${MODEL_ID}" \
  --reflex-cu-limit 280000

echo "SUCCESS: 100% offline local solana-test-validator drill passed end-to-end (0 public internet packets)!"
