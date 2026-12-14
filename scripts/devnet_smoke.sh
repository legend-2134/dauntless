#!/usr/bin/env bash
# Hardened Solana Public Devnet Wire Drill (`M10.4`):
#   - REFUSES to run unless `--allow-public-devnet` is explicitly passed (use
#     `scripts/local_validator_smoke.sh` for 100% offline zero-leak drills).
#   - Generates isolated `/tmp` ephemeral burner deployer & program keypairs (never reuses
#     operator wallet or mainnet program IDs).
#   - Verifies zero-string OpSec scrub + sBPFv3 ELF Flags 0x3 before deploying.
#   - Blasts 64+ chunks of ChaCha20-cloaked pure random synthetic noise (ZERO GGUF headers).
#   - Registers a `trap` cleanup that executes `solana program close --bypass-warning` on
#     every temporary program deployed during the run to wipe `.so` accounts from Devnet
#     AccountsDB immediately upon exit.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPC_URL="${DEVNET_RPC:-https://api.devnet.solana.com}"
ALLOW_PUBLIC_DEVNET=0
FUND_FROM=""
MODEL_ID="$(( (RANDOM % 50000) + 1000 ))"
WALLETS=8
CU_LIMIT=96
TPS=20

while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-public-devnet) ALLOW_PUBLIC_DEVNET=1; shift ;;
    --rpc) RPC_URL="$2"; shift 2 ;;
    --fund-from) FUND_FROM="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --wallets) WALLETS="$2"; shift 2 ;;
    --cu-limit) CU_LIMIT="$2"; shift 2 ;;
    --tps) TPS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 --allow-public-devnet [--rpc URL] [--fund-from KEYPAIR] [--model-id U16] [--wallets N] [--cu-limit U32] [--tps N]"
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

WORK_DIR="$(mktemp -d -t unbound-devnet-burner-XXXXXX)"
DEPLOYER_KP="${WORK_DIR}/burner_deployer.json"
PROG_KP="${WORK_DIR}/burner_prog.json"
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

echo "[0/7] Generating isolated /tmp burner deployer & program keypairs..."
solana-keygen new --no-bip39-passphrase --silent --outfile "${DEPLOYER_KP}"
solana-keygen new --no-bip39-passphrase --silent --outfile "${PROG_KP}"
DEPLOYER_PUBKEY="$(solana-keygen pubkey "${DEPLOYER_KP}")"
RECIPIENT_PUBKEY="${DEPLOYER_PUBKEY}"
if [[ -n "${FUND_FROM}" ]]; then
  RECIPIENT_PUBKEY="$(solana-keygen pubkey "${FUND_FROM}")"
fi
echo "  -> RPC=${RPC_URL} | BurnerDeployer=${DEPLOYER_PUBKEY} | model_id=${MODEL_ID} | wallets=${WALLETS} | cu_limit=${CU_LIMIT}"

echo "[1/7] Funding isolated burner deployer on Devnet..."
if [[ -n "${FUND_FROM}" ]]; then
  solana transfer "${DEPLOYER_PUBKEY}" 0.6 --allow-unfunded-recipient --url "${RPC_URL}" --keypair "${FUND_FROM}"
else
  solana airdrop 2 "${DEPLOYER_PUBKEY}" --url "${RPC_URL}" || true
fi
echo "  -> Burner balance: $(solana balance "${DEPLOYER_PUBKEY}" --url "${RPC_URL}")"

echo "[2/7] Building sBPFv3 program, verifying OpSec scrub, and building blaster/CLI..."
(cd "${REPO_ROOT}" && cargo build-sbf --manifest-path crates/unbound-manifest-prog/Cargo.toml --sbf-out-dir target/deploy --arch v3)
SO_PATH="${REPO_ROOT}/target/deploy/unbound_manifest_prog.so"
readelf -h "${SO_PATH}" | grep -q "Flags:.*0x3" || { echo "FATAL: not sBPFv3!" >&2; exit 1; }
if grep -aqiE 'unbound|dauntless|qwen|gguf|reflex|enclave|obliterat' "${SO_PATH}"; then
  echo "FATAL: OpSec string leak detected in ${SO_PATH}!" >&2
  exit 1
fi
(cd "${REPO_ROOT}" && cargo build --release -p unbound-blaster -p unbound-cli)
BLASTER_BIN="${REPO_ROOT}/target/release/unbound-blaster"
UNBOUND_BIN="${REPO_ROOT}/target/release/unbound"

echo "[3/7] Deploying burner program to Devnet (auto-wiped on exit)..."
DEPLOY_OUT="$(solana program deploy "${SO_PATH}" \
  --url "${RPC_URL}" \
  --keypair "${DEPLOYER_KP}" \
  --program-id "${PROG_KP}" \
  --output json)"
PROGRAM_ID="$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["programId"])' <<< "${DEPLOY_OUT}")"
DEPLOYED_PROGRAMS+=("${PROGRAM_ID}")
echo "  -> Ephemeral Program ID: ${PROGRAM_ID} (registered for auto-close wipe)"

echo "[4/7] Generating 64+ chunks of ChaCha20-cloaked synthetic random noise (ZERO GGUF headers)..."
NOISE_BIN="${WORK_DIR}/synthetic_noise.bin"
CHUNKS_DIR="${WORK_DIR}/chunks"
PYTHON_BIN="${REPO_ROOT}/python/forge/.venv/bin/python"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="python3"

"${PYTHON_BIN}" - <<PY
import hashlib, json, os, struct
from pathlib import Path
import zstandard as zstd
import sys
sys.path.insert(0, "${REPO_ROOT}/python/forge")
from gguf_q4k_pack import (
    ARCHIVE_MAGIC, ARCHIVE_VERSION, TPRT_MAGIC, DEFAULT_CHUNK_SIZE,
    cloak_chunk, build_merkle_root
)

# Pure cryptographic random noise (260,000 bytes -> >= 66 chunks; ZERO GGUF headers!)
raw_noise = os.urandom(260_000)
assert b"GGUF" not in raw_noise
Path("${NOISE_BIN}").write_bytes(raw_noise)
noise_sha = hashlib.sha256(raw_noise).digest()

# Self-contained opaque archive with 0 tensor plane entries (raw noise passthrough)
seg0_raw = TPRT_MAGIC + struct.pack("<QI", len(raw_noise), 0)
cctx = zstd.ZstdCompressor(level=1)
segs = [cctx.compress(seg0_raw)]
for off in range(0, len(raw_noise), 65536):
    segs.append(cctx.compress(raw_noise[off:off + 65536]))

archive = bytearray()
archive.extend(ARCHIVE_MAGIC)
archive.extend(struct.pack("<HHQII", ARCHIVE_VERSION, 0, len(raw_noise), 65536, len(segs)))
for s in segs:
    archive.extend(struct.pack("<I", len(s)))
for s in segs:
    archive.extend(s)
archive_bytes = bytes(archive)

cloak_key = os.urandom(32)
out_dir = Path("${CHUNKS_DIR}")
out_dir.mkdir(parents=True, exist_ok=True)
chunks = []
for idx, off in enumerate(range(0, len(archive_bytes), DEFAULT_CHUNK_SIZE)):
    c = cloak_chunk(archive_bytes[off:off + DEFAULT_CHUNK_SIZE], cloak_key, idx)
    (out_dir / f"chunk_{idx:08d}.bin").write_bytes(c)
    chunks.append(c)

assert len(chunks) >= 64
assert not chunks[0].startswith(ARCHIVE_MAGIC)
assert b"GGUF" not in chunks[0]

meta = {
    "gguf_sha256": noise_sha.hex(),
    "archive_bytes": len(archive_bytes),
    "total_chunks": len(chunks),
    "chunk_size": DEFAULT_CHUNK_SIZE,
    "merkle_root": build_merkle_root(chunks).hex(),
    "cloak_key": cloak_key.hex(),
    "cloaked": True,
}
(out_dir / "manifest_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta))
PY

ORIG_SHA="$(sha256sum "${NOISE_BIN}" | awk '{print $1}')"
echo "  -> Synthetic noise SHA-256: ${ORIG_SHA}"

echo "[5/7] Funding ${WALLETS} ephemeral HD wallets and blasting cloaked txv1 chunks (--cu-limit ${CU_LIMIT})..."
"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  fund --lamports-each 2000000

sleep 3

BLAST_JSON="$("${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  blast \
  --program-id "${PROGRAM_ID}" \
  --model-id "${MODEL_ID}" \
  --chunks-dir "${CHUNKS_DIR}" \
  --bitmap "${WORK_DIR}/completed.bitmap" \
  --tps "${TPS}" \
  --cu-limit "${CU_LIMIT}" \
  --gguf-sha256 "${ORIG_SHA}" \
  --finalize)"
echo "${BLAST_JSON}"

MANIFEST_PDA="$(python3 -c 'import json,sys; print(json.loads(sys.stdin.read())["manifest_pda"])' <<< "${BLAST_JSON}")"
echo "  -> Frozen ManifestPDA: ${MANIFEST_PDA}"

echo "[6/7] Sweeping ephemeral HD wallets back to burner deployer (${DEPLOYER_PUBKEY})..."
"${BLASTER_BIN}" \
  --rpc "${RPC_URL}" \
  --master-keypair "${DEPLOYER_KP}" \
  --wallets "${WALLETS}" \
  sweep --treasury "${DEPLOYER_PUBKEY}"

echo "[7/7] Pulling cloaked payload back from Devnet RPC (maxSupportedTransactionVersion: 1) and verifying SHA-256..."
sleep 4
PULLED_BIN="${WORK_DIR}/pulled_noise.bin"
"${UNBOUND_BIN}" pull \
  --manifest "${MANIFEST_PDA}" \
  --rpc "${RPC_URL}" \
  --out "${PULLED_BIN}"

PULLED_SHA="$(sha256sum "${PULLED_BIN}" | awk '{print $1}')"
if [[ "${ORIG_SHA}" != "${PULLED_SHA}" ]]; then
  echo "FATAL: Devnet round-trip SHA-256 mismatch! orig=${ORIG_SHA} pulled=${PULLED_SHA}" >&2
  exit 1
fi

echo "SUCCESS: Hardened Devnet burner drill passed! ManifestPDA=${MANIFEST_PDA} | SHA-256=${PULLED_SHA} (program will auto-wipe on exit)"
