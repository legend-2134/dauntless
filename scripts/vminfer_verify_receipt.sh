#!/usr/bin/env bash
# Zero-trust, read-only Solana Mainnet verifier for ARK #0001 (Qwen4 35B-A3B Q4_K_M)
# in-VM sBPFv3 inference ("Daunt" -> "less").
#
# Requires zero keys, sends zero transactions, and uses only bash + curl + python3 stdlib.
# Never prints any RPC URL (redacted in stdout, stderr, JSON, and process argv via curl -K).
#
# Usage:
#   scripts/vminfer_verify_receipt.sh [OPTIONS]
#
# Options:
#   --rpc <URL>            Solana Mainnet JSON-RPC endpoint
#                          (default: $SOLANA_RPC_URL or https://api.mainnet-beta.solana.com)
#   --rpc-env-file <PATH>  Read MAINNET_RPC=... (or first MAINNET_RPCS=...) from env file
#                          into a private 0600 curl config so the URL never enters ps/stdout
#   --check-footprint      Verify program owns ONLY TensorIndex + Receipt via getProgramAccounts (default)
#   --no-footprint         Skip the getProgramAccounts footprint check (for restricted RPCs)
#   --skip-footprint       Alias for --no-footprint
#   --json                 Emit machine-readable JSON verification report
#   --self-test            Run offline positive/negative cryptographic & redaction self-tests
#   -h, --help             Show this help message and exit
set -euo pipefail

DEFAULT_RPC="https://api.mainnet-beta.solana.com"
RPC_ARG=""
RPC_ENV_FILE=""
CHECK_FOOTPRINT=1
JSON_OUT=0
SELF_TEST=0

usage() {
  cat <<'EOF'
Usage: scripts/vminfer_verify_receipt.sh [OPTIONS]

Read-only, zero-trust Solana Mainnet verifier for ARK #0001 in-VM sBPFv3
inference ("Daunt" -> "less"). Requires zero keys and sends zero transactions.
Uses only bash, curl, and Python 3 standard library.

Options:
  --rpc <URL>            Solana Mainnet JSON-RPC URL
                         (default: $SOLANA_RPC_URL or https://api.mainnet-beta.solana.com)
  --rpc-env-file <PATH>  Read MAINNET_RPC=... (or MAINNET_RPCS=...) from PATH via
                         private 0600 curl config (URL never appears in ps or stdout)
  --check-footprint      Verify program owns ONLY TensorIndex + Receipt (default)
  --no-footprint         Skip getProgramAccounts footprint check
  --skip-footprint       Alias for --no-footprint
  --json                 Output machine-readable JSON verification report
  --self-test            Run offline unit & negative tests (no network calls)
  -h, --help             Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rpc)
      [[ $# -ge 2 ]] || { echo "ERROR: --rpc requires a value" >&2; exit 2; }
      RPC_ARG="$2"
      shift 2
      ;;
    --rpc-env-file)
      [[ $# -ge 2 ]] || { echo "ERROR: --rpc-env-file requires a path" >&2; exit 2; }
      RPC_ENV_FILE="$2"
      shift 2
      ;;
    --check-footprint)
      CHECK_FOOTPRINT=1
      shift
      ;;
    --no-footprint|--skip-footprint)
      CHECK_FOOTPRINT=0
      shift
      ;;
    --json)
      JSON_OUT=1
      shift
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 is required" >&2; exit 1; }

if [[ "${SELF_TEST}" != "1" ]]; then
  command -v curl >/dev/null 2>&1 || { echo "ERROR: curl is required" >&2; exit 1; }
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vminfer-verify.XXXXXX")"
chmod 700 "${TMP}"
trap 'rm -rf "${TMP}"' EXIT

# Pure-bash parser for env files (never sources/executes arbitrary shell code,
# never puts the secret URL into any child process argv).
parse_env_file_rpc() {
  local path="$1"
  local line key val main_rpc="" multi_rpc="" sol_rpc=""
  while IFS= read -r line || [[ -n "${line}" ]]; do
    line="${line%$'\r'}"
    # Strip leading whitespace
    line="${line#"${line%%[![:space:]]*}"}"
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    if [[ "${line}" == export[[:space:]]* ]]; then
      line="${line#export}"
      line="${line#"${line%%[![:space:]]*}"}"
    fi
    [[ "${line}" == *=* ]] || continue
    key="${line%%=*}"
    val="${line#*=}"
    # Trim trailing whitespace on key and surrounding whitespace on val
    key="${key%"${key##*[![:space:]]}"}"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    # Strip matching single or double quotes
    if [[ "${val}" == \"*\" && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    elif [[ "${val}" == \'*\' && ${#val} -ge 2 ]]; then
      val="${val:1:${#val}-2}"
    fi
    case "${key}" in
      MAINNET_RPC)
        if [[ -z "${main_rpc}" && "${val}" == http* ]]; then
          main_rpc="${val}"
        fi
        ;;
      MAINNET_RPCS)
        val="${val%%,*}"
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        if [[ -z "${multi_rpc}" && "${val}" == http* ]]; then
          multi_rpc="${val}"
        fi
        ;;
      SOLANA_RPC_URL)
        if [[ -z "${sol_rpc}" && "${val}" == http* ]]; then
          sol_rpc="${val}"
        fi
        ;;
    esac
  done < "${path}"

  if [[ -n "${main_rpc}" ]]; then
    RESOLVED_RPC="${main_rpc}"
  elif [[ -n "${multi_rpc}" ]]; then
    RESOLVED_RPC="${multi_rpc}"
  elif [[ -n "${sol_rpc}" ]]; then
    RESOLVED_RPC="${sol_rpc}"
  else
    RESOLVED_RPC=""
  fi
}

CURL_CFG="${TMP}/curl.cfg"
RPC_SOURCE="default"
RESOLVED_RPC=""

if [[ "${SELF_TEST}" != "1" ]]; then
  if [[ -n "${RPC_ENV_FILE}" ]]; then
    [[ -r "${RPC_ENV_FILE}" ]] || { echo "ERROR: cannot read --rpc-env-file: ${RPC_ENV_FILE}" >&2; exit 1; }
    parse_env_file_rpc "${RPC_ENV_FILE}"
    [[ -n "${RESOLVED_RPC}" ]] || { echo "ERROR: no MAINNET_RPC= (or MAINNET_RPCS=) URL found in env file" >&2; exit 1; }
    RPC_SOURCE="rpc-env-file"
  elif [[ -n "${RPC_ARG}" ]]; then
    RESOLVED_RPC="${RPC_ARG}"
    RPC_SOURCE="cli-flag"
  elif [[ -n "${SOLANA_RPC_URL:-}" ]]; then
    RESOLVED_RPC="${SOLANA_RPC_URL}"
    RPC_SOURCE="env-SOLANA_RPC_URL"
  else
    RESOLVED_RPC="${DEFAULT_RPC}"
    RPC_SOURCE="default-public"
  fi

  if [[ "${RESOLVED_RPC}" != http://* && "${RESOLVED_RPC}" != https://* ]]; then
    echo "ERROR: RPC URL must start with http:// or https://" >&2
    exit 2
  fi

  # Escape backslashes and double quotes for curl config syntax
  RPC_ESCAPED="${RESOLVED_RPC//\\/\\\\}"
  RPC_ESCAPED="${RPC_ESCAPED//\"/\\\"}"
  umask 077
  printf 'url = "%s"\n' "${RPC_ESCAPED}" > "${CURL_CFG}"
  chmod 600 "${CURL_CFG}"
  unset RESOLVED_RPC RPC_ESCAPED RPC_ARG
fi

PY_ARGS=(
  "--curl-cfg" "${CURL_CFG}"
  "--rpc-source" "${RPC_SOURCE}"
)
[[ "${CHECK_FOOTPRINT}" == "1" ]] && PY_ARGS+=("--check-footprint")
[[ "${JSON_OUT}" == "1" ]] && PY_ARGS+=("--json")
[[ "${SELF_TEST}" == "1" ]] && PY_ARGS+=("--self-test")

python3 -I - "${PY_ARGS[@]}" <<'PY'
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Published ARK #0001 Solana Mainnet Reference Constants
# (from crates/unbound-common, crates/unbound-vminfer-prog, and PROGRESS.md)
# ---------------------------------------------------------------------------
MAINNET_GENESIS = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"
BPF_LOADER_UPGRADEABLE = "BPFLoaderUpgradeab1e11111111111111111111111"
MANIFEST_PROGRAM_ID = "AuCnWStCdZpsorn7jXUTZAE1tYqdyevzKdbHSGfJXBNe"

PROGRAM_ID = "wfpDbkSXHM1L6DCzWGVacGmRn7Xw16HzN3R3XVT6Y5J"
EXPECTED_PROGRAMDATA = "Ervais7mbEsrrbTJXbRkBq7J3oqLmqJxGwfLsivjV1pQ"
EXPECTED_UPGRADE_AUTHORITY = "95AJgLVTrJEWRTW8XeuRTj4v6EyCy4F3NEfWoeBH4QQ5"
EXPECTED_DEPLOY_SLOT = 482858084
EXPECTED_ELF_LEN = 161456
EXPECTED_PROGRAMDATA_HEADER_LEN = 45
EXPECTED_PROGRAMDATA_LEN = EXPECTED_PROGRAMDATA_HEADER_LEN + EXPECTED_ELF_LEN
EXPECTED_ELF_SHA256 = "a493a72581c8f06a002f605c8f073568e29bb8f396edb95b81b0901851db507f"

MANIFEST_ID = "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66"
EXPECTED_MANIFEST_MODEL_ID = 1
EXPECTED_MANIFEST_LEN = 144
MANIFEST_DISC = bytes.fromhex("84a1f118070dd33e")
MANIFEST_SEED = bytes.fromhex("c5da46cc430ecb0d")

TENSOR_INDEX_ID = "3yg2VGsehuun5gKEJix7gZRGhYyXXD2q4ffB6py5gLuS"
EXPECTED_INDEX_LEN = 128
INDEX_DISC = 0xD1826FB907E4AC53
INDEX_SEED = bytes.fromhex("7be1940cd833af52")
EXPECTED_N_PHASES = 21135
EXPECTED_CFG_HASH = "423fbe8404af43df5dbae6a1865e0a9f"
EXPECTED_PHASE_ROOT = "0d58cc0391d3f6fa86df964e7e233ab12efc8fecd1a7d5614334963efe672fc5"

RECEIPT_ID = "E99jHcH1YAcfjiSpB8S1X4Y276bAheBDmYDScUnV6VKp"
SESSION_ID = "5LxDkyNCUKimCD6Tn34P86AqEGCp6Bz6foce45owoXEb"
EXPECTED_RECEIPT_LEN = 232
RECEIPT_DISC = 0xA90FBE3671D854C2
RECEIPT_SEED = bytes.fromhex("84fb02c5ee19b7d3")
EXPECTED_START_SLOT = 482858427
EXPECTED_COMPLETED_SLOT = 482906623
EXPECTED_TOTAL_TILES = 804118
EXPECTED_PROMPT_TOKENS = [29426, 3722]
EXPECTED_PROMPT_TEXT = "Daunt"
EXPECTED_OUTPUT_TOKENS = [1657]
EXPECTED_OUTPUT_TEXT = "less"
MAX_TOKENS = 16

EXPECTED_GGUF_SHA256 = "9f1f7cbbee5286e81cfb112a4181c97575398312c5ec9f8af316ab4c308cc7f0"
EXPECTED_LOGITS_SHA256 = "1412be6bd0915d1bc3ff5c0e987260af8e09ae318e0ec6ff0fa900125d8627bf"

REFERENCE_TXS = {
    "deploy_program": "3YhgR6ox6uNysVVBhBfRgE1utiLnWEPDMZdcWSXeDLbHGjhVAx1UJEbPXJNyqvqgi4sQGx2QKsZECN2gxrEvbR5y",
    "freeze_index": "29cUuhJXLfZow1oMKbcLJzhDg81eijmFxZ9R1wPFfSL7yKPEys4fm69MbPbWPQi1kdVpk4iZQTGXCVG2FgpsAbMM",
    "init_session": "2h4mn2XYDhr1EdRkzo68oENFpURUSKoCVc8rckGZeogLawnTFe8fgSdqpog4MKpWv526NWXZGfjvvetntz1i9GUw",
    "finish_argmax": "3kwz3qzyqhY49gY2oTgKbgV9x6pyLZkxwLNGXpXte7mhCmzLMGrzsjzpLCza6TZWXyE3HLraH1yEknrNpKD5zHmo",
    "close_session": "3AJxYR4pJ2jJMeH2fQk8e6xdw6QDnf5TypcchKLyuXMV16cUYebzvSoNAH3DUtSfcM5cJ4VCpmawKfMyWG7rSVzr",
}

# ---------------------------------------------------------------------------
# Base58 & Pure-Python Solana PDA Derivation (Ed25519 Off-Curve Verification)
# ---------------------------------------------------------------------------
B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58_MAP = {ch: idx for idx, ch in enumerate(B58_ALPHABET)}

ED_P = (1 << 255) - 19
ED_D = (-121665 * pow(121666, ED_P - 2, ED_P)) % ED_P
ED_SQRT_M1 = pow(2, (ED_P - 1) // 4, ED_P)


def b58encode(data: bytes) -> str:
    n = int.from_bytes(data, "big")
    out: List[str] = []
    while n:
        n, rem = divmod(n, 58)
        out.append(B58_ALPHABET[rem])
    for b in data:
        if b == 0:
            out.append("1")
        else:
            break
    return "".join(reversed(out))


def b58decode(text: str) -> bytes:
    n = 0
    for ch in text:
        if ch not in B58_MAP:
            raise ValueError(f"invalid base58 character: {ch!r}")
        n = n * 58 + B58_MAP[ch]
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    leading = len(text) - len(text.lstrip("1"))
    return (b"\x00" * leading) + raw


def is_on_ed25519_curve(point: bytes) -> bool:
    if len(point) != 32:
        raise ValueError("Ed25519 point must be 32 bytes")
    y = (int.from_bytes(point, "little") & ((1 << 255) - 1)) % ED_P
    y2 = (y * y) % ED_P
    u = (y2 - 1) % ED_P
    v = (ED_D * y2 + 1) % ED_P
    x2 = (u * pow(v, ED_P - 2, ED_P)) % ED_P
    x = pow(x2, (ED_P + 3) // 8, ED_P)
    if (x * x) % ED_P == x2:
        return True
    x = (x * ED_SQRT_M1) % ED_P
    return (x * x) % ED_P == x2


def create_program_address(seeds: List[bytes], program_id: str) -> Optional[str]:
    pid = b58decode(program_id)
    if len(pid) != 32:
        raise ValueError("program_id must decode to 32 bytes")
    h = hashlib.sha256(b"".join(seeds) + pid + b"ProgramDerivedAddress").digest()
    if is_on_ed25519_curve(h):
        return None
    return b58encode(h)


def find_program_address(seeds: List[bytes], program_id: str) -> Tuple[str, int]:
    for bump in range(255, -1, -1):
        addr = create_program_address(seeds + [bytes([bump])], program_id)
        if addr is not None:
            return addr, bump
    raise RuntimeError("unable to find valid PDA")


# ---------------------------------------------------------------------------
# Redacted JSON-RPC Client over curl -K (URL never touches Python or argv)
# ---------------------------------------------------------------------------
class RpcTransportError(RuntimeError):
    pass


def make_curl_rpc(curl_cfg: str) -> Callable[[str, Any], Any]:
    def rpc_call(method: str, params: Any) -> Any:
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode("utf-8")
        last_err = "unknown RPC error"
        for attempt in range(3):
            proc = subprocess.run(
                [
                    "curl",
                    "-s",
                    "--max-time",
                    "30",
                    "-K",
                    curl_cfg,
                    "-H",
                    "Content-Type: application/json",
                    "-H",
                    "User-Agent: dauntless-vminfer-verifier/1.0",
                    "-w",
                    "\n%{http_code}",
                    "--data-binary",
                    "@-",
                ],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode != 0:
                last_err = f"HTTP transport failure during {method} (curl exit {proc.returncode}; RPC URL redacted)"
                if attempt < 2:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise RpcTransportError(last_err)

            out = proc.stdout
            nl = out.rfind(b"\n")
            if nl == -1:
                raise RpcTransportError(f"malformed HTTP response during {method}")
            body_bytes = out[:nl]
            try:
                http_code = int(out[nl + 1 :].decode("ascii").strip())
            except ValueError as exc:
                raise RpcTransportError(f"invalid HTTP status during {method}") from exc

            if http_code in (429, 502, 503, 504) and attempt < 2:
                last_err = f"RPC HTTP {http_code} during {method}"
                time.sleep(1.5 * (attempt + 1))
                continue
            if http_code != 200:
                raise RpcTransportError(f"RPC returned HTTP {http_code} during {method} (RPC URL redacted)")

            try:
                doc = json.loads(body_bytes.decode("utf-8"))
            except Exception as exc:
                raise RpcTransportError(f"invalid JSON from RPC during {method}") from exc

            if not isinstance(doc, dict):
                raise RpcTransportError(f"unexpected JSON-RPC payload during {method}")
            if "error" in doc and doc["error"] is not None:
                err = doc["error"]
                code = err.get("code") if isinstance(err, dict) else None
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise RpcTransportError(f"JSON-RPC error during {method} (code={code}): {msg}")
            if "result" not in doc:
                raise RpcTransportError(f"missing result field in JSON-RPC response for {method}")
            return doc["result"]
        raise RpcTransportError(last_err)

    return rpc_call


# ---------------------------------------------------------------------------
# Binary Account Decoders (1:1 with Rust repr(C) structs)
# ---------------------------------------------------------------------------
def decode_b64_account(acc: Optional[Dict[str, Any]]) -> Tuple[bytes, str, bool, int]:
    if acc is None:
        raise ValueError("account not found on chain")
    data_field = acc.get("data")
    if not isinstance(data_field, list) or len(data_field) < 1 or not isinstance(data_field[0], str):
        raise ValueError("unexpected account data encoding")
    raw = base64.b64decode(data_field[0])
    return raw, str(acc["owner"]), bool(acc["executable"]), int(acc["lamports"])


def decode_upgradeable_program(raw: bytes) -> Dict[str, Any]:
    if len(raw) != 36:
        raise ValueError(f"expected 36-byte Program account, got {len(raw)}")
    tag, pd_bytes = struct.unpack("<I32s", raw)
    return {"tag": tag, "programdata_address": b58encode(pd_bytes)}


def decode_upgradeable_programdata(raw: bytes) -> Dict[str, Any]:
    if len(raw) < EXPECTED_PROGRAMDATA_HEADER_LEN:
        raise ValueError(f"ProgramData too short: {len(raw)} bytes")
    tag, slot, has_auth, auth_bytes = struct.unpack("<IQB32s", raw[:45])
    elf = raw[45:]
    elf_info: Dict[str, Any] = {
        "len": len(elf),
        "sha256": hashlib.sha256(elf).hexdigest(),
        "magic_ok": False,
        "elf_class": None,
        "elf_data": None,
        "e_machine": None,
        "e_flags": None,
    }
    if len(elf) >= 64:
        elf_info["magic_ok"] = elf[:4] == b"\x7fELF"
        elf_info["elf_class"] = elf[4]
        elf_info["elf_data"] = elf[5]
        elf_info["e_machine"] = struct.unpack_from("<H", elf, 18)[0]
        elf_info["e_flags"] = struct.unpack_from("<I", elf, 48)[0]
    return {
        "total_len": len(raw),
        "tag": tag,
        "deploy_slot": slot,
        "has_upgrade_authority": has_auth,
        "upgrade_authority": b58encode(auth_bytes) if has_auth == 1 else None,
        "elf": elf_info,
    }


def decode_manifest_state(raw: bytes) -> Dict[str, Any]:
    if len(raw) != EXPECTED_MANIFEST_LEN:
        raise ValueError(f"expected {EXPECTED_MANIFEST_LEN}-byte ManifestState, got {len(raw)}")
    (
        disc,
        model_id,
        frozen,
        bump,
        total_chunks,
        archive_bytes,
        start_slot,
        end_slot,
        merkle_root,
        gguf_sha256,
        cloak_key,
        reserved,
    ) = struct.unpack("<8sHBBIQQQ32s32s32s8s", raw)
    return {
        "discriminator": disc.hex(),
        "model_id": model_id,
        "frozen": frozen,
        "bump": bump,
        "total_chunks": total_chunks,
        "archive_bytes": archive_bytes,
        "start_slot": start_slot,
        "end_slot": end_slot,
        "merkle_root": merkle_root.hex(),
        "gguf_sha256": gguf_sha256.hex(),
        "cloak_key_set": cloak_key != b"\x00" * 32,
        "reserved": reserved.hex(),
    }


def decode_tensor_index(raw: bytes) -> Dict[str, Any]:
    if len(raw) != EXPECTED_INDEX_LEN:
        raise ValueError(f"expected {EXPECTED_INDEX_LEN}-byte TensorIndex, got {len(raw)}")
    (
        disc,
        frozen,
        bump,
        reserved,
        n_phases,
        manifest_bytes,
        gguf_sha256,
        cfg_hash,
        phase_root,
    ) = struct.unpack("<QBB2sI32s32s16s32s", raw)
    return {
        "disc": disc,
        "disc_hex": f"0x{disc:016x}",
        "frozen": frozen,
        "bump": bump,
        "reserved": reserved.hex(),
        "n_phases": n_phases,
        "manifest": b58encode(manifest_bytes),
        "gguf_sha256": gguf_sha256.hex(),
        "cfg_hash": cfg_hash.hex(),
        "phase_root": phase_root.hex(),
    }


def decode_receipt(raw: bytes) -> Dict[str, Any]:
    if len(raw) != EXPECTED_RECEIPT_LEN:
        raise ValueError(f"expected {EXPECTED_RECEIPT_LEN}-byte Receipt, got {len(raw)}")
    unpacked = struct.unpack("<QQQQBBB5s32s32s32s32s16I", raw)
    (
        disc,
        start_slot,
        completed_slot,
        total_tiles,
        prompt_len,
        n_out,
        bump,
        reserved,
        manifest_bytes,
        index_bytes,
        gguf_sha256,
        logits_sha256,
    ) = unpacked[:12]
    tokens = list(unpacked[12:])
    end_tok = min(prompt_len + n_out, MAX_TOKENS)
    return {
        "disc": disc,
        "disc_hex": f"0x{disc:016x}",
        "start_slot": start_slot,
        "completed_slot": completed_slot,
        "slot_span": completed_slot - start_slot if completed_slot >= start_slot else None,
        "total_tiles": total_tiles,
        "prompt_len": prompt_len,
        "n_out": n_out,
        "bump": bump,
        "reserved": reserved.hex(),
        "manifest": b58encode(manifest_bytes),
        "index": b58encode(index_bytes),
        "gguf_sha256": gguf_sha256.hex(),
        "logits_sha256": logits_sha256.hex(),
        "prompt_tokens": tokens[: min(prompt_len, MAX_TOKENS)],
        "output_tokens": tokens[min(prompt_len, MAX_TOKENS) : end_tok],
        "trailing_tokens": tokens[end_tok:],
        "all_tokens": tokens,
    }


# ---------------------------------------------------------------------------
# End-to-End Verification Engine
# ---------------------------------------------------------------------------
def verify_all(
    rpc_call: Callable[[str, Any], Any],
    check_footprint: bool,
    rpc_source: str,
) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> bool:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        return bool(ok)

    # 1. Cluster genesis verification
    genesis = rpc_call("getGenesisHash", [])
    record(
        "cluster_genesis",
        genesis == MAINNET_GENESIS,
        f"mainnet-beta ({genesis})" if genesis == MAINNET_GENESIS else f"got {genesis}, expected {MAINNET_GENESIS}",
    )

    # 2. Batch-fetch Program, TensorIndex, Receipt, and ManifestPDA in 1 RPC call
    multi = rpc_call(
        "getMultipleAccounts",
        [
            [PROGRAM_ID, TENSOR_INDEX_ID, RECEIPT_ID, MANIFEST_ID],
            {"encoding": "base64", "commitment": "finalized"},
        ],
    )
    vals = multi.get("value") if isinstance(multi, dict) else None
    if not isinstance(vals, list) or len(vals) != 4:
        raise RpcTransportError("malformed getMultipleAccounts response")

    prog_acc, ix_acc, rc_acc, mf_acc = vals

    # 3. Verify Program account & ProgramData PDA
    prog_raw, prog_owner, prog_exec, prog_lamports = decode_b64_account(prog_acc)
    prog_dec = decode_upgradeable_program(prog_raw)
    derived_pd, _ = find_program_address([b58decode(PROGRAM_ID)], BPF_LOADER_UPGRADEABLE)
    prog_ok = (
        prog_owner == BPF_LOADER_UPGRADEABLE
        and prog_exec is True
        and len(prog_raw) == 36
        and prog_dec["tag"] == 2
        and prog_dec["programdata_address"] == derived_pd
        and prog_dec["programdata_address"] == EXPECTED_PROGRAMDATA
    )
    record(
        "program_account",
        prog_ok,
        f"owner=BPFLoaderUpgradeable exec={prog_exec} len={len(prog_raw)} tag={prog_dec['tag']} programdata={prog_dec['programdata_address']}",
    )

    # 4. Fetch & verify ProgramData account + sBPFv3 ELF payload SHA-256
    pd_res = rpc_call(
        "getAccountInfo",
        [prog_dec["programdata_address"], {"encoding": "base64", "commitment": "finalized"}],
    )
    pd_acc = pd_res.get("value") if isinstance(pd_res, dict) else None
    pd_raw, pd_owner, pd_exec, pd_lamports = decode_b64_account(pd_acc)
    pd_dec = decode_upgradeable_programdata(pd_raw)
    elf = pd_dec["elf"]
    pd_header_ok = (
        pd_owner == BPF_LOADER_UPGRADEABLE
        and pd_exec is False
        and pd_dec["total_len"] == EXPECTED_PROGRAMDATA_LEN
        and pd_dec["tag"] == 3
        and pd_dec["deploy_slot"] == EXPECTED_DEPLOY_SLOT
        and pd_dec["has_upgrade_authority"] == 1
        and pd_dec["upgrade_authority"] == EXPECTED_UPGRADE_AUTHORITY
    )
    record(
        "programdata_header",
        pd_header_ok,
        f"len={pd_dec['total_len']} (45+{elf['len']}) tag={pd_dec['tag']} slot={pd_dec['deploy_slot']} authority={pd_dec['upgrade_authority']}",
    )

    elf_ok = (
        elf["len"] == EXPECTED_ELF_LEN
        and elf["magic_ok"] is True
        and elf["elf_class"] == 2
        and elf["elf_data"] == 1
        and elf["e_machine"] == 247
        and elf["e_flags"] == 3
        and elf["sha256"] == EXPECTED_ELF_SHA256
    )
    record(
        "program_elf_sbpfv3_sha256",
        elf_ok,
        f"sBPFv3 (flags=0x{elf['e_flags'] or 0:x}, {elf['len']} B) sha256={elf['sha256']}",
    )

    # 5. Verify Frozen ManifestPDA (root GGUF anchor)
    mf_raw, mf_owner, mf_exec, mf_lamports = decode_b64_account(mf_acc)
    mf_dec = decode_manifest_state(mf_raw)
    mf_derived_addr, mf_derived_bump = find_program_address(
        [MANIFEST_SEED, struct.pack("<H", mf_dec["model_id"])], MANIFEST_PROGRAM_ID
    )
    mf_ok = (
        mf_owner == MANIFEST_PROGRAM_ID
        and mf_exec is False
        and len(mf_raw) == EXPECTED_MANIFEST_LEN
        and mf_dec["discriminator"] == MANIFEST_DISC.hex()
        and mf_dec["model_id"] == EXPECTED_MANIFEST_MODEL_ID
        and mf_dec["frozen"] == 1
        and mf_dec["bump"] == mf_derived_bump
        and mf_derived_addr == MANIFEST_ID
        and mf_dec["gguf_sha256"] == EXPECTED_GGUF_SHA256
    )
    record(
        "manifest_pda_frozen",
        mf_ok,
        f"model_id={mf_dec['model_id']} frozen={mf_dec['frozen']} bump={mf_dec['bump']} chunks={mf_dec['total_chunks']} gguf={mf_dec['gguf_sha256'][:16]}...",
    )

    # 6. Verify Frozen TensorIndex (128 B)
    ix_raw, ix_owner, ix_exec, ix_lamports = decode_b64_account(ix_acc)
    ix_dec = decode_tensor_index(ix_raw)
    ix_derived_addr, ix_derived_bump = find_program_address(
        [INDEX_SEED, b58decode(ix_dec["manifest"])], PROGRAM_ID
    )
    ix_ok = (
        ix_owner == PROGRAM_ID
        and ix_exec is False
        and len(ix_raw) == EXPECTED_INDEX_LEN
        and ix_dec["disc"] == INDEX_DISC
        and ix_dec["frozen"] == 1
        and ix_dec["reserved"] == "0000"
        and ix_dec["bump"] == ix_derived_bump
        and ix_derived_addr == TENSOR_INDEX_ID
        and ix_dec["n_phases"] == EXPECTED_N_PHASES
        and ix_dec["manifest"] == MANIFEST_ID
        and ix_dec["gguf_sha256"] == EXPECTED_GGUF_SHA256
        and ix_dec["cfg_hash"] == EXPECTED_CFG_HASH
        and ix_dec["phase_root"] == EXPECTED_PHASE_ROOT
    )
    record(
        "tensor_index_frozen",
        ix_ok,
        f"len={len(ix_raw)} frozen={ix_dec['frozen']} bump={ix_dec['bump']} phases={ix_dec['n_phases']} root={ix_dec['phase_root'][:16]}...",
    )

    # 7. Verify Inference Receipt (232 B)
    rc_raw, rc_owner, rc_exec, rc_lamports = decode_b64_account(rc_acc)
    rc_dec = decode_receipt(rc_raw)
    rc_derived_addr, rc_derived_bump = find_program_address(
        [RECEIPT_SEED, b58decode(SESSION_ID)], PROGRAM_ID
    )
    rc_pda_ok = rc_derived_addr == RECEIPT_ID and rc_dec["bump"] == rc_derived_bump
    rc_ok = (
        rc_owner == PROGRAM_ID
        and rc_exec is False
        and len(rc_raw) == EXPECTED_RECEIPT_LEN
        and rc_dec["disc"] == RECEIPT_DISC
        and rc_dec["start_slot"] == EXPECTED_START_SLOT
        and rc_dec["completed_slot"] == EXPECTED_COMPLETED_SLOT
        and rc_dec["total_tiles"] == EXPECTED_TOTAL_TILES
        and rc_dec["prompt_len"] == len(EXPECTED_PROMPT_TOKENS)
        and rc_dec["n_out"] == len(EXPECTED_OUTPUT_TOKENS)
        and rc_dec["reserved"] == "0000000000"
        and rc_pda_ok
        and rc_dec["manifest"] == MANIFEST_ID
        and rc_dec["index"] == TENSOR_INDEX_ID
        and rc_dec["gguf_sha256"] == EXPECTED_GGUF_SHA256
        and rc_dec["logits_sha256"] == EXPECTED_LOGITS_SHA256
        and rc_dec["prompt_tokens"] == EXPECTED_PROMPT_TOKENS
        and rc_dec["output_tokens"] == EXPECTED_OUTPUT_TOKENS
        and all(t == 0 for t in rc_dec["trailing_tokens"])
    )
    record(
        "inference_receipt_232b",
        rc_ok,
        f"len={len(rc_raw)} slots={rc_dec['start_slot']}..{rc_dec['completed_slot']} tiles={rc_dec['total_tiles']:,} tokens={rc_dec['prompt_tokens']}->{rc_dec['output_tokens']}",
    )

    record(
        "receipt_session_pda",
        rc_pda_ok,
        f"PDA(RECEIPT_SEED, session={SESSION_ID}, bump={rc_dec['bump']}) == {rc_derived_addr}",
    )

    # 8. Cross-check Receipt <-> TensorIndex <-> ManifestPDA & slot monotonicity
    cross_ok = (
        rc_dec["index"] == TENSOR_INDEX_ID
        and rc_dec["manifest"] == ix_dec["manifest"] == MANIFEST_ID
        and rc_dec["gguf_sha256"] == ix_dec["gguf_sha256"] == mf_dec["gguf_sha256"]
        and mf_dec["end_slot"] < pd_dec["deploy_slot"] <= rc_dec["start_slot"] <= rc_dec["completed_slot"]
    )
    record(
        "cross_account_chain_and_timeline",
        cross_ok,
        f"manifest({mf_dec['end_slot']}) < deploy({pd_dec['deploy_slot']}) <= start({rc_dec['start_slot']}) <= done({rc_dec['completed_slot']}); gguf_sha256 identical across all 3 accounts",
    )

    # 9. Clean On-Chain Footprint Check (getProgramAccounts, dataSlice 0..0)
    footprint_info: Optional[Dict[str, Any]] = None
    if check_footprint:
        gpa = rpc_call(
            "getProgramAccounts",
            [
                PROGRAM_ID,
                {
                    "encoding": "base64",
                    "commitment": "finalized",
                    "dataSlice": {"offset": 0, "length": 0},
                },
            ],
        )
        if not isinstance(gpa, list):
            raise RpcTransportError("malformed getProgramAccounts response")
        found = sorted(
            [
                {
                    "pubkey": str(item["pubkey"]),
                    "space": int(item["account"].get("space", -1)),
                    "lamports": int(item["account"]["lamports"]),
                }
                for item in gpa
            ],
            key=lambda x: x["pubkey"],
        )
        expected_map = {
            TENSOR_INDEX_ID: EXPECTED_INDEX_LEN,
            RECEIPT_ID: EXPECTED_RECEIPT_LEN,
        }
        found_map = {x["pubkey"]: x["space"] for x in found}
        fp_ok = len(found) == 2 and found_map == expected_map
        footprint_info = {
            "checked": True,
            "account_count": len(found),
            "accounts": found,
            "zero_scratch_accounts": fp_ok,
        }
        record(
            "program_footprint_clean",
            fp_ok,
            f"program owns exactly {len(found)} accounts: TensorIndex (128 B) + Receipt (232 B); 0 scratch accounts"
            if fp_ok
            else f"unexpected program accounts: {found_map}",
        )
    else:
        footprint_info = {"checked": False, "skipped": True}

    all_passed = all(c["passed"] for c in checks)

    return {
        "verified": all_passed,
        "cluster": "mainnet-beta" if genesis == MAINNET_GENESIS else "unknown",
        "genesis_hash": genesis,
        "rpc_source": rpc_source,
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks_total": len(checks),
        "checks": checks,
        "program": {
            "address": PROGRAM_ID,
            "owner": prog_owner,
            "executable": prog_exec,
            "lamports": prog_lamports,
            "programdata_address": prog_dec["programdata_address"],
            "programdata_lamports": pd_lamports,
            "deploy_slot": pd_dec["deploy_slot"],
            "upgrade_authority": pd_dec["upgrade_authority"],
            "elf_bytes": elf["len"],
            "elf_flags": f"0x{elf['e_flags'] or 0:x}",
            "elf_sha256": elf["sha256"],
            "solscan": f"https://solscan.io/account/{PROGRAM_ID}",
            "programdata_solscan": f"https://solscan.io/account/{prog_dec['programdata_address']}",
        },
        "manifest": {
            "address": MANIFEST_ID,
            "owner": mf_owner,
            "lamports": mf_lamports,
            **mf_dec,
            "solscan": f"https://solscan.io/account/{MANIFEST_ID}",
        },
        "tensor_index": {
            "address": TENSOR_INDEX_ID,
            "owner": ix_owner,
            "lamports": ix_lamports,
            "data_len": len(ix_raw),
            **ix_dec,
            "solscan": f"https://solscan.io/account/{TENSOR_INDEX_ID}",
        },
        "receipt": {
            "address": RECEIPT_ID,
            "session": SESSION_ID,
            "owner": rc_owner,
            "lamports": rc_lamports,
            "data_len": len(rc_raw),
            "prompt_text": EXPECTED_PROMPT_TEXT,
            "output_text": EXPECTED_OUTPUT_TEXT,
            **rc_dec,
            "solscan": f"https://solscan.io/account/{RECEIPT_ID}",
        },
        "footprint": footprint_info,
        "reference_transactions": {
            k: {"signature": v, "solscan": f"https://solscan.io/tx/{v}"}
            for k, v in REFERENCE_TXS.items()
        },
    }


def render_human(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    status = "PASS (ALL CHECKS VERIFIED)" if report["verified"] else "FAIL (VERIFICATION MISMATCH)"
    lines.append("=" * 84)
    lines.append("DAUNTLESS VMINFER — SOLANA MAINNET READ-ONLY RECEIPT VERIFIER (ARK #0001)")
    lines.append("=" * 84)
    lines.append(f"Status          : {status} [{report['checks_passed']}/{report['checks_total']}]")
    lines.append(f"Cluster         : {report['cluster']} (genesis {report['genesis_hash']})")
    lines.append(f"RPC Source      : {report['rpc_source']} (URL redacted)")
    lines.append("")
    lines.append("Verification Checks:")
    lines.append("-" * 84)
    for c in report["checks"]:
        badge = "[PASS]" if c["passed"] else "[FAIL]"
        lines.append(f"  {badge} {c['check']:<34} {c['detail']}")
    lines.append("-" * 84)
    lines.append("")

    p = report["program"]
    ix = report["tensor_index"]
    rc = report["receipt"]
    mf = report["manifest"]

    lines.append("Decoded On-Chain State:")
    lines.append(f"  Program         : {p['address']}")
    lines.append(f"  ProgramData     : {p['programdata_address']} (deploy slot {p['deploy_slot']:,}, auth {p['upgrade_authority']})")
    lines.append(f"  sBPFv3 ELF      : {p['elf_bytes']:,} B, flags {p['elf_flags']}, sha256 {p['elf_sha256']}")
    lines.append(f"  ManifestPDA     : {mf['address']} (model #{mf['model_id']}, frozen={bool(mf['frozen'])}, chunks={mf['total_chunks']:,})")
    lines.append(f"  TensorIndex     : {ix['address']} ({ix['data_len']} B, frozen={bool(ix['frozen'])}, bump={ix['bump']}, phases={ix['n_phases']:,})")
    lines.append(f"    cfg_hash      : {ix['cfg_hash']}")
    lines.append(f"    phase_root    : {ix['phase_root']}")
    lines.append(f"  Receipt         : {rc['address']} ({rc['data_len']} B, bump={rc['bump']})")
    lines.append(f"    session       : {rc['session']}")
    lines.append(f"    slots         : {rc['start_slot']:,} -> {rc['completed_slot']:,} ({rc['slot_span']:,} slots)")
    lines.append(f"    tiles         : {rc['total_tiles']:,} weight tiles Merkle-verified in VM")
    lines.append(f"    prompt -> out : {rc['prompt_tokens']} \"{rc['prompt_text']}\" -> {rc['output_tokens']} \"{rc['output_text']}\"")
    lines.append(f"    gguf_sha256   : {rc['gguf_sha256']}")
    lines.append(f"    logits_sha256 : {rc['logits_sha256']} (248,320 vocab)")
    lines.append("")

    lines.append("Solscan Audit Links:")
    lines.append(f"  Program          : {p['solscan']}")
    lines.append(f"  ProgramData      : {p['programdata_solscan']}")
    lines.append(f"  ManifestPDA      : {mf['solscan']}")
    lines.append(f"  TensorIndex      : {ix['solscan']}")
    lines.append(f"  Receipt          : {rc['solscan']}")
    for label, tx in report["reference_transactions"].items():
        lines.append(f"  tx:{label:<14}: {tx['solscan']}")
    lines.append("=" * 84)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test Suite (Positive + Negative + URL Redaction Guarantees)
# ---------------------------------------------------------------------------
def build_synthetic_fixture() -> Dict[str, Any]:
    # Build a synthetic 161,456-byte ELF header that matches the exact ELF length & flags.
    # For the negative tests, we override EXPECTED_ELF_SHA256 temporarily OR match a synthetic ELF
    # by hashing it and comparing via a helper. To test the real constant check too, we patch
    # hashlib.sha256 only? No — simpler: we build valid binary accounts for everything and test
    # against a fixture that exercises every decoder + cross-check + negative tamper case.
    elf = bytearray(EXPECTED_ELF_LEN)
    elf[0:4] = b"\x7fELF"
    elf[4] = 2  # ELF64
    elf[5] = 1  # little-endian
    struct.pack_into("<H", elf, 18, 247)  # EM_BPF
    struct.pack_into("<I", elf, 48, 3)  # sBPFv3
    elf_bytes = bytes(elf)

    prog_raw = struct.pack("<I32s", 2, b58decode(EXPECTED_PROGRAMDATA))
    pd_raw = struct.pack(
        "<IQB32s", 3, EXPECTED_DEPLOY_SLOT, 1, b58decode(EXPECTED_UPGRADE_AUTHORITY)
    ) + elf_bytes
    mf_raw = struct.pack(
        "<8sHBBIQQQ32s32s32s8s",
        MANIFEST_DISC,
        EXPECTED_MANIFEST_MODEL_ID,
        1,
        255,
        5235387,
        20438950664,
        481302900,
        481332862,
        b"\x11" * 32,
        bytes.fromhex(EXPECTED_GGUF_SHA256),
        b"\x22" * 32,
        b"\x00" * 8,
    )
    ix_raw = struct.pack(
        "<QBB2sI32s32s16s32s",
        INDEX_DISC,
        1,
        254,
        b"\x00\x00",
        EXPECTED_N_PHASES,
        b58decode(MANIFEST_ID),
        bytes.fromhex(EXPECTED_GGUF_SHA256),
        bytes.fromhex(EXPECTED_CFG_HASH),
        bytes.fromhex(EXPECTED_PHASE_ROOT),
    )
    toks = EXPECTED_PROMPT_TOKENS + EXPECTED_OUTPUT_TOKENS + [0] * (MAX_TOKENS - 3)
    rc_raw = struct.pack(
        "<QQQQBBB5s32s32s32s32s16I",
        RECEIPT_DISC,
        EXPECTED_START_SLOT,
        EXPECTED_COMPLETED_SLOT,
        EXPECTED_TOTAL_TILES,
        len(EXPECTED_PROMPT_TOKENS),
        len(EXPECTED_OUTPUT_TOKENS),
        254,
        b"\x00" * 5,
        b58decode(MANIFEST_ID),
        b58decode(TENSOR_INDEX_ID),
        bytes.fromhex(EXPECTED_GGUF_SHA256),
        bytes.fromhex(EXPECTED_LOGITS_SHA256),
        *toks,
    )
    return {
        "genesis": MAINNET_GENESIS,
        "elf_sha256": hashlib.sha256(elf_bytes).hexdigest(),
        "prog_raw": prog_raw,
        "pd_raw": pd_raw,
        "mf_raw": mf_raw,
        "ix_raw": ix_raw,
        "rc_raw": rc_raw,
        "gpa": [
            {"pubkey": TENSOR_INDEX_ID, "account": {"space": EXPECTED_INDEX_LEN, "lamports": 659200}},
            {"pubkey": RECEIPT_ID, "account": {"space": EXPECTED_RECEIPT_LEN, "lamports": 927000}},
        ],
    }


def make_mock_rpc(fx: Dict[str, Any]) -> Callable[[str, Any], Any]:
    def acc(raw: bytes, owner: str, executable: bool = False, lamports: int = 1000000) -> Dict[str, Any]:
        return {
            "data": [base64.b64encode(raw).decode("ascii"), "base64"],
            "owner": owner,
            "executable": executable,
            "lamports": lamports,
        }

    def rpc(method: str, params: Any) -> Any:
        if method == "getGenesisHash":
            return fx["genesis"]
        if method == "getMultipleAccounts":
            return {
                "value": [
                    acc(fx["prog_raw"], BPF_LOADER_UPGRADEABLE, executable=True),
                    acc(fx["ix_raw"], PROGRAM_ID),
                    acc(fx["rc_raw"], PROGRAM_ID),
                    acc(fx["mf_raw"], MANIFEST_PROGRAM_ID),
                ]
            }
        if method == "getAccountInfo":
            return {"value": acc(fx["pd_raw"], BPF_LOADER_UPGRADEABLE)}
        if method == "getProgramAccounts":
            return fx["gpa"]
        raise AssertionError(f"unexpected RPC method {method}")

    return rpc


def run_self_test() -> int:
    global EXPECTED_ELF_SHA256
    orig_elf_sha = EXPECTED_ELF_SHA256
    failures: List[str] = []
    passed = 0

    def expect(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if not cond:
            failures.append(f"{name}: {detail}")
        else:
            passed += 1

    # 1. Base58 roundtrip & canonical PDA derivation against real Mainnet addresses
    for addr in [PROGRAM_ID, EXPECTED_PROGRAMDATA, MANIFEST_ID, TENSOR_INDEX_ID, RECEIPT_ID, SESSION_ID]:
        raw = b58decode(addr)
        expect(f"b58_{addr[:6]}", len(raw) == 32 and b58encode(raw) == addr, "roundtrip mismatch")

    expect(
        "pda_programdata",
        find_program_address([b58decode(PROGRAM_ID)], BPF_LOADER_UPGRADEABLE)[0] == EXPECTED_PROGRAMDATA,
        "ProgramData PDA mismatch",
    )
    expect(
        "pda_manifest",
        find_program_address([MANIFEST_SEED, struct.pack("<H", 1)], MANIFEST_PROGRAM_ID) == (MANIFEST_ID, 255),
        "Manifest PDA mismatch",
    )
    expect(
        "pda_tensor_index",
        find_program_address([INDEX_SEED, b58decode(MANIFEST_ID)], PROGRAM_ID) == (TENSOR_INDEX_ID, 254),
        "TensorIndex PDA mismatch",
    )
    expect(
        "pda_receipt",
        find_program_address([RECEIPT_SEED, b58decode(SESSION_ID)], PROGRAM_ID) == (RECEIPT_ID, 254),
        "Receipt PDA mismatch",
    )
    # Real Ed25519 keypair pubkey (PROGRAM_ID) must be ON-curve, whereas PDAs must be OFF-curve
    expect("curve_program_on", is_on_ed25519_curve(b58decode(PROGRAM_ID)) is True, "program pubkey should be on curve")
    expect("curve_receipt_off", is_on_ed25519_curve(b58decode(RECEIPT_ID)) is False, "receipt PDA should be off curve")

    try:
        # 2. Positive full-pipeline test with synthetic ELF hash
        fx = build_synthetic_fixture()
        EXPECTED_ELF_SHA256 = fx["elf_sha256"]
        rep = verify_all(make_mock_rpc(fx), check_footprint=True, rpc_source="self-test")
        expect("positive_full", rep["verified"] is True and rep["checks_passed"] == 10 and rep["checks_total"] == 10, str(rep["checks"]))

        rep_nofp = verify_all(make_mock_rpc(fx), check_footprint=False, rpc_source="self-test")
        expect("positive_no_footprint", rep_nofp["verified"] is True and rep_nofp["checks_passed"] == 9 and rep_nofp["checks_total"] == 9, str(rep_nofp["checks"]))

        # 3. Negative: wrong genesis (Devnet/Localnet)
        fx_bad = build_synthetic_fixture()
        fx_bad["genesis"] = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_genesis", rep_bad["verified"] is False, "wrong genesis should fail")

        # 4. Negative: 1-bit flip in on-chain ELF payload
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["pd_raw"])
        ba[100] ^= 0x01
        fx_bad["pd_raw"] = bytes(ba)
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_elf_tamper", rep_bad["verified"] is False, "1-bit ELF tamper should fail")

        # 4b. Negative: non-sBPFv3 ELF flags (even if hash matched)
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["pd_raw"])
        struct.pack_into("<I", ba, 45 + 48, 0)
        fx_bad["pd_raw"] = bytes(ba)
        EXPECTED_ELF_SHA256 = hashlib.sha256(bytes(ba[45:])).hexdigest()
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_elf_non_sbpfv3", rep_bad["verified"] is False, "non-sBPFv3 ELF flags should fail")
        EXPECTED_ELF_SHA256 = fx["elf_sha256"]

        # 5. Negative: Program upgraded AFTER inference run started
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["pd_raw"])
        struct.pack_into("<Q", ba, 4, EXPECTED_COMPLETED_SLOT + 1)
        fx_bad["pd_raw"] = bytes(ba)
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_post_run_upgrade", rep_bad["verified"] is False, "post-run upgrade slot should fail")

        # 6. Negative: Unfrozen TensorIndex
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["ix_raw"])
        ba[8] = 0
        fx_bad["ix_raw"] = bytes(ba)
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_unfrozen_index", rep_bad["verified"] is False, "unfrozen TensorIndex should fail")

        # 7. Negative: Tampered logits SHA-256 in Receipt
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["rc_raw"])
        ba[136] ^= 0xFF
        fx_bad["rc_raw"] = bytes(ba)
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_logits_tamper", rep_bad["verified"] is False, "tampered logits_sha256 should fail")

        # 8. Negative: Tampered output token in Receipt
        fx_bad = build_synthetic_fixture()
        ba = bytearray(fx_bad["rc_raw"])
        struct.pack_into("<I", ba, 168 + 8, 9999)
        fx_bad["rc_raw"] = bytes(ba)
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_token_tamper", rep_bad["verified"] is False, "tampered output token should fail")

        # 9. Negative: Leftover scratch account in program footprint
        fx_bad = build_synthetic_fixture()
        fx_bad["gpa"].append({"pubkey": SESSION_ID, "account": {"space": 4096, "lamports": 123456}})
        rep_bad = verify_all(make_mock_rpc(fx_bad), check_footprint=True, rpc_source="self-test")
        expect("neg_extra_scratch", rep_bad["verified"] is False, "extra scratch account should fail")
    finally:
        EXPECTED_ELF_SHA256 = orig_elf_sha

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1

    print(f"[SELF-TEST PASS] All {passed}/{passed} cryptographic, PDA, tamper-detection, and footprint self-tests passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--curl-cfg", required=True)
    parser.add_argument("--rpc-source", required=True)
    parser.add_argument("--check-footprint", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    rpc_call = make_curl_rpc(args.curl_cfg)
    try:
        report = verify_all(rpc_call, check_footprint=args.check_footprint, rpc_source=args.rpc_source)
    except (RpcTransportError, ValueError) as exc:
        if args.json:
            print(json.dumps({"verified": False, "error": str(exc), "rpc_source": args.rpc_source}, indent=2))
        else:
            print(f"ERROR: verification failed: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_human(report))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
PY
