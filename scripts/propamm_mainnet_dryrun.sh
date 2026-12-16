#!/usr/bin/env bash
# DAUNTLESS-PROPAMM Mainnet pilot --dry-run report (WSOL + USDC). Sends NOTHING.
#   - Reads only public data: mint decimals over public Mainnet RPC, USD prices from Jupiter's
#     keyless price API.
#   - Sizes Tranche 1 so the pool's effective spot equals the live DEX mid
#     (virtual_token_offset = quote / mid - base), then runs `dauntless propamm init-pool --dry-run`
#     with the 40 bps --dex-mid-jupiter pre-flight.
#   - The authority and keeper below are PLACEHOLDER pubkeys: replace them with the real POL
#     authority and a dedicated keeper key at pilot time. The program id is the local build's
#     keypair address (not yet deployed).
# Usage: scripts/propamm_mainnet_dryrun.sh [--sol-quote 2] [--usdc-quote 300] [--base-tokens auto|N]  (auto: real base = 50% of effective base)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"
RPC="${PROPAMM_MAINNET_RPC:-https://api.mainnet-beta.solana.com}"
SOL_QUOTE="2"; USDC_QUOTE="300"; BASE_TOKENS="auto"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sol-quote) SOL_QUOTE="$2"; shift 2 ;;
    --usdc-quote) USDC_QUOTE="$2"; shift 2 ;;
    --base-tokens) BASE_TOKENS="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
DAUNTLESS="EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa"
WSOL="So11111111111111111111111111111111111111112"
USDC="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
ARK1="56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66"
PROGRAM_ID="$(solana-keygen pubkey "${ROOT}/target/deploy/unbound_propamm_prog-keypair.json")"
# Placeholders (no real keys are read).
AUTH_PLACEHOLDER="PoLAuthority1111111111111111111111111111111"
KEEPER_PLACEHOLDER="PropammKeeper111111111111111111111111111111"
(cd "${ROOT}" && nice cargo build --release -q -p unbound-cli --bin dauntless 2>/dev/null)
BIN="${ROOT}/target/release/dauntless"
SO="${ROOT}/target/deploy/unbound_propamm_prog.so"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${ROOT}/logs"
OUT="${ROOT}/logs/propamm_mainnet_dryrun_${TS}.json"

python3 - "$RPC" "$DAUNTLESS" "$WSOL" "$USDC" "$SOL_QUOTE" "$USDC_QUOTE" "$BASE_TOKENS" > "${OUT}.sizing" <<'PY'
import json, sys, urllib.request
rpc, base, wsol, usdc, solq, usdcq, base_tokens = sys.argv[1:8]
def post(m, p):
    r = urllib.request.Request(rpc, json.dumps({"jsonrpc":"2.0","id":1,"method":m,"params":p}).encode(), {"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r, timeout=20))["result"]
def decimals(mint):
    v = post("getAccountInfo", [mint, {"encoding":"jsonParsed"}])["value"]
    return v["data"]["parsed"]["info"]["decimals"]
px = json.load(urllib.request.urlopen(f"https://lite-api.jup.ag/price/v3?ids={base},{wsol},{usdc}", timeout=20))
usd = {m: px[m]["usdPrice"] for m in (base, wsol, usdc)}
bd = decimals(base)
out = {"base_decimals": bd, "usd": usd, "pools": {}}
for name, mint, q in (("wsol", wsol, float(solq)), ("usdc", usdc, float(usdcq))):
    qd = 9 if name == "wsol" else 6
    mid = usd[base] / usd[mint]                    # quote per 1 base token
    quote_raw = int(q * 10**qd)
    eff_base_raw = int(quote_raw / (mid * 10**qd) * 10**bd)
    base_raw = eff_base_raw // 2 if base_tokens == "auto" else int(float(base_tokens) * 10**bd)
    if base_raw > eff_base_raw:
        sys.exit(f"{name}: {base_raw} real base atoms exceed the effective base {eff_base_raw} implied by the quote at mid; add quote or lower --base-tokens")
    offset = eff_base_raw - base_raw
    out["pools"][name] = {"quote_mint": mint, "mid": mid, "base_raw": base_raw, "quote_raw": quote_raw,
        "virtual_token_offset": offset, "min_real_token_floor": base_raw // 20,
        "quote_usd_value": q * usd[mint], "real_base_usd_value": base_raw / 10**bd * usd[base]}
print(json.dumps(out))
PY

run_pool() {
  local name="$1"
  python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["pools"][sys.argv[2]]; print(p["quote_mint"], p["base_raw"], p["quote_raw"], p["virtual_token_offset"], p["min_real_token_floor"])' "${OUT}.sizing" "$name" | {
    read -r QMINT BRAW QRAW OFF FLOOR
    "${BIN}" propamm init-pool --dry-run --rpc "${RPC}" --program-id "${PROGRAM_ID}" \
      --authority-pubkey "${AUTH_PLACEHOLDER}" --base-mint "${DAUNTLESS}" --quote-mint "${QMINT}" \
      --oracle-keeper "${KEEPER_PLACEHOLDER}" --brain-signer "${ARK1}" \
      --base-amount "${BRAW}" --quote-amount "${QRAW}" --virtual-token-offset "${OFF}" --min-real-token-floor "${FLOOR}" \
      --dex-mid-jupiter
  }
}
WSOL_JSON="$(run_pool wsol)"
USDC_JSON="$(run_pool usdc)"
python3 - "${OUT}.sizing" "${OUT}" "${PROGRAM_ID}" "$(sha256sum "${SO}" | cut -d' ' -f1)" "${RPC}" <<PY
import json, sys
sizing = json.load(open(sys.argv[1]))
report = {"kind": "DAUNTLESS-PROPAMM Mainnet pilot dry-run (nothing sent)", "rpc": sys.argv[5],
  "program_id_local_build": sys.argv[3], "so_sha256": sys.argv[4], "sizing": sizing,
  "placeholders": {"authority": "${AUTH_PLACEHOLDER}", "oracle_keeper": "${KEEPER_PLACEHOLDER}"},
  "wsol_init_pool": json.loads('''${WSOL_JSON}'''), "usdc_init_pool": json.loads('''${USDC_JSON}''')}
json.dump(report, open(sys.argv[2], "w"), indent=2)
for k in ("wsol_init_pool", "usdc_init_pool"):
    d = report[k]
    print(k, "pool", d["details"]["pool"], "preflight", json.dumps(d["details"]["preflight"]))
PY
rm -f "${OUT}.sizing"
echo "Report: ${OUT}"
