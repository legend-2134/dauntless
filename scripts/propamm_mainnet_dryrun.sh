#!/usr/bin/env bash
# DAUNTLESS-PROPAMM Mainnet pilot --dry-run report. Sends NOTHING.
#   - Reads only public data: mint decimals and $DAUNTLESS supply over public Mainnet RPC, USD
#     prices from Jupiter's keyless price API.
#   - Sizes each pool with `dauntless propamm init-pool --dry-run --ceiling-multiple M`: real vs
#     virtual $DAUNTLESS chosen so the pool prices at the live mid and the constant-product price at
#     the real-token floor is M x spot. Runs the 40 bps --dex-mid-jupiter pre-flight.
#   - Replays each sized pool with the trained gen0001 brain in the exact Python core: repeated
#     buys until the floor (CeilingBreached) to report the realised ceiling multiple.
#   - Authority and keeper are PLACEHOLDER pubkeys; the program id is the local build's keypair
#     address (not deployed).
# Usage: scripts/propamm_mainnet_dryrun.sh [--ceiling-multiple 1.62] [--staleness 900]
#        [--configs "wsol:2 wsol:18 usdc:1000"]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.local/share/solana/install/active_release/bin:${HOME}/.cargo/bin:${PATH}"
RPC="${PROPAMM_MAINNET_RPC:-https://api.mainnet-beta.solana.com}"
CEILING="1.62"
STALENESS="900"
CONFIGS="wsol:2 wsol:18 usdc:1000"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ceiling-multiple) CEILING="$2"; shift 2 ;;
    --staleness) STALENESS="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
DAUNTLESS="EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa"
WSOL="So11111111111111111111111111111111111111112"
USDC="EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
ARK1="56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66"
PROGRAM_ID="$(solana-keygen pubkey "${ROOT}/target/deploy/unbound_propamm_prog-keypair.json")"
AUTH_PLACEHOLDER="PoLAuthority1111111111111111111111111111111"
KEEPER_PLACEHOLDER="PropammKeeper111111111111111111111111111111"
PY="${ROOT}/python/forge/.venv/bin/python"
[[ -x "${PY}" ]] || PY="${HOME}/unbound-l1/python/forge/.venv/bin/python"
(cd "${ROOT}" && nice cargo build --release -q -p unbound-cli --bin dauntless 2>/dev/null)
BIN="${ROOT}/target/release/dauntless"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "${ROOT}/logs"
OUT="${ROOT}/logs/propamm_mainnet_dryrun_${TS}.json"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

for cfg in ${CONFIGS}; do
  kind="${cfg%%:*}"; ui="${cfg##*:}"
  case "${kind}" in
    wsol) QMINT="${WSOL}"; QRAW="$(python3 -c "print(int(round(${ui} * 10**9)))")" ;;
    usdc) QMINT="${USDC}"; QRAW="$(python3 -c "print(int(round(${ui} * 10**6)))")" ;;
    *) echo "unknown pool kind ${kind}" >&2; exit 2 ;;
  esac
  "${BIN}" propamm init-pool --dry-run --rpc "${RPC}" --program-id "${PROGRAM_ID}" \
    --authority-pubkey "${AUTH_PLACEHOLDER}" --base-mint "${DAUNTLESS}" --quote-mint "${QMINT}" \
    --oracle-keeper "${KEEPER_PLACEHOLDER}" --brain-signer "${ARK1}" \
    --max-oracle-staleness-slots "${STALENESS}" \
    --quote-amount "${QRAW}" --ceiling-multiple "${CEILING}" --dex-mid-jupiter > "${WORK}/${kind}_${ui}.json"
  sleep 3
done

OMP_NUM_THREADS=1 "${PY}" - "${WORK}" "${OUT}" "${RPC}" "${PROGRAM_ID}" "${ROOT}" "${CONFIGS}" <<'PY'
import json, sys, urllib.request
from pathlib import Path
work, out, rpc, program_id, root, configs = sys.argv[1:7]
sys.path.insert(0, f"{root}/python/forge")
import propamm_core as pc

BASE = "EjHFefFvbHHt8Fzq4DnTtMLQeXCWCkybkVS5m6DWUKYa"
MINTS = {"wsol": "So11111111111111111111111111111111111111112", "usdc": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"}

def post(m, p):
    r = urllib.request.Request(rpc, json.dumps({"jsonrpc": "2.0", "id": 1, "method": m, "params": p}).encode(),
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=20))["result"]

supply = post("getTokenSupply", [BASE])["value"]
supply_ui = int(supply["amount"]) / 10 ** supply["decimals"]
ids = ",".join([BASE] + list(MINTS.values()))
def jupiter_usd(ids: str) -> dict:
    import time
    for attempt in range(6):
        if attempt:
            time.sleep(5 * attempt)  # keyless API rate-limits (HTTP 429)
        try:
            v = json.load(urllib.request.urlopen(f"https://lite-api.jup.ag/price/v3?ids={ids}", timeout=20))
        except Exception:
            continue
        if all(i in v for i in ids.split(",")):
            return {k: x["usdPrice"] for k, x in v.items()}
    raise SystemExit("Jupiter price API unavailable")


usd = jupiter_usd(ids)
gen1 = Path(f"{root}/python/forge/artifacts/gen0001_propamm_weights.bin").read_bytes()


def simulate_ceiling(sz: dict, qdec: int, staleness: int) -> dict:
    """Buys of ~2% of the quote reserve, 3 slots apart, oracle refreshed each fill, until the
    floor reverts a buy; then halves the size until 1/1000 of the reserve. Brain: gen0001."""
    p = pc.default_pool(qdec)
    p.reserve_base = int(sz["base_raw"]); p.reserve_quote = int(sz["quote_raw"])
    p.virtual_token_offset = int(sz["virtual_token_offset"]); p.min_real_token_floor = int(sz["min_real_token_floor"])
    p.inventory_anchor_base = p.reserve_base; p.max_oracle_staleness_slots = staleness
    p.set_twap(p.spot_q64())
    spot0 = p.spot_q64(); slot = 1_000_000; frac = 200; bought_quote = 0; fills = 0
    while frac <= 10_000_000:
        slot += 3
        p.set_oracle_price(p.spot_q64()); p.oracle_updated_slot = slot
        amt = max(1, p.reserve_quote // frac)
        try:
            q = pc.quote_swap(p, gen1, slot, amt, True)
        except pc.PropError as e:
            if e.name in ("CeilingBreached", "ZeroOutput"):
                frac *= 2
                continue
            raise
        pc.apply_swap(p, slot, q); bought_quote += amt; fills += 1
    real_left = p.reserve_base
    return {"realised_multiple": p.spot_q64() / spot0, "fills": fills,
            "quote_spent_ui": bought_quote / 10 ** qdec, "real_base_left_ui": real_left / 1e6,
            "floor_ui": p.min_real_token_floor / 1e6}


rows = []
for cfg in configs.split():
    kind, ui = cfg.split(":")
    d = json.load(open(f"{work}/{kind}_{ui}.json"))
    det = d["details"]; sz = det["sizing"]; qdec = 9 if kind == "wsol" else 6
    q_usd = usd[MINTS[kind]]
    mid_usd = sz["mid_ui"] * q_usd
    sim = simulate_ceiling(sz, qdec, det["max_oracle_staleness_slots"])
    rows.append({
        "config": f"{kind.upper()} {ui}", "pool_pda": det["pool"], "brains": det["brains"],
        "base_vault": det["base_vault"], "quote_vault": det["quote_vault"],
        "quote_raw": sz["quote_raw"], "quote_usd": int(sz["quote_raw"]) / 10 ** qdec * q_usd,
        "base_raw": sz["base_raw"], "real_base_ui": int(sz["base_raw"]) / 1e6,
        "real_base_usd": int(sz["base_raw"]) / 1e6 * mid_usd,
        "virtual_token_offset": sz["virtual_token_offset"], "virtual_base_ui": int(sz["virtual_token_offset"]) / 1e6,
        "min_real_token_floor": sz["min_real_token_floor"], "real_share": sz["real_share"],
        "mid_ui": sz["mid_ui"], "mid_usd": mid_usd, "spot_mcap_usd": mid_usd * supply_ui,
        "ceiling_multiple_cp": sz["realised_multiple"], "ceiling_mcap_usd_cp": mid_usd * supply_ui * sz["realised_multiple"],
        "gen0001_sim": sim, "ceiling_mcap_usd_sim": mid_usd * supply_ui * sim["realised_multiple"],
        "preflight_bps": det["preflight"]["deviation_bps"], "max_oracle_staleness_slots": det["max_oracle_staleness_slots"],
        "max_clip_bps": det["max_clip_bps"], "cu_limit": d["compute_unit_limit"], "instructions": len(d["instructions"]),
        "init_pool_dry_run": d,
    })

report = {"kind": "DAUNTLESS-PROPAMM Mainnet pilot dry-run (nothing sent)", "rpc": rpc, "program_id_local_build": program_id,
          "dauntless_supply_ui": supply_ui, "usd": usd, "pools": rows,
          "placeholders": {"authority": "PoLAuthority1111111111111111111111111111111", "oracle_keeper": "PropammKeeper111111111111111111111111111111"}}
json.dump(report, open(out, "w"), indent=2)

print(f"$DAUNTLESS ${usd[BASE]:.8f}  supply {supply_ui:,.0f}  spot mcap ${usd[BASE] * supply_ui:,.0f}  "
      f"SOL ${usd[MINTS['wsol']]:.2f}  USDC ${usd[MINTS['usdc']]:.4f}")
hdr = ["config", "quote (USD)", "real $DAUNTLESS (USD)", "virtual $DAUNTLESS", "real/virtual", "floor",
       "ceiling x (CP / gen0001 sim)", "ceiling mcap (CP / sim)", "pre-flight", "pool PDA"]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    s = r["gen0001_sim"]
    print(f"| {r['config']} | {int(r['quote_raw']) / (1e9 if 'WSOL' in r['config'] else 1e6):,.2f} (${r['quote_usd']:,.0f}) "
          f"| {r['real_base_ui']:,.0f} (${r['real_base_usd']:,.0f}) | {r['virtual_base_ui']:,.0f} "
          f"| {r['real_share'] * 100:.1f}% / {100 - r['real_share'] * 100:.1f}% | {int(r['min_real_token_floor']) / 1e6:,.0f} "
          f"| {r['ceiling_multiple_cp']:.3f} / {s['realised_multiple']:.3f} "
          f"| ${r['ceiling_mcap_usd_cp']:,.0f} / ${r['ceiling_mcap_usd_sim']:,.0f} | {r['preflight_bps']:.2f} bps | {r['pool_pda']} |")
print(f"Report: {out}")
PY
