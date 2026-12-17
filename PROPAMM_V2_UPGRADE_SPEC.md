# PropAMM v2: changelog and design notes

Program `9hdUfAVfN1qJJ5RLaoa2TjK48CkXAsHYjnPn2btoLbpy`, pool `DSS6oCrCWHNpYABc94EsqvbsZibEv4fazQ3yzxZR4eeN`.
v2 is an in-place program upgrade (same program id, upgrade authority retained, ProgramData `--max-len 115800`).
Existing pool accounts keep working unchanged and become v2 when the authority first calls `SetRepegParams`.

Deployment record: see `PROGRESS.md` ("PropAMM v2").

## Summary of changes

- **Oracle-gap pricing.** The fee floor that protects the pool against a lagging price is measured on the
  pre-trade gap between pool spot and the keeper oracle, and applies to the side of the book that the gap favours
  (`fee >= gap + 15 bps`, capped at the 1,000 bps maximum fee). The other side pays the neural fee.
- **Directional breaker.** When that gap exceeds 900 bps (beyond what the fee cap can cover), swaps on the
  gap-favoured side fail with `AdverseGapBreaker` (20). The other side keeps trading. It only applies with a fresh
  oracle; with a stale oracle the existing stale-fee floor applies instead.
- **Keeper re-peg.** New `Repeg` instruction (0x09): the oracle keeper can step the curve toward its own freshly
  posted oracle by changing the virtual offsets only. No tokens move. It is bounded by a cooldown, a per-step cap,
  a band around an authority-set anchor, and a rolling 24 h budget.
- **Two-sided virtual reserves.** `virtual_quote_offset` sits alongside `virtual_token_offset`, so the curve
  can be re-pegged in either direction. A `min_real_quote_floor` caps the real quote that sells can take out.
- **Keeper key rotation.** New `SetOracleKeeper` instruction (0x0B), authority only.
- **Gen #0002 brain** trained with oracle-gap regimes (see below).

## Account layout

`PoolState` stays 704 bytes. Every v1 offset is unchanged. The new fields fill the formerly reserved tail
(64 bytes at offset 640, all zero on v1 accounts). All-zero values reproduce the v1 curve with re-peg disabled.

| offset | field | type |
|---|---|---|
| 640 | `virtual_quote_offset` | u64 |
| 648 | `min_real_quote_floor` | u64 |
| 656 | `last_repeg_slot` | u64 |
| 664 | `peg_anchor_q64` | u128 (2 x u64) |
| 680 | `repeg_window_start_slot` | u64 |
| 688 | `repeg_band_bps` | u16 |
| 690 | `repeg_step_bps` | u16 |
| 692 | `repeg_trigger_bps` | u16 |
| 694 | `repeg_cooldown_slots` | u16 |
| 696 | `repeg_max_staleness_slots` | u16 |
| 698 | `repeg_window_used_bps` | u16 |
| 700 | `repeg_window_budget_bps` | u16 |
| 702 | `reserved2` | [u8; 2] |

`version` (offset 496) becomes 2 on the first `SetRepegParams`. `effective_quote = reserve_quote +
virtual_quote_offset` drives the curve and spot. Features and size checks still use real reserves.

## Instructions

| ix | name | signer | data |
|---|---|---|---|
| 0x02 | `DepositAndRecenter` | authority | 33 bytes (v1) or 41 bytes (+ `virtual_quote_offset` u64). On v2 pools it re-anchors the peg at the new spot and resets the budget window |
| 0x09 | `Repeg` | oracle keeper | `[0x09]` |
| 0x0A | `SetRepegParams` | authority | `[0x0A, band, step, trigger, cooldown, max_staleness, window_budget (u16 each), min_real_quote_floor u64]`; anchors the peg at the current spot |
| 0x0B | `SetOracleKeeper` | authority | `[0x0B, new keeper (32)]`; the zero key is rejected |

`Repeg` checks, in order: not paused; re-peg enabled; oracle no older than `max_staleness`; cooldown since the
last re-peg; gap at least `trigger`. It then steps at most `step` toward the oracle (never past it), clamps to
`anchor ± band`, and charges the step against the window budget. Offsets are solved in u128 with the real
reserves fixed, and the result must land within 1 bps of the target. Error codes: `RepegDisabled` 21,
`RepegCooldown` 22, `RepegOracleStale` 23, `RepegBelowTrigger` 24, `RepegBandExhausted` 25,
`RepegBudgetExhausted` 26.

Parameter bounds (`SetRepegParams` rejects values outside them):

| param | bound | Mainnet setting |
|---|---|---|
| step | 1..=250 bps | 250 |
| trigger | >= max(step, 100) bps | 300 |
| cooldown | >= 100 slots | 140 |
| max staleness | 1..=150 slots | 50 |
| band | 0..=5,000 bps (0 disables) | 3,000 |
| window budget (400,000 slots) | <= 20,000 bps | 6,000 |
| real quote floor | <= reserve_quote | 5% of the real quote reserve |

A keeper key can move spot at most `band` from the authority's anchor, one step per cooldown, within the daily
budget. It cannot move funds, change floors or the anchor, or rotate brains. The authority can replace it with
`SetOracleKeeper`. When the band or budget is used up, the pool keeps running: the breaker still guards the
gap-favoured side and the operator re-anchors with `reset-anchor` or `recenter`.

## Off-chain components

- **Mirrors** (`unbound-common`, `python/forge/propamm_core.py`, `apps/cyber-terminal/src/lib/propamm`,
  `dauntless-jupiter-sdk`): same layout, curve, gap fee, breaker, quote floor and re-peg planner. The
  vectors in `propamm_vectors.json` (v2 cases plus 300 re-peg plans) are checked bit for bit in Python and
  TypeScript.
- **Keeper** (`--propamm-repeg`, `--propamm-raydium-cpmm-pool`, `--propamm-agree-bps`): it samples three price
  sources every 2 s:
  - Jupiter, with exponential back-off on HTTP 429;
  - DexScreener;
  - the Raydium CPMM pool's vault balances, read on-chain net of accrued fees.

  Each source's value is the median of its last 3 fresh samples. A mid is confirmed when 2 of the 3 agree within
  250 bps. When a confirmed mid calls for a re-peg (checked locally with the on-chain planner), the keeper sends
  `[UpdateMicroprice(mid), Repeg]` in one transaction, and logs a WARN when the band or budget blocks it.
- **CLI** (`dauntless propamm ...`):
  - `status` shows the v2 fields, the anchor, the budget and the breaker state;
  - new `set-repeg-params`, `reset-anchor` (re-submits the current parameters, re-anchoring at the live spot
    without moving reserves), `set-keeper` and `repeg`;
  - `recenter --virtual-quote-offset` and `--dex-mid-dexscreener`.
- **`/swap`**: decodes v2 pools and shows a notice when the oracle gap is past 900 bps. It disables the blocked
  direction and leaves the other direction open.

## Gen #0002

Trained by `python/forge/train_propamm_bitnet.py --gap-regimes --seed 2`. In 45% of episodes the oracle leads
the pool by 1-8.8% on either side, decaying as re-pegs land. Exact detector units on the oracle-gap thermometer
(block C) stack an adverse-gap surge on the surge logit, sized so that the neural fee at each thermometer level
covers the top of that level plus 15 bps.

Held-out acceptance (brain in the loop):
- 100% of gap-favoured fills at 100-485 bps gaps priced at or above `min(gap + 15, 500)`;
- 85% of opposite-side fills against a gap of 100 bps or more at 40 bps or less;
- no-gap class bands: calm 88%, directional 94%, burst 100%.

Python and Rust agree bit for bit on fresh vectors generated from the Gen #0002 weights.

## Verification

- `unbound-common` unit tests, the LiteSVM suite and the 50-swap exact-delta parity fuzz. The fuzz covers gap
  fees, `>900 bps` directional rejections, `virtual_quote_offset > 0`, and re-peg cooldown, band and budget.
- Python parity, plus vitest for the TypeScript mirror.
- `scripts/propamm_validator_drill.sh`: v1 binary deployed on a local validator, then v1 pools exercised; then an
  in-place upgrade (pool bytes identical, dumped program hash equals the build), the v2 checks above on both a
  WSOL and a USDC pool, and the Gen #0002 rotation.
- `.so` OpSec string scan; reproducible `./scripts/build_all_sbf.sh` (cargo-build-sbf 4.6.0).

## Rollback

`deploy/propamm/v1_6c866713.so` is the previous program binary (sha256 `6c866713…bbb`, rebuilt from source).
Before redeploying it, recenter every pool to `virtual_quote_offset = 0`. v1 ignores the tail fields and would
otherwise price on real quote reserves only.
