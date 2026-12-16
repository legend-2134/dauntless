#!/usr/bin/env python3
"""
DAUNTLESS-PROPAMM 24 h markout evolution: grade fills, propose a mutated brain, gate it on a
7-day walk-forward replay, and on pass write a signed standby bundle for the 100-slot rotation.

Input is the node keeper's SQLite table `propamm_fills` (schema below, used verbatim).

Conventions (see `grade_fill`):
- fill price = the fee-exclusive average execution price, quote raw units per base raw unit
  (user buy: (in * (1 - fee)) / out; user sell: out / (in * (1 - fee)));
- adverse_markout_bps > 0 means the mid moved against the pool after the fill: for a user buy
  (pool sells base) the mark is above the fill price, for a user sell the mark is below it;
- edge_bps = fee_bps - adverse_markout_bps.

Walk-forward replay: fills are replayed per pool on a reconstructed pool state (re-centred to the
recorded pre-trade spot, oracle fresh at that spot) with the incumbent driving the path. Both
brains price every fill on the same state. Simulated pool PnL per fill, in quote raw units:
`survival * notional * (0.7 * fee_bps - adverse_bps) / 10_000` (0.7 = the retained share after
the 30% burn). `survival` is 1 when the brain's fee is at or below the recorded fee, or when the
fill was informed (its adverse markout exceeds the brain's fee); otherwise
`exp(-(fee - recorded_fee) / elasticity_bps)`, so fee increases on uninformed flow lose volume.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")  # shared box
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

import propamm_core as pc  # noqa: E402
import propamm_crypto as crypto  # noqa: E402
from x_firewall_checks import check_post  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_INCUMBENT = HERE / "artifacts" / "gen0001_propamm_weights.bin"
DEFAULT_ARK_URL = "http://127.0.0.1:8081/v1/chat/completions"

SCHEMA = """CREATE TABLE IF NOT EXISTS propamm_fills(
  signature TEXT PRIMARY KEY,
  slot INTEGER,
  ts_ms INTEGER,
  pool TEXT,
  signer TEXT,
  quote_to_base INTEGER,
  in_amount TEXT,
  out_amount TEXT,
  fee_bps INTEGER,
  spot_q64_pre TEXT,
  mark_2s_q64 TEXT,
  mark_10s_q64 TEXT,
  mark_60s_q64 TEXT,
  generation INTEGER
)"""

HORIZONS = (2, 10, 60)
CLASSES = ("calm", "directional", "burst")
DAY_MS = 86_400_000
ROUND_TRIP_WINDOW_MS = 60_000
ROUND_TRIP_LIMIT = 0.30
RETAINED_SHARE = 1.0 - pc.BURN_SHARE_BPS / pc.BPS  # 0.7
Q64 = float(1 << 64)


# ---------------------------------------------------------------------------
# Fills
# ---------------------------------------------------------------------------


@dataclass
class Fill:
    signature: str
    slot: int
    ts_ms: int
    pool: str
    signer: str
    quote_to_base: bool
    in_amount: int
    out_amount: int
    fee_bps: int
    spot_q64_pre: int
    marks: Dict[int, Optional[int]]
    generation: int
    # derived
    cls: str = "calm"
    round_trip: bool = False
    fill_price: float = 0.0
    notional: float = 0.0
    adverse: Dict[int, Optional[float]] = field(default_factory=dict)


def init_db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.execute(SCHEMA)
    return con


def load_fills(path: Path) -> List[Fill]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT signature, slot, ts_ms, pool, signer, quote_to_base, in_amount, out_amount, fee_bps, "
        "spot_q64_pre, mark_2s_q64, mark_10s_q64, mark_60s_q64, generation FROM propamm_fills"
    ).fetchall()
    con.close()
    out = []
    for r in rows:
        marks = {h: (int(v) if v not in (None, "") else None) for h, v in zip(HORIZONS, r[10:13])}
        out.append(Fill(
            signature=r[0], slot=int(r[1]), ts_ms=int(r[2]), pool=r[3], signer=r[4],
            quote_to_base=bool(r[5]), in_amount=int(r[6]), out_amount=int(r[7]), fee_bps=int(r[8]),
            spot_q64_pre=int(r[9]), marks=marks, generation=int(r[13] or 0),
        ))
    out.sort(key=lambda f: (f.ts_ms, f.slot, f.signature))
    return out


def grade_fill(f: Fill) -> None:
    """Fills `fill_price`, `notional` (quote raw units) and `adverse[h]` (bps, None if unmarked)."""
    keep = (pc.BPS - f.fee_bps) / pc.BPS
    if f.quote_to_base:
        price = f.in_amount * keep / max(1, f.out_amount)
        f.notional = float(f.in_amount)
    else:
        price = f.out_amount / max(1e-9, f.in_amount * keep)
        f.notional = float(f.out_amount)
    f.fill_price = price
    for h in HORIZONS:
        m = f.marks.get(h)
        if m is None or price <= 0:
            f.adverse[h] = None
            continue
        rel = (m / Q64) / price - 1.0
        f.adverse[h] = rel * 1e4 if f.quote_to_base else -rel * 1e4


def classify(fills: List[Fill]) -> None:
    """burst = shares its slot with the previous fill of the pool; directional = 4th or later
    same-direction fill in a row; calm = everything else. Same definitions as the trainer."""
    by_pool: Dict[str, List[Fill]] = {}
    for f in fills:
        by_pool.setdefault(f.pool, []).append(f)
    for fs in by_pool.values():
        fs.sort(key=lambda f: (f.slot, f.ts_ms, f.signature))
        prev: Optional[Fill] = None
        streak = 0
        for f in fs:
            same_slot = prev is not None and prev.slot == f.slot
            if prev is not None and prev.quote_to_base == f.quote_to_base:
                aligned = streak
            else:
                aligned = 0
            if same_slot:
                f.cls = "burst"
            elif aligned >= 3:
                f.cls = "directional"
            else:
                f.cls = "calm"
            streak = aligned + 1
            prev = f


def mark_round_trips(fills: List[Fill]) -> None:
    """A fill is round-trip flow when the same signer has a fill in the opposite direction on the
    same pool within 60 s (before or after it). Both legs count."""
    groups: Dict[Tuple[str, str], List[Fill]] = {}
    for f in fills:
        groups.setdefault((f.pool, f.signer), []).append(f)
    for fs in groups.values():
        fs.sort(key=lambda f: f.ts_ms)
        for side in (True, False):
            opp = [g.ts_ms for g in fs if g.quote_to_base != side]
            if not opp:
                continue
            for f in fs:
                if f.quote_to_base != side:
                    continue
                i = bisect.bisect_left(opp, f.ts_ms - ROUND_TRIP_WINDOW_MS)
                if i < len(opp) and opp[i] <= f.ts_ms + ROUND_TRIP_WINDOW_MS:
                    f.round_trip = True


def round_trip_share(fills: Sequence[Fill]) -> float:
    total = sum(f.notional for f in fills)
    if total <= 0:
        return 0.0
    return sum(f.notional for f in fills if f.round_trip) / total


def markout_summary(fills: Sequence[Fill]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for cls in CLASSES:
        fs = [f for f in fills if f.cls == cls]
        row: Dict[str, object] = {"n": len(fs)}
        if fs:
            row["mean_fee_bps"] = round(float(np.mean([f.fee_bps for f in fs])), 2)
            row["volume_quote"] = round(float(sum(f.notional for f in fs)), 1)
        for h in HORIZONS:
            adv = [f.adverse[h] for f in fs if f.adverse.get(h) is not None]
            if adv:
                edges = [f.fee_bps - f.adverse[h] for f in fs if f.adverse.get(h) is not None]  # type: ignore[operator]
                row[f"{h}s"] = {
                    "n": len(adv),
                    "adverse_bps_mean": round(float(np.mean(adv)), 2),
                    "adverse_bps_median": round(float(np.median(adv)), 2),
                    "edge_bps_mean": round(float(np.mean(edges)), 2),
                }
        out[cls] = row
    return out


def pnl_horizon(f: Fill, pref: int) -> Optional[float]:
    for h in (pref, 10, 2, 60):
        v = f.adverse.get(h)
        if v is not None:
            return v
    return None


# ---------------------------------------------------------------------------
# Synthetic fills (tests, drills)
# ---------------------------------------------------------------------------


def _rand_key(rng: np.random.Generator, n: int = 32) -> str:
    return crypto.b58encode(bytes(rng.integers(0, 256, size=n, dtype=np.uint8).tolist()))


def synthetic_fills(n: int, seed: int = 7, weights: Optional[bytes] = None, roundtrip_share: float = 0.0,
                    days: int = 7, active_days: Optional[Sequence[int]] = None,
                    end_ts_ms: int = 1_797_000_000_000, generation: int = 1) -> List[dict]:
    """Rolls a reference pool forward with the exact core and `weights` (gen0001 by default),
    then draws marks per class: calm flow is uninformed, one-sided runs are informed, same-slot
    bursts carry the largest adverse moves. `roundtrip_share` adds wash pairs (one signer buying
    and selling back within 5-50 s) until roughly that share of volume is round-trip.
    `active_days` (0 = oldest) restricts which days get fills."""
    rng = np.random.default_rng(seed)
    if weights is None:
        weights = DEFAULT_INCUMBENT.read_bytes()
    pool_key = _rand_key(rng)
    pool = pc.default_pool(9)
    slot = 300_000_000
    start_ts = end_ts_ms - days * DAY_MS
    days_list = list(active_days) if active_days is not None else list(range(days))
    retail = [_rand_key(rng) for _ in range(400)]
    whales = [_rand_key(rng) for _ in range(6)]
    bots = [_rand_key(rng) for _ in range(3)]
    adverse_mu = {"calm": (0.5, 1.0, 1.5), "directional": (25.0, 55.0, 90.0), "burst": (90.0, 160.0, 220.0)}
    adverse_sd = {"calm": (3.0, 4.0, 6.0), "directional": (15.0, 25.0, 35.0), "burst": (40.0, 60.0, 80.0)}
    rows: List[dict] = []
    per_day = max(1, n // len(days_list))
    for day in days_list:
        ts = start_ts + day * DAY_MS + int(rng.integers(0, 3_600_000))
        made = 0
        while made < per_day and len(rows) < n:
            kind = rng.random()
            if kind < 0.6:
                episode = [("calm", bool(rng.random() < 0.5), retail[int(rng.integers(len(retail)))],
                            float(np.exp(rng.uniform(np.log(0.5), np.log(25.0)))), int(rng.integers(1, 12)))
                           for _ in range(int(rng.integers(3, 10)))]
            elif kind < 0.85:
                buy = bool(rng.random() < 0.5)
                who = whales[int(rng.integers(len(whales)))]
                episode = [("dir", buy, who, float(np.exp(rng.uniform(np.log(5.0), np.log(40.0)))), int(rng.integers(1, 4)))
                           for _ in range(int(rng.integers(5, 14)))]
            else:
                buy = bool(rng.random() < 0.5)
                bot = bots[int(rng.integers(len(bots)))]
                episode = [("burst", buy, retail[int(rng.integers(len(retail)))], float(np.exp(rng.uniform(np.log(10.0), np.log(60.0)))),
                            int(rng.integers(1, 6)))]
                episode += [("burst", buy, bot if rng.random() < 0.3 else retail[int(rng.integers(len(retail)))],
                             float(np.exp(rng.uniform(np.log(10.0), np.log(60.0)))), 0)
                            for _ in range(int(rng.integers(1, 4)))]
            for _, buy, signer, size, gap in episode:
                if made >= per_day or len(rows) >= n:
                    break
                slot += gap
                ts += gap * 400 + int(rng.integers(0, 300))
                pool.set_oracle_price(pool.spot_q64())
                pool.oracle_updated_slot = slot
                spot_pre = pool.spot_q64()
                real_in = pool.reserve_quote if buy else pool.reserve_base
                amt = max(1, int(real_in * size / 1e4))
                try:
                    q = pc.simulate_exact_in(pool, weights, slot, amt, buy)
                except pc.PropError:
                    continue
                # Mean-revert reserves towards the anchor so the walk stays near the start price.
                if abs(pool.reserve_base - pool.inventory_anchor_base) > pool.inventory_anchor_base // 10:
                    pool.reserve_base = (pool.reserve_base + pool.inventory_anchor_base) // 2
                    pool.reserve_quote = pc.default_pool(9).reserve_quote
                rows.append(_row(rng, pool_key, signer, slot, ts, buy, amt, q.out_amount, q.fee_bps, spot_pre,
                                 generation, adverse_mu, adverse_sd, kind_of(gap, episode)))
                made += 1
    # Wash round-trips.
    if roundtrip_share > 0:
        total = sum(_notional(r) for r in rows)
        washed = 0.0
        washer = _rand_key(rng)
        while total > 0 and washed / (total + washed) < roundtrip_share:
            base = rows[int(rng.integers(len(rows)))]
            spot = int(base["spot_q64_pre"])
            q_in = max(1, int(5_000_000_000 * float(np.exp(rng.uniform(np.log(0.2), np.log(2.0))))))
            out_base = int(q_in * 0.999 * Q64 / spot)
            ts0 = int(base["ts_ms"]) + 1
            back_ts = ts0 + int(rng.integers(5_000, 50_000))
            for leg, (buy, t, i_amt, o_amt) in enumerate(((True, ts0, q_in, out_base), (False, back_ts, out_base, int(q_in * 0.998)))):
                r = _row(rng, pool_key, washer, int(base["slot"]) + 1 + leg * 100, t, buy, i_amt, o_amt, 11, spot,
                         generation, adverse_mu, adverse_sd, "calm")
                rows.append(r)
                washed += _notional(r)
    return rows


def kind_of(gap: int, episode) -> str:
    return "burst" if gap == 0 else ("directional" if episode[0][0] == "dir" else "calm")


def _notional(r: dict) -> float:
    return float(r["in_amount"]) if r["quote_to_base"] else float(r["out_amount"])


def _row(rng, pool_key, signer, slot, ts, buy, in_amt, out_amt, fee_bps, spot_pre, generation, mu, sd, cls) -> dict:
    keep = (pc.BPS - fee_bps) / pc.BPS
    price = (in_amt * keep / max(1, out_amt)) if buy else (out_amt / max(1e-9, in_amt * keep))
    marks = []
    for hi in range(3):
        adv = float(rng.normal(mu[cls][hi], sd[cls][hi]))
        rel = adv / 1e4 if buy else -adv / 1e4
        marks.append(str(int(price * (1 + rel) * Q64)))
    return {
        "signature": crypto.b58encode(bytes(rng.integers(0, 256, size=64, dtype=np.uint8).tolist())),
        "slot": int(slot), "ts_ms": int(ts), "pool": pool_key, "signer": signer, "quote_to_base": int(buy),
        "in_amount": str(in_amt), "out_amount": str(out_amt), "fee_bps": int(fee_bps),
        "spot_q64_pre": str(spot_pre), "mark_2s_q64": marks[0], "mark_10s_q64": marks[1],
        "mark_60s_q64": marks[2], "generation": int(generation),
    }


def write_fills(path: Path, rows: Sequence[dict]) -> None:
    con = init_db(path)
    con.executemany(
        "INSERT OR REPLACE INTO propamm_fills VALUES (:signature, :slot, :ts_ms, :pool, :signer, :quote_to_base, "
        ":in_amount, :out_amount, :fee_bps, :spot_q64_pre, :mark_2s_q64, :mark_10s_q64, :mark_60s_q64, :generation)",
        list(rows),
    )
    con.commit()
    con.close()


# ---------------------------------------------------------------------------
# Brain surgery
# ---------------------------------------------------------------------------


@dataclass
class L3:
    w: np.ndarray  # (8, 256) int8
    s: np.ndarray  # (8,) int64
    b: np.ndarray  # (8,) int64


def read_l3(blob: bytes) -> L3:
    ev = pc.BitnetEval(blob)
    return L3(ev.w3.astype(np.int8).copy(), ev.s3.copy(), ev.b3.copy())


def write_l3(blob: bytes, l3: L3) -> bytes:
    out = bytearray(blob)
    for k in range(pc.OUT_DIM):
        pos = [0] * 4
        neg = [0] * 4
        for c in range(pc.H2_DIM):
            v = int(l3.w[k, c])
            if v > 0:
                pos[c >> 6] |= 1 << (c & 63)
            elif v < 0:
                neg[c >> 6] |= 1 << (c & 63)
        base = pc.L3_WEIGHTS_OFFSET + k * 64
        struct.pack_into("<4Q", out, base, *pos)
        struct.pack_into("<4Q", out, base + 32, *neg)
        struct.pack_into("<i", out, pc.L3_SCALES_OFFSET + k * 4, int(np.clip(l3.s[k], pc.I32_MIN, pc.I32_MAX)))
        struct.pack_into("<i", out, pc.L3_BIASES_OFFSET + k * 4, int(np.clip(l3.b[k], pc.I32_MIN, pc.I32_MAX)))
    return bytes(out)


def fee_logit(bps: float) -> float:
    return (bps - pc.MIN_FEE_BPS) / (pc.MAX_BASE_FEE_BPS - pc.MIN_FEE_BPS) * 4096 - 2048


@dataclass
class Steer:
    band: str  # calm | directional | burst
    move: str  # up | down
    bps: int
    source: str  # ark | fallback


def apply_steer(blob: bytes, steer: Steer, acc_medians: Dict[Tuple[int, str], float], factor: float = 1.0) -> bytes:
    """Moves one fee band by `steer.bps * factor` while holding the other band of the same logit.

    Fee logits [0]/[1] are `s * acc + b`; with the median accumulators of calm and directional
    fills (from the replay), calm moves by re-solving (s, b) with the directional point held,
    and vice versa. Burst moves shift the surge biases [2]/[3]."""
    l3 = read_l3(blob)
    delta_bps = steer.bps * factor * (1 if steer.move == "up" else -1)
    d_logit = delta_bps / (pc.MAX_BASE_FEE_BPS - pc.MIN_FEE_BPS) * 4096
    if steer.band == "burst":
        d_surge = delta_bps / pc.MAX_SURGE_BPS * 4096
        for k in (2, 3):
            l3.b[k] += int(round(d_surge))
        return write_l3(blob, l3)
    for k in (0, 1):
        a_c = acc_medians.get((k, "calm"))
        a_d = acc_medians.get((k, "directional"))
        s, b = float(l3.s[k]), float(l3.b[k])
        if a_c is None or a_d is None or abs(a_d - a_c) < 1:
            l3.b[k] += int(round(d_logit))
            continue
        y_c, y_d = s * a_c + b, s * a_d + b
        if steer.band == "calm":
            y_c += d_logit
        else:
            y_d += d_logit
        s2 = max(1, int(round((y_d - y_c) / (a_d - a_c))))
        # The integer scale takes the rounding on the directional point; the calm point (the
        # narrow band) is always placed exactly.
        b2 = y_c - s2 * a_c
        l3.s[k], l3.b[k] = s2, int(round(b2))
    return write_l3(blob, l3)


def jitter(blob: bytes, rng: np.random.Generator, flip_frac: float, bias_jitter: int) -> bytes:
    """Flips a small fraction of L3 ternary weights (slope/telemetry rows only, so fee bands keep
    their calibration) and jitters the fee and surge biases."""
    l3 = read_l3(blob)
    rows = np.arange(4, 8)
    for k in rows:
        flips = rng.random(pc.H2_DIM) < flip_frac
        for c in np.nonzero(flips)[0]:
            choices = [v for v in (-1, 0, 1) if v != int(l3.w[k, c])]
            l3.w[k, c] = choices[int(rng.integers(len(choices)))]
    for k in (0, 1, 2, 3):
        l3.b[k] += int(rng.integers(-bias_jitter, bias_jitter + 1))
    return write_l3(blob, l3)


# ---------------------------------------------------------------------------
# Walk-forward replay
# ---------------------------------------------------------------------------


@dataclass
class ReplayPoint:
    fill: Fill
    pool: pc.PoolState
    pre: pc.PreTrade
    features: List[int]


def build_replay(fills: Sequence[Fill], incumbent: bytes) -> Tuple[List[ReplayPoint], int]:
    """Reconstructs each pool along the recorded flow (incumbent drives the state). Returns the
    replay points and the number of fills that could not be replayed (clip / ceiling)."""
    pools: Dict[str, pc.PoolState] = {}
    points: List[ReplayPoint] = []
    skipped = 0
    for f in sorted(fills, key=lambda f: (f.pool, f.slot, f.ts_ms, f.signature)):
        pool = pools.get(f.pool)
        if pool is None:
            pool = pc.default_pool(9)
            pools[f.pool] = pool
        # Re-centre on the recorded pre-trade spot; oracle fresh at that spot.
        eff_base = pool.effective_base()
        rq = max(1, (f.spot_q64_pre * eff_base) >> 64)
        if rq > pc.U64_MAX or rq >= pc.MAX_EFFECTIVE_RESERVE:
            skipped += 1
            continue
        pool.reserve_quote = rq
        pool.set_oracle_price(pool.spot_q64())
        pool.oracle_updated_slot = f.slot
        try:
            pc.precheck(pool, f.in_amount, f.quote_to_base)
            feats, pre = pc.build_features(pool, f.slot, f.in_amount, f.quote_to_base)
            snap = pool.clone()
            q = pc.price_with_logits(pool, pc.bitnet_for(incumbent)(feats), pre, f.in_amount, f.quote_to_base)
            pc.apply_swap(pool, f.slot, q)
        except pc.PropError:
            skipped += 1
            continue
        points.append(ReplayPoint(f, snap, pre, feats))
    return points, skipped


def price_points(points: Sequence[ReplayPoint], blob: bytes) -> np.ndarray:
    """Final fee_bps the brain would charge at each replay point (exact core; -1 on error)."""
    if not points:
        return np.zeros(0)
    logits = pc.bitnet_for(blob).batch(np.asarray([p.features for p in points], dtype=np.int32))
    out = np.zeros(len(points))
    for i, p in enumerate(points):
        try:
            q = pc.price_with_logits(p.pool, [int(v) for v in logits[i]], p.pre, p.fill.in_amount, p.fill.quote_to_base)
            out[i] = q.fee_bps
        except pc.PropError:
            out[i] = -1
    return out


def simulated_pnl(points: Sequence[ReplayPoint], fees: np.ndarray, horizon: int, elasticity_bps: float) -> np.ndarray:
    pnl = np.zeros(len(points))
    for i, p in enumerate(points):
        f = p.fill
        fee = fees[i]
        adv = pnl_horizon(f, horizon)
        if fee < 0 or adv is None:
            continue
        if fee <= f.fee_bps or adv >= fee:
            surv = 1.0
        else:
            surv = math.exp(-(fee - f.fee_bps) / elasticity_bps)
        pnl[i] = surv * f.notional * (RETAINED_SHARE * fee - adv) / pc.BPS
    return pnl


@dataclass
class GateResult:
    total_incumbent: float
    total_candidate: float
    day_deltas: List[float]
    days_improved: int
    walk_forward_pass: bool
    round_trip_share: float
    round_trip_pass: bool

    @property
    def passed(self) -> bool:
        return self.walk_forward_pass and self.round_trip_pass

    def as_dict(self) -> dict:
        return {
            "walk_forward": {
                "incumbent_pnl_quote": round(self.total_incumbent, 1),
                "candidate_pnl_quote": round(self.total_candidate, 1),
                "delta_pnl_quote": round(self.total_candidate - self.total_incumbent, 1),
                "day_deltas_quote": [round(d, 1) for d in self.day_deltas],
                "days_improved": self.days_improved,
                "pass": self.walk_forward_pass,
            },
            "round_trip": {"share": round(self.round_trip_share, 4), "limit": ROUND_TRIP_LIMIT, "pass": self.round_trip_pass},
            "pass": self.passed,
        }


def walk_forward(points: Sequence[ReplayPoint], inc_fees: np.ndarray, cand_fees: np.ndarray, end_ts: int,
                 days: int, horizon: int, elasticity_bps: float, rt_share: float) -> GateResult:
    pi = simulated_pnl(points, inc_fees, horizon, elasticity_bps)
    pcand = simulated_pnl(points, cand_fees, horizon, elasticity_bps)
    start = end_ts - days * DAY_MS
    deltas = [0.0] * days
    for i, p in enumerate(points):
        d = int((p.fill.ts_ms - start) // DAY_MS)
        d = min(max(d, 0), days - 1)
        deltas[d] += pcand[i] - pi[i]
    improved = sum(1 for d in deltas if d > 0)
    total_i, total_c = float(pi.sum()), float(pcand.sum())
    wf = total_c > total_i and improved >= 4
    return GateResult(total_i, total_c, deltas, improved, wf, rt_share, rt_share < ROUND_TRIP_LIMIT)


# ---------------------------------------------------------------------------
# ARK steering
# ---------------------------------------------------------------------------


LAST_ARK_STATUS: Optional[int] = None


def ark_request(url: str, summary: dict, timeout: float = 8.0) -> str:
    """One chat completion against ARK #0001 (llama-server). Returns the reply text."""
    prompt = (
        "You tune the fee bands of an on-chain market maker. Classes: calm (retail), directional "
        "(one-sided runs), burst (same-slot sandwiches and sweeps). edge_bps = fee - adverse markout; "
        "negative edge means the pool is underpaid. Markout summary (bps):\n"
        + json.dumps(summary, separators=(",", ":"))
        + '\nReply with JSON only: {"band": "calm|directional|burst", "move": "up|down", "bps": 1-40}'
    )
    body = {
        "model": "ark-0001",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 80,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    global LAST_ARK_STATUS
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        LAST_ARK_STATUS = resp.status
        doc = json.loads(resp.read().decode("utf-8", "replace"))
    return str(doc["choices"][0]["message"]["content"])


def parse_steer(text: str) -> Optional[Steer]:
    m = re.search(r"\{[^{}]*\}", text or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    band, move, bps = d.get("band"), d.get("move"), d.get("bps")
    if band not in CLASSES or move not in ("up", "down"):
        return None
    try:
        bps = int(bps)
    except (TypeError, ValueError):
        return None
    if not 1 <= bps <= 40:
        return None
    return Steer(band, move, bps, "ark")


def fallback_steer(fills: Sequence[Fill], horizon: int, elasticity_bps: float) -> Steer:
    """Deterministic: try +-step on each band against the recorded fills with the same PnL model
    as the gate (no brain needed) and pick the best move."""
    best: Optional[Tuple[float, Steer]] = None
    for band in CLASSES:
        fs = [f for f in fills if f.cls == band and pnl_horizon(f, horizon) is not None]
        if not fs:
            continue
        step = {"calm": 2, "directional": 15, "burst": 30}[band]
        for move in ("up", "down"):
            delta = step if move == "up" else -step
            gain = 0.0
            for f in fs:
                adv = pnl_horizon(f, horizon)
                assert adv is not None
                fee = max(pc.MIN_FEE_BPS, f.fee_bps + delta)
                surv = 1.0 if (fee <= f.fee_bps or adv >= fee) else math.exp(-(fee - f.fee_bps) / elasticity_bps)
                gain += surv * f.notional * (RETAINED_SHARE * fee - adv) / pc.BPS
                gain -= f.notional * (RETAINED_SHARE * f.fee_bps - adv) / pc.BPS
            if best is None or gain > best[0]:
                best = (gain, Steer(band, move, step, "fallback"))
    return best[1] if best else Steer("calm", "up", 1, "fallback")


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


def read_seed(path: Path) -> bytes:
    raw = path.read_bytes()
    if len(raw) == 32:
        return raw
    txt = raw.decode("ascii", "ignore").strip()
    if re.fullmatch(r"[0-9a-fA-F]{64}", txt):
        return bytes.fromhex(txt)
    raise SystemExit(f"--signer-seed must hold a raw 32-byte seed (or 64 hex chars), got {len(raw)} bytes")


def write_bundle(out_dir: Path, blob: bytes, *, generation: int, program_id: str, pool: str, standby_slot: int,
                 rotation_nonce: int, seed: bytes) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(blob).digest()
    msg = pc.rotation_message(crypto.b58decode32(program_id), crypto.b58decode32(pool), standby_slot, generation,
                              sha, rotation_nonce)
    sig = crypto.sign(seed, msg)
    pub = crypto.public_key(seed)
    assert crypto.verify(pub, msg, sig)
    (out_dir / "weights.bin").write_bytes(blob)
    chunks = []
    for i, c in enumerate(pc.brain_chunks(blob)):
        name = f"chunk_{i:02d}.bin"
        (out_dir / name).write_bytes(c)
        chunks.append({"index": i, "file": name, "sha256": hashlib.sha256(c).hexdigest()})
    manifest = {
        "generation": generation,
        "weights_sha256": sha.hex(),
        "program_id": program_id,
        "pool": pool,
        "standby_slot": standby_slot,
        "rotation_nonce": rotation_nonce,
        "rotation_message_hex": msg.hex(),
        "signature_hex": sig.hex(),
        "signer_pubkey": crypto.b58encode(pub),
        "chunks": chunks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def band_medians(points: Sequence[ReplayPoint], fees: np.ndarray) -> Dict[str, float]:
    out = {}
    for cls in CLASSES:
        v = [fees[i] for i, p in enumerate(points) if p.fill.cls == cls and fees[i] >= 0]
        if v:
            out[cls] = float(np.median(v))
    return out


def autopsy_text(generation: int, steer: Steer, summary: dict, gate: GateResult, inc_med: Dict[str, float],
                 cand_med: Dict[str, float], sha_hex: str, horizon: int) -> str:
    names = {"calm": "calm retail", "directional": "one-sided runs", "burst": "same-slot bursts"}

    def fee_line(meds: Dict[str, float]) -> str:
        return ", ".join(f"{names[c]} {meds[c]:.0f} bps" for c in CLASSES if c in meds)

    edges = []
    for c in CLASSES:
        row = summary.get(c, {}).get(f"{horizon}s")
        if row:
            edges.append(f"{names[c]} {row['edge_bps_mean']:+.1f} bps")
    lines = [
        f"PROPAMM brain generation {generation} is staged on the standby slot.",
        (f"It moves the {names[steer.band]} fee band {steer.move}: median quoted fee "
         f"{inc_med.get(steer.band, 0):.0f} bps before, {cand_med.get(steer.band, 0):.0f} bps after."),
        f"All bands on the replay, before: {fee_line(inc_med)}. After: {fee_line(cand_med)}.",
    ]
    if edges:
        lines.append(f"Average {horizon} s markout edge over the last 7 days under the current brain: {', '.join(edges)}.")
    lines.append(
        f"In a day by day replay of those 7 days the new brain kept {gate.total_candidate - gate.total_incumbent:,.0f} "
        f"more quote units for the pool and came out ahead on {gate.days_improved} of 7 days."
    )
    lines.append(
        f"Activation waits out the {pc.ROTATION_TIMELOCK_SLOTS}-slot timelock, so the weights can be checked "
        f"against sha256 {sha_hex[:16]} before they go live. $DAUNTLESS"
    )
    text = "\n".join(lines) + "\n"
    return text


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


ArkFn = Callable[[dict], str]


def run(args: argparse.Namespace, ark_fn: Optional[ArkFn] = None, log: Callable[[str], None] = print) -> int:
    """Returns 0 on promotion, 2 when the round-trip gate refuses, 3 when the walk-forward gate refuses."""
    fills_all = load_fills(args.db)
    if not fills_all:
        log("[evolve] no fills")
        return 3
    end_ts = max(f.ts_ms for f in fills_all)
    start_ts = end_ts - args.days * DAY_MS
    fills = [f for f in fills_all if f.ts_ms > start_ts]
    for f in fills:
        grade_fill(f)
    classify(fills)
    mark_round_trips(fills)
    rt = round_trip_share(fills)
    summary = markout_summary(fills)
    log(f"[evolve] {len(fills)} fills in the last {args.days} days ({len(fills_all)} in db)")
    for cls in CLASSES:
        row = summary[cls]
        parts = [f"n={row['n']}"]
        for h in HORIZONS:
            if f"{h}s" in row:
                parts.append(f"{h}s adverse={row[f'{h}s']['adverse_bps_mean']:+.1f} edge={row[f'{h}s']['edge_bps_mean']:+.1f}")
        log(f"  {cls:12s} " + " | ".join(parts))
    log(f"[gate] round-trip share {rt:.3f} (limit < {ROUND_TRIP_LIMIT:.2f}): {'PASS' if rt < ROUND_TRIP_LIMIT else 'FAIL'}")
    if rt >= ROUND_TRIP_LIMIT:
        log("[evolve] REFUSE: round-trip flow at or above 30% of volume; data treated as gamed, no promotion")
        return 2

    incumbent = Path(args.incumbent).read_bytes()
    if len(incumbent) != pc.WEIGHTS_BLOB_SIZE:
        raise SystemExit(f"incumbent must be {pc.WEIGHTS_BLOB_SIZE} bytes")
    points, skipped = build_replay(fills, incumbent)
    log(f"[replay] {len(points)} fills replayed, {skipped} skipped")
    inc_fees = price_points(points, incumbent)

    # Median fee-logit accumulators of the incumbent per band (for band surgery).
    ev = pc.bitnet_for(incumbent)
    acc_medians: Dict[Tuple[int, str], float] = {}
    if points:
        _, h2 = ev.hidden(np.asarray([p.features for p in points], dtype=np.int32))
        acc = h2 @ ev.w3.T
        for k, buy in ((0, True), (1, False)):
            for cls in ("calm", "directional"):
                sel = [i for i, p in enumerate(points) if p.fill.cls == cls and p.fill.quote_to_base == buy]
                if sel:
                    acc_medians[(k, cls)] = float(np.median(acc[sel, k]))

    # Steering: ARK suggestion if valid, deterministic fallback otherwise.
    steer: Optional[Steer] = None
    if not args.no_ark:
        try:
            reply = ark_fn(summary) if ark_fn else ark_request(args.ark_url, summary, timeout=args.ark_timeout)
            steer = parse_steer(reply)
            log(f"[ark] reply {'valid' if steer else 'not valid JSON steering; using fallback'}")
        except urllib.error.HTTPError as e:
            log(f"[ark] HTTP {e.code}; using fallback")
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError, TypeError, TimeoutError) as e:
            log(f"[ark] unreachable or malformed reply ({type(e).__name__}); using fallback")
        if LAST_ARK_STATUS is not None and ark_fn is None:
            log(f"[ark] HTTP {LAST_ARK_STATUS}")
    if steer is None:
        steer = fallback_steer(fills, args.horizon, args.elasticity_bps)
    log(f"[steer] {steer.source}: move {steer.band} {steer.move} {steer.bps} bps")

    rng = np.random.default_rng(args.seed)
    factors = [1.0, 0.5, 1.5, 1.0, 0.75, 1.25, 2.0, 0.25][: max(1, args.candidates)]
    best: Optional[Tuple[float, bytes, GateResult, np.ndarray, int]] = None
    for ci, fac in enumerate(factors):
        cand = apply_steer(incumbent, steer, acc_medians, fac * args.mutation_scale)
        if ci > 0 and args.mutation_scale > 0:
            cand = jitter(cand, rng, args.flip_frac * args.mutation_scale, int(round(12 * args.mutation_scale)))
        cand_fees = price_points(points, cand)
        g = walk_forward(points, inc_fees, cand_fees, end_ts, args.days, args.horizon, args.elasticity_bps, rt)
        log(f"[candidate {ci}] x{fac:.2f} delta={g.total_candidate - g.total_incumbent:+,.0f} quote, "
            f"days improved {g.days_improved}/{args.days} -> {'pass' if g.walk_forward_pass else 'fail'}")
        if g.walk_forward_pass and (best is None or g.total_candidate > best[0]):
            best = (g.total_candidate, cand, g, cand_fees, ci)
    if best is None:
        g0 = walk_forward(points, inc_fees, price_points(points, apply_steer(incumbent, steer, acc_medians, factors[0] * args.mutation_scale)),
                          end_ts, args.days, args.horizon, args.elasticity_bps, rt)
        log(f"[gate] walk-forward: FAIL (best effort delta {g0.total_candidate - g0.total_incumbent:+,.0f}, "
            f"days improved {g0.days_improved}/{args.days}, need total > 0 and >= 4 days)")
        log("[evolve] REFUSE: no candidate beat the incumbent on the 7-day walk-forward")
        return 3
    _, blob, gate, cand_fees, ci = best
    log(f"[gate] walk-forward: PASS (candidate {ci}, delta {gate.total_candidate - gate.total_incumbent:+,.0f} quote, "
        f"{gate.days_improved}/{args.days} days improved)")
    log(f"[gate] round-trip: PASS ({rt:.3f})")

    if args.out_dir is None:
        log("[evolve] gates passed; no --out-dir, nothing written")
        return 0
    seed = read_seed(Path(args.signer_seed))
    out_dir = Path(args.out_dir)
    manifest = write_bundle(out_dir, blob, generation=args.generation, program_id=args.program_id, pool=args.pool,
                            standby_slot=args.standby_slot, rotation_nonce=args.rotation_nonce, seed=seed)
    text = autopsy_text(args.generation, steer, summary, gate, band_medians(points, inc_fees),
                        band_medians(points, cand_fees), manifest["weights_sha256"], args.horizon)
    problems = check_post(text)
    if problems:
        raise SystemExit(f"autopsy draft failed the firewall checks: {problems}")
    (out_dir / "autopsy_draft.txt").write_text(text)
    (out_dir / "gates.json").write_text(json.dumps({"steer": steer.__dict__, "markout": summary, **gate.as_dict()}, indent=2) + "\n")
    log(f"[bundle] {out_dir} generation {args.generation} sha256={manifest['weights_sha256']} signer={manifest['signer_pubkey']}")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DAUNTLESS-PROPAMM markout evolution")
    ap.add_argument("--db", type=Path, required=True, help="SQLite file with table propamm_fills")
    ap.add_argument("--synthetic-fills", type=int, default=0, help="write N synthetic fills into --db first")
    ap.add_argument("--synthetic-roundtrip-share", type=float, default=0.0)
    ap.add_argument("--synthetic-seed", type=int, default=7)
    ap.add_argument("--synthetic-only", action="store_true", help="stop after writing synthetic fills")
    ap.add_argument("--incumbent", type=Path, default=DEFAULT_INCUMBENT)
    ap.add_argument("--generation", type=int, default=2)
    ap.add_argument("--program-id", default=None)
    ap.add_argument("--pool", default=None)
    ap.add_argument("--standby-slot", type=int, default=1)
    ap.add_argument("--rotation-nonce", type=int, default=0)
    ap.add_argument("--signer-seed", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--horizon", type=int, default=60, choices=HORIZONS)
    ap.add_argument("--elasticity-bps", type=float, default=40.0)
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--mutation-scale", type=float, default=1.0)
    ap.add_argument("--flip-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ark-url", default=DEFAULT_ARK_URL)
    ap.add_argument("--ark-timeout", type=float, default=8.0)
    ap.add_argument("--no-ark", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.out_dir is not None:
        missing = [n for n in ("program_id", "pool", "signer_seed") if getattr(args, n) is None]
        if missing:
            ap.error("--out-dir needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
    if args.standby_slot not in (0, 1):
        ap.error("--standby-slot must be 0 or 1")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.synthetic_fills:
        rows = synthetic_fills(args.synthetic_fills, seed=args.synthetic_seed, weights=Path(args.incumbent).read_bytes(),
                               roundtrip_share=args.synthetic_roundtrip_share, days=args.days)
        write_fills(args.db, rows)
        print(f"[synthetic] wrote {len(rows)} fills to {args.db}")
        if args.synthetic_only:
            return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
