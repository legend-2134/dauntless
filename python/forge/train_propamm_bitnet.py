#!/usr/bin/env python3
"""
Trains the DAUNTLESS-PROPAMM ternary brain (256 -> 512 -> 256 -> 8) on simulated market scenarios.

Scenarios are rolled forward with the exact Python core (`propamm_core`), so every feature vector
is what the program would build on chain:

- calm retail: small two-sided flow, at least one slot between fills;
- directional skew: one-sided runs (the 4th and later fills of a run are labelled directional;
  the first fills of a run are unlabelled, fills against the run are labelled `counter`);
- same-slot bursts: sandwiches (front-run, victims, back-run) and same-side sweeps; every fill
  after the first in its slot is labelled burst.

The oracle price is set to the pre-trade spot before every fill, but its age is sampled per fill
over 0..=900 slots: 70% healthy heartbeat ages (0..=600), 30% degraded (601..=900). The staleness
thermometer only resolves one boundary in 600..900 (bit 6 of block C, age >= 640), so the
"ramp toward the 250 bps stale shield" is realised as one step: ages >= 640 add a +125 bps surge
(calm ~136, directional ~250 bps), younger ages add nothing. Past `max_oracle_staleness_slots`
the program's own 250 bps floor takes over.

Model: L1/L2 are fixed sparse ternary random projections over the 128 state features (the ring
block [128, 256) is ignored by L1, so the training data does not depend on the brain that
produced the ring entries), with thresholds set from activation quantiles. L3 is fitted per
logit: ridge regression on the L2 activations, ternarised, refined by coordinate descent on the
ternary weights against a window-clamped loss, then integer scale/bias by least squares.

Calibration targets (neural fee = base + surge, which is the final fee_bps whenever the stale
floor and the FX shield do not bind): calm 8..15 bps, directional 60..220 bps, burst 300..850 bps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"  # shared box, and a reproducible artifact
os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import propamm_core as pc  # noqa: E402
from distill_reflex_bitnet import pack_reflex_weights_blob  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "artifacts" / "gen0001_propamm_weights.bin"

CLASSES = ("calm", "directional", "burst")
BANDS = {"calm": (8, 15), "directional": (60, 220), "burst": (300, 850)}
STATE_FEATURES = 128  # L1 reads features [0, 128) only

# Target neural terms per class: (base fee bps, surge bps, slope multiple, confidence logit)
TARGETS = {
    "calm": (11.5, 0.0, 1.00, 1500),
    "counter": (11.5, 0.0, 1.00, 1500),
    "directional": (125.0, 0.0, 1.20, 0),
    "burst": (70.0, 440.0, 1.35, -1500),
}
SURGE_OFF_LOGIT = -2400  # anything <= -2048 maps to zero surge

# Oracle age sampling and the stale step.
HEALTHY_AGE_MAX = 600
STALE_AGE_MAX = 900
DEGRADED_SHARE = 0.30
STALE_BIT_FEATURE = 110  # block C staleness thermometer bit 6: stale_q > 40 <=> age >= 640
STALE_STEP_AGE = 640
STALE_SURGE_BPS = 125.0

# Gen #0002: oracle-gap regimes and exact adverse-gap detectors. Block C feature 96..104 is the
# thermometer of clamp(div_bps(spot, oracle) / 8, -64, 64) * dir, which is negative exactly when the
# trade is adverse for the pool (buy below the oracle, sell above it). Bit j is -127 once the
# adverse gap reaches GAP_LEVELS_BPS[j] (q <= THERMO[j]).
GAP_FEATURES = (99, 98, 97, 96)
GAP_LEVELS_BPS = (64, 192, 320, 448)
GAP_LEVEL_UPPER_BPS = (192, 320, 448, 10_000)  # the next level; the last one saturates the surge
GAP_BASE_FEE_FLOOR_BPS = 8.0  # lowest calm base fee the surge has to stack on
GAP_SHARE = 0.45  # share of episodes run with an oracle gap


def burst_surge_scale() -> int:
    on, off = surge_to_logit(TARGETS["burst"][1]), SURGE_OFF_LOGIT
    return int(np.ceil((on - off) / (2 * N_FLAG_L2)))


def gap_copies() -> Tuple[int, ...]:
    """L2 copies per gap level so that, stacked on the surge logit [2] (scale `burst_surge_scale`),
    the neural fee at each level covers the top of that level's gap plus the 15 bps margin."""
    sc = burst_surge_scale()
    logit = float(SURGE_OFF_LOGIT)
    out = []
    for upper in GAP_LEVEL_UPPER_BPS:
        need_surge = min(float(pc.MAX_SURGE_BPS), upper + pc.FX_SHIELD_MARGIN_BPS - GAP_BASE_FEE_FLOOR_BPS)
        need_logit = surge_to_logit(need_surge) if need_surge < pc.MAX_SURGE_BPS else 2048.0
        n = max(1, int(np.ceil((need_logit - logit) / (2 * sc))))
        logit += 2 * sc * n
        out.append(n)
    return tuple(out)


# ---------------------------------------------------------------------------
# Logit <-> term helpers
# ---------------------------------------------------------------------------


def fee_to_logit(fee_bps: float) -> float:
    return (fee_bps - pc.MIN_FEE_BPS) / (pc.MAX_BASE_FEE_BPS - pc.MIN_FEE_BPS) * 4096 - 2048


def surge_to_logit(surge_bps: float) -> float:
    if surge_bps <= 0:
        return SURGE_OFF_LOGIT
    return surge_bps / pc.MAX_SURGE_BPS * 4096 - 2048


def slope_to_logit(mult: float) -> float:
    q32 = mult * (1 << 32)
    return (q32 - pc.SLOPE_MIN_Q32) / (pc.SLOPE_MAX_Q32 - pc.SLOPE_MIN_Q32) * 4096 - 2048


def target_logits(label: str, quote_to_base: bool, skew_bps: int, stale: bool = False) -> List[int]:
    """Logits that realise the class target exactly (used to drive the simulator)."""
    base, surge, slope, conf = TARGETS.get(label, TARGETS["calm"])
    if stale:
        surge = max(surge, STALE_SURGE_BPS)
    fl = int(round(fee_to_logit(base)))
    sl = int(round(slope_to_logit(slope)))
    su = int(round(surge_to_logit(surge)))
    inv = int(max(-2048, min(2048, -skew_bps)))
    return [fl, fl, su, su, sl, sl, inv, conf]


# ---------------------------------------------------------------------------
# Scenario simulation
# ---------------------------------------------------------------------------


@dataclass
class Sample:
    features: List[int]
    quote_to_base: bool
    label: str  # calm | directional | burst | counter | lead | transition
    kind: str  # burst subtype: sandwich | sweep | ''
    skew_bps: int
    neural_fee_bps: int = 0
    fee_bps: int = 0
    flags: int = 0
    oracle_age: int = 0
    oracle_div_bps: int = 0  # div_bps(spot, oracle) as the brain saw it (0 with no oracle)


LogitFn = Callable[[List[int], "pc.PreTrade", str, bool], List[int]]


class Sim:
    def __init__(self, rng: np.random.Generator, logit_fn: Optional[Callable[[List[int]], List[int]]] = None):
        self.rng = rng
        self.logit_fn = logit_fn
        self.gap_bps = 0.0  # oracle vs spot, + = oracle above the pool (gap regimes only)
        self.gap_decay = 1.0
        qd = 9 if rng.random() < 0.6 else 6
        scale = float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))
        num = int(scale * 1000)
        self.pool = pc.default_pool(qd, num, 1000)
        self.slot = int(rng.integers(10_000, 5_000_000))
        self.held_base = 0
        self.samples: List[Sample] = []

    def sample_age(self) -> int:
        if self.rng.random() < DEGRADED_SHARE:
            return int(self.rng.integers(HEALTHY_AGE_MAX + 1, STALE_AGE_MAX + 1))
        return int(self.rng.integers(0, HEALTHY_AGE_MAX + 1))

    def refresh_oracle(self) -> int:
        age = self.sample_age()
        spot = self.pool.spot_q64()
        if self.gap_bps:
            g = self.gap_bps + float(self.rng.uniform(-20, 20))
            spot = spot + int(spot * g) // 10_000
            self.gap_bps *= self.gap_decay  # the keeper re-pegs the gap away over the episode
            if abs(self.gap_bps) < 30:
                self.gap_bps = 0.0
        self.pool.set_oracle_price(spot)
        self.pool.oracle_updated_slot = max(0, self.slot - age)
        return age

    def advance(self, lo: int, hi: int) -> None:
        self.slot += int(self.rng.integers(lo, hi + 1))

    def trade(self, quote_to_base: bool, size_bps: float, label: str, kind: str = "") -> Optional["pc.SwapQuote"]:
        pool = self.pool
        age = self.refresh_oracle()
        real_in = pool.reserve_quote if quote_to_base else pool.reserve_base
        amount = max(1, int(real_in * size_bps / 10_000))
        try:
            pc.precheck(pool, amount, quote_to_base)
            feats, pre = pc.build_features(pool, self.slot, amount, quote_to_base)
        except pc.PropError:
            return None
        if self.logit_fn is not None:
            logits = self.logit_fn(feats)
        else:
            tl = label if label in TARGETS else "calm"
            logits = target_logits(tl, quote_to_base, pre.skew_bps, stale=feats[STALE_BIT_FEATURE] > 0)
        try:
            q = pc.price_with_logits(pool, logits, pre, amount, quote_to_base)
            pc.apply_swap(pool, self.slot, q)
        except pc.PropError:
            return None
        div = pre.oracle_div_bps if pool.oracle_price() else 0
        adverse = (-div if quote_to_base else div)
        if label in ("calm", "warmup") and adverse >= GAP_LEVELS_BPS[0]:
            label = "adverse_gap"
        elif label == "calm" and -adverse >= 100:
            label = "favourable_gap"
        self.samples.append(Sample(feats, quote_to_base, label, kind, pre.skew_bps,
                                   q.neural_fee_bps, q.fee_bps, q.flags, age, div))
        return q

    # -- episode building blocks -------------------------------------------
    def calm_size(self) -> float:
        return float(np.exp(self.rng.uniform(np.log(0.5), np.log(25.0))))

    def calm(self, n: int, label: str = "calm") -> None:
        for _ in range(n):
            self.advance(1, 12)
            buy = bool(self.rng.random() < 0.5)
            self.trade(buy, self.calm_size(), label)

    def directional(self, n: int, buy: bool) -> None:
        run = 0
        for _ in range(n):
            self.advance(1, 4)
            if run >= 3 and self.rng.random() < 0.1:
                self.trade(not buy, self.calm_size(), "counter")
                continue
            size = float(np.exp(self.rng.uniform(np.log(5.0), np.log(60.0))))
            run += 1
            label = "directional" if self.pool.streak * (1 if buy else -1) >= 3 else "transition"
            self.trade(buy, size, label)

    def sandwich(self) -> None:
        self.advance(1, 8)
        buy = bool(self.rng.random() < 0.5)
        front = float(np.exp(self.rng.uniform(np.log(20.0), np.log(200.0))))
        q = self.trade(buy, front, "lead", "sandwich")
        for _ in range(int(self.rng.integers(1, 4))):
            self.trade(buy, float(np.exp(self.rng.uniform(np.log(5.0), np.log(60.0)))), "burst", "sandwich")
        if q is None:
            return
        # Back-run: dump what the front-run received.
        out = q.out_amount
        real_in = self.pool.reserve_base if buy else self.pool.reserve_quote
        size = out * 10_000 / max(1, real_in)
        self.trade(not buy, min(size, 990.0), "burst", "sandwich")

    def sweep(self) -> None:
        self.advance(1, 8)
        buy = bool(self.rng.random() < 0.5)
        self.trade(buy, float(np.exp(self.rng.uniform(np.log(10.0), np.log(100.0)))), "lead", "sweep")
        for _ in range(int(self.rng.integers(2, 6))):
            self.trade(buy, float(np.exp(self.rng.uniform(np.log(10.0), np.log(100.0)))), "burst", "sweep")


def simulate_episode(rng: np.random.Generator, logit_fn=None, gap_regimes: bool = False) -> List[Sample]:
    sim = Sim(rng, logit_fn)
    sim.calm(int(rng.integers(12, 30)), label="warmup")
    if gap_regimes and rng.random() < GAP_SHARE:
        # A lagging pool: the oracle sits 1-8.8% away (either side) and decays as re-pegs land.
        sim.gap_bps = float(rng.uniform(100, 880)) * (1 if rng.random() < 0.5 else -1)
        sim.gap_decay = float(rng.uniform(0.95, 1.0))
    kind = rng.random()
    if kind < 0.4:
        sim.calm(int(rng.integers(20, 50)))
    elif kind < 0.7:
        sim.calm(int(rng.integers(3, 10)))
        sim.directional(int(rng.integers(12, 35)), bool(rng.random() < 0.5))
        if rng.random() < 0.5:
            sim.calm(int(rng.integers(3, 10)), label="post")  # EMAs still loaded: unlabelled
    else:
        for _ in range(int(rng.integers(2, 5))):
            sim.calm(int(rng.integers(2, 8)))
            if rng.random() < 0.55:
                sim.sandwich()
            else:
                sim.sweep()
    return sim.samples


def generate(seed: int, episodes: int, logit_fn=None, gap_regimes: bool = False) -> List[Sample]:
    rng = np.random.default_rng(seed)
    out: List[Sample] = []
    for _ in range(episodes):
        out.extend(simulate_episode(rng, logit_fn, gap_regimes))
    return out


# ---------------------------------------------------------------------------
# Fixed L1 / L2 projections
# ---------------------------------------------------------------------------


N_BIAS_L1 = 8  # L1 units that are +1 on every realistic state (stand-in for a bias)
N_SAMESLOT_L1 = 4  # L1 units: +1 unless the fill shares its slot with the previous fill
N_SAMESLOT_L2 = 8  # L2 copies of the same-slot detector
N_FLAG_L1 = 2  # L1 units each for "same-slot reversal" (feature 80) and "same-slot burst" (88)
N_FLAG_L2 = 8  # L2 copies of each
N_STALE_L1 = 2  # L1 units on the age >= 640 staleness bit
N_STALE_L2 = 3  # L2 copies; 3 lets one surge logit carry both reversal (440) and stale (125) exactly
N_DIR_L2 = 96  # L2 bagged "aligned one-sided flow" detectors
MAX_DETECTOR_ROWS = 24_000
DIR_POS_WEIGHT = 0.2  # class weight of positives when fitting them (calm errors cost more)
DIR_POS = ("directional",)
DIR_NEG = ("calm", "warmup", "lead", "counter")


def make_hidden(X_state: np.ndarray, labels: np.ndarray, seed: int,
                gap_detectors: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """L1: bias units, same-slot detectors and sparse ternary random projections (each unit reads
    1-3 of the 16 state scalars with a random sign / bit subset, threshold at a random quantile).
    L2: copies of the same-slot detector, bagged ternary detectors of aligned one-sided flow
    (ridge on L1 activations, ternarised), then random pass-through / mixing units."""
    rng = np.random.default_rng(seed)
    n_blocks = STATE_FEATURES // 8
    w1 = np.zeros((pc.H1_DIM, pc.IN_DIM), dtype=np.int32)
    t1 = np.zeros(pc.H1_DIM, dtype=np.int32)
    n = 0
    for _ in range(N_BIAS_L1):
        # sum_b (bit0_b - bit7_b) >= 0, > 0 as soon as one scalar sits strictly inside (-56, 56].
        for b in range(n_blocks):
            w1[n, b * 8] = 1
            w1[n, b * 8 + 7] = -1
        n += 1
    for _ in range(N_SAMESLOT_L1):
        w1[n, 32] = 1  # gap thermometer bits 0 and 1: both -127 only when same slot
        w1[n, 33] = 1
        n += 1
    for feat in (80, 88):  # reversal, same-side burst thermometers (+127 when true)
        for _ in range(N_FLAG_L1):
            w1[n, feat] = 1
            w1[n, feat + 1] = 1
            n += 1
    stale_l1 = n
    for _ in range(N_STALE_L1):
        w1[n, STALE_BIT_FEATURE] = 1  # +-127 -> +-1 exactly (threshold 0)
        n += 1
    gap_l1 = n
    if gap_detectors:
        for feat in GAP_FEATURES:
            w1[n, feat] = -1  # +1 exactly when the adverse gap reached this level
            n += 1
    first_random = n
    for n in range(first_random, pc.H1_DIM):
        blocks = rng.choice(n_blocks, size=int(rng.integers(1, 4)), replace=False)
        for b in blocks:
            sign = 1 if rng.random() < 0.5 else -1
            bits = rng.random(8) < 0.6
            if not bits.any():
                bits[int(rng.integers(0, 8))] = True
            w1[n, b * 8:(b + 1) * 8] = np.where(bits, sign, 0)
    x0 = pc.BitnetEval.quantize(X_state).astype(np.float32)
    a1 = (x0 @ w1[:, :STATE_FEATURES].T.astype(np.float32)).astype(np.int32)
    for n in range(first_random, pc.H1_DIM):
        t1[n] = int(np.quantile(np.abs(a1[:, n]), rng.uniform(0.2, 0.7)))
    h1 = np.where(a1 > t1, 1, np.where(a1 < -t1, -1, 0)).astype(np.float32)

    w2 = np.zeros((pc.H2_DIM, pc.H1_DIM), dtype=np.int32)
    t2 = np.zeros(pc.H2_DIM, dtype=np.int32)
    m = 0
    for i in range(N_SAMESLOT_L2):
        w2[m, N_BIAS_L1 + (i % N_SAMESLOT_L1)] = 1
        m += 1
    for f in range(2):  # reversal copies, then burst copies
        for i in range(N_FLAG_L2):
            w2[m, N_BIAS_L1 + N_SAMESLOT_L1 + f * N_FLAG_L1 + (i % N_FLAG_L1)] = 1
            m += 1
    for i in range(N_STALE_L2):
        w2[m, stale_l1 + (i % N_STALE_L1)] = 1
        m += 1
    if gap_detectors:
        for j, copies in enumerate(gap_copies()):
            for _ in range(copies):
                w2[m, gap_l1 + j] = 1
                m += 1

    # Bagged directional detectors. One weighted Gram matrix over all L1 units; each detector
    # solves a ridge on its own random half of the units (no per-detector n x d temporaries).
    pos = np.isin(labels, DIR_POS)
    neg = np.isin(labels, DIR_NEG) & (h1[:, N_BIAS_L1] > 0)  # not same-slot
    sel = np.nonzero(pos | neg)[0]
    if len(sel) > MAX_DETECTOR_ROWS:
        sel = np.sort(rng.choice(sel, size=MAX_DETECTOR_ROWS, replace=False))
    Hs = h1[sel].astype(np.float32)
    y = np.where(pos[sel], 1.0, -1.0).astype(np.float32)
    # Integer class weights (ratio DIR_POS_WEIGHT : 1 - DIR_POS_WEIGHT per class total) keep every
    # sum below exact in float64, so the result does not depend on BLAS summation order.
    n_pos, n_neg = int((y > 0).sum()), int((y < 0).sum())
    wts = np.where(y > 0, round(DIR_POS_WEIGHT * 100) * n_neg, round((1 - DIR_POS_WEIGHT) * 100) * n_pos)
    Hd = Hs.astype(np.float64)
    Gw = (Hd * wts[:, None]).T @ Hd
    rw = (Hd * wts[:, None]).T @ y.astype(np.float64)
    del Hd
    bias_cum = np.concatenate([np.zeros((len(Hs), 1), np.float32), np.cumsum(Hs[:, :N_BIAS_L1], axis=1)], axis=1)
    pool_idx = np.arange(first_random, pc.H1_DIM)
    correct_w = wts.astype(np.float64)
    for _ in range(N_DIR_L2):
        sub = np.concatenate([np.arange(N_BIAS_L1), rng.choice(pool_idx, size=len(pool_idx) // 2, replace=False)])
        G = Gw[np.ix_(sub, sub)]
        coef = np.linalg.solve(G + 1e-3 * float(np.trace(G)) / len(sub) * np.eye(len(sub)), rw[sub])
        absc = np.abs(coef[N_BIAS_L1:])
        best = None
        for k in (32, 64, 128):
            k = min(k, len(sub) - N_BIAS_L1)
            order = sub[N_BIAS_L1:][np.argsort(-absc)[:k]]
            wfull = np.zeros(pc.H1_DIM, np.float32)
            wfull[order] = np.sign(coef[N_BIAS_L1:][np.argsort(-absc)[:k]])
            acc0 = Hs @ wfull
            # Bias units carry the intercept: pick c copies (sign) in [-8, 8] maximising accuracy.
            for c in range(-N_BIAS_L1, N_BIAS_L1 + 1):
                acc = acc0 + np.sign(c) * bias_cum[:, abs(c)] if c else acc0
                accu = float(correct_w[(acc > 0) == (y > 0)].sum())
                if best is None or accu > best[0]:
                    wb = wfull.copy()
                    wb[:abs(c)] = np.sign(c)
                    best = (accu, wb)
        assert best is not None
        w2[m] = best[1].astype(np.int32)
        m += 1
    for n in range(m, pc.H2_DIM):
        if rng.random() < 0.5:
            w2[n, int(rng.choice(pool_idx))] = 1
        else:
            idx = rng.choice(pool_idx, size=int(rng.integers(2, 6)), replace=False)
            w2[n, idx] = rng.choice([-1, 1], size=len(idx))
            a2n = h1 @ w2[n].astype(np.float32)
            t2[n] = int(np.quantile(np.abs(a2n), rng.uniform(0.2, 0.6)))
    return w1, t1.astype(np.int16), w2, t2.astype(np.int16)


# ---------------------------------------------------------------------------
# L3 fit
# ---------------------------------------------------------------------------


def _clamped(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(v, lo, hi)


def fit_output(H: np.ndarray, y: np.ndarray, mask: np.ndarray, sample_w: np.ndarray,
               lo: float, hi: float, ridge: float = 3.0, cd_rounds: int = 3) -> Tuple[np.ndarray, int, int, float]:
    """Fits ternary w (256), int scale and bias so that clamp(s*H@w+b) ~ clamp(y) on masked rows.

    Targets are rounded to integers and sample weights are small integers, so every sum below is
    exact in float64 (deterministic whatever the BLAS summation order)."""
    sel = mask > 0
    Hs = H[sel].astype(np.float64)
    yc = np.rint(_clamped(y[sel], lo, hi)).astype(np.float64)
    ws = np.rint(sample_w[sel] * 2).astype(np.float64)
    wsum = float(ws.sum())
    n_feat = Hs.shape[1]

    # Ridge with an intercept column (normal equations from exact integer sums).
    X1 = np.concatenate([Hs, np.ones((len(Hs), 1))], axis=1)
    A = (X1 * ws[:, None]).T @ X1
    r = (X1 * ws[:, None]).T @ yc
    reg = ridge * wsum / len(ws) * np.eye(n_feat + 1)
    reg[-1, -1] = 0.0
    wr = np.linalg.solve(A + reg, r)[:n_feat]
    del X1

    def fit_sb(acc: np.ndarray) -> Tuple[int, int]:
        sw, sa, say = wsum, float((ws * acc).sum()), float((ws * acc * acc).sum())
        sy, sxy = float((ws * yc).sum()), float((ws * acc * yc).sum())
        den = sw * say - sa * sa
        slope = (sw * sxy - sa * sy) / den if den > 0 else 1.0
        s_i = int(max(1, round(slope)))
        b_i = int(round((sy - s_i * sa) / sw))
        return s_i, b_i

    def loss_of(acc: np.ndarray, s_i: int, b_i: int) -> float:
        pred = _clamped(s_i * acc + b_i, lo, hi)
        return float((((pred - yc) ** 2) * ws).sum())

    best = None
    absw = np.abs(wr)
    for qt in np.linspace(0.3, 0.95, 14):
        th = np.quantile(absw, qt)
        wt = np.where(absw > th, np.sign(wr), 0).astype(np.float64)
        if not wt.any():
            continue
        acc = Hs @ wt
        s_i, b_i = fit_sb(acc)
        l = loss_of(acc, s_i, b_i)
        if best is None or l < best[0]:
            best = (l, wt, s_i, b_i)
    assert best is not None
    loss, wt, s, b = best

    # Coordinate descent on ternary weights with s, b fixed, then refit s, b.
    for _ in range(cd_rounds):
        acc = Hs @ wt
        improved = False
        for j in range(n_feat):
            cur = wt[j]
            hj = Hs[:, j]
            base_acc = acc - cur * hj
            best_v, best_l = cur, None
            for v in (-1.0, 0.0, 1.0):
                l = loss_of(base_acc + v * hj, s, b)
                if best_l is None or l < best_l:
                    best_l, best_v = l, v
            if best_v != cur:
                wt[j] = best_v
                acc = base_acc + best_v * hj
                improved = True
        cand = []
        for s2 in sorted({max(1, s + d) for d in (-2, -1, 0, 1, 2)}):
            b2 = int(round(float((ws * (yc - s2 * acc)).sum()) / wsum))
            for db in (-60, -30, -10, 0, 10, 30, 60):
                cand.append((loss_of(acc, s2, b2 + db), s2, b2 + db))
        loss, s, b = min(cand)
        if not improved:
            break
    return wt.astype(np.int8), int(s), int(b), float(loss / wsum)


@dataclass
class Dataset:
    X: np.ndarray  # (n, 256) int8
    dirs: np.ndarray  # (n,) bool quote_to_base
    labels: np.ndarray  # (n,) str
    skew: np.ndarray  # (n,) int


def to_dataset(samples: Sequence[Sample]) -> Dataset:
    return Dataset(
        X=np.asarray([s.features for s in samples], dtype=np.int8),
        dirs=np.asarray([s.quote_to_base for s in samples], dtype=bool),
        labels=np.asarray([s.label for s in samples]),
        skew=np.asarray([s.skew_bps for s in samples], dtype=np.int64),
    )


def build_targets(ds: Dataset) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(ds.labels)
    Y = np.zeros((n, 8))
    M = np.zeros((n, 8))
    W = np.ones(n)
    for i in range(n):
        lab = ds.labels[i]
        if lab in ("calm", "warmup", "lead", "adverse_gap", "favourable_gap"):
            key = "calm"
        elif lab in TARGETS:
            key = lab
        else:
            continue  # transition: unlabelled
        base, surge, slope, conf = TARGETS[key]
        buy = bool(ds.dirs[i])
        fk, sk = (0, 4) if buy else (1, 5)
        Y[i, fk] = fee_to_logit(base)
        M[i, fk] = 1
        Y[i, sk] = slope_to_logit(slope)
        M[i, sk] = 1
        if key == "burst":
            Y[i, 2] = surge_to_logit(surge)
            Y[i, 3] = surge_to_logit(surge)
        elif ds.X[i, STALE_BIT_FEATURE] > 0:
            Y[i, 2] = SURGE_OFF_LOGIT
            Y[i, 3] = surge_to_logit(STALE_SURGE_BPS)
        else:
            Y[i, 2] = Y[i, 3] = SURGE_OFF_LOGIT
        M[i, 2] = M[i, 3] = 1
        Y[i, 6] = max(-2048, min(2048, -int(ds.skew[i])))
        M[i, 6] = 1
        Y[i, 7] = conf
        M[i, 7] = 1
        # Class balance: burst and directional are rarer than calm.
        W[i] = {"calm": 1.0, "counter": 0.5, "directional": 2.0, "burst": 3.0}[key]
        if lab == "lead":
            W[i] = 0.5
    return Y, M, W


def train(train_ds: Dataset, seed: int, gap_detectors: bool = False) -> Tuple[bytes, Dict]:
    Xs = train_ds.X[:, :STATE_FEATURES]
    w1s, t1, w2, t2 = make_hidden(Xs, train_ds.labels, seed, gap_detectors)
    w1 = w1s  # already (512, 256) with zeros on the ring block
    ev_tmp = _Hidden(w1, t1, w2, t2)
    H = ev_tmp.h2(train_ds.X).astype(np.float32)
    Y, M, W = build_targets(train_ds)

    w3 = np.zeros((8, pc.H2_DIM), dtype=np.int8)
    s3 = np.zeros(8, dtype=np.int32)
    b3 = np.zeros(8, dtype=np.int32)
    same0 = 0
    rev0 = same0 + N_SAMESLOT_L2
    burst0 = rev0 + N_FLAG_L2
    stale0 = burst0 + N_FLAG_L2
    gap0 = stale0 + N_STALE_L2
    n_gap = sum(gap_copies()) if gap_detectors else 0
    dir0 = gap0 + n_gap
    dir1 = dir0 + N_DIR_L2

    # Base fee logits [0] buy / [1] sell: sum of the directional detectors, mapped so the median
    # calm fill lands on the calm target and the median directional fill on the directional one.
    labels = train_ds.labels
    for k, buy in ((0, True), (1, False)):
        w3[k, dir0:dir1] = 1
        acc = H[:, dir0:dir1].sum(1)
        rows = train_ds.dirs == buy
        a_calm = float(np.median(acc[rows & np.isin(labels, ("calm",))]))
        a_dir = float(np.median(acc[rows & (labels == "directional")]))
        y_calm, y_dir = fee_to_logit(TARGETS["calm"][0]), fee_to_logit(TARGETS["directional"][0])
        sc = (y_dir - y_calm) / max(1.0, a_dir - a_calm)
        s3[k] = max(1, int(round(sc)))
        b3[k] = int(round(y_calm - s3[k] * a_calm))

    # Surge logits: [2] same-side burst copies, [3] same-slot reversal copies plus the stale copies
    # (all exact +-1 detectors).
    on, off = surge_to_logit(TARGETS["burst"][1]), SURGE_OFF_LOGIT
    w3[2, burst0:burst0 + N_FLAG_L2] = 1
    sc = burst_surge_scale()
    s3[2] = sc
    b3[2] = int(round(on - sc * N_FLAG_L2))
    if n_gap:
        # Adverse-gap copies stack on [2]; with no gap they are all -1, compensated in the bias so
        # the no-gap surge is exactly the gen0001 one.
        w3[2, gap0:gap0 + n_gap] = 1
        b3[2] += sc * n_gap
    # [3]: sum = rev (+-8) + stale (+-3). Pin "reversal, not stale" to `on` and "stale, not
    # reversal" to the stale surge exactly; check "neither" maps to zero surge.
    w3[3, rev0:rev0 + N_FLAG_L2] = 1
    w3[3, stale0:stale0 + N_STALE_L2] = 1
    st = surge_to_logit(STALE_SURGE_BPS)
    r, k3 = N_FLAG_L2, N_STALE_L2
    s3[3] = int(round((on - st) / (2 * (r - k3))))
    b3[3] = int(round(st + s3[3] * (r - k3)))
    assert s3[3] * (-r - k3) + b3[3] <= -2048, "neither reversal nor stale must map to zero surge"
    assert s3[3] * (k3 - r) + b3[3] == round(st), "stale alone must hit the stale surge exactly"
    assert abs(s3[3] * (r - k3) + b3[3] - on) < 1.0, "reversal alone must keep the burst surge"

    losses = {}
    # Slopes and telemetry: generic ternary fit over all L2 units.
    for k in range(4, 8):
        wt, sc, b, loss = fit_output(H, Y[:, k], M[:, k], W, -2048.0, 2048.0)
        w3[k], s3[k], b3[k] = wt, sc, b
        losses[k] = round(loss ** 0.5, 2)
    blob = pack_reflex_weights_blob(w1.astype(np.int8), t1, w2.astype(np.int8), t2, w3, s3, b3)
    return blob, {"l3_rmse_logit": losses, "scales": s3.tolist(), "biases": b3.tolist()}


class _Hidden:
    def __init__(self, w1, t1, w2, t2):
        self.w1, self.t1 = w1.astype(np.int32), t1.astype(np.int32)
        self.w2, self.t2 = w2.astype(np.int32), t2.astype(np.int32)

    def h2(self, X: np.ndarray) -> np.ndarray:
        return pc.ternary_forward(X, self.w1, self.t1, self.w2, self.t2)[1]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def heldout_samples(blob: bytes, seed: int = 90_001, episodes: int = 160, gap_regimes: bool = False) -> List[Sample]:
    """Held-out scenarios rolled forward with the brain itself in the loop (exact core)."""
    ev = pc.bitnet_for(blob)
    return generate(seed, episodes, logit_fn=ev, gap_regimes=gap_regimes)


def class_report(samples: Sequence[Sample]) -> Dict[str, Dict]:
    rep: Dict[str, Dict] = {}
    for cls in CLASSES + ("counter",):
        neural = np.asarray([s.neural_fee_bps for s in samples if s.label == cls], dtype=np.float64)
        final_free = np.asarray(
            [s.fee_bps for s in samples if s.label == cls and not (s.flags & (pc.FLAG_FX_SHIELD | pc.FLAG_STALE_FLOOR))],
            dtype=np.float64,
        )
        shield = np.asarray([bool(s.flags & pc.FLAG_FX_SHIELD) for s in samples if s.label == cls])
        if len(neural) == 0:
            continue
        r = {
            "n": int(len(neural)),
            "p5": float(np.percentile(neural, 5)),
            "median": float(np.median(neural)),
            "p95": float(np.percentile(neural, 95)),
            "fx_shield_share": round(float(shield.mean()), 3),
        }
        if cls in BANDS:
            lo, hi = BANDS[cls]
            r["band"] = [lo, hi]
            r["in_band_share"] = round(float(((neural >= lo) & (neural <= hi)).mean()), 4)
        if len(final_free):
            r["final_unbound_median"] = float(np.median(final_free))
        rep[cls] = r
    return rep


def age_report(samples: Sequence[Sample]) -> Dict[str, Dict[str, float]]:
    """Median neural fee per class and oracle-age bucket (healthy 0..600, the unresolved
    601..639 slice, and the stale step 640..900)."""
    buckets = (("0-600", 0, HEALTHY_AGE_MAX), ("601-639", HEALTHY_AGE_MAX + 1, STALE_STEP_AGE - 1),
               ("640-900", STALE_STEP_AGE, STALE_AGE_MAX))
    out: Dict[str, Dict[str, float]] = {}
    for cls in CLASSES:
        row = {}
        for name, lo, hi in buckets:
            v = [s.neural_fee_bps for s in samples if s.label == cls and lo <= s.oracle_age <= hi]
            if v:
                row[name] = float(np.median(v))
                row[name + "_n"] = len(v)
        out[cls] = row
    return out


def gap_report(samples: Sequence[Sample]) -> Dict[str, float]:
    """Gen #0002 acceptance: adverse fills (gap 100..485 bps, the range the brain can resolve
    below the 500 bps surge cap) must carry neural >= min(gap + 15, 500); favourable calm fills
    against a >= 100 bps gap must stay <= 40 bps. Gaps past that are the on-chain shield's job."""
    adv, fav = [], []
    for s in samples:
        a = -s.oracle_div_bps if s.quote_to_base else s.oracle_div_bps
        if s.oracle_age > HEALTHY_AGE_MAX:
            continue  # stale oracle: the stale floor applies and the gap is not trusted on-chain
        if 100 <= a <= 485:
            adv.append(s.neural_fee_bps >= min(a + pc.FX_SHIELD_MARGIN_BPS, 500))
        elif a <= -100 and s.label in ("favourable_gap",):
            fav.append(s.neural_fee_bps <= 40)
    return {
        "adverse_n": len(adv), "adverse_covered_share": round(float(np.mean(adv)), 4) if adv else 0.0,
        "favourable_n": len(fav), "favourable_low_share": round(float(np.mean(fav)), 4) if fav else 0.0,
    }


def gap_ok(g: Dict[str, float]) -> bool:
    return g["adverse_n"] >= 200 and g["adverse_covered_share"] >= 0.9 and g["favourable_n"] >= 100 \
        and g["favourable_low_share"] >= 0.8


def bands_ok(rep: Dict[str, Dict], min_share: float = 0.8) -> bool:
    for cls in CLASSES:
        r = rep.get(cls)
        if r is None:
            return False
        lo, hi = BANDS[cls]
        if not (lo <= r["median"] <= hi) or r["in_band_share"] < min_share:
            return False
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train the DAUNTLESS-PROPAMM ternary brain (gen0001)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--episodes", type=int, default=2500)
    ap.add_argument("--heldout-episodes", type=int, default=160)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--gap-regimes", action="store_true",
                    help="Gen #0002: train and evaluate with oracle-gap regimes and adverse-gap detectors")
    args = ap.parse_args(argv)
    gap = bool(args.gap_regimes)

    t0 = time.time()
    samples = generate(args.seed * 7_919 + 11, args.episodes, gap_regimes=gap)
    ds = to_dataset(samples)
    counts = {c: int((ds.labels == c).sum()) for c in sorted(set(ds.labels.tolist()))}
    print(f"[train] {len(samples)} samples {counts} ({time.time() - t0:.1f}s)")
    blob, info = train(ds, seed=args.seed, gap_detectors=gap)
    print(f"[train] L3 fit {info} ({time.time() - t0:.1f}s)")

    held = heldout_samples(blob, episodes=args.heldout_episodes, gap_regimes=gap)
    rep = class_report(held)
    print(f"[heldout] {len(held)} fills, brain in the loop ({time.time() - t0:.1f}s)")
    for cls, r in rep.items():
        print(f"  {cls:12s} n={r['n']:5d} p5={r['p5']:6.1f} median={r['median']:6.1f} p95={r['p95']:6.1f} "
              f"in_band={r.get('in_band_share', '-')} fx_shield={r['fx_shield_share']}")
    # Class bands describe the no-gap behaviour: fills that carry an adverse-gap surge are judged by
    # the gap acceptance below instead.
    healthy = [s for s in held if s.oracle_age <= HEALTHY_AGE_MAX
               and (-s.oracle_div_bps if s.quote_to_base else s.oracle_div_bps) < GAP_LEVELS_BPS[0]]
    rep = class_report(healthy)
    print(f"[heldout] calibration on healthy-age fills (0..{HEALTHY_AGE_MAX}) without an adverse gap: {len(healthy)}")
    for cls, r in rep.items():
        print(f"  {cls:12s} n={r['n']:5d} median={r['median']:6.1f} in_band={r.get('in_band_share', '-')}")
    ages = age_report(held)
    print("[heldout] median neural fee by oracle age:")
    for cls, row in ages.items():
        print(f"  {cls:12s} " + "  ".join(f"{k}: {v:6.1f} (n={row[k + '_n']})" for k, v in row.items() if not k.endswith("_n")))
    ok = bands_ok(rep)
    print(f"[heldout] bands {'OK' if ok else 'MISSED'}")
    gaps = None
    if gap:
        gaps = gap_report(held)
        print(f"[heldout] oracle gap: {gaps} -> {'OK' if gap_ok(gaps) else 'MISSED'}")
        ok = ok and gap_ok(gaps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    sha = hashlib.sha256(blob).hexdigest()
    print(f"[export] {args.out} {len(blob)} bytes sha256={sha}")
    if args.report_json:
        args.report_json.write_text(json.dumps({"sha256": sha, "report": rep, "by_oracle_age": ages, "gap": gaps,
                                                "gap_copies": list(gap_copies()) if gap else None, "fit": info}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
