"""
DAUNTLESS-PROPAMM Python <-> Rust parity, gen0001 calibration and pure-Python Ed25519.

(a) every case in fixtures/propamm_vectors.json (synthetic brain) reproduces features, logits,
    quote fields / error and post-pool bytes; scalar vectors match;
(b) the trained gen0001 brain: fresh Rust vectors from `propamm-vectors` match bit for bit;
(c) gen0001 calibration bands on the held-out scenario set;
(d) Ed25519 (RFC 8032 vectors) and base58.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import propamm_core as pc
import propamm_crypto as crypto
from distill_reflex_bitnet import eval_reflex_bitnet_py

HERE = Path(__file__).resolve().parent
WORKSPACE_ROOT = HERE.parents[1]
FIXTURE = HERE / "fixtures" / "propamm_vectors.json"
GEN0002 = HERE / "artifacts" / "gen0002_propamm_weights.bin"
GEN0001 = HERE / "artifacts" / "gen0001_propamm_weights.bin"
BIG_FIELDS = ("out_amount", "fee_amount", "burn_amount", "retained_fee", "slope_q32")


def _result_json(q: pc.SwapQuote) -> dict:
    return {"ok": {k: (str(v) if k in BIG_FIELDS else v) for k, v in pc.quote_to_dict(q).items()}}


def check_vectors(doc: dict) -> int:
    """Asserts every case of a vector document; returns the number of ok quotes."""
    weights = bytes.fromhex(doc["weights_hex"])
    ev = pc.bitnet_for(weights)
    ok = 0
    for i, c in enumerate(doc["cases"]):
        pool = pc.PoolState.load(bytes.fromhex(c["pool_hex"]))
        assert pool.to_bytes().hex() == c["pool_hex"], f"case {i}: pool round-trip"
        slot, amt, buy = int(c["slot"]), int(c["in_amount"]), bool(c["quote_to_base"])
        if c["features"] is not None:
            feats, _ = pc.build_features(pool, slot, amt, buy)
            assert feats == c["features"], f"case {i}: features"
            assert ev(feats) == c["logits"], f"case {i}: logits"
        try:
            q = pc.quote_swap(pool, weights, slot, amt, buy)
            res = _result_json(q)
            pc.apply_swap(pool, slot, q)
            post = pool.to_bytes().hex()
            ok += 1
        except pc.PropError as e:
            res, post = {"err": e.name}, None
        assert res == c["result"], f"case {i}: quote {res} != {c['result']}"
        assert post == c["post_pool_hex"], f"case {i}: post-pool bytes"
    return ok


def check_repeg_vectors(doc: dict) -> int:
    ok = 0
    for i, c in enumerate(doc["repeg"]):
        pool = pc.PoolState.load(bytes.fromhex(c["pool_hex"]))
        assert pool.to_bytes().hex() == c["pool_hex"], f"repeg {i}: round-trip"
        slot = int(c["slot"])
        try:
            pl = pc.plan_repeg(pool, slot)
            res = {"ok": {
                "target_q64": str(pl.target_q64), "new_spot_q64": str(pl.new_spot_q64),
                "virtual_token_offset": str(pl.virtual_token_offset),
                "virtual_quote_offset": str(pl.virtual_quote_offset),
                "step_bps": pl.step_bps, "window_used_bps": pl.window_used_bps,
            }}
            pc.apply_repeg(pool, slot, pl)
            post = pool.to_bytes().hex()
            ok += 1
        except pc.PropError as e:
            res, post = {"err": e.name}, None
        assert res == c["result"], f"repeg {i}: {res} != {c['result']}"
        assert post == c["post_pool_hex"], f"repeg {i}: post bytes"
    return ok


def test_repeg_vectors_match(vectors: dict) -> None:
    assert check_repeg_vectors(vectors) > 30


@pytest.fixture(scope="module")
def vectors() -> dict:
    return json.loads(FIXTURE.read_text())


# ---------------------------------------------------------------------------
# (a) fixture parity
# ---------------------------------------------------------------------------


def test_layout_and_constants_match_fixture(vectors: dict) -> None:
    lay = vectors["layout"]
    assert lay["pool_state_size"] == pc.POOL_STATE_SIZE
    assert lay["brain_header_size"] == pc.BRAIN_HEADER_SIZE and lay["brain_pda_size"] == pc.BRAIN_PDA_SIZE
    for name, off in lay["offsets"].items():
        assert pc.POOL_FIELD_OFFSETS[name] == off, name
    k = vectors["constants"]
    assert k["POOL_DISCRIMINATOR"] == pc.POOL_DISCRIMINATOR.hex()
    assert k["BRAIN_DISCRIMINATOR"] == pc.BRAIN_DISCRIMINATOR.hex()
    assert k["POOL_SEED_PREFIX"] == pc.POOL_SEED_PREFIX.hex()
    assert k["BRAIN_SEED_PREFIX"] == pc.BRAIN_SEED_PREFIX.hex()
    assert k["ROTATION_DOMAIN"] == pc.ROTATION_DOMAIN.hex()
    assert k["ARK_0001_MANIFEST"] == pc.ARK_0001_MANIFEST.hex()
    for name in ("MIN_FEE_BPS", "MAX_BASE_FEE_BPS", "MAX_SURGE_BPS", "MAX_FEE_BPS", "STALE_ORACLE_FEE_FLOOR_BPS",
                 "FX_SHIELD_MARGIN_BPS", "BURN_SHARE_BPS", "LOGIT_HALF_RANGE", "DIV_BPS_BITS",
                 "ROTATION_TIMELOCK_SLOTS", "BRAIN_CHUNK_COUNT", "BRAIN_CHUNK_BYTES"):
        assert int(k[name]) == getattr(pc, name), name
    for name in ("SLOPE_MIN_Q32", "SLOPE_MAX_Q32", "MAX_EFFECTIVE_RESERVE"):
        assert int(k[name]) == getattr(pc, name), name
    assert tuple(k["THERMO"]) == pc.THERMO


def test_synthetic_weights_port(vectors: dict) -> None:
    assert vectors["weights_source"] == "synthetic_weights(11)"
    assert pc.synthetic_weights(11).hex() == vectors["weights_hex"]


def test_fixture_cases_bit_exact(vectors: dict) -> None:
    assert len(vectors["cases"]) == 276  # 180 rolling + 36 oracle-age sweep + 60 v2 (virtual quote, breaker)
    ages = set()
    for c in vectors["cases"]:
        p = pc.PoolState.load(bytes.fromhex(c["pool_hex"]))
        if p.oracle_price():
            ages.add(int(c["slot"]) - p.oracle_updated_slot)
    assert {639, 640, 900, 901} <= ages  # healthy edge, thermometer step, floor edge, past floor
    ok = check_vectors(vectors)
    assert ok == sum(1 for c in vectors["cases"] if "ok" in c["result"])


def test_batched_kernel_matches_reference_port(vectors: dict) -> None:
    w = bytes.fromhex(vectors["weights_hex"])
    feats = [c["features"] for c in vectors["cases"] if c["features"] is not None][:6]
    rng = np.random.default_rng(5)
    feats += [rng.integers(-127, 128, size=256).tolist() for _ in range(4)]
    batch = pc.BitnetEval(w).batch(np.asarray(feats))
    for f, row in zip(feats, batch):
        assert eval_reflex_bitnet_py(w, f) == [int(v) for v in row]


def test_scalar_vectors(vectors: dict) -> None:
    for x, v in vectors["flog"]:
        assert pc.flog(int(x)) == v
    for p, r, v in vectors["div_bps"]:
        assert pc.div_bps(int(p), int(r)) == v
    for q, t, v in vectors["spot_q64"]:
        assert pc.spot_q64(int(q), int(t)) == int(v)
    assert pc.flog(1) == 0 and pc.flog(2) == 4 and pc.flog(3) == 6 and pc.flog(1 << 40) == 160
    assert pc.div_bps(10_100, 10_000) == 100 and pc.div_bps(9_900, 10_000) == -100


def test_rust_division_semantics() -> None:
    assert pc.tdiv(-7, 2) == -3 and pc.tdiv(7, -2) == -3 and pc.tdiv(-7, -2) == 3
    assert pc.skew_bps(99, 100) == -100 and pc.skew_bps(0, 3) == -10_000
    assert pc.skew_bps(1, 3) == -6_666  # trunc(-6666.67)


def test_rotation_message_and_chunks() -> None:
    m = pc.rotation_message(bytes([1] * 32), bytes([2] * 32), 1, 7, bytes([3] * 32), 9)
    assert len(m) == pc.ROTATION_MSG_LEN == 157
    assert m[:16] == pc.ROTATION_DOMAIN and m[80:112] == pc.ARK_0001_MANIFEST and m[112] == 1
    assert m[113:117] == (7).to_bytes(4, "little") and m[149:157] == (9).to_bytes(8, "little")
    total = 0
    for i in range(pc.BRAIN_CHUNK_COUNT):
        s, e = pc.brain_chunk_range(i)
        assert s == total
        total = e
    assert total == pc.WEIGHTS_BLOB_SIZE
    assert pc.brain_chunk_range(17) == (63_920, 67_648) and pc.brain_chunk_range(18) is None


# ---------------------------------------------------------------------------
# (b) gen0001 vs Rust
# ---------------------------------------------------------------------------


def test_gen0001_blob_shape() -> None:
    blob = GEN0001.read_bytes()
    assert len(blob) == pc.WEIGHTS_BLOB_SIZE == 67_648
    print("gen0001 sha256", hashlib.sha256(blob).hexdigest())


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")
def test_gen0001_rust_vectors_bit_exact(tmp_path: Path) -> None:
    out = tmp_path / "gen0001_vectors.json"
    subprocess.run(
        ["cargo", "run", "-q", "-p", "dauntless-jupiter-sdk", "--bin", "propamm-vectors", "--", str(out), str(GEN0001)],
        cwd=str(WORKSPACE_ROOT), check=True,
    )
    doc = json.loads(out.read_text())
    assert doc["weights_hex"] == GEN0001.read_bytes().hex()
    ok = check_vectors(doc)
    assert ok > 100  # most cases quote; errors (clip / ceiling) are compared too


# ---------------------------------------------------------------------------
# (c) calibration bands
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gen0001_heldout():
    from train_propamm_bitnet import heldout_samples

    return heldout_samples(GEN0001.read_bytes())


def test_gen0001_calibration_bands(gen0001_heldout) -> None:
    """Bands hold on healthy heartbeat ages (oracle age 0..=600)."""
    from train_propamm_bitnet import BANDS, HEALTHY_AGE_MAX, class_report

    rep = class_report([s for s in gen0001_heldout if s.oracle_age <= HEALTHY_AGE_MAX])
    for cls, (lo, hi) in BANDS.items():
        r = rep[cls]
        print(cls, r)
        assert r["n"] >= 100, cls
        assert lo <= r["median"] <= hi, (cls, r)
        assert r["in_band_share"] >= 0.8, (cls, r)


def test_gen0001_oracle_age_step(gen0001_heldout) -> None:
    """No age penalty below the 640-slot thermometer step; +125 bps surge (calm ~136,
    directional ~250) at ages 640..=900."""
    from train_propamm_bitnet import STALE_STEP_AGE, age_report

    rep = age_report(gen0001_heldout)
    print(rep)
    for cls in ("calm", "directional"):
        assert abs(rep[cls]["601-639"] - rep[cls]["0-600"]) <= 3, (cls, rep[cls])
    assert 120 <= rep["calm"]["640-900"] <= 150, rep["calm"]
    assert 235 <= rep["directional"]["640-900"] <= 265, rep["directional"]
    assert rep["burst"]["640-900"] >= rep["burst"]["0-600"], rep["burst"]
    assert all(s.oracle_age <= 900 for s in gen0001_heldout)
    assert any(s.oracle_age >= STALE_STEP_AGE for s in gen0001_heldout)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")
def test_gen0002_rust_vectors_bit_exact(tmp_path: Path) -> None:
    out = tmp_path / "gen0002_vectors.json"
    subprocess.run(
        ["cargo", "run", "-q", "-p", "dauntless-jupiter-sdk", "--bin", "propamm-vectors", "--", str(out), str(GEN0002)],
        cwd=str(WORKSPACE_ROOT), check=True,
    )
    doc = json.loads(out.read_text())
    assert doc["weights_hex"] == GEN0002.read_bytes().hex()
    assert check_vectors(doc) > 100
    check_repeg_vectors(doc)


def test_gen0002_gap_acceptance() -> None:
    """Gen #0002 on held-out gap regimes (brain in the loop): adverse fills cover gap + 15 bps,
    favourable fills stay cheap, and the no-gap class bands still hold."""
    from train_propamm_bitnet import (BANDS, GAP_LEVELS_BPS, HEALTHY_AGE_MAX, class_report, gap_ok,
                                      gap_report, heldout_samples)

    held = heldout_samples(GEN0002.read_bytes(), gap_regimes=True)
    g = gap_report(held)
    print(g)
    assert gap_ok(g), g
    rep = class_report([s for s in held if s.oracle_age <= HEALTHY_AGE_MAX
                        and (-s.oracle_div_bps if s.quote_to_base else s.oracle_div_bps) < GAP_LEVELS_BPS[0]])
    for cls, (lo, hi) in BANDS.items():
        assert lo <= rep[cls]["median"] <= hi and rep[cls]["in_band_share"] >= 0.8, (cls, rep[cls])


# ---------------------------------------------------------------------------
# (d) Ed25519 / base58
# ---------------------------------------------------------------------------

RFC8032 = [
    # (secret seed, public key, message, signature): RFC 8032 section 7.1 tests 1-3
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
]


@pytest.mark.parametrize("seed,pub,msg,sig", RFC8032)
def test_ed25519_rfc8032(seed: str, pub: str, msg: str, sig: str) -> None:
    sk, m = bytes.fromhex(seed), bytes.fromhex(msg)
    assert crypto.public_key(sk).hex() == pub
    s = crypto.sign(sk, m)
    assert s.hex() == sig
    assert crypto.verify(bytes.fromhex(pub), m, s)
    assert not crypto.verify(bytes.fromhex(pub), m + b"x", s)
    bad = bytearray(s)
    bad[5] ^= 1
    assert not crypto.verify(bytes.fromhex(pub), m, bytes(bad))


def test_rotation_signature_roundtrip() -> None:
    seed = hashlib.sha256(b"propamm-test-seed").digest()
    msg = pc.rotation_message(bytes(32), bytes([9] * 32), 1, 2, hashlib.sha256(b"w").digest(), 5)
    sig = crypto.sign(seed, msg)
    assert crypto.verify(crypto.public_key(seed), msg, sig)


def test_base58() -> None:
    assert crypto.b58encode(pc.ARK_0001_MANIFEST) == "56CH51kouCqu9JZyKBxJpMWJPgyTUXwwPGY5c5pWAF66"
    assert crypto.b58decode32("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA") == bytes(
        [6, 221, 246, 225, 215, 101, 161, 147, 217, 203, 225, 70, 206, 235, 121, 172, 28, 180, 133, 237,
         95, 91, 55, 145, 58, 140, 245, 133, 126, 255, 0, 169])
    assert crypto.b58encode(bytes(32)) == "1" * 32
    assert crypto.b58decode("1" * 32) == bytes(32)
    for raw in (b"\x00\x00abc", b"", b"\xff" * 40):
        assert crypto.b58decode(crypto.b58encode(raw)) == raw
