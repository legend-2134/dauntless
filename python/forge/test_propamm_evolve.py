"""
Tests for the PROPAMM markout evolution pipeline (`evolve_propamm.py`). Offline: the ARK call is
always mocked (an injected function) or disabled.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
from pathlib import Path

import pytest

import evolve_propamm as ev
import propamm_core as pc
import propamm_crypto as crypto
from x_firewall_checks import check_post, count_cashtags

PROGRAM_ID = crypto.b58encode(hashlib.sha256(b"propamm-program").digest())
POOL = crypto.b58encode(hashlib.sha256(b"propamm-pool").digest())
GEN0001 = ev.DEFAULT_INCUMBENT


def _args(tmp: Path, db: Path, **over) -> "ev.argparse.Namespace":
    seed = tmp / "seed.bin"
    if not seed.exists():
        seed.write_bytes(hashlib.sha256(b"ephemeral-test-seed:" + str(tmp).encode()).digest())
    argv = ["--db", str(db), "--generation", "2", "--program-id", PROGRAM_ID, "--pool", POOL,
            "--standby-slot", "1", "--rotation-nonce", "7", "--signer-seed", str(seed),
            "--out-dir", str(tmp / "bundle")]
    for k, v in over.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        else:
            argv += [flag, str(v)]
    return ev.parse_args(argv)


@pytest.fixture(scope="module")
def normal_db(tmp_path_factory) -> Path:
    db = tmp_path_factory.mktemp("fills") / "fills.db"
    ev.write_fills(db, ev.synthetic_fills(2_000, seed=11, weights=GEN0001.read_bytes()))
    return db


def _logger(lines):
    return lambda s: lines.append(s)


# ---------------------------------------------------------------------------
# Grading conventions
# ---------------------------------------------------------------------------


def _fill(buy: bool, ts: int, signer: str = "S", mark_rel: float = 0.0, fee: int = 10, slot: int = 1) -> ev.Fill:
    spot = 1 << 64  # price 1.0
    in_amt = 1_000_000
    keep = (10_000 - fee) / 10_000
    out_amt = int(in_amt * keep)  # executes at exactly 1.0 ex-fee
    mark = int((1 + mark_rel) * (1 << 64))
    return ev.Fill("sig%d" % ts, slot, ts, "P", signer, buy, in_amt, out_amt, fee, spot, {2: mark, 10: mark, 60: None}, 1)


def test_markout_sign_convention() -> None:
    buy_up = _fill(True, 0, mark_rel=0.01)  # user bought, mid rose 100 bps: adverse for the pool
    ev.grade_fill(buy_up)
    assert buy_up.adverse[2] == pytest.approx(100, abs=0.5)
    assert buy_up.adverse[60] is None
    sell_down = _fill(False, 0, mark_rel=-0.01)  # user sold, mid fell: adverse
    ev.grade_fill(sell_down)
    assert sell_down.adverse[10] == pytest.approx(100, abs=0.5)
    sell_up = _fill(False, 0, mark_rel=0.01)  # user sold, mid rose: pool gained
    ev.grade_fill(sell_up)
    assert sell_up.adverse[10] == pytest.approx(-100, abs=0.5)
    summ = ev.markout_summary([buy_up])
    assert summ["calm"]["2s"]["edge_bps_mean"] == pytest.approx(10 - 100, abs=0.5)


def test_round_trip_definition() -> None:
    a = _fill(True, 0, "A")
    b = _fill(False, 59_000, "A")  # same signer reverses within 60 s: both legs
    c = _fill(True, 0, "C")
    d = _fill(False, 61_000, "C")  # too late
    e = _fill(True, 1_000, "E")
    f = _fill(True, 2_000, "E")  # same direction: not a round trip
    fills = [a, b, c, d, e, f]
    for x in fills:
        ev.grade_fill(x)
    ev.mark_round_trips(fills)
    assert [x.round_trip for x in fills] == [True, True, False, False, False, False]
    assert ev.round_trip_share(fills) == pytest.approx(2 / 6, rel=0.01)


def test_classify() -> None:
    fills = [_fill(True, i * 1000, slot=10 + i) for i in range(5)] + [_fill(False, 9_000, slot=14)]
    ev.classify(fills)
    assert [f.cls for f in fills] == ["calm", "calm", "calm", "directional", "directional", "burst"]


def test_parse_steer() -> None:
    s = ev.parse_steer('Sure. {"band": "burst", "move": "down", "bps": 12}')
    assert s is not None and (s.band, s.move, s.bps, s.source) == ("burst", "down", 12, "ark")
    for bad in ("raise fees", '{"band": "x", "move": "up", "bps": 3}', '{"band": "calm", "move": "up", "bps": 400}',
                '{"band": "calm", "move": "up"', ""):
        assert ev.parse_steer(bad) is None


# ---------------------------------------------------------------------------
# Pipeline runs
# ---------------------------------------------------------------------------


def test_passing_run_writes_signed_bundle(tmp_path: Path, normal_db: Path) -> None:
    calls = []

    def fake_ark(summary: dict) -> str:
        calls.append(summary)
        return '{"band": "directional", "move": "up", "bps": 20}'

    lines: list = []
    rc = ev.run(_args(tmp_path, normal_db), ark_fn=fake_ark, log=_logger(lines))
    assert rc == 0, "\n".join(lines)
    assert calls and set(calls[0]) == {"calm", "directional", "burst"}
    assert any("[steer] ark: move directional up 20" in l for l in lines)
    assert any("walk-forward: PASS" in l for l in lines) and any("round-trip: PASS" in l for l in lines)

    out = tmp_path / "bundle"
    blob = (out / "weights.bin").read_bytes()
    assert len(blob) == pc.WEIGHTS_BLOB_SIZE
    assert blob != GEN0001.read_bytes()
    chunks = [(out / f"chunk_{i:02d}.bin").read_bytes() for i in range(pc.BRAIN_CHUNK_COUNT)]
    assert b"".join(chunks) == blob
    for i, c in enumerate(chunks):
        s, e = pc.brain_chunk_range(i)
        assert c == blob[s:e]
    # 67,648 - 17 * 3,760 = 3,728 (the Rust doc comment says 3,748; the code, ported here, gives 3,728).
    assert len(chunks[-1]) == 3_728 and all(len(c) == 3_760 for c in chunks[:-1])

    m = json.loads((out / "manifest.json").read_text())
    assert set(m) == {"generation", "weights_sha256", "program_id", "pool", "standby_slot", "rotation_nonce",
                      "rotation_message_hex", "signature_hex", "signer_pubkey", "chunks"}
    assert m["weights_sha256"] == hashlib.sha256(blob).hexdigest()
    assert (m["generation"], m["standby_slot"], m["rotation_nonce"]) == (2, 1, 7)
    assert m["program_id"] == PROGRAM_ID and m["pool"] == POOL
    msg = pc.rotation_message(crypto.b58decode32(PROGRAM_ID), crypto.b58decode32(POOL), 1, 2,
                              bytes.fromhex(m["weights_sha256"]), 7)
    assert m["rotation_message_hex"] == msg.hex()
    seed = (tmp_path / "seed.bin").read_bytes()
    assert m["signer_pubkey"] == crypto.b58encode(crypto.public_key(seed))
    assert crypto.verify(crypto.b58decode32(m["signer_pubkey"]), msg, bytes.fromhex(m["signature_hex"]))
    assert not crypto.verify(crypto.b58decode32(m["signer_pubkey"]), msg[:-1] + bytes([msg[-1] ^ 1]), bytes.fromhex(m["signature_hex"]))
    for c in m["chunks"]:
        assert c["sha256"] == hashlib.sha256((out / c["file"]).read_bytes()).hexdigest()

    text = (out / "autopsy_draft.txt").read_text()
    assert check_post(text) == []
    assert count_cashtags(text) == 1 and "$DAUNTLESS" in text
    assert "—" not in text and "–" not in text
    assert "100-slot timelock" in text and "generation 2" in text

    # The candidate brain still quotes through the exact core.
    pool = pc.default_pool(9)
    q = pc.quote_swap(pool, blob, 10, 1_000_000_000, True)
    assert pc.MIN_FEE_BPS <= q.fee_bps <= pc.MAX_FEE_BPS


def test_ark_unreachable_or_garbage_falls_back(tmp_path: Path, normal_db: Path) -> None:
    def down(_summary: dict) -> str:
        raise urllib.error.URLError("connection refused")

    lines: list = []
    rc = ev.run(_args(tmp_path, normal_db, out_dir=tmp_path / "b1"), ark_fn=down, log=_logger(lines))
    assert rc == 0
    assert any("unreachable" in l for l in lines) and any("[steer] fallback" in l for l in lines)

    lines2: list = []
    rc2 = ev.run(_args(tmp_path, normal_db, out_dir=tmp_path / "b2"), ark_fn=lambda s: "raise everything!!",
                 log=_logger(lines2))
    assert rc2 == 0
    assert any("not valid JSON" in l for l in lines2) and any("[steer] fallback" in l for l in lines2)
    # Same data, same deterministic fallback, same brain.
    assert (tmp_path / "b1" / "weights.bin").read_bytes() == (tmp_path / "b2" / "weights.bin").read_bytes()


def test_refuses_when_round_trip_share_too_high(tmp_path: Path) -> None:
    db = tmp_path / "gamed.db"
    ev.write_fills(db, ev.synthetic_fills(1_500, seed=12, weights=GEN0001.read_bytes(), roundtrip_share=0.45))
    lines: list = []
    rc = ev.run(_args(tmp_path, db), ark_fn=lambda s: '{"band": "calm", "move": "up", "bps": 2}', log=_logger(lines))
    assert rc == 2
    assert any("round-trip share" in l and "FAIL" in l for l in lines)
    assert not (tmp_path / "bundle").exists()


def test_refuses_when_walk_forward_fails_without_mutation(tmp_path: Path, normal_db: Path) -> None:
    # With mutation scale 0 every candidate equals the incumbent: no improvement, no promotion.
    lines: list = []
    rc = ev.run(_args(tmp_path, normal_db, mutation_scale=0), ark_fn=lambda s: '{"band": "directional", "move": "up", "bps": 20}',
                log=_logger(lines))
    assert rc == 3
    assert any("walk-forward: FAIL" in l for l in lines)
    assert not (tmp_path / "bundle").exists()


def test_refuses_when_fewer_than_four_days_improve(tmp_path: Path) -> None:
    # Fills on only 3 of the 7 days: even a better brain cannot improve on 4 days.
    db = tmp_path / "sparse.db"
    ev.write_fills(db, ev.synthetic_fills(1_200, seed=13, weights=GEN0001.read_bytes(), active_days=[4, 5, 6]))
    lines: list = []
    rc = ev.run(_args(tmp_path, db), ark_fn=lambda s: '{"band": "directional", "move": "up", "bps": 20}', log=_logger(lines))
    assert rc == 3
    assert any("walk-forward: FAIL" in l for l in lines)
    assert not (tmp_path / "bundle").exists()


def test_cli_synthetic_drill(tmp_path: Path) -> None:
    db = tmp_path / "drill.db"
    seed = tmp_path / "seed.bin"
    seed.write_bytes(bytes(range(32)))
    rc = ev.main(["--db", str(db), "--synthetic-fills", "1500", "--no-ark", "--generation", "3",
                  "--program-id", PROGRAM_ID, "--pool", POOL, "--signer-seed", str(seed),
                  "--out-dir", str(tmp_path / "out")])
    assert rc in (0, 3)
    con = ev.sqlite3.connect(str(db))
    cols = [r[1] for r in con.execute("PRAGMA table_info(propamm_fills)")]
    assert cols == ["signature", "slot", "ts_ms", "pool", "signer", "quote_to_base", "in_amount", "out_amount",
                    "fee_bps", "spot_q64_pre", "mark_2s_q64", "mark_10s_q64", "mark_60s_q64", "generation"]
    assert con.execute("SELECT COUNT(*) FROM propamm_fills").fetchone()[0] >= 1_400
