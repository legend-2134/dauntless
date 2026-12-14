#!/usr/bin/env python3
"""
1.58-Bit Ternary BitNet Reflex Distiller (256 -> 512 -> 256 -> 8 = 264,192 params).

Distills UNBOUND-35B teacher audit labels (or deterministic synthetic Solana security dataset
for CI/devnet drills) into a 100% integer SWAR-packed `reflex_weights.bin` (67,648 bytes exact)
for synchronous in-VM execution inside `unbound-reflex-prog` on Solana sBPFv3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

REFLEX_IN_DIM = 256
REFLEX_H1_DIM = 512
REFLEX_H2_DIM = 256
REFLEX_OUT_DIM = 8
REFLEX_INPUT_DEADZONE = 16
REFLEX_WEIGHTS_BLOB_SIZE = 67_648

LOGIT_NAMES = (
    "safe_score",
    "rug_risk",
    "honeypot_risk",
    "drainer_hook_risk",
    "lp_pull_risk",
    "wash_volume_risk",
    "alpha_signal",
    "confidence",
)


def ste_ternarize(w: np.ndarray) -> np.ndarray:
    """1.58-bit BitNet absmean ternary quantizer -> {-1, 0, +1} as int8."""
    scale = float(np.mean(np.abs(w))) + 1e-8
    return np.clip(np.round(w / scale), -1, 1).astype(np.int8)


def pack_ternary_matrix(w_tern: np.ndarray) -> bytes:
    """
    Packs a ternary matrix of shape `(out_dim, in_dim)` (values in {-1, 0, +1}, in_dim % 64 == 0)
    into `[pos_mask: u64 LE * (in_dim/64), neg_mask: u64 LE * (in_dim/64)]` per neuron.
    """
    out_dim, in_dim = w_tern.shape
    assert in_dim % 64 == 0
    n_words = in_dim // 64
    out = bytearray(out_dim * n_words * 8 * 2)
    off = 0
    for r in range(out_dim):
        row = w_tern[r]
        pos_words = [0] * n_words
        neg_words = [0] * n_words
        for c in range(in_dim):
            v = int(row[c])
            if v > 0:
                pos_words[c >> 6] |= 1 << (c & 63)
            elif v < 0:
                neg_words[c >> 6] |= 1 << (c & 63)
        for pw in pos_words:
            struct.pack_into("<Q", out, off, pw)
            off += 8
        for nw in neg_words:
            struct.pack_into("<Q", out, off, nw)
            off += 8
    return bytes(out)


def unpack_ternary_matrix(buf: bytes, offset: int, out_dim: int, in_dim: int) -> np.ndarray:
    n_words = in_dim // 64
    mat = np.zeros((out_dim, in_dim), dtype=np.int32)
    cur = offset
    for r in range(out_dim):
        pos_words = struct.unpack_from(f"<{n_words}Q", buf, cur)
        cur += n_words * 8
        neg_words = struct.unpack_from(f"<{n_words}Q", buf, cur)
        cur += n_words * 8
        for c in range(in_dim):
            w_idx = c >> 6
            bit = c & 63
            p = (pos_words[w_idx] >> bit) & 1
            n = (neg_words[w_idx] >> bit) & 1
            mat[r, c] = int(p) - int(n)
    return mat


def pack_reflex_weights_blob(
    w1_tern: np.ndarray,
    t1_i16: np.ndarray,
    w2_tern: np.ndarray,
    t2_i16: np.ndarray,
    w3_tern: np.ndarray,
    s3_i32: np.ndarray,
    b3_i32: np.ndarray,
) -> bytes:
    """Packs all 3 ternary layers + thresholds + scales + biases into exact 67,648-byte blob."""
    assert w1_tern.shape == (REFLEX_H1_DIM, REFLEX_IN_DIM)
    assert t1_i16.shape == (REFLEX_H1_DIM,)
    assert w2_tern.shape == (REFLEX_H2_DIM, REFLEX_H1_DIM)
    assert t2_i16.shape == (REFLEX_H2_DIM,)
    assert w3_tern.shape == (REFLEX_OUT_DIM, REFLEX_H2_DIM)
    assert s3_i32.shape == (REFLEX_OUT_DIM,)
    assert b3_i32.shape == (REFLEX_OUT_DIM,)

    blob = bytearray()
    blob.extend(pack_ternary_matrix(w1_tern))
    blob.extend(np.ascontiguousarray(t1_i16, dtype="<i2").tobytes())
    blob.extend(pack_ternary_matrix(w2_tern))
    blob.extend(np.ascontiguousarray(t2_i16, dtype="<i2").tobytes())
    blob.extend(pack_ternary_matrix(w3_tern))
    blob.extend(np.ascontiguousarray(s3_i32, dtype="<i4").tobytes())
    blob.extend(np.ascontiguousarray(b3_i32, dtype="<i4").tobytes())

    assert len(blob) == REFLEX_WEIGHTS_BLOB_SIZE, f"Expected {REFLEX_WEIGHTS_BLOB_SIZE}, got {len(blob)}"
    return bytes(blob)


def eval_reflex_bitnet_py(weights_blob: bytes, features_i8: np.ndarray | Iterable[int]) -> List[int]:
    """
    Bit-exact Python reference matching Rust `unbound_common::onchain::eval_reflex_bitnet`
    and Solana sBPFv3 `unbound-reflex-prog::InferSync`.
    """
    if len(weights_blob) != REFLEX_WEIGHTS_BLOB_SIZE:
        raise ValueError(f"Expected {REFLEX_WEIGHTS_BLOB_SIZE} weight bytes, got {len(weights_blob)}")

    feat = np.asarray(list(features_i8), dtype=np.int8)
    if feat.shape != (REFLEX_IN_DIM,):
        raise ValueError(f"Expected {REFLEX_IN_DIM} i8 features, got {feat.shape}")

    x0 = np.where(feat > REFLEX_INPUT_DEADZONE, 1, np.where(feat < -REFLEX_INPUT_DEADZONE, -1, 0)).astype(np.int32)

    w1 = unpack_ternary_matrix(weights_blob, 0, REFLEX_H1_DIM, REFLEX_IN_DIM)
    t1 = np.frombuffer(weights_blob, dtype="<i2", count=REFLEX_H1_DIM, offset=32_768).astype(np.int32)
    acc1 = w1 @ x0
    x1 = np.where(acc1 > t1, 1, np.where(acc1 < -t1, -1, 0)).astype(np.int32)

    w2 = unpack_ternary_matrix(weights_blob, 33_792, REFLEX_H2_DIM, REFLEX_H1_DIM)
    t2 = np.frombuffer(weights_blob, dtype="<i2", count=REFLEX_H2_DIM, offset=66_560).astype(np.int32)
    acc2 = w2 @ x1
    x2 = np.where(acc2 > t2, 1, np.where(acc2 < -t2, -1, 0)).astype(np.int32)

    w3 = unpack_ternary_matrix(weights_blob, 67_072, REFLEX_OUT_DIM, REFLEX_H2_DIM)
    s3 = np.frombuffer(weights_blob, dtype="<i4", count=REFLEX_OUT_DIM, offset=67_584).astype(np.int64)
    b3 = np.frombuffer(weights_blob, dtype="<i4", count=REFLEX_OUT_DIM, offset=67_616).astype(np.int64)
    acc3 = (w3 @ x2).astype(np.int64)

    logits = []
    for k in range(REFLEX_OUT_DIM):
        prod = max(-(1 << 31), min((1 << 31) - 1, int(acc3[k] * s3[k])))
        val = max(-(1 << 31), min((1 << 31) - 1, prod + int(b3[k])))
        logits.append(int(val))
    return logits


def generate_synthetic_solana_dataset(
    n_samples: int = 256, seed: int = 1337
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deterministic synthetic Solana token-rug / drainer / honeypot / alpha audit dataset
    for CI distillation and Devnet smoke drills.
    Feature buckets (256 i8 slots):
      - 0..32:   Mint/freeze authority & upgradeability signals
      - 32..64:  Transfer-hook / drainer bytecode signatures
      - 64..96:  LP concentration & unlock cliffs
      - 96..128: Wash-volume & circular trading entropy
      - 128..192: Healthy holder dispersion & immutable verification flags
      - 192..256: Alpha momentum & organic liquidity depth
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(-30, 31, size=(n_samples, REFLEX_IN_DIM), dtype=np.int16)
    Y = np.zeros((n_samples, REFLEX_OUT_DIM), dtype=np.float32)

    for i in range(n_samples):
        cls = i % 6  # 0=safe, 1=rug, 2=honeypot, 3=drainer, 4=lp_pull, 5=wash+alpha
        if cls == 0:  # Safe immutable protocol
            X[i, 128:192] = rng.integers(50, 120, size=64)
            X[i, 0:64] = rng.integers(-110, -40, size=64)
            Y[i] = [1.0, -1.0, -1.0, -1.0, -1.0, -0.8, 0.4, 0.9]
        elif cls == 1:  # Mint/freeze authority rug
            X[i, 0:32] = rng.integers(60, 125, size=32)
            X[i, 128:160] = rng.integers(-110, -50, size=32)
            Y[i] = [-1.0, 1.0, 0.3, 0.1, 0.5, 0.2, -0.9, 0.9]
        elif cls == 2:  # Honeypot / freeze-hook
            X[i, 0:16] = rng.integers(50, 120, size=16)
            X[i, 32:48] = rng.integers(60, 125, size=16)
            Y[i] = [-1.0, 0.6, 1.0, 0.4, 0.2, 0.1, -1.0, 0.85]
        elif cls == 3:  # Drainer hook bytecode
            X[i, 32:64] = rng.integers(70, 126, size=32)
            Y[i] = [-1.0, 0.7, 0.5, 1.0, 0.2, 0.0, -1.0, 0.95]
        elif cls == 4:  # LP pull risk
            X[i, 64:96] = rng.integers(65, 125, size=32)
            Y[i] = [-0.9, 0.8, 0.1, 0.0, 1.0, 0.3, -0.8, 0.88]
        else:  # High alpha / wash mix
            X[i, 96:128] = rng.integers(45, 110, size=32)
            X[i, 192:256] = rng.integers(60, 125, size=64)
            Y[i] = [0.2, -0.3, -0.6, -0.8, -0.3, 0.9, 1.0, 0.8]

    return np.clip(X, -127, 127).astype(np.int8), Y


def load_teacher_jsonl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        xs.append(np.asarray(row["features_i8"], dtype=np.int8))
        ys.append(np.asarray(row["teacher_logits"], dtype=np.float32))
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


def train_ternary_reflex_ste(
    X_i8: np.ndarray,
    Y_target: np.ndarray,
    epochs: int = 25,
    lr: float = 0.04,
    seed: int = 42,
) -> Tuple[bytes, dict]:
    """Trains the 256 -> 512 -> 256 -> 8 ternary BitNet via Straight-Through Estimator (STE)."""
    rng = np.random.default_rng(seed)
    X_tern = np.where(
        X_i8 > REFLEX_INPUT_DEADZONE,
        1.0,
        np.where(X_i8 < -REFLEX_INPUT_DEADZONE, -1.0, 0.0),
    ).astype(np.float32)

    w1 = rng.normal(0.0, 0.15, size=(REFLEX_H1_DIM, REFLEX_IN_DIM)).astype(np.float32)
    w2 = rng.normal(0.0, 0.12, size=(REFLEX_H2_DIM, REFLEX_H1_DIM)).astype(np.float32)
    w3 = rng.normal(0.0, 0.15, size=(REFLEX_OUT_DIM, REFLEX_H2_DIM)).astype(np.float32)
    b3 = np.zeros((REFLEX_OUT_DIM,), dtype=np.float32)

    t1 = np.full((REFLEX_H1_DIM,), 4, dtype=np.int16)
    t2 = np.full((REFLEX_H2_DIM,), 6, dtype=np.int16)

    n = len(X_tern)
    initial_loss = 0.0
    final_loss = 0.0

    for ep in range(epochs):
        w1_q = ste_ternarize(w1).astype(np.float32)
        w2_q = ste_ternarize(w2).astype(np.float32)
        w3_q = ste_ternarize(w3).astype(np.float32)

        z1 = X_tern @ w1_q.T
        a1 = np.where(z1 > t1, 1.0, np.where(z1 < -t1, -1.0, 0.0)).astype(np.float32)
        z2 = a1 @ w2_q.T
        a2 = np.where(z2 > t2, 1.0, np.where(z2 < -t2, -1.0, 0.0)).astype(np.float32)
        pred = (a2 @ w3_q.T) / 32.0 + b3

        err = pred - Y_target
        loss = float(np.mean(err * err))
        if ep == 0:
            initial_loss = loss
        final_loss = loss

        # Straight-Through Estimator backward pass
        d_pred = (2.0 / (n * REFLEX_OUT_DIM)) * err
        dw3 = (d_pred.T @ a2) / 32.0
        db3 = np.sum(d_pred, axis=0)

        da2 = (d_pred @ w3_q) / 32.0
        dz2 = da2 * (np.abs(z2) <= 48.0).astype(np.float32)
        dw2 = dz2.T @ a1

        da1 = dz2 @ w2_q
        dz1 = da1 * (np.abs(z1) <= 48.0).astype(np.float32)
        dw1 = dz1.T @ X_tern

        w3 -= lr * dw3
        b3 -= lr * db3
        w2 -= lr * 0.5 * dw2
        w1 -= lr * 0.5 * dw1

    w1_q = ste_ternarize(w1)
    w2_q = ste_ternarize(w2)
    w3_q = ste_ternarize(w3)
    s3_i32 = np.full((REFLEX_OUT_DIM,), 4, dtype=np.int32)
    b3_i32 = np.round(b3 * 128.0).astype(np.int32)

    blob = pack_reflex_weights_blob(w1_q, t1, w2_q, t2, w3_q, s3_i32, b3_i32)
    sha256_hex = hashlib.sha256(blob).hexdigest()
    return blob, {
        "weights_bytes": len(blob),
        "total_params": 264_192,
        "epochs": epochs,
        "initial_mse": round(initial_loss, 6),
        "final_mse": round(final_loss, 6),
        "distill_sha256": sha256_hex,
    }


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="UNBOUND-L1 1.58-bit Ternary Reflex BitNet Distiller")
    p.add_argument("--teacher-jsonl", type=Path, default=None, help="Optional UNBOUND-35B teacher labels JSONL")
    p.add_argument("--out", type=Path, required=True, help="Output 67,648-byte reflex_weights.bin path")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    if args.teacher_jsonl is not None:
        X, Y = load_teacher_jsonl(args.teacher_jsonl)
    else:
        X, Y = generate_synthetic_solana_dataset(n_samples=args.samples, seed=args.seed)

    blob, metrics = train_ternary_reflex_ste(X, Y, epochs=args.epochs, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(json.dumps({"out": str(args.out), **metrics}, indent=2))


if __name__ == "__main__":
    main()
