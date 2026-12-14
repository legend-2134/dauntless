"""
Bit-exact Python <-> Rust ternary BitNet reflex logit parity tests (`M8.4`).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from distill_reflex_bitnet import (
    REFLEX_IN_DIM,
    REFLEX_WEIGHTS_BLOB_SIZE,
    eval_reflex_bitnet_py,
    generate_synthetic_solana_dataset,
    train_ternary_reflex_ste,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def ensure_rust_reflex_verify_binary() -> Path:
    subprocess.run(
        ["cargo", "build", "-p", "unbound-common", "--bin", "unbound-reflex-verify"],
        cwd=str(WORKSPACE_ROOT),
        check=True,
    )
    bin_path = WORKSPACE_ROOT / "target" / "debug" / "unbound-reflex-verify"
    assert bin_path.exists(), f"Missing Rust binary {bin_path}"
    return bin_path


def test_python_distill_and_bit_exact_rust_reflex_logit_parity(tmp_path: Path) -> None:
    X, Y = generate_synthetic_solana_dataset(n_samples=192, seed=2026)
    blob, metrics = train_ternary_reflex_ste(X, Y, epochs=20, seed=42)

    assert len(blob) == REFLEX_WEIGHTS_BLOB_SIZE == 67_648
    assert metrics["final_mse"] < metrics["initial_mse"], (
        f"STE training should reduce MSE: {metrics}"
    )

    weights_path = tmp_path / "reflex_weights.bin"
    weights_path.write_bytes(blob)

    rust_bin = ensure_rust_reflex_verify_binary()

    # Assert bit-exact [i32; 8] logit equality across 10 diverse feature vectors
    rng = np.random.default_rng(999)
    test_vectors = [X[i] for i in range(6)] + [
        rng.integers(-127, 128, size=(REFLEX_IN_DIM,), dtype=np.int8) for _ in range(4)
    ]

    for idx, vec in enumerate(test_vectors):
        py_logits = eval_reflex_bitnet_py(blob, vec)
        feat_path = tmp_path / f"feat_{idx}.json"
        feat_path.write_text(json.dumps([int(v) for v in vec]), encoding="utf-8")

        proc = subprocess.run(
            [str(rust_bin), str(weights_path), str(feat_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_logits = json.loads(proc.stdout.strip())
        assert rust_logits == py_logits, (
            f"Bit-exact logit mismatch on vector {idx}: py={py_logits} vs rust={rust_logits}"
        )
