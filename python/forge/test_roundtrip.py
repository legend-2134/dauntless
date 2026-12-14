"""
Cross-language Python->Rust bit-exact GGUF pack/unpack round-trip tests
and TableFree x OBLITERATUS BF16 streaming delta-grafting tests.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gguf_q4k_pack import (
    ARCHIVE_MAGIC,
    DEFAULT_CHUNK_SIZE,
    GGML_LAYOUT,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    pack_gguf_file,
)
from graft_tablefree_obliteratus import (
    DEFAULT_BASE_REVISION,
    DEFAULT_OBLITERATUS_REVISION,
    DEFAULT_TABLEFREE_REVISION,
    MIN_LLAMA_CPP_BUILD,
    bf16_bytes_to_f32,
    f32_to_bf16_bytes,
    graft_streaming,
    index_safetensors_dir,
    parse_llama_build_number,
    read_tensor_f32,
    write_safetensors_shard,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def build_synthetic_gguf(rng: np.random.Generator) -> bytes:
    """Constructs a valid GGUF v3 file with aligned Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32 tensors."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3

    tensor_specs = [
        ("blk.0.attn_q.weight", (256, 32), GGML_TYPE_Q4_K),
        ("blk.0.ffn_gate.weight", (256, 16), GGML_TYPE_Q5_K),
        ("blk.0.ffn_down.weight", (256, 20), GGML_TYPE_Q6_K),
        ("blk.0.attn_k.weight", (32, 64), GGML_TYPE_Q8_0),
        ("blk.0.attn_norm.weight", (2048,), GGML_TYPE_F32),
        ("blk.0.ffn_norm.weight", (2048,), GGML_TYPE_BF16),
        ("token_embd.weight", (128, 32), GGML_TYPE_F16),
    ]

    # 3 KV metadata entries including array and alignment
    buf.extend(struct.pack("<QQ", len(tensor_specs), 3))

    def write_str(s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)

    # KV 1: general.architecture = "qwen4moe"
    write_str("general.architecture")
    buf.extend(struct.pack("<I", 8))
    write_str("qwen4moe")

    # KV 2: general.alignment = 32
    write_str("general.alignment")
    buf.extend(struct.pack("<II", 4, 32))

    # KV 3: tokenizer.scores (array of 4 float32)
    write_str("tokenizer.scores")
    buf.extend(struct.pack("<IIQ", 9, 6, 4))
    for v in (0.1, 0.2, 0.3, 0.4):
        buf.extend(struct.pack("<f", v))

    rel_offset = 0
    payloads = []
    for name, dims, gtype in tensor_specs:
        n_elems = 1
        for d in dims:
            n_elems *= d
        be, bb = GGML_LAYOUT[gtype]
        n_bytes = (n_elems // be) * bb

        write_str(name)
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", gtype, rel_offset))

        # Structured-yet-random data so zstd gets real byte-plane compression gains
        raw = rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tobytes()
        payloads.append((rel_offset, raw))
        nxt = rel_offset + n_bytes
        rem = nxt % 32
        rel_offset = nxt if rem == 0 else nxt + (32 - rem)

    rem = len(buf) % 32
    if rem != 0:
        buf.extend(b"\x00" * (32 - rem))
    data_start = len(buf)

    for rel, raw in payloads:
        target = data_start + rel
        if len(buf) < target:
            buf.extend(b"\x00" * (target - len(buf)))
        buf.extend(raw)

    return bytes(buf)


def ensure_rust_unpack_binary() -> Path:
    subprocess.run(
        ["cargo", "build", "-p", "unbound-common", "--bin", "unbound-unpack-verify"],
        cwd=str(WORKSPACE_ROOT),
        check=True,
    )
    bin_path = WORKSPACE_ROOT / "target" / "debug" / "unbound-unpack-verify"
    assert bin_path.exists(), f"Missing Rust unpack binary at {bin_path}"
    return bin_path


def test_python_pack_rust_unpack_bit_exact_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(1337)
    gguf_bytes = build_synthetic_gguf(rng)
    orig_sha = hashlib.sha256(gguf_bytes).hexdigest()

    in_gguf = tmp_path / "synthetic_qwen4.gguf"
    in_gguf.write_bytes(gguf_bytes)

    chunks_dir = tmp_path / "chunks"
    py_meta = pack_gguf_file(
        gguf_path=in_gguf,
        out_dir=chunks_dir,
        segment_size=8192,
        zstd_level=9,
        chunk_size=DEFAULT_CHUNK_SIZE,
    )

    assert py_meta["gguf_sha256"] == orig_sha
    assert py_meta["total_chunks"] >= 3
    cloak_key_hex = py_meta["cloak_key"]
    assert cloak_key_hex != "00" * 32, "default pack must generate non-zero ChaCha20 cloak_key"

    # Verify every non-final chunk is 3,904 bytes AND chunk 0 is cloaked (hides archive magic!)
    chunk0 = (chunks_dir / "chunk_00000000.bin").read_bytes()
    assert not chunk0.startswith(ARCHIVE_MAGIC), "chunk 0 must be ChaCha20 cloaked before reveal!"
    for idx in range(py_meta["total_chunks"] - 1):
        c_bytes = (chunks_dir / f"chunk_{idx:08d}.bin").read_bytes()
        assert len(c_bytes) == DEFAULT_CHUNK_SIZE

    # Delete off-chain JSON to prove Rust reconstructs 100% from cloaked chunks + on-chain cloak_key!
    (chunks_dir / "manifest_meta.json").unlink()

    rust_bin = ensure_rust_unpack_binary()
    out_gguf = tmp_path / "reconstructed.gguf"
    proc = subprocess.run(
        [str(rust_bin), str(chunks_dir), str(out_gguf), cloak_key_hex],
        capture_output=True,
        text=True,
        check=True,
    )
    rust_res = json.loads(proc.stdout.strip())

    assert rust_res["cloaked"] is True
    assert rust_res["chunk_count"] == py_meta["total_chunks"]
    assert rust_res["archive_bytes"] == py_meta["archive_bytes"]
    assert rust_res["merkle_root"] == py_meta["merkle_root"], "Cross-language cloaked Merkle root mismatch!"
    assert rust_res["gguf_sha256"] == orig_sha, "Cross-language GGUF SHA-256 mismatch!"
    assert out_gguf.read_bytes() == gguf_bytes, "Reconstructed GGUF differs from original!"


def test_tablefree_x_obliteratus_streaming_bf16_graft(tmp_path: Path) -> None:
    tf_dir = tmp_path / "tablefree"
    ob_dir = tmp_path / "obliteratus"
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "grafted"
    for d in (tf_dir, ob_dir, base_dir):
        d.mkdir()

    # Donor config with ple_layer_ids=[], MTP key, and vision_config that must be stripped
    (tf_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForCausalLM"],
                "ple_layer_ids": [],
                "num_nextn_predict_layers": 1,
                "vision_config": {"depth": 32},
                "hidden_size": 16,
            }
        ),
        encoding="utf-8",
    )

    w_tf = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    w_base = np.full((8, 8), 0.5, dtype=np.float32)
    w_ob = np.full((8, 8), 1.0, dtype=np.float32)  # delta = +0.5
    alpha = 0.8  # expected = w_tf + 0.4

    write_safetensors_shard(
        tf_dir / "model.safetensors",
        [
            ("model.layers.0.self_attn.q_proj.weight", "BF16", (8, 8), f32_to_bf16_bytes(w_tf)),
            ("model.embed_tokens.weight", "BF16", (4, 8), f32_to_bf16_bytes(np.ones((4, 8), dtype=np.float32))),
            ("mtp.layers.0.weight", "BF16", (8, 8), f32_to_bf16_bytes(np.ones((8, 8), dtype=np.float32))),
            ("per_layer_token_embd.weight", "BF16", (4, 8), f32_to_bf16_bytes(np.ones((4, 8), dtype=np.float32))),
            ("visual.patch_embed.proj.weight", "BF16", (4, 4), f32_to_bf16_bytes(np.ones((4, 4), dtype=np.float32))),
            ("model.visual.blocks.0.weight", "BF16", (4, 4), f32_to_bf16_bytes(np.ones((4, 4), dtype=np.float32))),
            ("vision_tower.encoder.weight", "BF16", (4, 4), f32_to_bf16_bytes(np.ones((4, 4), dtype=np.float32))),
        ],
    )
    write_safetensors_shard(
        base_dir / "model.safetensors",
        [("model.layers.0.self_attn.q_proj.weight", "BF16", (8, 8), f32_to_bf16_bytes(w_base))],
    )
    write_safetensors_shard(
        ob_dir / "model.safetensors",
        [("model.layers.0.self_attn.q_proj.weight", "BF16", (8, 8), f32_to_bf16_bytes(w_ob))],
    )

    summary = graft_streaming(tf_dir, ob_dir, base_dir, out_dir, alpha=alpha, max_shard_bytes=128)
    assert summary["grafted_tensors"] == 1
    assert summary["passthrough_tensors"] == 1
    assert summary["output_tensor_count"] == 2
    assert summary["stripped_vision_tensors"] == 3
    assert summary["stripped_ple_tensors"] == 1
    assert summary["stripped_mtp_tensors"] == 1
    assert summary["stripped_tensors"] == 5
    assert summary["ple_layer_ids"] == []

    out_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["ple_layer_ids"] == []
    assert "num_nextn_predict_layers" not in out_cfg
    assert "vision_config" not in out_cfg

    out_idx = index_safetensors_dir(out_dir)
    for forbidden in (
        "mtp.layers.0.weight",
        "per_layer_token_embd.weight",
        "visual.patch_embed.proj.weight",
        "model.visual.blocks.0.weight",
        "vision_tower.encoder.weight",
    ):
        assert forbidden not in out_idx
    assert "model.layers.0.self_attn.q_proj.weight" in out_idx

    got = read_tensor_f32(out_idx["model.layers.0.self_attn.q_proj.weight"])
    expected = bf16_bytes_to_f32(f32_to_bf16_bytes(w_tf), (8, 8)) + np.float32(alpha) * (
        bf16_bytes_to_f32(f32_to_bf16_bytes(w_ob), (8, 8))
        - bf16_bytes_to_f32(f32_to_bf16_bytes(w_base), (8, 8))
    )
    np.testing.assert_allclose(got, expected, atol=1e-2)


def test_pinned_revisions_safe_open_and_llama_version_gate() -> None:
    assert DEFAULT_BASE_REVISION == "849378c8db0d4537b7c6731738147378729d8920"
    assert DEFAULT_OBLITERATUS_REVISION == "e933657bd3d583d63f6f45333f68a47b7f87408f"
    assert DEFAULT_TABLEFREE_REVISION == "main"
    assert MIN_LLAMA_CPP_BUILD == 13006

    # Verify grafter never imports or calls load_file
    src = (Path(__file__).parent / "graft_tablefree_obliteratus.py").read_text(encoding="utf-8")
    assert "safe_open" in src
    assert "from safetensors" in src
    assert "load_file(" not in src

    assert parse_llama_build_number("version: 13006 (abc1234)") == 13006
    assert parse_llama_build_number("llama-quantize b13142") == 13142
    with pytest.raises(RuntimeError):
        parse_llama_build_number("no version string here")


def test_zstd22_ram_worker_cap_prevents_oom() -> None:
    from gguf_q4k_pack import safe_zstd_workers

    # When available RAM < 36 GiB, zstd -22 MUST cap threads tightly even if caller requests 16
    assert safe_zstd_workers(zstd_level=22, requested_workers=16, available_ram_gib=4.5) == 1
    assert safe_zstd_workers(zstd_level=22, requested_workers=16, available_ram_gib=18.0) <= 2
    assert safe_zstd_workers(zstd_level=22, requested_workers=16, available_ram_gib=30.0) <= 4
    assert safe_zstd_workers(zstd_level=22, requested_workers=None, available_ram_gib=8.0) == 1
    # When plenty of RAM (>= 36 GiB), allows up to cpu_count (capped at 8 default)
    assert safe_zstd_workers(zstd_level=22, requested_workers=None, available_ram_gib=64.0) >= 1
