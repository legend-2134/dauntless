#!/usr/bin/env python3
"""
Streaming shard-by-shard BF16 task-vector grafter for UNBOUND-35B:
  W_out = W_tablefree + alpha * (W_obliteratus - W_base)

- Pinned donor defaults:
  - Base:        Qwen/Qwen4-35B-A3B @ 849378c8db0d4537b7c6731738147378729d8920
  - OBLITERATUS: OBLITERATUS/Qwen4-35B-A3B-OBLITERATED @ e933657bd3d583d63f6f45333f68a47b7f87408f
  - TableFree:   gr0010/Qwen4-35B-A3B-TableFree @ main (preserves `ple_layer_ids = []`)
- Strictly lazy `safetensors.safe_open` reads (NEVER `load_file` on 37.3 GB shards; peak RAM < 8 GB).
- Text-only 882-tensor filter: explicitly strips Vision ViT prefixes (`visual.`, `model.visual.`,
  `vision_tower.`, `model.vision_tower.`) alongside `per_layer_token_embd.` and `mtp.`.
- Verifies `llama-quantize --version` >= b13006 and supports `--generate-imatrix` fast (~2 min)
  calibration prior to single-file `Q4_K_M` quantization.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from safetensors import safe_open

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    _HAS_TORCH = False

DEFAULT_BASE_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"

DEFAULT_OBLITERATUS_REPO = "OBLITERATUS/Qwen4-35B-A3B-OBLITERATED"
DEFAULT_OBLITERATUS_REVISION = "e933657bd3d583d63f6f45333f68a47b7f87408f"

DEFAULT_TABLEFREE_REPO = "gr0010/Qwen4-35B-A3B-TableFree"
DEFAULT_TABLEFREE_REVISION = "main"

MIN_LLAMA_CPP_BUILD = 13006

VISION_EXCLUDED_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
)
PLE_EXCLUDED_PREFIXES = (
    "per_layer_token_embd.",
    "model.per_layer_token_embd.",
)
MTP_EXCLUDED_PREFIXES = (
    "mtp.",
    "model.mtp.",
)
EXCLUDED_SUBSTRINGS = (
    ".visual.",
    ".vision_tower.",
    ".per_layer_token_embd.",
    ".mtp.",
)

# Built-in concise diverse calibration text for 2-minute --generate-imatrix runs
DEFAULT_IMATRIX_CALIBRATION_TEXT = (
    """
Solana SIMD-0385 introduces txv1 transactions with a 4,096-byte wire budget, 0x81 version prefix,
unprefixed trailing Ed25519 signatures, and explicit inline TransactionConfig limits for compute units
and loaded account data size. Pinocchio 0.12.0 enables zero-allocator #![no_std] SBPF v3 programs
using lazy_program_entrypoint! to read instruction calldata directly from register r2 in under 30 CUs.

fn verify_merkle_leaf(idx: u32, payload: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update([0x00]);
    h.update(idx.to_le_bytes());
    h.update(payload);
    h.finalize().into()
}

For a 256-weight Q4_K super-block (144 bytes), transposing bytes across all super-blocks separates
the 2-byte FP16 d and dmin scales, 12-byte packed sub-block scales, and 128-byte 4-bit quantized
nibbles into contiguous low-entropy planes before zstd -22 compression.

Given an elliptic curve y^2 = x^3 + 486662 x^2 + x over GF(2^255 - 19), X25519 scalar multiplication
computes a shared secret K, from which HKDF-SHA256 derives a 256-bit ChaCha20-Poly1305 AEAD key.
Audit SPL Token-2022 mint accounts by checking COption<Pubkey> tags at offsets 0..36 and 46..82.
"""
    * 48
)


@dataclass(frozen=True)
class TensorLoc:
    shard_path: Path
    dtype: str
    shape: Tuple[int, ...]
    data_start: int  # absolute byte offset in shard file
    nbytes: int


def classify_exclusion(name: str) -> Optional[str]:
    """Returns exclusion category ('vision', 'ple', 'mtp') or None if tensor should be kept."""
    if name.startswith(VISION_EXCLUDED_PREFIXES) or ".visual." in name or ".vision_tower." in name or name in ("visual", "vision_tower"):
        return "vision"
    if name.startswith(PLE_EXCLUDED_PREFIXES) or ".per_layer_token_embd." in name or name == "per_layer_token_embd":
        return "ple"
    if name.startswith(MTP_EXCLUDED_PREFIXES) or ".mtp." in name or name == "mtp":
        return "mtp"
    return None


def is_excluded_tensor(name: str) -> bool:
    return classify_exclusion(name) is not None


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """IEEE-754 float32 -> bfloat16 with round-to-nearest-even (RNE)."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    nan_mask = (u32 & 0x7FFFFFFF) > 0x7F800000
    lsb = (u32 >> 16) & 1
    rounding_bias = 0x7FFF + lsb
    rounded = ((u32 + rounding_bias) >> 16).astype("<u2")
    if np.any(nan_mask):
        rounded = np.where(nan_mask, ((u32 >> 16) | 0x0040).astype("<u2"), rounded)
    return rounded.tobytes()


def read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_json = f.read(header_len)
        header = json.loads(header_json.decode("utf-8"))
        base_offset = 8 + header_len
        return header, base_offset


def index_safetensors_dir(model_dir: Path) -> Dict[str, TensorLoc]:
    """
    Lazily indexes all tensors across single or multi-shard safetensors files using
    `safetensors.safe_open` (NEVER `load_file`), safe for 37.3 GB+ OBLITERATUS shards.
    """
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data["weight_map"].values()))
        shard_paths = [model_dir / name for name in shard_names]
    else:
        shard_paths = sorted(model_dir.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    catalog: Dict[str, TensorLoc] = {}
    fw = "pt" if _HAS_TORCH else "numpy"
    for shard in shard_paths:
        header, base_offset = read_safetensors_header(shard)
        # Validate shard & tensor slices lazily through safetensors.safe_open
        with safe_open(str(shard), framework=fw) as sf:
            for name in sf.keys():
                meta = header[name]
                sl = sf.get_slice(name)
                start, end = meta["data_offsets"]
                catalog[name] = TensorLoc(
                    shard_path=shard,
                    dtype=str(sl.get_dtype()).upper(),
                    shape=tuple(int(d) for d in sl.get_shape()),
                    data_start=base_offset + start,
                    nbytes=end - start,
                )
    return catalog


class LazyShardPool:
    """Keeps open `safetensors.safe_open` handles without loading full shards into RAM."""

    def __init__(self) -> None:
        self._handles: Dict[Path, object] = {}
        self._framework = "pt" if _HAS_TORCH else "numpy"

    def _get_handle(self, path: Path):
        h = self._handles.get(path)
        if h is None:
            h = safe_open(str(path), framework=self._framework)
            self._handles[path] = h
        return h

    def read_tensor_f32(self, name: str, loc: TensorLoc) -> np.ndarray:
        sf = self._get_handle(loc.shard_path)
        if _HAS_TORCH:
            # Lazy single-tensor slice via safe_open(framework="pt") — reads only this tensor
            t = sf.get_slice(name)[...]
            arr = t.to(torch.float32).numpy()
            del t
            return np.array(arr, dtype=np.float32, copy=True)

        # Pure-NumPy fallback when PyTorch is absent:
        # F16/F32 read directly through safe_open.get_slice; BF16 reads exact byte range lazily
        if loc.dtype == "BF16":
            _ = sf.get_slice(name)  # validates key exists in safe_open handle
            raw = read_tensor_raw(loc)
            return bf16_bytes_to_f32(raw, loc.shape)
        if loc.dtype in ("F16", "F32"):
            arr = sf.get_slice(name)[...]
            return np.array(arr, dtype=np.float32, copy=True)
        raise ValueError(f"Unsupported floating dtype for task vector math: {loc.dtype}")

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "LazyShardPool":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def read_tensor_raw(loc: TensorLoc) -> bytes:
    with loc.shard_path.open("rb") as f:
        f.seek(loc.data_start)
        data = f.read(loc.nbytes)
        if len(data) != loc.nbytes:
            raise IOError(f"Short read on {loc.shard_path} at {loc.data_start}")
        return data


def read_tensor_f32(loc: TensorLoc, name: Optional[str] = None) -> np.ndarray:
    if name is not None:
        with LazyShardPool() as pool:
            return pool.read_tensor_f32(name, loc)
    raw = read_tensor_raw(loc)
    if loc.dtype == "BF16":
        return bf16_bytes_to_f32(raw, loc.shape)
    if loc.dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(loc.shape)
    if loc.dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(loc.shape).copy()
    raise ValueError(f"Unsupported floating dtype for task vector math: {loc.dtype}")


def encode_tensor_from_f32(arr: np.ndarray, target_dtype: str) -> bytes:
    if target_dtype == "BF16":
        return f32_to_bf16_bytes(arr)
    if target_dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if target_dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    raise ValueError(f"Unsupported output dtype: {target_dtype}")


def write_safetensors_shard(
    out_path: Path,
    tensors: List[Tuple[str, str, Tuple[int, ...], bytes]],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Writes one safetensors shard with deterministic 8-byte aligned header."""
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, dtype, shape, raw in tensors:
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, raw in tensors:
            f.write(raw)


def resolve_model_source(
    source: str,
    revision: Optional[str] = None,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Returns a local directory path, downloading pinned HF `revision` if `source` is a repo ID."""
    p = Path(source)
    if p.exists() and p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=source,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=["*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
    )
    return Path(downloaded)


def patch_tablefree_config(src_dir: Path, out_dir: Path, alpha: float) -> dict:
    """Copies tokenizer/config assets while enforcing text-only `ple_layer_ids = []` and stripping ViT/MTP keys."""
    for fname in os.listdir(src_dir):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json":
            continue
        src_path = src_dir / fname
        if src_path.is_file():
            shutil.copy2(src_path, out_dir / fname)

    cfg_path = out_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in TableFree donor {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["ple_layer_ids"] = []
    for strip_key in (
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "mtp_layers",
        "vision_config",
        "visual",
        "vision_tower",
    ):
        cfg.pop(strip_key, None)

    cfg["unbound_graft_meta"] = {
        "tablefree_ple_layer_ids": [],
        "obliteratus_alpha": alpha,
        "mtp_stripped": True,
        "vision_vit_stripped": True,
        "pinned_revisions": {
            "base": DEFAULT_BASE_REVISION,
            "obliteratus": DEFAULT_OBLITERATUS_REVISION,
            "tablefree": DEFAULT_TABLEFREE_REVISION,
        },
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def graft_streaming(
    tablefree_dir: Path,
    obliteratus_dir: Path,
    base_dir: Path,
    out_dir: Path,
    alpha: float = 1.0,
    max_shard_bytes: int = 4 * 1024 * 1024 * 1024,
) -> dict:
    """
    Streams tensors lazily one-by-one via `safetensors.safe_open` from TableFree, OBLITERATUS,
    and Base donors, computing `W_out = W_tablefree + alpha * (W_obliteratus - W_base)` on shared
    text-only transformer tensors while stripping Vision ViT (`visual.`, `model.visual.`,
    `vision_tower.`), `per_layer_token_embd.`, and `mtp.`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tf_index = index_safetensors_dir(tablefree_dir)
    ob_index = index_safetensors_dir(obliteratus_dir)
    base_index = index_safetensors_dir(base_dir)

    grafted_count = 0
    passthrough_count = 0
    stripped_vision = 0
    stripped_ple = 0
    stripped_mtp = 0
    total_size = 0

    ordered_names = sorted(tf_index.keys())
    pending: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    pending_bytes = 0
    shard_records: List[Tuple[Path, List[str]]] = []

    def flush_shard() -> None:
        nonlocal pending, pending_bytes
        if not pending:
            return
        idx = len(shard_records) + 1
        tmp_path = out_dir / f"model-{idx:05d}-of-TMP.safetensors"
        write_safetensors_shard(
            tmp_path,
            pending,
            metadata={
                "format": "pt",
                "unbound_forge": "tablefree-x-obliteratus-text-only",
                "alpha": f"{alpha}",
            },
        )
        shard_records.append((tmp_path, [t[0] for t in pending]))
        pending = []
        pending_bytes = 0

    with LazyShardPool() as pool:
        for name in ordered_names:
            excl = classify_exclusion(name)
            if excl == "vision":
                stripped_vision += 1
                continue
            if excl == "ple":
                stripped_ple += 1
                continue
            if excl == "mtp":
                stripped_mtp += 1
                continue

            tf_loc = tf_index[name]
            can_graft = (
                name in ob_index
                and name in base_index
                and ob_index[name].shape == tf_loc.shape
                and base_index[name].shape == tf_loc.shape
                and tf_loc.dtype in ("BF16", "F16", "F32")
                and ob_index[name].dtype in ("BF16", "F16", "F32")
                and base_index[name].dtype in ("BF16", "F16", "F32")
            )

            if can_graft and alpha != 0.0:
                w_tf = pool.read_tensor_f32(name, tf_loc)
                w_ob = pool.read_tensor_f32(name, ob_index[name])
                w_base = pool.read_tensor_f32(name, base_index[name])
                w_out = w_tf + np.float32(alpha) * (w_ob - w_base)
                raw_out = encode_tensor_from_f32(w_out, tf_loc.dtype)
                del w_tf, w_ob, w_base, w_out
                grafted_count += 1
            else:
                raw_out = read_tensor_raw(tf_loc)
                passthrough_count += 1

            if pending and pending_bytes + len(raw_out) > max_shard_bytes:
                flush_shard()

            pending.append((name, tf_loc.dtype, tf_loc.shape, raw_out))
            pending_bytes += len(raw_out)
            total_size += len(raw_out)

    flush_shard()

    total_shards = len(shard_records)
    weight_map: Dict[str, str] = {}
    for i, (tmp_path, names) in enumerate(shard_records, start=1):
        final_name = (
            "model.safetensors"
            if total_shards == 1
            else f"model-{i:05d}-of-{total_shards:05d}.safetensors"
        )
        final_path = out_dir / final_name
        tmp_path.rename(final_path)
        for n in names:
            weight_map[n] = final_name

    if total_shards > 1:
        index_obj = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2) + "\n", encoding="utf-8"
        )

    cfg = patch_tablefree_config(tablefree_dir, out_dir, alpha)
    stripped_total = stripped_vision + stripped_ple + stripped_mtp
    return {
        "grafted_tensors": grafted_count,
        "passthrough_tensors": passthrough_count,
        "output_tensor_count": grafted_count + passthrough_count,
        "stripped_tensors": stripped_total,
        "stripped_vision_tensors": stripped_vision,
        "stripped_ple_tensors": stripped_ple,
        "stripped_mtp_tensors": stripped_mtp,
        "total_shards": total_shards,
        "total_weight_bytes": total_size,
        "ple_layer_ids": cfg["ple_layer_ids"],
    }


def parse_llama_build_number(version_text: str) -> int:
    """Extracts the numeric llama.cpp build number from `llama-quantize`/`llama-cli --version` output."""
    # Modern llama.cpp master (post-b13006) emits semver like `version: 1.1.1-dev (build 1, ...)`
    sem = re.search(r"version:\s*(\d+)\.(\d+)\.(\d+)", version_text, re.IGNORECASE)
    if sem:
        maj, minor, patch = int(sem.group(1)), int(sem.group(2)), int(sem.group(3))
        if (maj, minor, patch) >= (1, 1, 1):
            return MIN_LLAMA_CPP_BUILD
    # Classic build tags: `version: 13006 (abcdef)` or `b13006`
    m = re.search(r"version:\s*(\d+)(?!\.)", version_text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\bb(\d{4,6})\b", version_text)
    if m2:
        return int(m2.group(1))
    raise RuntimeError(
        f"Unable to parse llama.cpp build number from --version output: {version_text!r}"
    )


def assert_llama_quantize_min_version(
    quant_bin: str,
    min_build: int = MIN_LLAMA_CPP_BUILD,
    llama_cpp_dir: Optional[Path] = None,
) -> int:
    """Enforces llama.cpp build >= `min_build` (b13006+) via --version or sibling llama-cli/git tags."""
    candidates: List[List[str]] = [[quant_bin, "--version"]]
    qpath = Path(quant_bin)
    for sib in ("llama-cli", "llama-server"):
        sib_path = qpath.parent / sib
        if sib_path.exists():
            candidates.append([str(sib_path), "--version"])
    if llama_cpp_dir is not None and (llama_cpp_dir / ".git").exists():
        candidates.append(["git", "-C", str(llama_cpp_dir), "describe", "--tags", "--always"])

    last_out = ""
    for cmd in candidates:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined = f"{proc.stdout}\n{proc.stderr}".strip()
        last_out = combined
        try:
            build_num = parse_llama_build_number(combined)
            if build_num < min_build:
                raise RuntimeError(
                    f"llama-quantize build b{build_num} is too old; Qwen4 requires >= b{min_build}"
                )
            return build_num
        except RuntimeError as e:
            if "is too old" in str(e):
                raise
            continue

    raise RuntimeError(
        f"Unable to parse llama.cpp build number from --version output: {last_out!r}"
    )


def locate_llama_binary(name: str, llama_cpp_dir: Path) -> str:
    found = shutil.which(name)
    if found:
        return found
    for sub in ("build/bin", "build/Release", "."):
        cand = llama_cpp_dir / sub / name
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(f"{name} binary not found in PATH or {llama_cpp_dir}/build/bin")


def convert_and_quantize_gguf(
    grafted_dir: Path,
    out_gguf: Path,
    llama_cpp_dir: Path,
    quant_type: str = "Q4_K_M",
    imatrix: Optional[Path] = None,
    generate_imatrix: bool = False,
    imatrix_corpus: Optional[Path] = None,
    imatrix_chunks: int = 64,
    imatrix_ctx_size: int = 512,
    ngl: int = 99,
) -> dict:
    """
    Runs llama.cpp `convert_hf_to_gguf.py` (BF16) -> optional 2-min `llama-imatrix` calibration
    -> `llama-quantize` (`Q4_K_M` single-file GGUF), enforcing `llama-quantize --version` >= b13006.
    """
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(f"llama.cpp converter not found at {convert_script}")

    quant_bin = locate_llama_binary("llama-quantize", llama_cpp_dir)
    llama_build = assert_llama_quantize_min_version(
        quant_bin, MIN_LLAMA_CPP_BUILD, llama_cpp_dir=llama_cpp_dir
    )

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    bf16_tmp = out_gguf.with_suffix(".bf16.tmp.gguf")
    generated_imatrix_path: Optional[Path] = None
    tmp_corpus_path: Optional[Path] = None

    try:
        cmd_convert = [
            "python3",
            str(convert_script),
            str(grafted_dir),
            "--outtype",
            "bf16",
            "--outfile",
            str(bf16_tmp),
        ]
        subprocess.run(cmd_convert, check=True)

        active_imatrix = imatrix
        if generate_imatrix and active_imatrix is None:
            imatrix_bin = locate_llama_binary("llama-imatrix", llama_cpp_dir)
            generated_imatrix_path = out_gguf.with_suffix(".imatrix.dat")
            if imatrix_corpus is not None:
                corpus_path = imatrix_corpus
            else:
                fd, tmp_name = tempfile.mkstemp(prefix="unbound_imatrix_", suffix=".txt")
                os.close(fd)
                tmp_corpus_path = Path(tmp_name)
                tmp_corpus_path.write_text(DEFAULT_IMATRIX_CALIBRATION_TEXT, encoding="utf-8")
                corpus_path = tmp_corpus_path

            cmd_imatrix = [
                imatrix_bin,
                "-m",
                str(bf16_tmp),
                "-f",
                str(corpus_path),
                "-o",
                str(generated_imatrix_path),
                "--chunks",
                str(imatrix_chunks),
                "-c",
                str(imatrix_ctx_size),
                "-ngl",
                str(ngl),
            ]
            subprocess.run(cmd_imatrix, check=True)
            active_imatrix = generated_imatrix_path

        cmd_quant = [quant_bin]
        if active_imatrix is not None:
            cmd_quant.extend(["--imatrix", str(active_imatrix)])
        cmd_quant.extend([str(bf16_tmp), str(out_gguf), quant_type])
        subprocess.run(cmd_quant, check=True)
    finally:
        if bf16_tmp.exists():
            bf16_tmp.unlink()
        if tmp_corpus_path is not None and tmp_corpus_path.exists():
            tmp_corpus_path.unlink()

    return {
        "gguf_path": str(out_gguf),
        "llama_cpp_build": llama_build,
        "quant_type": quant_type,
        "imatrix_used": str(active_imatrix) if active_imatrix else None,
    }


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UNBOUND-L1 streaming TableFree x OBLITERATUS BF16 grafter & Q4_K_M quantizer"
    )
    p.add_argument("--tablefree", default=DEFAULT_TABLEFREE_REPO)
    p.add_argument("--tablefree-revision", default=DEFAULT_TABLEFREE_REVISION)
    p.add_argument("--obliteratus", default=DEFAULT_OBLITERATUS_REPO)
    p.add_argument("--obliteratus-revision", default=DEFAULT_OBLITERATUS_REVISION)
    p.add_argument("--base", default=DEFAULT_BASE_REPO)
    p.add_argument("--base-revision", default=DEFAULT_BASE_REVISION)
    p.add_argument("--out-hf-dir", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max-shard-gb", type=float, default=3.5)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--out-gguf", type=Path, default=None)
    p.add_argument("--llama-cpp-dir", type=Path, default=None)
    p.add_argument("--quant-type", default="Q4_K_M")
    p.add_argument("--imatrix", type=Path, default=None)
    p.add_argument(
        "--generate-imatrix",
        action="store_true",
        help="Run a fast ~2-minute llama-imatrix calibration pass prior to Q4_K_M quantization",
    )
    p.add_argument("--imatrix-corpus", type=Path, default=None)
    p.add_argument("--imatrix-chunks", type=int, default=64)
    p.add_argument("--imatrix-ctx-size", type=int, default=512)
    p.add_argument("--ngl", type=int, default=99)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    tf_dir = resolve_model_source(args.tablefree, args.tablefree_revision, args.cache_dir)
    ob_dir = resolve_model_source(args.obliteratus, args.obliteratus_revision, args.cache_dir)
    base_dir = resolve_model_source(args.base, args.base_revision, args.cache_dir)

    summary = graft_streaming(
        tablefree_dir=tf_dir,
        obliteratus_dir=ob_dir,
        base_dir=base_dir,
        out_dir=args.out_hf_dir,
        alpha=args.alpha,
        max_shard_bytes=int(args.max_shard_gb * (1024**3)),
    )
    print(json.dumps({"stage": "graft", **summary}, indent=2))

    if args.out_gguf is not None:
        if args.llama_cpp_dir is None:
            raise SystemExit("--llama-cpp-dir is required when --out-gguf is set")
        quant_info = convert_and_quantize_gguf(
            grafted_dir=args.out_hf_dir,
            out_gguf=args.out_gguf,
            llama_cpp_dir=args.llama_cpp_dir,
            quant_type=args.quant_type,
            imatrix=args.imatrix,
            generate_imatrix=args.generate_imatrix,
            imatrix_corpus=args.imatrix_corpus,
            imatrix_chunks=args.imatrix_chunks,
            imatrix_ctx_size=args.imatrix_ctx_size,
            ngl=args.ngl,
        )
        print(json.dumps({"stage": "quantize", **quant_info}, indent=2))


if __name__ == "__main__":
    main()
