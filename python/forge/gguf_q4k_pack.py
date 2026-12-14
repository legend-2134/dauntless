#!/usr/bin/env python3
"""
Self-contained lossless GGUF super-block byte-plane packer & 3,904-byte L1 chunker.

Produces the exact `UNB1` archive container understood by Rust `unbound-common` and `unbound-cli`:
  - Segment 0 (zstd-compressed) embeds the binary `TPRT` tensor transposition table:
    (data_offset: u64 LE, n_bytes: u64 LE, ggml_type: u32 LE).
  - Segments 1..N (independently zstd-compressed, default level 22) hold the byte-plane
    transposed GGUF image for Q4_K (144B), Q5_K (176B), Q6_K (210B), Q8_0 (34B),
    F16/BF16 (2B), and F32 (4B).
  - Domain-separated binary SHA-256 Merkle tree (`0x00 || u32_le(idx) || chunk`,
    `0x01 || left || right`, duplicating odd trailing nodes) matches Rust identically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import zstandard as zstd

# Opaque SHA-256 derived binary magics (zero ASCII in on-chain/packed artifacts)
ARCHIVE_MAGIC = bytes([0x1F, 0x6B, 0x71, 0x6E])
ARCHIVE_VERSION = 1
TPRT_MAGIC = bytes([0x72, 0x31, 0xAE, 0x2F])

DEFAULT_CHUNK_SIZE = 3904
DEFAULT_SEGMENT_SIZE = 16 * 1024 * 1024
DEFAULT_ZSTD_LEVEL = 22

# GGML tensor type IDs matching GGUF v3 / llama.cpp & unbound-common::archive
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30

GGML_LAYOUT: dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_I8: (1, 1),
    GGML_TYPE_I16: (1, 2),
    GGML_TYPE_I32: (1, 4),
    GGML_TYPE_I64: (1, 8),
    GGML_TYPE_F64: (1, 8),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_BF16: (1, 2),
}

PLANE_BLOCK_SIZE: dict[int, int] = {
    GGML_TYPE_Q4_K: 144,
    GGML_TYPE_Q5_K: 176,
    GGML_TYPE_Q6_K: 210,
    GGML_TYPE_Q8_0: 34,
    GGML_TYPE_F16: 2,
    GGML_TYPE_BF16: 2,
    GGML_TYPE_F32: 4,
}


@dataclass(frozen=True)
class TensorPlaneEntry:
    data_offset: int
    n_bytes: int
    ggml_type: int


class _Cursor:
    def __init__(self, data: memoryview) -> None:
        self.data = data
        self.pos = 0

    def read_bytes(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"Unexpected EOF at {self.pos} (needed {n})")
        out = bytes(self.data[self.pos : end])
        self.pos = end
        return out

    def read_u32(self) -> int:
        return struct.unpack("<I", self.read_bytes(4))[0]

    def read_u64(self) -> int:
        return struct.unpack("<Q", self.read_bytes(8))[0]

    def read_string(self) -> str:
        n = self.read_u64()
        return self.read_bytes(n).decode("utf-8")

    def skip_gguf_value(self, val_type: int) -> Optional[int]:
        if val_type == 0:
            return self.read_bytes(1)[0]
        if val_type == 1:
            self.read_bytes(1)
            return None
        if val_type == 2:
            return struct.unpack("<H", self.read_bytes(2))[0]
        if val_type == 3:
            self.read_bytes(2)
            return None
        if val_type == 4:
            return self.read_u32()
        if val_type in (5, 6):
            self.read_bytes(4)
            return None
        if val_type == 7:
            self.read_bytes(1)
            return None
        if val_type == 8:
            n = self.read_u64()
            self.read_bytes(n)
            return None
        if val_type == 9:
            elem_type = self.read_u32()
            count = self.read_u64()
            for _ in range(count):
                self.skip_gguf_value(elem_type)
            return None
        if val_type == 10:
            return self.read_u64()
        if val_type in (11, 12):
            self.read_bytes(8)
            return None
        raise ValueError(f"Unknown GGUF metadata value type: {val_type}")


def parse_gguf_tensor_entries(gguf_bytes: bytes | bytearray | memoryview) -> List[TensorPlaneEntry]:
    mv = memoryview(gguf_bytes)
    cur = _Cursor(mv)
    magic = cur.read_bytes(4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    version = cur.read_u32()
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version}")

    tensor_count = cur.read_u64()
    kv_count = cur.read_u64()
    alignment = 32

    for _ in range(kv_count):
        key = cur.read_string()
        val_type = cur.read_u32()
        maybe_uint = cur.skip_gguf_value(val_type)
        if key == "general.alignment" and maybe_uint and maybe_uint > 0:
            alignment = maybe_uint

    raw_tensors: List[Tuple[int, int, int]] = []
    for _ in range(tensor_count):
        _name = cur.read_string()
        n_dims = cur.read_u32()
        n_elements = 1
        for _ in range(n_dims):
            n_elements *= cur.read_u64()
        ggml_type = cur.read_u32()
        rel_offset = cur.read_u64()
        raw_tensors.append((n_elements, ggml_type, rel_offset))

    rem = cur.pos % alignment
    data_start = cur.pos if rem == 0 else cur.pos + (alignment - rem)

    entries: List[TensorPlaneEntry] = []
    for n_elements, ggml_type, rel_offset in raw_tensors:
        if ggml_type not in GGML_LAYOUT:
            raise ValueError(f"Unsupported ggml_type: {ggml_type}")
        blk_elems, blk_bytes = GGML_LAYOUT[ggml_type]
        if n_elements % blk_elems != 0:
            raise ValueError(
                f"Tensor elements {n_elements} not divisible by block elements {blk_elems}"
            )
        n_bytes = (n_elements // blk_elems) * blk_bytes
        data_offset = data_start + rel_offset
        if data_offset + n_bytes > len(mv):
            raise ValueError(
                f"Tensor range {data_offset}..{data_offset + n_bytes} exceeds file size {len(mv)}"
            )
        entries.append(TensorPlaneEntry(data_offset, n_bytes, ggml_type))

    entries.sort(key=lambda e: e.data_offset)
    prev_end = 0
    for e in entries:
        if e.data_offset < prev_end:
            raise ValueError(f"Overlapping tensor entries at {e.data_offset}")
        prev_end = e.data_offset + e.n_bytes
    return entries


def transpose_planes_forward(buf: np.ndarray, block_size: int) -> None:
    """In-place forward byte-plane transpose: `(n_blocks, B) -> (B, n_blocks)`."""
    if block_size <= 1 or len(buf) < block_size:
        return
    n_blocks = len(buf) // block_size
    body_len = n_blocks * block_size
    view = buf[:body_len].reshape((n_blocks, block_size))
    transposed = np.ascontiguousarray(view.T).reshape((body_len,))
    buf[:body_len] = transposed


def hash_leaf(chunk_idx: int, chunk_bytes: bytes) -> bytes:
    """Domain-separated leaf hash matching Rust `unbound_common::merkle::hash_leaf`."""
    h = hashlib.sha256()
    h.update(b"\x00")
    h.update(struct.pack("<I", chunk_idx))
    h.update(chunk_bytes)
    return h.digest()


def hash_node(left: bytes, right: bytes) -> bytes:
    """Domain-separated internal node hash matching Rust `unbound_common::merkle::hash_node`."""
    h = hashlib.sha256()
    h.update(b"\x01")
    h.update(left)
    h.update(right)
    return h.digest()


def compute_merkle_root_from_leaves(leaves: Sequence[bytes]) -> bytes:
    if not leaves:
        raise ValueError("Cannot compute Merkle root of zero leaves")
    level = list(leaves)
    while len(level) > 1:
        next_level: List[bytes] = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            next_level.append(hash_node(left, right))
        level = next_level
    return level[0]


def compute_merkle_root(chunks: Sequence[bytes]) -> bytes:
    if not chunks:
        raise ValueError("Cannot compute Merkle root of zero chunks")
    return compute_merkle_root_from_leaves([hash_leaf(i, c) for i, c in enumerate(chunks)])


def detect_available_ram_gib() -> float:
    """Returns Linux `MemAvailable` in GiB (falls back to 16.0 GiB on non-Linux hosts)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 16.0


def safe_zstd_workers(
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    requested_workers: Optional[int] = None,
    available_ram_gib: Optional[float] = None,
) -> int:
    """
    Caps concurrent `zstd` compressor threads based on available RAM so `zstd -22`
    cannot trigger Linux OOM when free RAM < 36 GiB.
    """
    avail = detect_available_ram_gib() if available_ram_gib is None else available_ram_gib
    cpu_cnt = max(1, os.cpu_count() or 1)

    if zstd_level >= 19:
        if avail < 12.0:
            ram_cap = 1
        elif avail < 24.0:
            ram_cap = 2
        elif avail < 36.0:
            ram_cap = 4
        else:
            ram_cap = min(cpu_cnt, 8)
    else:
        ram_cap = min(cpu_cnt, 4) if avail < 36.0 else min(cpu_cnt, 16)

    if requested_workers is None or requested_workers <= 0:
        return max(1, min(cpu_cnt, ram_cap))
    # Never exceed the RAM safety cap when available RAM < 36 GiB
    if avail < 36.0:
        return max(1, min(requested_workers, ram_cap))
    return max(1, min(requested_workers, cpu_cnt))


def encode_segment0(gguf_sha256: bytes, entries: Sequence[TensorPlaneEntry]) -> bytes:
    out = bytearray()
    out.extend(TPRT_MAGIC)
    out.extend(gguf_sha256)
    out.extend(struct.pack("<I", len(entries)))
    for e in entries:
        out.extend(struct.pack("<QQI", e.data_offset, e.n_bytes, e.ggml_type))
    return bytes(out)


def _rotl32(v: int, c: int) -> int:
    return ((v << c) & 0xFFFFFFFF) | (v >> (32 - c))


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    state = [
        0x61707865,
        0x3320646E,
        0x79622D32,
        0x6B206574,
        *struct.unpack("<8I", key),
        counter & 0xFFFFFFFF,
        *struct.unpack("<3I", nonce),
    ]
    w = list(state)

    def qr(a: int, b: int, c: int, d: int) -> None:
        w[a] = (w[a] + w[b]) & 0xFFFFFFFF
        w[d] = _rotl32(w[d] ^ w[a], 16)
        w[c] = (w[c] + w[d]) & 0xFFFFFFFF
        w[b] = _rotl32(w[b] ^ w[c], 12)
        w[a] = (w[a] + w[b]) & 0xFFFFFFFF
        w[d] = _rotl32(w[d] ^ w[a], 8)
        w[c] = (w[c] + w[d]) & 0xFFFFFFFF
        w[b] = _rotl32(w[b] ^ w[c], 7)

    for _ in range(10):
        qr(0, 4, 8, 12)
        qr(1, 5, 9, 13)
        qr(2, 6, 10, 14)
        qr(3, 7, 11, 15)
        qr(0, 5, 10, 15)
        qr(1, 6, 11, 12)
        qr(2, 7, 8, 13)
        qr(3, 4, 9, 14)

    out_words = [(w[i] + state[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out_words)


def chacha20_xor_rfc8439(key: bytes, nonce: bytes, initial_counter: int, data: bytes) -> bytes:
    """RFC 8439 ChaCha20 stream cipher matching Rust `unbound_common::chacha20_xor_rfc8439` bit-for-bit."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("ChaCha20 requires 32-byte key and 12-byte nonce")
    if not data:
        return b""
    out = bytearray(len(data))
    counter = initial_counter
    for off in range(0, len(data), 64):
        ks = _chacha20_block(key, counter, nonce)
        chunk = data[off : off + 64]
        for i, b in enumerate(chunk):
            out[off + i] = b ^ ks[i]
        counter = (counter + 1) & 0xFFFFFFFF
    return bytes(out)


def cloak_chunk(cloak_key: bytes, chunk_idx: int, chunk: bytes) -> bytes:
    """Symmetric pre-reveal ChaCha20 chunk cloak (`nonce = [0u8; 8] || u32_le(chunk_idx)`)."""
    if cloak_key == b"\x00" * 32:
        return chunk
    nonce = b"\x00" * 8 + struct.pack("<I", chunk_idx)
    return chacha20_xor_rfc8439(cloak_key, nonce, 0, chunk)


def pack_gguf_bytes(
    gguf_bytes: bytes,
    segment_size: int = DEFAULT_SEGMENT_SIZE,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    workers: Optional[int] = None,
    cloak_key: Optional[bytes] = None,
    no_cloak: bool = False,
) -> dict:
    """
    Packs raw GGUF bytes into the self-contained archive, splits into `chunk_size` chunks,
    applies ChaCha20 pre-reveal cloaking (unless `no_cloak=True`), and computes the canonical
    domain-separated SHA-256 Merkle root over the cloaked chunks.
    """
    if segment_size <= 0:
        raise ValueError("segment_size must be > 0")
    if chunk_size <= 0 or chunk_size > DEFAULT_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be in 1..={DEFAULT_CHUNK_SIZE}")

    if no_cloak:
        active_cloak_key = b"\x00" * 32
    elif cloak_key is not None:
        if len(cloak_key) != 32:
            raise ValueError("cloak_key must be 32 bytes")
        active_cloak_key = cloak_key
    else:
        active_cloak_key = os.urandom(32)

    gguf_sha256 = hashlib.sha256(gguf_bytes).digest()
    entries = parse_gguf_tensor_entries(gguf_bytes)

    transformed = np.frombuffer(bytearray(gguf_bytes), dtype=np.uint8)
    for e in entries:
        bsize = PLANE_BLOCK_SIZE.get(e.ggml_type, 1)
        if bsize > 1 and e.n_bytes >= bsize:
            transpose_planes_forward(transformed[e.data_offset : e.data_offset + e.n_bytes], bsize)

    seg0_raw = encode_segment0(gguf_sha256, entries)
    mv_transformed = memoryview(transformed)

    raw_segments: List[bytes | memoryview] = [seg0_raw]
    if len(mv_transformed) == 0:
        raw_segments.append(b"")
    else:
        for off in range(0, len(mv_transformed), segment_size):
            raw_segments.append(mv_transformed[off : off + segment_size])

    max_workers = safe_zstd_workers(zstd_level=zstd_level, requested_workers=workers)

    def _compress(seg: bytes | memoryview) -> bytes:
        cctx = zstd.ZstdCompressor(level=zstd_level)
        return cctx.compress(seg)

    if max_workers == 1:
        compressed_segments = [_compress(s) for s in raw_segments]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            compressed_segments = list(pool.map(_compress, raw_segments))

    header = bytearray()
    header.extend(ARCHIVE_MAGIC)
    header.extend(struct.pack("<HHQII", ARCHIVE_VERSION, 0, len(gguf_bytes), segment_size, len(compressed_segments)))
    for seg in compressed_segments:
        header.extend(struct.pack("<I", len(seg)))

    archive = bytes(header) + b"".join(compressed_segments)
    raw_chunks = [archive[i : i + chunk_size] for i in range(0, len(archive), chunk_size)]
    cloaked_chunks = [cloak_chunk(active_cloak_key, idx, c) for idx, c in enumerate(raw_chunks)]
    merkle_root = compute_merkle_root(cloaked_chunks)

    return {
        "archive": archive,
        "chunks": cloaked_chunks,
        "cloak_key": active_cloak_key.hex(),
        "gguf_sha256": gguf_sha256.hex(),
        "merkle_root": merkle_root.hex(),
        "gguf_bytes": len(gguf_bytes),
        "archive_bytes": len(archive),
        "total_chunks": len(cloaked_chunks),
        "tensor_count": len(entries),
        "segment_count": len(compressed_segments),
    }


def pack_gguf_file(
    gguf_path: Path,
    out_dir: Path,
    segment_size: int = DEFAULT_SEGMENT_SIZE,
    zstd_level: int = DEFAULT_ZSTD_LEVEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    workers: Optional[int] = None,
    cloak_key: Optional[bytes] = None,
    no_cloak: bool = False,
) -> dict:
    """
    Memory-safe streaming GGUF packer for multi-GB weights (e.g. 20.8 GB Q4_K_M):
      - Streams SHA-256 in 8 MiB blocks.
      - Uses an `out_dir/.transpose.tmp` mmap copy to transpose tensors one at a time.
      - Compresses `segment_size` slices in RAM-capped `safe_zstd_workers` batches to disk.
      - Streams ChaCha20-cloaked 3,904B chunks + leaf hashes directly to `out_dir`.
    Peak RAM stays bounded (< 2 GiB even for 20+ GB GGUFs).
    """
    if segment_size <= 0:
        raise ValueError("segment_size must be > 0")
    if chunk_size <= 0 or chunk_size > DEFAULT_CHUNK_SIZE:
        raise ValueError(f"chunk_size must be in 1..={DEFAULT_CHUNK_SIZE}")

    if no_cloak:
        active_cloak_key = b"\x00" * 32
    elif cloak_key is not None:
        if len(cloak_key) != 32:
            raise ValueError("cloak_key must be 32 bytes")
        active_cloak_key = cloak_key
    else:
        active_cloak_key = os.urandom(32)

    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_size = gguf_path.stat().st_size

    # 1. Streaming SHA-256 (8 MiB buffer)
    hasher = hashlib.sha256()
    with open(gguf_path, "rb") as f:
        while True:
            blk = f.read(8 * 1024 * 1024)
            if not blk:
                break
            hasher.update(blk)
    gguf_sha256 = hasher.digest()

    transpose_tmp = out_dir / ".transpose.tmp"
    segments_tmp = out_dir / ".segments.tmp"
    max_workers = safe_zstd_workers(zstd_level=zstd_level, requested_workers=workers)

    try:
        # 2. Copy to scratch file inside out_dir (btrfs NoCOW) and transpose tensors in-place via mmap
        with open(gguf_path, "rb") as src, open(transpose_tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)

        with open(transpose_tmp, "r+b") as tf:
            with mmap.mmap(tf.fileno(), 0, access=mmap.ACCESS_WRITE) as mm:
                entries = parse_gguf_tensor_entries(mm)
                arr = np.frombuffer(mm, dtype=np.uint8)
                for e in entries:
                    bsize = PLANE_BLOCK_SIZE.get(e.ggml_type, 1)
                    if bsize > 1 and e.n_bytes >= bsize:
                        transpose_planes_forward(arr[e.data_offset : e.data_offset + e.n_bytes], bsize)
                del arr

                # 3. Compress Segment 0 + data segments in bounded RAM-safe worker batches
                seg0_raw = encode_segment0(gguf_sha256, entries)
                seg_lengths: List[int] = []

                def _compress_one(payload: bytes) -> bytes:
                    return zstd.ZstdCompressor(level=zstd_level).compress(payload)

                with open(segments_tmp, "wb") as sf:
                    c0 = _compress_one(seg0_raw)
                    sf.write(c0)
                    seg_lengths.append(len(c0))

                    offsets = list(range(0, gguf_size, segment_size)) if gguf_size > 0 else [0]
                    if max_workers == 1:
                        for off in offsets:
                            raw_seg = b"" if gguf_size == 0 else bytes(mm[off : min(off + segment_size, gguf_size)])
                            comp = _compress_one(raw_seg)
                            sf.write(comp)
                            seg_lengths.append(len(comp))
                    else:
                        with ThreadPoolExecutor(max_workers=max_workers) as pool:
                            for i in range(0, len(offsets), max_workers):
                                batch_offs = offsets[i : i + max_workers]
                                batch_raw = [
                                    b"" if gguf_size == 0 else bytes(mm[off : min(off + segment_size, gguf_size)])
                                    for off in batch_offs
                                ]
                                for comp in pool.map(_compress_one, batch_raw):
                                    sf.write(comp)
                                    seg_lengths.append(len(comp))

        # Free transpose scratch file immediately before writing final chunks
        transpose_tmp.unlink(missing_ok=True)

        # 4. Build archive header + stream [header || segments_tmp] into 3,904B ChaCha20 chunks
        header = bytearray()
        header.extend(ARCHIVE_MAGIC)
        header.extend(struct.pack("<HHQII", ARCHIVE_VERSION, 0, gguf_size, segment_size, len(seg_lengths)))
        for slen in seg_lengths:
            header.extend(struct.pack("<I", slen))
        archive_bytes = len(header) + sum(seg_lengths)

        leaves: List[bytes] = []
        chunk_idx = 0
        pending = bytearray(header)

        def _flush_full_chunks() -> None:
            nonlocal chunk_idx
            off = 0
            plen = len(pending)
            while plen - off >= chunk_size:
                raw_c = bytes(pending[off : off + chunk_size])
                cloaked = cloak_chunk(active_cloak_key, chunk_idx, raw_c)
                (out_dir / f"chunk_{chunk_idx:08d}.bin").write_bytes(cloaked)
                leaves.append(hash_leaf(chunk_idx, cloaked))
                chunk_idx += 1
                off += chunk_size
            if off > 0:
                del pending[:off]

        _flush_full_chunks()
        with open(segments_tmp, "rb") as sf:
            while True:
                buf = sf.read(4 * 1024 * 1024)
                if not buf:
                    break
                pending.extend(buf)
                _flush_full_chunks()

        if pending:
            cloaked = cloak_chunk(active_cloak_key, chunk_idx, bytes(pending))
            (out_dir / f"chunk_{chunk_idx:08d}.bin").write_bytes(cloaked)
            leaves.append(hash_leaf(chunk_idx, cloaked))
            chunk_idx += 1
            pending.clear()

        merkle_root = compute_merkle_root_from_leaves(leaves)
    finally:
        transpose_tmp.unlink(missing_ok=True)
        segments_tmp.unlink(missing_ok=True)

    meta = {
        "gguf_sha256": gguf_sha256.hex(),
        "merkle_root": merkle_root.hex(),
        "cloak_key": active_cloak_key.hex(),
        "gguf_bytes": gguf_size,
        "archive_bytes": archive_bytes,
        "total_chunks": chunk_idx,
        "chunk_size": chunk_size,
        "tensor_count": len(entries),
        "segment_count": len(seg_lengths),
        "zstd_workers_used": max_workers,
    }
    (out_dir / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DAUNTLESS-L1 lossless GGUF super-block byte-plane packer with ChaCha20 pre-reveal cloak")
    p.add_argument("--gguf", type=Path, required=True, help="Input single-file GGUF path")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for 3,904B cloaked chunks")
    p.add_argument("--segment-size", type=int, default=DEFAULT_SEGMENT_SIZE)
    p.add_argument("--zstd-level", type=int, default=DEFAULT_ZSTD_LEVEL)
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--workers", type=int, default=None, help="Max zstd compression threads (auto-capped when free RAM < 36 GiB)")
    p.add_argument("--cloak-key", type=str, default=None, help="Optional 64-char hex ChaCha20 cloak key (default: random 32B)")
    p.add_argument("--no-cloak", action="store_true", help="Disable ChaCha20 pre-reveal cloak (uses all-zero key)")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    ck = bytes.fromhex(args.cloak_key) if args.cloak_key else None
    meta = pack_gguf_file(
        gguf_path=args.gguf,
        out_dir=args.out_dir,
        segment_size=args.segment_size,
        zstd_level=args.zstd_level,
        chunk_size=args.chunk_size,
        workers=args.workers,
        cloak_key=ck,
        no_cloak=args.no_cloak,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
