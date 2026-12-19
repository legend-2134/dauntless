#!/usr/bin/env bash
# Compiles the deterministic integer Q4_K_M tile kernel (`vminfer_int_tile.cu`)
# into `target/cuda/libvminfer_int_tile.so` targeting RTX 3090 (sm_86).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NVCC="${NVCC:-/home/qwen/miniforge3/envs/trellis2/bin/nvcc}"
CCBIN="${CCBIN:-/home/qwen/miniforge3/envs/trellis2/bin/g++}"
CUDA_ARCH="${CUDA_ARCH:-sm_86}"
SRC="${ROOT}/crates/unbound-compute-court-prog/kernels/vminfer_int_tile.cu"
OUT_DIR="${ROOT}/target/cuda"
OUT="${OUT_DIR}/libvminfer_int_tile.so"

mkdir -p "${OUT_DIR}"
LIB_DIR="$(dirname "${CCBIN}")/../lib"

"${NVCC}" \
  -ccbin "${CCBIN}" \
  -O3 \
  -arch="${CUDA_ARCH}" \
  --shared \
  -Xcompiler -fPIC \
  -Xlinker "-rpath=${LIB_DIR}" \
  "${SRC}" \
  -o "${OUT}"

echo "Built ${OUT} ($(stat -c %s "${OUT}") bytes, arch=${CUDA_ARCH})"
nm -D "${OUT}" | grep -E ' T vminfer_' | sort
