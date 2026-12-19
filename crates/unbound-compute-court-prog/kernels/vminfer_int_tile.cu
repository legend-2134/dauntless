// ============================================================================
// DAUNTLESS ComputeCourt — Deterministic Integer Q4_K_M Tile Kernel (CUDA)
// ============================================================================
//
// BIT-IDENTITY SPECIFICATION:
//   This CUDA kernel implements the EXACT 20-bit integer Q4_K_M tile dot-product
//   and 128-bit two's-complement row accumulator math from:
//     - `crates/unbound-common/src/vminfer/kernels.rs` (`block_q4_k`, `acc_add_shl`, `acc_round`)
//     - `crates/unbound-common/src/vminfer/fx.rs`      (`f16_parts`)
//     - `crates/unbound-compute-court-prog/src/tile.rs` (`eval_q4k_tile_acc`)
//
// WHY ZERO FLOATING-POINT FALSE-SLASH RISK IS GUARANTEED:
//   1. No IEEE-754 float/half/bf16 arithmetic (`float`, `double`, `__half`, `fmaf`)
//      is executed anywhere in the dot-product or accumulation path.
//   2. Inputs `x_q20` are signed 20-bit integers (`|x_q20[i]| <= 2^20`), matching
//      `vminfer::engine::quantize` (`norm_shift(max_abs, 20)`).
//   3. GGUF Q4_K super-block scales `d` and `dmin` (binary16 bit patterns) are
//      decomposed by exact integer bit manipulation into `(signed_mantissa, shift)`
//      via `f16_parts(bits)` such that `value = mantissa * 2^(shift - 24)`.
//   4. Every Q4_K super-block (256 weights, 144 bytes) accumulates exact signed
//      products `isum * d * 2^ds - msum * m * 2^ms` into a 128-bit two's-complement
//      integer `VminferAcc128 { uint64_t lo; uint64_t hi; }` (ABI-identical to
//      Rust `Acc = [u64; 2]`).
//   5. Modular 128-bit two's-complement addition is STRICTLY ASSOCIATIVE AND
//      COMMUTATIVE:
//        (A + B) + C == A + (B + C)  and  A + B == B + A  for ALL 128-bit values.
//      Therefore, parallel warp-shuffle (`__shfl_down_sync`) and block reductions
//      across arbitrary GPU thread counts produce the 100% BIT-IDENTICAL 128-bit
//      accumulator as sequential host CPU execution and on-chain Solana sBPFv3
//      `ResolveSingleTile` verification.
//
// OVERFLOW BOUNDS (per Q4_K super-block of 256 weights):
//   - |x_q20[i]| <= 2^20
//   - 4-bit nibble q in [0, 15], 6-bit scale s in [0, 63]
//   - |lo|, |hi| <= 32 * 15 * 2^20 < 2^29
//   - |isum| <= 8 * 63 * 2^29 < 2^38
//   - |msum| <= 8 * 63 * 32 * 2^20 < 2^34
//   - |d|, |m| <= 2047 (< 2^11), shifts ds, ms in [0, 30]
//   - |isum * d|, |msum * m| < 2^49  (strictly fits signed int64_t with 14+ bits headroom!)
//   - Shifted by <= 30 bits into signed 128-bit accumulator: |term| < 2^79 (48+ bits headroom!)
//
// ============================================================================
// HOST FFI SPECIFICATION (C ABI / Rust `extern "C"`):
// ============================================================================
//   #[repr(C)]
//   #[derive(Clone, Copy, Debug, PartialEq, Eq)]
//   pub struct VminferAcc128 {
//       pub lo: u64,
//       pub hi: u64,
//   }
//
//   extern "C" {
//       /// Accumulates `num_rows * blocks_per_row` Q4_K super-blocks into `acc_io[0..num_rows]`
//       /// (in-place associative addition: `acc_io[r] += dot_q4k(W[r], x_q20)`).
//       /// Returns `0` on success (`cudaSuccess`), or a non-zero `cudaError_t` / `-1` on invalid args.
//       pub fn vminfer_q4k_tile_dot_cuda(
//           q4k_blocks: *const u8,        // device ptr: num_rows * blocks_per_row * 144 bytes
//           x_q20: *const i32,            // device ptr: blocks_per_row * 256 signed 20-bit ints
//           bs: *const i64,               // device ptr: blocks_per_row * 16 block sums (16-elem groups)
//           acc_io: *mut VminferAcc128,   // device ptr: num_rows * 16 bytes (read-modify-write)
//           num_rows: u32,
//           blocks_per_row: u32,
//           stream: *mut core::ffi::c_void, // cudaStream_t (null for default stream)
//       ) -> i32;
//
//       /// Computes 16-element activation block sums `bs[k] = sum_{j=0..15} x_q20[16*k + j]`.
//       pub fn vminfer_compute_bs_cuda(
//           x_q20: *const i32,            // device ptr: num_groups * 16
//           bs_out: *mut i64,             // device ptr: num_groups
//           num_groups: u32,
//           stream: *mut core::ffi::c_void,
//       ) -> i32;
//
//       /// Rounds `acc_in[0..num_rows]` by `round_shift` (0 < round_shift < 64) with saturation
//       /// to `+-2^38`, bit-identical to `unbound_common::vminfer::kernels::acc_round`.
//       pub fn vminfer_acc_round_cuda(
//           acc_in: *const VminferAcc128, // device ptr: num_rows
//           out_q24: *mut i64,            // device ptr: num_rows
//           num_rows: u32,
//           round_shift: u32,
//           stream: *mut core::ffi::c_void,
//       ) -> i32;
//   }
// ============================================================================

#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <stdlib.h>
#include <string.h>
#define VMINFER_HD __host__ __device__ __forceinline__
#define VMINFER_UNROLL _Pragma("unroll")
#else
#define VMINFER_HD static inline
#define VMINFER_UNROLL
#endif

#ifdef __cplusplus
extern "C" {
#endif

/// Two's-complement 128-bit integer accumulator, layout-identical to Rust `Acc = [u64; 2]`.
typedef struct VminferAcc128 {
    uint64_t lo;
    uint64_t hi;
} VminferAcc128;

#define VMINFER_Q4K_BLOCK_BYTES 144u
#define VMINFER_Q4K_BLOCK_ELEMS 256u
#define VMINFER_ACC_ROUND_LIM   (1LL << 38)

/// Portable UB-free arithmetic right shift for signed 64-bit integers (`0 <= s < 64`).
VMINFER_HD int64_t vminfer_asr64(int64_t v, uint32_t s) {
    if (s == 0u) {
        return v;
    }
    uint64_t uv = (uint64_t)v;
    uint64_t sign_mask = (v < 0) ? (~0ULL << (64u - s)) : 0ULL;
    return (int64_t)((uv >> s) | sign_mask);
}

/// Exact associative & commutative 128-bit two's-complement addition: `a += (lo, hi)`.
/// Bit-identical to `unbound_common::vminfer::kernels::acc_add`.
VMINFER_HD void vminfer_acc_add(VminferAcc128* a, uint64_t lo, uint64_t hi) {
    uint64_t sum_lo = a->lo + lo;
    uint64_t carry = (sum_lo < a->lo) ? 1ULL : 0ULL;
    a->lo = sum_lo;
    a->hi = a->hi + hi + carry;
}

/// Exact 128-bit addition of `v * 2^s` for `0 <= s < 64`.
/// Bit-identical to `unbound_common::vminfer::kernels::acc_add_shl`.
VMINFER_HD void vminfer_acc_add_shl(VminferAcc128* a, int64_t v, uint32_t s) {
    if (s == 0u) {
        uint64_t sign_ext = (uint64_t)vminfer_asr64(v, 63u);
        vminfer_acc_add(a, (uint64_t)v, sign_ext);
    } else {
        uint64_t lo = ((uint64_t)v) << s;
        uint64_t hi = (uint64_t)vminfer_asr64(v, 64u - s);
        vminfer_acc_add(a, lo, hi);
    }
}

/// IEEE-754 binary16 decoded as an exact integer multiple of `2^-24`: `(signed_mantissa, left_shift)`.
/// Bit-identical to `unbound_common::vminfer::fx::f16_parts`.
VMINFER_HD void vminfer_f16_parts(uint16_t bits, int64_t* out_mant, uint32_t* out_shift) {
    uint32_t e = ((uint32_t)bits >> 10u) & 31u;
    int64_t f = (int64_t)(bits & 0x3ffu);
    int64_t m = (e == 0u) ? f : (f | 0x400LL);
    uint32_t s = (e == 0u) ? 0u : (e - 1u);
    *out_mant = ((bits >> 15u) != 0u) ? -m : m;
    *out_shift = s;
}

/// Little-endian unaligned `u16` load from raw GGUF Q4_K block bytes.
VMINFER_HD uint16_t vminfer_u16_le(const uint8_t* b, uint32_t offset) {
    return (uint16_t)((uint16_t)b[offset] | ((uint16_t)b[offset + 1u] << 8u));
}

/// Extracts 6-bit `(scale, min)` of sub-block `j` (`0 <= j < 8`) from Q4_K's packed 12-byte scales.
/// Bit-identical to `unbound_common::vminfer::kernels::scale_min`.
VMINFER_HD void vminfer_q4k_scale_min(const uint8_t* s, int j, int64_t* out_sc, int64_t* out_mn) {
    if (j < 4) {
        *out_sc = (int64_t)(s[j] & 63u);
        *out_mn = (int64_t)(s[j + 4] & 63u);
    } else {
        uint8_t b = s[j + 4];
        *out_sc = (int64_t)((b & 15u) | ((s[j - 4] >> 6u) << 4u));
        *out_mn = (int64_t)((b >> 4u) | ((s[j] >> 6u) << 4u));
    }
}

/// Exact single Q4_K super-block (256 weights, 144 bytes) contribution added to `acc`.
/// Bit-identical to `unbound_common::vminfer::kernels::block_q4_k`.
VMINFER_HD void vminfer_block_q4_k(
    const uint8_t* b,
    const int32_t* x_q20,
    const int64_t* bs,
    VminferAcc128* acc
) {
    const uint8_t* scales = b + 4;
    int64_t isum = 0;
    int64_t msum = 0;

    VMINFER_UNROLL
    for (int g = 0; g < 4; ++g) {
        const uint8_t* q = b + 16 + 32 * g;
        const int32_t* xg = x_q20 + 64 * g;
        int64_t lo = 0;
        int64_t hi = 0;

        VMINFER_UNROLL
        for (int j = 0; j < 32; ++j) {
            int64_t byte_val = (int64_t)q[j];
            lo += (byte_val & 15LL) * (int64_t)xg[j];
            hi += (byte_val >> 4) * (int64_t)xg[j + 32];
        }

        int64_t s0, m0, s1, m1;
        vminfer_q4k_scale_min(scales, 2 * g, &s0, &m0);
        vminfer_q4k_scale_min(scales, 2 * g + 1, &s1, &m1);

        isum += s0 * lo + s1 * hi;
        msum += m0 * (bs[4 * g] + bs[4 * g + 1]) + m1 * (bs[4 * g + 2] + bs[4 * g + 3]);
    }

    int64_t d, m;
    uint32_t ds, ms;
    vminfer_f16_parts(vminfer_u16_le(b, 0u), &d, &ds);
    vminfer_f16_parts(vminfer_u16_le(b, 2u), &m, &ms);

    vminfer_acc_add_shl(acc, isum * d, ds);
    vminfer_acc_add_shl(acc, -(msum * m), ms);
}

/// Rounds a 128-bit accumulator right by `s` (`0 < s < 64`) with half-up rounding and saturation
/// to `+-2^38`. Bit-identical to `unbound_common::vminfer::kernels::acc_round`.
VMINFER_HD int64_t vminfer_acc_round(VminferAcc128 a, uint32_t s) {
    uint64_t half = 1ULL << (s - 1u);
    uint64_t lo = a.lo + half;
    uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
    int64_t hi = (int64_t)(a.hi + carry);
    int64_t top = vminfer_asr64(hi, s);
    uint64_t v_u64 = (((uint64_t)hi) << (64u - s)) | (lo >> s);
    int64_t v = (int64_t)v_u64;

    if (top > 0 || (top == 0 && (v < 0 || v > VMINFER_ACC_ROUND_LIM))) {
        return VMINFER_ACC_ROUND_LIM;
    }
    if (top < -1 || (top == -1 && (v < -VMINFER_ACC_ROUND_LIM || v >= 0))) {
        return -VMINFER_ACC_ROUND_LIM;
    }
    return v;
}

#ifdef __CUDACC__

/// Warp-level associative 128-bit reduction using `__shfl_down_sync`.
__device__ __forceinline__ VminferAcc128 vminfer_warp_reduce_acc(VminferAcc128 val) {
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other_lo = __shfl_down_sync(mask, val.lo, offset);
        uint64_t other_hi = __shfl_down_sync(mask, val.hi, offset);
        vminfer_acc_add(&val, other_lo, other_hi);
    }
    return val;
}

/// Computes exact 128-bit Q4_K_M tile dot-product for `num_rows` rows (one CTA block per row,
/// parallelizing over `blocks_per_row` Q4_K super-blocks with associative 128-bit reduction).
__global__ void vminfer_q4k_tile_dot_kernel(
    const uint8_t* __restrict__ q4k_blocks,
    const int32_t* __restrict__ x_q20,
    const int64_t* __restrict__ bs,
    VminferAcc128* __restrict__ acc_io,
    uint32_t num_rows,
    uint32_t blocks_per_row
) {
    uint32_t row = blockIdx.x;
    if (row >= num_rows) {
        return;
    }

    VminferAcc128 local_acc = {0ULL, 0ULL};
    const uint8_t* row_ptr = q4k_blocks + (size_t)row * (size_t)blocks_per_row * VMINFER_Q4K_BLOCK_BYTES;

    for (uint32_t blk = threadIdx.x; blk < blocks_per_row; blk += blockDim.x) {
        const uint8_t* b = row_ptr + (size_t)blk * VMINFER_Q4K_BLOCK_BYTES;
        const int32_t* xb = x_q20 + (size_t)blk * VMINFER_Q4K_BLOCK_ELEMS;
        const int64_t* bsb = bs + (size_t)blk * 16u;
        vminfer_block_q4_k(b, xb, bsb, &local_acc);
    }

    // Associative warp reduction -> shared-memory cross-warp reduction (max 32 warps/block)
    local_acc = vminfer_warp_reduce_acc(local_acc);

    __shared__ uint64_t smem_lo[32];
    __shared__ uint64_t smem_hi[32];

    uint32_t lane = threadIdx.x & 31u;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t num_warps = (blockDim.x + 31u) >> 5u;

    if (lane == 0u) {
        smem_lo[warp] = local_acc.lo;
        smem_hi[warp] = local_acc.hi;
    }
    __syncthreads();

    if (warp == 0u) {
        VminferAcc128 warp_val = {0ULL, 0ULL};
        if (lane < num_warps) {
            warp_val.lo = smem_lo[lane];
            warp_val.hi = smem_hi[lane];
        }
        warp_val = vminfer_warp_reduce_acc(warp_val);
        if (lane == 0u) {
            VminferAcc128 cur = acc_io[row];
            vminfer_acc_add(&cur, warp_val.lo, warp_val.hi);
            acc_io[row] = cur;
        }
    }
}

/// Computes exact 16-element activation group sums `bs[k] = sum_{j=0..15} x_q20[16*k + j]`.
__global__ void vminfer_compute_bs_kernel(
    const int32_t* __restrict__ x_q20,
    int64_t* __restrict__ bs_out,
    uint32_t num_groups
) {
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= num_groups) {
        return;
    }
    const int32_t* src = x_q20 + (size_t)g * 16u;
    int64_t sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sum += (int64_t)src[j];
    }
    bs_out[g] = sum;
}

/// Settles 128-bit row accumulators to Q24 `int64_t` outputs.
__global__ void vminfer_acc_round_kernel(
    const VminferAcc128* __restrict__ acc_in,
    int64_t* __restrict__ out_q24,
    uint32_t num_rows,
    uint32_t round_shift
) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) {
        return;
    }
    out_q24[row] = vminfer_acc_round(acc_in[row], round_shift);
}

int32_t vminfer_q4k_tile_dot_cuda(
    const uint8_t* q4k_blocks,
    const int32_t* x_q20,
    const int64_t* bs,
    VminferAcc128* acc_io,
    uint32_t num_rows,
    uint32_t blocks_per_row,
    void* stream
) {
    if (!q4k_blocks || !x_q20 || !bs || !acc_io || num_rows == 0u || blocks_per_row == 0u) {
        return -1;
    }
    uint32_t threads = 256u;
    if (blocks_per_row < 32u) {
        threads = 32u;
    } else if (blocks_per_row < 128u) {
        threads = 128u;
    }
    vminfer_q4k_tile_dot_kernel<<<num_rows, threads, 0, (cudaStream_t)stream>>>(
        q4k_blocks, x_q20, bs, acc_io, num_rows, blocks_per_row
    );
    return (int32_t)cudaGetLastError();
}

int32_t vminfer_compute_bs_cuda(
    const int32_t* x_q20,
    int64_t* bs_out,
    uint32_t num_groups,
    void* stream
) {
    if (!x_q20 || !bs_out || num_groups == 0u) {
        return -1;
    }
    uint32_t threads = 128u;
    uint32_t grid = (num_groups + threads - 1u) / threads;
    vminfer_compute_bs_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
        x_q20, bs_out, num_groups
    );
    return (int32_t)cudaGetLastError();
}

int32_t vminfer_acc_round_cuda(
    const VminferAcc128* acc_in,
    int64_t* out_q24,
    uint32_t num_rows,
    uint32_t round_shift,
    void* stream
) {
    if (!acc_in || !out_q24 || num_rows == 0u || round_shift == 0u || round_shift >= 64u) {
        return -1;
    }
    uint32_t threads = 128u;
    uint32_t grid = (num_rows + threads - 1u) / threads;
    vminfer_acc_round_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
        acc_in, out_q24, num_rows, round_shift
    );
    return (int32_t)cudaGetLastError();
}

/// Queries CUDA device metadata for `device_idx` without allocating any VRAM.
/// Returns `0` on success, or a non-zero error code if no GPU / invalid index.
int32_t vminfer_cuda_device_info(
    int32_t device_idx,
    char* name_buf,
    uint32_t name_buf_len,
    int32_t* cc_major,
    int32_t* cc_minor,
    uint64_t* total_mem_bytes
) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0 || device_idx < 0 || device_idx >= count) {
        return (err != cudaSuccess) ? (int32_t)err : -1;
    }
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device_idx);
    if (err != cudaSuccess) {
        return (int32_t)err;
    }
    if (name_buf && name_buf_len > 0u) {
        size_t n = strlen(prop.name);
        if (n >= (size_t)name_buf_len) {
            n = (size_t)name_buf_len - 1u;
        }
        memcpy(name_buf, prop.name, n);
        name_buf[n] = '\0';
    }
    if (cc_major) {
        *cc_major = prop.major;
    }
    if (cc_minor) {
        *cc_minor = prop.minor;
    }
    if (total_mem_bytes) {
        *total_mem_bytes = (uint64_t)prop.totalGlobalMem;
    }
    return 0;
}

/// Persistent single-tile GPU context (~2 KB total VRAM) for zero-churn tile execution.
typedef struct VminferCudaCtx {
    int32_t device_idx;
    cudaStream_t stream;
    uint8_t* d_q4k;
    int32_t* d_x_q20;
    int64_t* d_bs;
    VminferAcc128* d_acc;
    int64_t* d_out_q24;
} VminferCudaCtx;

VminferCudaCtx* vminfer_cuda_ctx_create(int32_t device_idx, int32_t* out_err) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0 || device_idx < 0 || device_idx >= count) {
        if (out_err) *out_err = (err != cudaSuccess) ? (int32_t)err : -1;
        return NULL;
    }
    err = cudaSetDevice(device_idx);
    if (err != cudaSuccess) {
        if (out_err) *out_err = (int32_t)err;
        return NULL;
    }
    VminferCudaCtx* ctx = (VminferCudaCtx*)calloc(1, sizeof(VminferCudaCtx));
    if (!ctx) {
        if (out_err) *out_err = -2;
        return NULL;
    }
    ctx->device_idx = device_idx;

    if ((err = cudaStreamCreate(&ctx->stream)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc((void**)&ctx->d_q4k, VMINFER_Q4K_BLOCK_BYTES)) != cudaSuccess) goto fail;
    if ((err = cudaMalloc((void**)&ctx->d_x_q20, VMINFER_Q4K_BLOCK_ELEMS * sizeof(int32_t))) != cudaSuccess) goto fail;
    if ((err = cudaMalloc((void**)&ctx->d_bs, 16u * sizeof(int64_t))) != cudaSuccess) goto fail;
    if ((err = cudaMalloc((void**)&ctx->d_acc, sizeof(VminferAcc128))) != cudaSuccess) goto fail;
    if ((err = cudaMalloc((void**)&ctx->d_out_q24, sizeof(int64_t))) != cudaSuccess) goto fail;

    if (out_err) *out_err = 0;
    return ctx;

fail:
    if (ctx->d_out_q24) cudaFree(ctx->d_out_q24);
    if (ctx->d_acc) cudaFree(ctx->d_acc);
    if (ctx->d_bs) cudaFree(ctx->d_bs);
    if (ctx->d_x_q20) cudaFree(ctx->d_x_q20);
    if (ctx->d_q4k) cudaFree(ctx->d_q4k);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
    if (out_err) *out_err = (int32_t)err;
    return NULL;
}

/// Evaluates one Q4_K super-block (256 weights, 144 bytes) on the GPU from host buffers:
/// computes `bs` on-device, executes `vminfer_q4k_tile_dot_cuda`, and optionally rounds to Q24.
int32_t vminfer_cuda_ctx_eval_tile(
    VminferCudaCtx* ctx,
    const uint8_t* h_q4k_block,
    const int32_t* h_x_q20,
    VminferAcc128* h_acc_io,
    int64_t* h_out_q24,
    uint32_t round_shift
) {
    if (!ctx || !h_q4k_block || !h_x_q20 || !h_acc_io) {
        return -1;
    }
    if (h_out_q24 && (round_shift == 0u || round_shift >= 64u)) {
        return -1;
    }
    cudaError_t err = cudaSetDevice(ctx->device_idx);
    if (err != cudaSuccess) return (int32_t)err;

    err = cudaMemcpyAsync(ctx->d_q4k, h_q4k_block, VMINFER_Q4K_BLOCK_BYTES, cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return (int32_t)err;
    err = cudaMemcpyAsync(ctx->d_x_q20, h_x_q20, VMINFER_Q4K_BLOCK_ELEMS * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return (int32_t)err;
    err = cudaMemcpyAsync(ctx->d_acc, h_acc_io, sizeof(VminferAcc128), cudaMemcpyHostToDevice, ctx->stream);
    if (err != cudaSuccess) return (int32_t)err;

    int32_t rc = vminfer_compute_bs_cuda(ctx->d_x_q20, ctx->d_bs, 16u, (void*)ctx->stream);
    if (rc != 0) return rc;
    rc = vminfer_q4k_tile_dot_cuda(ctx->d_q4k, ctx->d_x_q20, ctx->d_bs, ctx->d_acc, 1u, 1u, (void*)ctx->stream);
    if (rc != 0) return rc;

    if (h_out_q24) {
        rc = vminfer_acc_round_cuda(ctx->d_acc, ctx->d_out_q24, 1u, round_shift, (void*)ctx->stream);
        if (rc != 0) return rc;
    }

    err = cudaMemcpyAsync(h_acc_io, ctx->d_acc, sizeof(VminferAcc128), cudaMemcpyDeviceToHost, ctx->stream);
    if (err != cudaSuccess) return (int32_t)err;
    if (h_out_q24) {
        err = cudaMemcpyAsync(h_out_q24, ctx->d_out_q24, sizeof(int64_t), cudaMemcpyDeviceToHost, ctx->stream);
        if (err != cudaSuccess) return (int32_t)err;
    }

    err = cudaStreamSynchronize(ctx->stream);
    return (int32_t)err;
}

void vminfer_cuda_ctx_destroy(VminferCudaCtx* ctx) {
    if (!ctx) return;
    cudaSetDevice(ctx->device_idx);
    if (ctx->d_out_q24) cudaFree(ctx->d_out_q24);
    if (ctx->d_acc) cudaFree(ctx->d_acc);
    if (ctx->d_bs) cudaFree(ctx->d_bs);
    if (ctx->d_x_q20) cudaFree(ctx->d_x_q20);
    if (ctx->d_q4k) cudaFree(ctx->d_q4k);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    free(ctx);
}

#endif // __CUDACC__

/// Portable host C reference implementation sharing the exact device inline functions above.
/// Allows CPU-only CI harnesses (with `CUDA_VISIBLE_DEVICES=""`) to compile and cross-check
/// `vminfer_int_tile.cu` bit-for-bit against Rust `unbound_common::vminfer::kernels::tile_dot`.
int32_t vminfer_q4k_tile_dot_host_ref(
    const uint8_t* q4k_blocks,
    const int32_t* x_q20,
    const int64_t* bs,
    VminferAcc128* acc_io,
    uint32_t num_rows,
    uint32_t blocks_per_row
) {
    if (!q4k_blocks || !x_q20 || !bs || !acc_io || num_rows == 0u || blocks_per_row == 0u) {
        return -1;
    }
    for (uint32_t row = 0u; row < num_rows; ++row) {
        const uint8_t* row_ptr = q4k_blocks + (size_t)row * (size_t)blocks_per_row * VMINFER_Q4K_BLOCK_BYTES;
        for (uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
            const uint8_t* b = row_ptr + (size_t)blk * VMINFER_Q4K_BLOCK_BYTES;
            const int32_t* xb = x_q20 + (size_t)blk * VMINFER_Q4K_BLOCK_ELEMS;
            const int64_t* bsb = bs + (size_t)blk * 16u;
            vminfer_block_q4_k(b, xb, bsb, &acc_io[row]);
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
