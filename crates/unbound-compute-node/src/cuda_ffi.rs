//! Dynamic FFI loader for `libvminfer_int_tile.so` (RTX 3090 / sm_86 integer Q4_K_M tile kernel)
//! with automatic bit-identical CPU fallback when no CUDA GPU is visible.

use anyhow::{anyhow, bail, Result};
use serde::Serialize;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;
use std::sync::Mutex;
use unbound_common::vminfer::kernels::Acc;
use unbound_compute_court_prog::tile::{Q4K_BLOCK_BYTES, Q4K_BLOCK_ELEMS};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VminferAcc128 {
    pub lo: u64,
    pub hi: u64,
}

type FnDeviceInfo = unsafe extern "C" fn(
    device_idx: i32,
    name_buf: *mut c_char,
    name_buf_len: u32,
    cc_major: *mut i32,
    cc_minor: *mut i32,
    total_mem_bytes: *mut u64,
) -> i32;

type FnCtxCreate = unsafe extern "C" fn(device_idx: i32, out_err: *mut i32) -> *mut c_void;

type FnCtxEvalTile = unsafe extern "C" fn(
    ctx: *mut c_void,
    h_q4k_block: *const u8,
    h_x_q20: *const i32,
    h_acc_io: *mut VminferAcc128,
    h_out_q24: *mut i64,
    round_shift: u32,
) -> i32;

type FnCtxMaxTiles = unsafe extern "C" fn(ctx: *const c_void) -> u32;

type FnCtxUploadWeights =
    unsafe extern "C" fn(ctx: *mut c_void, h_q4k_blocks: *const u8, num_tiles: u32) -> i32;

type FnCtxEvalCourtTrace = unsafe extern "C" fn(
    ctx: *mut c_void,
    h_q4k_blocks: *const u8,
    h_x0: *const i32,
    h_acc_out: *mut VminferAcc128,
    h_y_q24_out: *mut i64,
    h_x_phases_out: *mut i32,
    num_phases: u32,
    tile_count: u32,
    round_shift: u32,
    use_cuda_graph: i32,
) -> i32;

type FnCtxDestroy = unsafe extern "C" fn(ctx: *mut c_void);

/// Maximum tiles per phase supported by `vminfer_court_trace_fused_kernel` (32 warps = 1024 threads).
pub const FUSED_MAX_TILE_COUNT: usize = 32;

/// Output of a single-launch fused GPU court trace across all phases and tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedCourtTraceOutput {
    pub acc_out: Vec<Acc>,
    pub y_q24: Vec<i64>,
    pub x_phases: Vec<[i32; Q4K_BLOCK_ELEMS]>,
}

#[derive(Clone, Debug, Serialize)]
pub struct GpuStatus {
    pub backend: String,
    pub device_name: String,
    pub compute_capability: Option<String>,
    pub vram_total_mib: Option<u64>,
    pub cuda_lib_loaded: bool,
    pub cuda_lib_path: String,
    pub fallback_reason: Option<String>,
}

struct FusedCourtFns {
    upload_weights_fn: FnCtxUploadWeights,
    eval_court_trace_fn: FnCtxEvalCourtTrace,
    max_tiles: u32,
}

struct CudaHandle {
    lib: *mut c_void,
    ctx: *mut c_void,
    eval_tile_fn: FnCtxEvalTile,
    destroy_fn: FnCtxDestroy,
    fused: Option<FusedCourtFns>,
    resident_weights_key: Option<([u8; 32], usize)>,
}

// SAFETY: Access to `CudaHandle` is exclusively serialized through `Mutex<CudaHandle>`.
// CUDA runtime contexts are thread-safe when synchronized and calls explicitly call `cudaSetDevice`.
unsafe impl Send for CudaHandle {}

impl Drop for CudaHandle {
    fn drop(&mut self) {
        unsafe {
            if !self.ctx.is_null() {
                (self.destroy_fn)(self.ctx);
                self.ctx = std::ptr::null_mut();
            }
            if !self.lib.is_null() {
                libc::dlclose(self.lib);
                self.lib = std::ptr::null_mut();
            }
        }
    }
}

pub struct CudaTileBackend {
    handle: Option<Mutex<CudaHandle>>,
    fused_max_tiles: usize,
    status: GpuStatus,
}

impl CudaTileBackend {
    /// Attempts to load `libvminfer_int_tile.so` and initialize a persistent GPU context
    /// on `device_idx`. If `force_cpu` is true or CUDA is unavailable, cleanly falls back to
    /// `cpu-ref` without failing startup.
    pub fn try_init(lib_path: &Path, device_idx: i32, force_cpu: bool) -> Self {
        let path_str = lib_path.display().to_string();
        if force_cpu {
            return Self::cpu_fallback(path_str, "forced CPU reference mode (--force-cpu)".into());
        }
        if !lib_path.exists() {
            return Self::cpu_fallback(
                path_str,
                "libvminfer_int_tile.so not found at configured path".into(),
            );
        }

        match Self::load_cuda(lib_path, device_idx) {
            Ok((handle, status)) => {
                let fused_max_tiles = handle
                    .fused
                    .as_ref()
                    .map(|f| f.max_tiles as usize)
                    .unwrap_or(0);
                Self {
                    handle: Some(Mutex::new(handle)),
                    fused_max_tiles,
                    status,
                }
            }
            Err(err) => Self::cpu_fallback(path_str, err.to_string()),
        }
    }

    fn cpu_fallback(path_str: String, reason: String) -> Self {
        Self {
            handle: None,
            fused_max_tiles: 0,
            status: GpuStatus {
                backend: "cpu-ref".to_string(),
                device_name: "CPU Integer Reference".to_string(),
                compute_capability: None,
                vram_total_mib: None,
                cuda_lib_loaded: false,
                cuda_lib_path: path_str,
                fallback_reason: Some(reason),
            },
        }
    }

    fn load_cuda(lib_path: &Path, device_idx: i32) -> Result<(CudaHandle, GpuStatus)> {
        let c_path = CString::new(lib_path.to_string_lossy().as_bytes())
            .map_err(|_| anyhow!("invalid NUL byte in cuda lib path"))?;

        let lib = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if lib.is_null() {
            let err_msg = unsafe {
                let p = libc::dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            bail!("dlopen failed: {err_msg}");
        }

        let load_sym = |name: &str| -> Result<*mut c_void> {
            let c_name = CString::new(name)?;
            let ptr = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
            if ptr.is_null() {
                bail!("missing required symbol `{name}` in {}", lib_path.display());
            }
            Ok(ptr)
        };

        let load_opt_sym = |name: &str| -> Option<*mut c_void> {
            let c_name = CString::new(name).ok()?;
            let ptr = unsafe { libc::dlsym(lib, c_name.as_ptr()) };
            if ptr.is_null() {
                None
            } else {
                Some(ptr)
            }
        };

        let init_result = (|| -> Result<(CudaHandle, GpuStatus)> {
            let info_fn: FnDeviceInfo =
                unsafe { std::mem::transmute(load_sym("vminfer_cuda_device_info")?) };
            let create_fn: FnCtxCreate =
                unsafe { std::mem::transmute(load_sym("vminfer_cuda_ctx_create")?) };
            let eval_tile_fn: FnCtxEvalTile =
                unsafe { std::mem::transmute(load_sym("vminfer_cuda_ctx_eval_tile")?) };
            let destroy_fn: FnCtxDestroy =
                unsafe { std::mem::transmute(load_sym("vminfer_cuda_ctx_destroy")?) };

            let mut name_buf = [0u8; 256];
            let mut cc_major: i32 = 0;
            let mut cc_minor: i32 = 0;
            let mut total_mem: u64 = 0;

            let info_rc = unsafe {
                info_fn(
                    device_idx,
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as u32,
                    &mut cc_major,
                    &mut cc_minor,
                    &mut total_mem,
                )
            };
            if info_rc != 0 {
                bail!("CUDA device {device_idx} unavailable (cudaError={info_rc})");
            }

            let device_name = unsafe {
                CStr::from_ptr(name_buf.as_ptr().cast::<c_char>())
                    .to_string_lossy()
                    .into_owned()
            };

            let mut create_err: i32 = 0;
            let ctx = unsafe { create_fn(device_idx, &mut create_err) };
            if ctx.is_null() || create_err != 0 {
                bail!("vminfer_cuda_ctx_create failed (err={create_err})");
            }

            let fused = match (
                load_opt_sym("vminfer_cuda_ctx_max_tiles"),
                load_opt_sym("vminfer_cuda_ctx_upload_weights"),
                load_opt_sym("vminfer_cuda_ctx_eval_court_trace"),
            ) {
                (Some(p_max), Some(p_up), Some(p_eval)) => {
                    let max_tiles_fn: FnCtxMaxTiles = unsafe { std::mem::transmute(p_max) };
                    let upload_weights_fn: FnCtxUploadWeights =
                        unsafe { std::mem::transmute(p_up) };
                    let eval_court_trace_fn: FnCtxEvalCourtTrace =
                        unsafe { std::mem::transmute(p_eval) };
                    let max_tiles = unsafe { max_tiles_fn(ctx) };
                    if max_tiles > 0 {
                        Some(FusedCourtFns {
                            upload_weights_fn,
                            eval_court_trace_fn,
                            max_tiles,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            let backend = format!("cuda-sm{cc_major}{cc_minor}");
            let status = GpuStatus {
                backend,
                device_name,
                compute_capability: Some(format!("{cc_major}.{cc_minor}")),
                vram_total_mib: Some(total_mem / (1024 * 1024)),
                cuda_lib_loaded: true,
                cuda_lib_path: lib_path.display().to_string(),
                fallback_reason: None,
            };

            Ok((
                CudaHandle {
                    lib,
                    ctx,
                    eval_tile_fn,
                    destroy_fn,
                    fused,
                    resident_weights_key: None,
                },
                status,
            ))
        })();

        if init_result.is_err() {
            unsafe {
                libc::dlclose(lib);
            }
        }
        init_result
    }

    pub fn is_cuda_active(&self) -> bool {
        self.handle.is_some()
    }

    pub fn has_fused_court_trace(&self) -> bool {
        self.fused_max_tiles > 0
    }

    /// Returns true if the loaded CUDA shared library supports fused single-launch
    /// evaluation for the given `(num_phases, tile_count)` geometry.
    pub fn supports_fused_court_trace(&self, num_phases: usize, tile_count: usize) -> bool {
        if self.fused_max_tiles == 0
            || num_phases == 0
            || num_phases > self.fused_max_tiles
            || tile_count == 0
            || tile_count > FUSED_MAX_TILE_COUNT
        {
            return false;
        }
        num_phases
            .checked_mul(tile_count)
            .is_some_and(|total| total > 0 && total <= self.fused_max_tiles)
    }

    pub fn status(&self) -> &GpuStatus {
        &self.status
    }

    pub fn backend_name(&self) -> &str {
        &self.status.backend
    }

    /// Evaluates one Q4_K super-block (256 weights, 144 bytes) on the CUDA GPU, returning
    /// the bit-exact 128-bit accumulator `acc_out` and settled Q24 `y_q24`.
    pub fn eval_tile_cuda(
        &self,
        q4k_block: &[u8; Q4K_BLOCK_BYTES],
        x_q20: &[i32; Q4K_BLOCK_ELEMS],
        acc_in: Acc,
        round_shift: u8,
    ) -> Result<(Acc, i64)> {
        let Some(lock) = &self.handle else {
            bail!("CUDA backend not active");
        };
        let guard = lock
            .lock()
            .map_err(|_| anyhow!("CUDA context mutex poisoned"))?;

        let mut acc_io = VminferAcc128 {
            lo: acc_in[0],
            hi: acc_in[1],
        };
        let mut out_q24: i64 = 0;

        let rc = unsafe {
            (guard.eval_tile_fn)(
                guard.ctx,
                q4k_block.as_ptr(),
                x_q20.as_ptr(),
                &mut acc_io,
                &mut out_q24,
                round_shift as u32,
            )
        };
        if rc != 0 {
            bail!("vminfer_cuda_ctx_eval_tile failed (cudaError={rc})");
        }
        Ok(([acc_io.lo, acc_io.hi], out_q24))
    }

    /// Evaluates an entire multi-phase court trace (`num_phases * tile_count` tiles) in a SINGLE
    /// GPU kernel launch (with resident-weight caching + optional captured CUDA Graph reuse).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_court_trace_cuda(
        &self,
        weight_root: [u8; 32],
        blocks: &[[u8; Q4K_BLOCK_BYTES]],
        x0: &[i32; Q4K_BLOCK_ELEMS],
        num_phases: usize,
        tile_count: usize,
        round_shift: u8,
        use_cuda_graph: bool,
    ) -> Result<FusedCourtTraceOutput> {
        let Some(lock) = &self.handle else {
            bail!("CUDA backend not active");
        };
        if round_shift == 0 || round_shift >= 64 {
            bail!("invalid round_shift {round_shift}");
        }
        if !self.supports_fused_court_trace(num_phases, tile_count) {
            bail!(
                "fused CUDA court trace unsupported for geometry ({num_phases} phases x {tile_count} tiles, max_tiles={})",
                self.fused_max_tiles
            );
        }
        let total_tiles = num_phases * tile_count;
        if blocks.len() != total_tiles {
            bail!(
                "blocks length mismatch: {} != {total_tiles}",
                blocks.len()
            );
        }

        let mut guard = lock
            .lock()
            .map_err(|_| anyhow!("CUDA context mutex poisoned"))?;
        let Some(fused) = guard.fused.as_ref() else {
            bail!("fused CUDA court trace symbols not available in loaded library");
        };
        let upload_weights_fn = fused.upload_weights_fn;
        let eval_court_trace_fn = fused.eval_court_trace_fn;

        let key = (weight_root, total_tiles);
        let q4k_ptr = if use_cuda_graph {
            if guard.resident_weights_key != Some(key) {
                let up_rc = unsafe {
                    upload_weights_fn(
                        guard.ctx,
                        blocks.as_ptr().cast::<u8>(),
                        total_tiles as u32,
                    )
                };
                if up_rc != 0 {
                    guard.resident_weights_key = None;
                    bail!("vminfer_cuda_ctx_upload_weights failed (cudaError={up_rc})");
                }
                guard.resident_weights_key = Some(key);
            }
            std::ptr::null()
        } else {
            // Direct upload path overwrites `d_q4k` with `blocks`
            guard.resident_weights_key = None;
            blocks.as_ptr().cast::<u8>()
        };

        let mut acc_buf = vec![VminferAcc128 { lo: 0, hi: 0 }; total_tiles];
        let mut y_q24 = vec![0i64; total_tiles];
        let mut x_phases = vec![[0i32; Q4K_BLOCK_ELEMS]; num_phases];

        let rc = unsafe {
            eval_court_trace_fn(
                guard.ctx,
                q4k_ptr,
                x0.as_ptr(),
                acc_buf.as_mut_ptr(),
                y_q24.as_mut_ptr(),
                x_phases.as_mut_ptr().cast::<i32>(),
                num_phases as u32,
                tile_count as u32,
                round_shift as u32,
                if use_cuda_graph { 1 } else { 0 },
            )
        };
        if rc != 0 {
            bail!("vminfer_cuda_ctx_eval_court_trace failed (cudaError={rc})");
        }
        if !use_cuda_graph {
            guard.resident_weights_key = Some(key);
        }

        let acc_out = acc_buf.into_iter().map(|a| [a.lo, a.hi]).collect();
        Ok(FusedCourtTraceOutput {
            acc_out,
            y_q24,
            x_phases,
        })
    }
}
