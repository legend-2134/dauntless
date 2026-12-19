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

type FnCtxDestroy = unsafe extern "C" fn(ctx: *mut c_void);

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

struct CudaHandle {
    lib: *mut c_void,
    ctx: *mut c_void,
    eval_tile_fn: FnCtxEvalTile,
    destroy_fn: FnCtxDestroy,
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
    status: GpuStatus,
}

impl CudaTileBackend {
    /// Attempts to load `libvminfer_int_tile.so` and initialize a persistent single-tile context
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
            Ok((handle, status)) => Self {
                handle: Some(Mutex::new(handle)),
                status,
            },
            Err(err) => Self::cpu_fallback(path_str, err.to_string()),
        }
    }

    fn cpu_fallback(path_str: String, reason: String) -> Self {
        Self {
            handle: None,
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
}
