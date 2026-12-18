//! Bit-exact integer tile kernels for GGUF weight blocks.
//!
//! A tile is a run of whole blocks of one matrix. Every kernel adds each block's exact
//! contribution into 128-bit row accumulators, so the result does not depend on tile order.
//! Units: accumulator = weight * 2^weight_frac * x * 2^x_frac.

use super::fx::{f16_parts, f16_q24, f32_fx};

pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const BF16: u32 = 30;

/// One row accumulator: a two's complement 128-bit integer as (low, high) words.
pub type Acc = [u64; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeInfo {
    /// Weights per block.
    pub elems: u32,
    pub bytes: u32,
    /// Full tile size in blocks.
    pub tile_blocks: u32,
    /// Fractional bits of the weight inside an accumulator.
    pub frac: u32,
}

pub const fn type_info(ty: u32) -> Option<TypeInfo> {
    let (elems, bytes, tile_blocks, frac) = match ty {
        F32 => (1, 4, 864, 28),
        BF16 => (1, 2, 1728, 28),
        F16 => (1, 2, 1728, 24),
        Q8_0 => (32, 34, 100, 24),
        Q4_K => (256, 144, 24, 24),
        Q5_K => (256, 176, 19, 24),
        Q6_K => (256, 210, 16, 24),
        _ => return None,
    };
    Some(TypeInfo { elems, bytes, tile_blocks, frac })
}

pub const MAX_TILE_BYTES: usize = 3456;

#[inline(always)]
fn acc_add(a: &mut Acc, lo: u64, hi: u64) {
    let (s, c) = a[0].overflowing_add(lo);
    a[0] = s;
    a[1] = a[1].wrapping_add(hi).wrapping_add(c as u64);
}

#[inline(always)]
fn acc_add_i64(a: &mut Acc, v: i64) {
    acc_add(a, v as u64, (v >> 63) as u64);
}

/// Adds `v * 2^s` exactly, for `s < 64`.
#[inline(always)]
fn acc_add_shl(a: &mut Acc, v: i64, s: u32) {
    if s == 0 {
        acc_add_i64(a, v);
    } else {
        acc_add(a, (v as u64) << s, (v >> (64 - s)) as u64);
    }
}

/// `acc >> s` with rounding, saturated to `+-2^38` (16384.0 in Q24). Requires `0 < s < 64`.
#[inline(always)]
pub fn acc_round(a: &Acc, s: u32) -> i64 {
    const LIM: i64 = 1 << 38;
    let (lo, c) = a[0].overflowing_add(1u64 << (s - 1));
    let hi = a[1].wrapping_add(c as u64) as i64;
    let top = hi >> s;
    let v = ((hi as u64) << (64 - s)) | (lo >> s);
    // the result fits an i64 only if `top` is the sign extension of `v`
    let v = v as i64;
    if top > 0 || (top == 0 && !(0..=LIM).contains(&v)) {
        LIM
    } else if top < -1 || (top == -1 && !(-LIM..0).contains(&v)) {
        -LIM
    } else {
        v
    }
}

#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

/// Dots 32 packed nibble pairs: low nibbles with `x[0..32]`, high nibbles with `x[32..64]`.
///
/// # Safety
/// `q` must be readable for 32 bytes and `x` for 64 values.
#[inline(always)]
unsafe fn nibbles64(q: *const u8, x: *const i64) -> (i64, i64) {
    let mut lo = 0i64;
    let mut hi = 0i64;
    let mut j = 0;
    macro_rules! step {
        ($k:expr) => {
            let b = *q.add(j + $k) as i64;
            lo += (b & 15) * *x.add(j + $k);
            hi += (b >> 4) * *x.add(j + $k + 32);
        };
    }
    while j < 32 {
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
        j += 8;
    }
    (lo, hi)
}

/// 6-bit scale and min of sub-block `j` from the packed 12-byte field of Q4_K / Q5_K.
#[inline(always)]
fn scale_min(s: &[u8], j: usize) -> (i64, i64) {
    if j < 4 {
        ((s[j] & 63) as i64, (s[j + 4] & 63) as i64)
    } else {
        let b = s[j + 4];
        (
            ((b & 15) | ((s[j - 4] >> 6) << 4)) as i64,
            ((b >> 4) | ((s[j] >> 6) << 4)) as i64,
        )
    }
}

#[inline(never)]
fn block_q4_k(b: &[u8], x: &[i64], bs: &[i64], acc: &mut Acc) {
    let (b, x, bs) = (&b[..144], &x[..256], &bs[..16]);
    let scales = &b[4..16];
    let mut isum = 0i64;
    let mut msum = 0i64;
    let mut g = 0;
    while g < 4 {
        // SAFETY: the slices above hold 128 nibble bytes after offset 16 and 256 inputs.
        let (lo, hi) = unsafe { nibbles64(b.as_ptr().add(16 + 32 * g), x.as_ptr().add(64 * g)) };
        let (s0, m0) = scale_min(scales, 2 * g);
        let (s1, m1) = scale_min(scales, 2 * g + 1);
        isum += s0 * lo + s1 * hi;
        msum += m0 * (bs[4 * g] + bs[4 * g + 1]) + m1 * (bs[4 * g + 2] + bs[4 * g + 3]);
        g += 1;
    }
    let (d, ds) = f16_parts(u16_at(b, 0));
    let (m, ms) = f16_parts(u16_at(b, 2));
    acc_add_shl(acc, isum * d, ds);
    acc_add_shl(acc, -(msum * m), ms);
}

#[inline(never)]
fn block_q5_k(b: &[u8], x: &[i64], bs: &[i64], acc: &mut Acc) {
    let (b, x, bs) = (&b[..176], &x[..256], &bs[..16]);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let mut isum = 0i64;
    let mut msum = 0i64;
    let mut g = 0;
    while g < 4 {
        // SAFETY: the slices above hold 128 nibble bytes after offset 48 and 256 inputs.
        let (mut lo, mut hi) =
            unsafe { nibbles64(b.as_ptr().add(48 + 32 * g), x.as_ptr().add(64 * g)) };
        let mut j = 0;
        while j < 32 {
            let h = qh[j] as i64 >> (2 * g);
            lo += (h & 1) * 16 * x[64 * g + j];
            hi += ((h >> 1) & 1) * 16 * x[64 * g + 32 + j];
            j += 1;
        }
        let (s0, m0) = scale_min(scales, 2 * g);
        let (s1, m1) = scale_min(scales, 2 * g + 1);
        isum += s0 * lo + s1 * hi;
        msum += m0 * (bs[4 * g] + bs[4 * g + 1]) + m1 * (bs[4 * g + 2] + bs[4 * g + 3]);
        g += 1;
    }
    let (d, ds) = f16_parts(u16_at(b, 0));
    let (m, ms) = f16_parts(u16_at(b, 2));
    acc_add_shl(acc, isum * d, ds);
    acc_add_shl(acc, -(msum * m), ms);
}

/// 16 six-bit weights: a nibble from `ql` (shifted by `ls`) and two bits of `qh` (at `hs`).
///
/// # Safety
/// `ql`, `qh` must be readable for 16 bytes and `x` for 16 values.
#[inline(always)]
unsafe fn six16(ql: *const u8, qh: *const u8, ls: u32, hs: u32, x: *const i64) -> i64 {
    let mut s = 0i64;
    let mut j = 0;
    macro_rules! step {
        ($k:expr) => {
            let l = (*ql.add(j + $k) as i64 >> ls) & 15;
            let h = (*qh.add(j + $k) as i64 >> hs) & 3;
            s += (l + h * 16) * *x.add(j + $k);
        };
    }
    while j < 16 {
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
        j += 8;
    }
    s
}

#[inline(never)]
fn block_q6_k(b: &[u8], x: &[i64], bs: &[i64], acc: &mut Acc) {
    let (b, x, bs) = (&b[..210], &x[..256], &bs[..16]);
    let mut isum = 0i64;
    let mut half = 0;
    while half < 2 {
        let mut k = 0;
        while k < 2 {
            // SAFETY: ql is b[0..128], qh is b[128..192], x holds 256 inputs.
            unsafe {
                let ql = b.as_ptr().add(64 * half + 16 * k);
                let ql2 = ql.add(32);
                let qh = b.as_ptr().add(128 + 32 * half + 16 * k);
                let px = x.as_ptr().add(128 * half + 16 * k);
                let base = 8 * half + k;
                let part = |i: usize, s: i64| (b[192 + i] as i8 as i64) * (s - 32 * bs[i]);
                isum += part(base, six16(ql, qh, 0, 0, px));
                isum += part(base + 2, six16(ql2, qh, 0, 2, px.add(32)));
                isum += part(base + 4, six16(ql, qh, 4, 4, px.add(64)));
                isum += part(base + 6, six16(ql2, qh, 4, 6, px.add(96)));
            }
            k += 1;
        }
        half += 1;
    }
    let (d, ds) = f16_parts(u16_at(b, 208));
    acc_add_shl(acc, isum * d, ds);
}

#[inline(never)]
fn block_q8_0(b: &[u8], x: &[i64], acc: &mut Acc) {
    let mut s = 0i64;
    for (&q, &v) in b[2..34].iter().zip(&x[..32]) {
        s += q as i8 as i64 * v;
    }
    let (d, ds) = f16_parts(u16_at(b, 0));
    acc_add_shl(acc, s * d, ds);
}

#[inline(always)]
fn word(ty: u32, b: &[u8], i: usize) -> i64 {
    match ty {
        F32 => f32_fx(u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]), 28),
        BF16 => f32_fx((u16_at(b, 2 * i) as u32) << 16, 28),
        _ => f16_q24(u16_at(b, 2 * i)),
    }
}

/// Unquantized weights `[i0, i0 + n)` of one row against `x`.
#[inline(never)]
fn run_float(ty: u32, b: &[u8], x: &[i64], acc: &mut Acc) {
    let mut s = 0i64;
    for (i, &v) in x.iter().enumerate() {
        s = s.wrapping_add(word(ty, b, i).wrapping_mul(v));
    }
    acc_add_i64(acc, s);
}

/// Adds a tile that starts at block `first` (counted from the lane's first row) into the
/// lane's row accumulators. `per_row` is blocks per row. With `row_local` the input is indexed
/// by weight position (`x[row * ne0 + col]`, starting at `x_base`) instead of by column.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub fn tile_dot(
    ty: u32,
    tile: &[u8],
    first: usize,
    per_row: usize,
    row_local: bool,
    x: &[i64],
    bs: &[i64],
    acc: &mut [Acc],
) {
    let Some(t) = type_info(ty) else { return };
    let bytes = t.bytes as usize;
    let n = tile.len() / bytes;
    if t.elems == 1 {
        let mut i = 0;
        while i < n {
            let (row, col) = ((first + i) / per_row, (first + i) % per_row);
            let run = (per_row - col).min(n - i);
            let at = if row_local { first + i } else { col };
            run_float(ty, &tile[i * bytes..], &x[at..at + run], &mut acc[row]);
            i += run;
        }
        return;
    }
    let mut row = first / per_row;
    let mut col = first % per_row;
    for b in tile.chunks_exact(bytes) {
        let at = col * t.elems as usize;
        match ty {
            Q4_K => block_q4_k(b, &x[at..], &bs[at / 16..], &mut acc[row]),
            Q5_K => block_q5_k(b, &x[at..], &bs[at / 16..], &mut acc[row]),
            Q6_K => block_q6_k(b, &x[at..], &bs[at / 16..], &mut acc[row]),
            _ => block_q8_0(b, &x[at..], &mut acc[row]),
        }
        col += 1;
        if col == per_row {
            col = 0;
            row += 1;
        }
    }
}

/// Adds raw weights as if every input were 1.0 with 20 fractional bits (small vectors).
#[inline(never)]
pub fn tile_load(ty: u32, tile: &[u8], first: usize, acc: &mut [Acc]) {
    let n = tile.len() / type_info(ty).map_or(1, |t| t.bytes as usize);
    for i in 0..n {
        acc_add_i64(&mut acc[first + i], word(ty, tile, i) << 20);
    }
}

#[inline(always)]
fn q24_i32(v: i64) -> i32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Decodes whole blocks of an embedding row to Q24 (exact for every quantized type).
#[inline(never)]
pub fn decode_row(ty: u32, tile: &[u8], out: &mut [i32]) {
    let Some(t) = type_info(ty) else { return };
    let (elems, bytes) = (t.elems as usize, t.bytes as usize);
    if elems == 1 {
        let down = t.frac - 24;
        for (i, o) in out.iter_mut().enumerate().take(tile.len() / bytes) {
            *o = q24_i32(super::fx::rshr(word(ty, tile, i), down));
        }
        return;
    }
    for (b, o) in tile.chunks_exact(bytes).zip(out.chunks_exact_mut(elems)) {
        decode_block(ty, b, o);
    }
}

#[inline(never)]
fn decode_block(ty: u32, b: &[u8], o: &mut [i32]) {
    for (i, o) in o.iter_mut().enumerate() {
        *o = q24_i32(match ty {
            Q4_K | Q5_K => {
                let (g, j) = (i / 64, i % 64);
                let at = 32 * g + j % 32;
                let qs = if ty == Q4_K { 16 } else { 48 };
                let up = (j / 32) as u32;
                let mut q = (b[qs + at] >> (4 * up)) & 15;
                if ty == Q5_K {
                    q |= ((b[16 + j % 32] >> (2 * g as u32 + up)) & 1) << 4;
                }
                let (s, m) = scale_min(&b[4..16], i / 32);
                f16_q24(u16_at(b, 0)) * s * q as i64 - f16_q24(u16_at(b, 2)) * m
            }
            Q6_K => {
                let (half, j) = (i / 128, i % 128);
                let quarter = (j / 32) as u32;
                let l = b[64 * half + 32 * (quarter as usize % 2) + j % 32] >> (4 * (quarter / 2));
                let h = b[128 + 32 * half + j % 32] >> (2 * quarter);
                let q = ((l & 15) | ((h & 3) << 4)) as i64 - 32;
                f16_q24(u16_at(b, 208)) * (b[192 + i / 16] as i8 as i64) * q
            }
            _ => f16_q24(u16_at(b, 0)) * (b[2 + i] as i8 as i64),
        });
    }
}
