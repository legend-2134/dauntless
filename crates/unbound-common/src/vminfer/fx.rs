//! Pure-integer fixed-point math. Values are `i64` with `FRAC` = 24 fractional bits (Q24)
//! unless a name says otherwise. No floating point is used or needed to build any table.

pub const FRAC: u32 = 24;
pub const ONE: i64 = 1 << FRAC;
const Q60: u128 = 1 << 60;
/// `ln(10^7)`, `ln 2` and `pi / 2` in Q60; `log2(e)` in Q30.
const LN_1E7_Q60: u128 = 18_582_899_089_299_942_696;
const LN2_Q60: u128 = 799_144_290_325_165_979;
const PI_2_Q60: u128 = 1_811_004_864_519_280_711;
const LOG2E_Q30: i64 = 1_549_082_005;

/// RoPE covers 64 of the head dimensions (32 pairs, base 1e7) for at most this many positions.
pub const MAX_POS: usize = 16;
pub const ROPE_PAIRS: usize = 32;
pub const ROPE_BASE: u32 = 10_000_000;

/// `e^-y` for `0 <= y < 1`, Q60 Taylor series.
const fn exp_neg_small(y: u128) -> u128 {
    let mut pos = Q60;
    let mut neg = 0u128;
    let mut term = Q60;
    let mut k = 1;
    while k < 26 {
        term = term * y / Q60 / k;
        if k % 2 == 1 {
            neg += term;
        } else {
            pos += term;
        }
        k += 1;
    }
    pos - neg
}

const fn to_q30(x: u128) -> i32 {
    ((x + (1 << 29)) >> 30) as i32
}

/// `sigmoid(i / 64)` in Q30 for `0 <= i <= 1024`.
static SIGMOID_LUT: [i32; 1025] = {
    let step = exp_neg_small(Q60 / 64);
    let mut t = [0i32; 1025];
    let mut e = Q60;
    let mut i = 0;
    while i < 1025 {
        t[i] = to_q30((Q60 << 60) / (Q60 + e));
        e = e * step / Q60;
        i += 1;
    }
    t
};

/// `2^(-i / 256)` in Q30 for `0 <= i <= 256`.
static EXP2_LUT: [i32; 257] = {
    let step = exp_neg_small(LN2_Q60 / 256);
    let mut t = [0i32; 257];
    let mut e = Q60;
    let mut i = 0;
    while i < 257 {
        t[i] = to_q30(e);
        e = e * step / Q60;
        i += 1;
    }
    t
};

/// Signed Q30 `(cos, sin)` of an angle given in Q60 radians.
const fn cos_sin(angle: u128) -> (i32, i32) {
    let quad = angle / PI_2_Q60;
    let x = (angle % PI_2_Q60) as i128;
    let one = Q60 as i128;
    let x2 = x * x / one;
    let (mut c, mut s) = (one, x);
    let (mut tc, mut ts) = (one, x);
    let mut k = 1i128;
    while k < 14 {
        tc = -tc * x2 / one / ((2 * k - 1) * (2 * k));
        ts = -ts * x2 / one / ((2 * k) * (2 * k + 1));
        c += tc;
        s += ts;
        k += 1;
    }
    let c = ((c + (1 << 29)) >> 30) as i32;
    let s = ((s + (1 << 29)) >> 30) as i32;
    match quad % 4 {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}

/// `[position][pair] = (cos, sin)` of `position * 1e7^(-pair / 32)` in Q30.
static ROPE_LUT: [[(i32, i32); ROPE_PAIRS]; MAX_POS] = {
    let ratio = exp_neg_small(LN_1E7_Q60 / 32);
    let mut t = [[(0, 0); ROPE_PAIRS]; MAX_POS];
    let mut inv = Q60;
    let mut i = 0;
    while i < ROPE_PAIRS {
        let mut p = 0;
        while p < MAX_POS {
            t[p][i] = cos_sin(inv * p as u128);
            p += 1;
        }
        inv = inv * ratio / Q60;
        i += 1;
    }
    t
};

/// Arithmetic right shift, rounding half up. `s` must be below 63.
#[inline(always)]
pub fn rshr(x: i64, s: u32) -> i64 {
    if s == 0 {
        x
    } else {
        (x + (1i64 << (s - 1))) >> s
    }
}

#[inline(always)]
pub fn clamp_abs(x: i64, lim: i64) -> i64 {
    if x > lim {
        lim
    } else if x < -lim {
        -lim
    } else {
        x
    }
}

/// Q24 product of two arbitrary Q24 values; 128-bit only when the operands need it.
#[inline(always)]
pub fn mul(a: i64, b: i64) -> i64 {
    const LIM: i64 = 1 << 31;
    if a < LIM && a > -LIM && b < LIM && b > -LIM {
        rshr(a * b, FRAC)
    } else {
        mul_wide(a, b)
    }
}

#[inline(never)]
fn mul_wide(a: i64, b: i64) -> i64 {
    ((a as i128 * b as i128 + (1 << (FRAC - 1))) >> FRAC) as i64
}

/// Newton integer square root, `floor(sqrt(x))`.
#[inline(never)]
pub fn isqrt(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let mut r = 1u64 << ((64 - x.leading_zeros()).div_ceil(2));
    loop {
        let n = (r + x / r) >> 1;
        if n >= r {
            return r;
        }
        r = n;
    }
}

/// Q24 sigmoid of a Q24 value.
#[inline(always)]
pub fn sigmoid(x: i64) -> i64 {
    let a = if x < 0 { -x } else { x };
    let i = (a >> 18) as usize;
    let s = if i >= 1024 {
        ONE
    } else {
        let t0 = SIGMOID_LUT[i] as i64;
        let t1 = SIGMOID_LUT[i + 1] as i64;
        ((t0 << 18) + (t1 - t0) * (a & 0x3ffff) + (1 << 23)) >> 24
    };
    if x < 0 {
        ONE - s
    } else {
        s
    }
}

/// Q24 SiLU, `x * sigmoid(x)`. Requires `|x| < 2^38`.
#[inline(always)]
pub fn silu(x: i64) -> i64 {
    rshr(x * sigmoid(x), FRAC)
}

/// `e^-x` in Q30 for a Q24 `x >= 0`.
#[inline(always)]
pub fn exp_neg(x: i64) -> i64 {
    if x >= 22 * ONE {
        return 0;
    }
    let y = (x * LOG2E_Q30) >> 30;
    let i = ((y >> 16) & 0xff) as usize;
    let t0 = EXP2_LUT[i] as i64;
    let t1 = EXP2_LUT[i + 1] as i64;
    (((t0 << 16) + (t1 - t0) * (y & 0xffff)) >> 16) >> (y >> 24)
}

/// Q24 `ln(1 + e^x)`, from `ln(1 + e) = 2 atanh(e / (2 + e))` with `e = e^-|x|`.
#[inline(never)]
pub fn softplus(x: i64) -> i64 {
    let a = if x < 0 { -x } else { x };
    let e = exp_neg(a);
    let z = (e << 30) / ((2 << 30) + e);
    let z2 = (z * z) >> 30;
    let mut p = z;
    let mut sum = z;
    let mut k = 3;
    while k < 19 {
        p = (p * z2) >> 30;
        sum += p / k;
        k += 2;
    }
    let tail = rshr(sum, 5);
    if x > 0 {
        x + tail
    } else {
        tail
    }
}

/// Left shift that brings `max` (> 0) into `[2^(bits-1), 2^bits)`; negative means shift right.
#[inline(always)]
pub fn norm_shift(max: i64, bits: i32) -> i32 {
    max.leading_zeros() as i32 - (64 - bits)
}

#[inline(always)]
pub fn shift(x: i64, left: i32) -> i64 {
    if left >= 0 {
        x << left
    } else {
        rshr(x, (-left) as u32)
    }
}

#[inline(never)]
pub fn max_abs(x: &[i64]) -> i64 {
    let mut hi = 0i64;
    let mut lo = 0i64;
    for &v in x {
        if v > hi {
            hi = v;
        }
        if v < lo {
            lo = v;
        }
    }
    if -lo > hi {
        -lo
    } else {
        hi
    }
}

/// `dst = src * sqrt(n_div) / sqrt(sum(src^2) + n_div * eps)` with `out` fractional bits.
/// `n_div = src.len()` is RMSNorm, `n_div = 1` is an L2 norm whose eps is added to the sum.
/// `src` is Q24 and holds at most 2048 values.
#[inline(never)]
pub fn norm_into(src: &[i64], dst: &mut [i64], n_div: u64, eps_q60: u64, out: i32) {
    let m = max_abs(src);
    if m == 0 {
        dst[..src.len()].fill(0);
        return;
    }
    let s = norm_shift(m, 26);
    let mut sum = 0u64;
    for &v in src {
        let x = shift(v, s);
        sum = sum.wrapping_add((x * x) as u64);
    }
    // eps in units of 2^-(48 + 2s)
    let e = eps_q60 as u128 * n_div as u128;
    let sh = 48 + 2 * s - 60;
    let e = if sh >= 0 { e << sh } else { e >> -sh };
    let total = sum as u128 + e;
    // bring the total into [2^61, 2^63) with an even shift
    let lz = total.leading_zeros() as i32;
    let j = (lz - 65).div_euclid(2);
    let w = if j >= 0 { total << (2 * j) } else { total >> (-2 * j) } as u64;
    let root = isqrt(w);
    let rn = isqrt(n_div << 52);
    let inv = ((rn << 31) / root) as i64;
    let rs = 57 - j - out;
    for (d, &v) in dst.iter_mut().zip(src) {
        *d = if rs < 63 { rshr(shift(v, s) * inv, rs as u32) } else { 0 };
    }
}

/// Block floating point: one `i64` shift, then `i16` mantissas; `value = m * 2^shift` in Q24.
pub const fn bfp_bytes(len: usize) -> usize {
    8 + 2 * len
}

#[inline(never)]
pub fn bfp_pack(src: &[i64], dst: &mut [u8]) {
    let m = max_abs(src);
    let left = if m == 0 { 0 } else { norm_shift(m, 15) };
    dst[..8].copy_from_slice(&(-left as i64).to_le_bytes());
    for (d, &v) in dst[8..].chunks_exact_mut(2).zip(src) {
        // rounding can reach 2^15 exactly, which an i16 cannot hold
        let q = shift(v, left);
        let q = if q > 32767 { 32767 } else { q };
        d.copy_from_slice(&(q as i16).to_le_bytes());
    }
}

#[inline(always)]
pub fn bfp_shift(src: &[u8]) -> i32 {
    i64::from_le_bytes([src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]]) as i32
}

#[inline(always)]
fn mantissa(b: &[u8]) -> i64 {
    i16::from_le_bytes([b[0], b[1]]) as i64
}

/// Q24 dot product of a packed block with a Q24 vector whose entries stay below `2^36`.
#[inline(never)]
pub fn bfp_dot(p: &[u8], x: &[i64]) -> i64 {
    let mut s = 0i64;
    for (b, &v) in p[8..].chunks_exact(2).zip(x) {
        s += mantissa(b) * v;
    }
    shift(s, bfp_shift(p) - FRAC as i32)
}

/// `acc += coef * block`, coef in Q24 with `|coef| <= 2^36`.
#[inline(never)]
pub fn bfp_axpy(p: &[u8], coef: i64, acc: &mut [i64]) {
    let sh = bfp_shift(p) - FRAC as i32;
    for (b, a) in p[8..].chunks_exact(2).zip(acc) {
        *a += shift(mantissa(b) * coef, sh);
    }
}

#[inline(never)]
pub fn bfp_unpack(p: &[u8], dst: &mut [i64], stride: usize, out_right: u32) {
    let sh = bfp_shift(p) - out_right as i32;
    for (b, d) in p[8..].chunks_exact(2).zip(dst.iter_mut().step_by(stride)) {
        *d = shift(mantissa(b), sh);
    }
}

/// Rotates the first 64 entries of a Q24 head vector in place (pairs `(i, i + 32)`).
#[inline(never)]
pub fn rope(v: &mut [i64], pos: usize) {
    let row = &ROPE_LUT[pos];
    for i in 0..ROPE_PAIRS {
        let (c, s) = (row[i].0 as i64, row[i].1 as i64);
        let (a, b) = (v[i], v[i + ROPE_PAIRS]);
        v[i] = rshr(a * c - b * s, 30);
        v[i + ROPE_PAIRS] = rshr(a * s + b * c, 30);
    }
}

/// IEEE-754 binary16 as an exact integer multiple of 2^-24: `(signed mantissa, left shift)`.
#[inline(always)]
pub fn f16_parts(bits: u16) -> (i64, u32) {
    let e = ((bits >> 10) & 31) as u32;
    let f = (bits & 0x3ff) as i64;
    let (m, s) = if e == 0 { (f, 0) } else { (f | 0x400, e - 1) };
    (if bits >> 15 != 0 { -m } else { m }, s)
}

#[inline(always)]
pub fn f16_q24(bits: u16) -> i64 {
    let (m, s) = f16_parts(bits);
    m << s
}

/// IEEE-754 binary32 rounded to `frac` fractional bits. The index builder rejects weights
/// that are not finite or that are out of range, so saturation here is only a backstop.
#[inline(always)]
pub fn f32_fx(bits: u32, frac: u32) -> i64 {
    let e = ((bits >> 23) & 255) as i32;
    if e == 0 {
        return 0;
    }
    let m = ((bits & 0x7f_ffff) | 0x80_0000) as i64;
    let sh = e - 150 + frac as i32;
    let v = if sh >= 0 {
        m << (if sh > 38 { 38 } else { sh })
    } else if sh > -62 {
        rshr(m, (-sh) as u32)
    } else {
        0
    };
    if bits >> 31 != 0 {
        -v
    } else {
        v
    }
}
