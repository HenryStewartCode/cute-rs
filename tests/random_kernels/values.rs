// SPDX-License-Identifier: MIT OR Apache-2.0

//! Input values: the edges of each type (zeros of both signs, infinities, NaNs with and
//! without payloads, subnormals, the extreme integers, values just past an integer type's
//! range, ties for rounding) mixed with random ones.

use cute_rs::ir::DType;

use super::rng::Rng;

fn f32_edges() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x7f80_0000, // +inf
        0xff80_0000, // -inf
        0x7fc0_0000, // canonical NaN
        0xffc0_0000, // negative quiet NaN
        0x7fa0_0001, // signalling NaN with a payload
        0x7fff_ffff, // NaN, all payload bits
        0x0000_0001, // smallest subnormal
        0x807f_ffff, // largest subnormal, negative
        0x0080_0000, // smallest normal
        0x7f7f_ffff, // largest finite
        0xff7f_ffff,
    ];
    for x in [
        1.0f32,
        -1.0,
        0.5,
        1.5,
        2.5,
        -2.5,
        -0.5,
        3.0,
        127.5,
        128.0,
        -128.5,
        -129.0,
        255.5,
        256.0,
        32767.5,
        32768.0,
        -32769.0,
        65535.9,
        65536.0,
        2147483520.0,
        2147483648.0,
        -2147483648.0,
        -2147483904.0,
        4294967040.0,
        4294967296.0,
        9.223372e18,
        -9.223372e18,
        1.8446743e19,
        1e30,
        65504.0,
        65520.0,
        448.0,
        464.0,
        57344.0,
        6.1035156e-5,
        5.9604645e-8,
        1e-40,
        std::f32::consts::PI,
        -100.0,
        1e-3,
        0.1,
    ] {
        v.push(x.to_bits());
    }
    v
}

fn f64_edges() -> Vec<u64> {
    let mut v: Vec<u64> = vec![
        0,
        1 << 63,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0xfff8_0000_0000_0000,
        0x7ff4_0000_0000_0001,
        0x7fff_ffff_ffff_ffff,
        1,
        0x800f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x7fef_ffff_ffff_ffff,
        0xffef_ffff_ffff_ffff,
        0x3690_0000_0000_0000, // below f32's smallest subnormal
        0x47f0_0000_0000_0000, // above f32's largest
    ];
    for x in [
        1.0f64,
        -1.0,
        0.5,
        2.5,
        -2.5,
        1.5,
        255.5,
        256.0,
        -129.0,
        65535.9,
        2147483647.5,
        2147483648.0,
        -2147483649.0,
        4294967295.5,
        4294967296.0,
        9.223_372_036_854_776e18,
        -9.223_372_036_854_776e18,
        1.844_674_407_370_955_2e19,
        1e300,
        65504.0,
        65520.0,
        3.4028235677973366e38,
        3.4028235677973366e38 * 1.0000001,
        1.401298464324817e-45,
        7.006492321624085e-46,
        1e-310,
        0.1,
        -1e-5,
    ] {
        v.push(x.to_bits());
    }
    v
}

fn half_edges(bf16: bool) -> Vec<u16> {
    if bf16 {
        vec![
            0x0000, 0x8000, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7fa1, 0x7fff, 0x0001, 0x807f, 0x0080, 0x7f7f, 0xff7f,
            0x3f80, 0xbf80, 0x3f00, 0x3fc0, 0x4020, 0xc020, 0x4300, 0x437f, 0x4380, 0xc301, 0x4f00, 0xcf00, 0x5f00,
            0x477f, 0x4780, 0x43e0, 0x4370,
        ]
    } else {
        vec![
            0x0000, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7d01, 0x7fff, 0x0001, 0x83ff, 0x0400, 0x7bff, 0xfbff,
            0x3c00, 0xbc00, 0x3800, 0x3e00, 0x4100, 0xc100, 0x5800, 0x5bf8, 0x5c00, 0xd808, 0x7800, 0x5f00, 0x5f40,
            0x3555, 0x2e66,
        ]
    }
}

fn int_edges(ty: DType) -> Vec<u128> {
    let w = ty.bits() as u32;
    let mask = if w == 128 { u128::MAX } else { (1u128 << w) - 1 };
    let min_signed = 1u128 << (w - 1);
    let mut v: Vec<u128> = vec![
        0,
        1,
        2,
        3,
        7,
        mask,
        mask - 1,
        min_signed,
        min_signed - 1,
        min_signed + 1,
        (w - 1) as u128,
        w as u128,
        (w + 1) as u128,
        2 * w as u128,
        0x55,
        0x80,
        0xff,
        0x100,
        0x7fff,
        0x8000,
        0xffff,
        0x1_0000,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x1_0000_0000,
        (-5i128) as u128,
        (-32i128) as u128,
    ];
    for x in &mut v {
        *x &= mask;
    }
    v
}

/// A value of `ty` for an input buffer, as raw bits: an edge value most of the time.
pub fn input_bits(ty: DType, rng: &mut Rng) -> u128 {
    let edge = rng.chance(60);
    let r = rng.next() as u128 | (rng.next() as u128) << 64;
    match ty {
        DType::Bool => r & 1,
        DType::F32 if edge => rng.pick(&f32_edges()) as u128,
        DType::F32 if rng.chance(50) => ((rng.next() as i64 % 2000) as f32 / 16.0).to_bits() as u128,
        DType::F64 if edge => rng.pick(&f64_edges()) as u128,
        DType::F64 if rng.chance(50) => ((rng.next() as i64 % 2000) as f64 / 16.0).to_bits() as u128,
        DType::F16 if edge => rng.pick(&half_edges(false)) as u128,
        DType::BF16 if edge => rng.pick(&half_edges(true)) as u128,
        DType::F16 if rng.chance(50) => cute_rs::F16::from_f32((rng.next() as i64 % 2000) as f32 / 16.0).0 as u128,
        DType::BF16 if rng.chance(50) => (((rng.next() as i64 % 2000) as f32 / 16.0).to_bits() >> 16) as u128,
        DType::F8E4M3FN | DType::F8E5M2 if edge => {
            let e4 = ty == DType::F8E4M3FN;
            let list: &[u8] = if e4 {
                &[0x00, 0x80, 0x7f, 0xff, 0x7e, 0x01, 0x07, 0x08, 0x38, 0xb8]
            } else {
                &[0x00, 0x80, 0x7c, 0xfc, 0x7e, 0x7f, 0x7b, 0x01, 0x04, 0x3c]
            };
            rng.pick(list) as u128
        }
        t if t.is_int() && edge => {
            let e = int_edges(t);
            let x = rng.pick(&e);
            // Sometimes negated (the edges of the other sign).
            if rng.chance(25) { x.wrapping_neg() & int_edges(t)[5] } else { x }
        }
        t if t.is_int() && rng.chance(40) => {
            // Small values, of either sign.
            let w = t.bits() as u32;
            let mask = if w == 128 { u128::MAX } else { (1u128 << w) - 1 };
            ((rng.next() % 64) as i128 - 32) as u128 & mask
        }
        t => {
            let w = t.bits() as u32;
            if w == 128 { r } else { r & ((1u128 << w) - 1) }
        }
    }
}

/// The value of the float `bits` of type `ty`.
fn float_value(ty: DType, bits: u128) -> f64 {
    match ty {
        DType::F64 => f64::from_bits(bits as u64),
        DType::F32 => f32::from_bits(bits as u32) as f64,
        DType::F16 => cute_rs::F16(bits as u16).to_f32() as f64,
        DType::BF16 => f32::from_bits((bits as u32) << 16) as f64,
        _ => unreachable!("not a float type"),
    }
}

/// The float of type `ty` nearest to `x` (ties to even), as bits.
fn float_bits(ty: DType, x: f64) -> u128 {
    match ty {
        DType::F64 => x.to_bits() as u128,
        DType::F32 => (x as f32).to_bits() as u128,
        DType::F16 => cute_rs::F16::from_f32(x as f32).0 as u128,
        DType::BF16 => {
            let b = (x as f32).to_bits();
            ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u128
        }
        _ => unreachable!("not a float type"),
    }
}

/// The smallest and largest finite values of the float type `f` (as bits) that convert to
/// the integer type `int` without leaving its range.
pub fn int_range_in_float(int: DType, f: DType) -> (u128, u128) {
    let w = int.bits() as u32;
    let (lo, hi): (i128, i128) =
        if int.is_signed() { (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1) } else { (0, (1i128 << w) - 1) };
    let sign = 1u128 << (f.bits() - 1);
    // Step a positive value's encoding down by one, a negative one's toward zero.
    let fits = |b: u128| {
        let v = float_value(f, b);
        v.is_finite() && v.trunc() as i128 >= lo && v.trunc() as i128 <= hi
    };
    let mut h = float_bits(f, hi as f64);
    while !fits(h) {
        h -= 1;
    }
    let mut l = float_bits(f, lo as f64);
    while !fits(l) {
        l = if l & sign != 0 { l - 1 } else { l + 1 };
    }
    (l, h)
}

/// Whether the float `bits` of type `f` converts to the integer type `int` without leaving
/// its range (NaN does not).
pub fn float_fits_int(f: DType, bits: u128, int: DType) -> bool {
    let (lo, hi) = int_range_in_float(int, f);
    let v = float_value(f, bits);
    v.is_finite() && v.trunc() >= float_value(f, lo) && v.trunc() <= float_value(f, hi)
}

/// An edge value of `ty` for a constant in the kernel.
pub fn const_bits(ty: DType, rng: &mut Rng) -> u128 {
    input_bits(ty, rng)
}

/// `n` values of `ty` as little-endian bytes.
pub fn input_bytes(ty: DType, n: usize, rng: &mut Rng) -> Vec<u8> {
    let bytes = ty.bytes();
    let mut out = Vec::with_capacity(n * bytes);
    for _ in 0..n {
        let b = input_bits(ty, rng);
        out.extend_from_slice(&b.to_le_bytes()[..bytes]);
    }
    out
}
