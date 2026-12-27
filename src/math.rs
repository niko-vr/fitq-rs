// SPDX-License-Identifier: Apache-2.0

//! Small numeric helpers that stay exact without `std`: a correctly rounded
//! `sqrt` fallback, ties-to-even rounding and exact powers of two.

/// Exact power of two `2^k` for `-1022 <= k <= 1023`.
#[inline]
pub fn pow2_f64(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// Round to nearest integer, ties to even. With `std` this is the hardware
/// intrinsic; without `std` an exact software path for finite values.
#[inline]
pub fn round_ties_even_f32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.round_ties_even()
    }
    #[cfg(not(feature = "std"))]
    {
        if !x.is_finite() || x == 0.0 {
            return x;
        }
        let a = x.abs();
        if a >= 8_388_608.0 {
            // 2^23: every f32 at or above this is already integral.
            return x;
        }
        let fl = a as u64;
        let frac = a - fl as f32;
        let r = if frac > 0.5 {
            fl + 1
        } else if frac < 0.5 {
            fl
        } else if fl & 1 == 1 {
            fl + 1
        } else {
            fl
        };
        if x < 0.0 {
            -(r as f32)
        } else {
            r as f32
        }
    }
}

/// Correctly rounded square root (IEEE-754 round-to-nearest-even).
/// With `std` this calls the intrinsic; without `std` it uses an exact
/// integer square root on the 53-bit significand.
#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt_f64_soft(x)
    }
}

fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x: u128 = 1u128 << ((bits + 1) / 2);
    loop {
        // n / x never overflows and iterates down to floor(sqrt(n)).
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Software correctly rounded square root; identical results to the `std`
/// intrinsic, also exercised by the unit tests.
pub fn sqrt_f64_soft(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let bits = x.to_bits();
    if bits >> 63 != 0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x.is_infinite() {
        return x;
    }
    // x = m * 2^e with m a 53-bit integer.
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mut m, mut e) = if exp == 0 {
        // Subnormal: value = frac * 2^-1074; normalize to a 53-bit mantissa.
        let l = 64 - frac.leading_zeros() as i32; // 1..=52
        (frac << (53 - l), -1074 - (53 - l))
    } else {
        ((1u64 << 52) | frac, exp - 1023 - 52)
    };
    if e & 1 != 0 {
        m <<= 1;
        e -= 1;
    }
    let e2 = e >> 1;
    // sqrt(x) = sqrt(m) * 2^e2 with m in [2^52, 2^54). Scale m by 2^74
    // (fits u128 exactly) so s = floor(sqrt(m * 2^74)) = floor(sqrt(m) * 2^37)
    // is a 64-bit floor, then round the 53-bit significand with the exact
    // remainder flag `frac_positive` (true iff s*s < m * 2^74).
    let big = (m as u128) << 74;
    let s = isqrt_u128(big);
    debug_assert!(s > 0 && s < (1u128 << 64));
    let bl = 128 - s.leading_zeros(); // 64
    let shift = bl as i32 - 53; // 11
    debug_assert!(shift > 0);
    let sh = shift as u32;
    let kept = s >> sh;
    let rem = s & ((1u128 << sh) - 1);
    let half = 1u128 << (sh - 1);
    let frac_positive = s * s < big;
    let round_up = rem > half || (rem == half && (frac_positive || (kept & 1) == 1));
    let rounded = if round_up { kept + 1 } else { kept };
    let (sig, p) = if rounded >> 53 != 0 {
        (rounded >> 1, e2 - 37 + shift + 1)
    } else {
        (rounded, e2 - 37 + shift)
    };
    let sig = sig as u64;
    debug_assert!(sig >> 52 == 1);
    let unbiased = p + 52;
    let exp_field = unbiased + 1023;
    if exp_field <= 0 {
        // Not reachable for f64 inputs (sqrt(2^-1074) = 2^-537), kept safe.
        return 0.0;
    }
    f64::from_bits(((exp_field as u64) << 52) | (sig & ((1u64 << 52) - 1)))
}
