// SPDX-License-Identifier: Apache-2.0

//! Exact numeric conversions for FITQ 2.0 stored data: FP16 and BF16 to FP32,
//! FP8 E4M3/E5M2 tables, exact-dtype sizes and FP32 bit helpers.

use crate::math::pow2_f64;

/// Exact dtype names of FITQ 2.0 `exact` tensors and their byte sizes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8E4M3,
    F8E5M2,
}

impl DType {
    pub fn from_name(s: &str) -> Option<DType> {
        Some(match s {
            "BOOL" => DType::Bool,
            "U8" => DType::U8,
            "I8" => DType::I8,
            "U16" => DType::U16,
            "I16" => DType::I16,
            "U32" => DType::U32,
            "I32" => DType::I32,
            "U64" => DType::U64,
            "I64" => DType::I64,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            "F64" => DType::F64,
            "F8_E4M3" => DType::F8E4M3,
            "F8_E5M2" => DType::F8E5M2,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "BOOL",
            DType::U8 => "U8",
            DType::I8 => "I8",
            DType::U16 => "U16",
            DType::I16 => "I16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::U64 => "U64",
            DType::I64 => "I64",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::F32 => "F32",
            DType::F64 => "F64",
            DType::F8E4M3 => "F8_E4M3",
            DType::F8E5M2 => "F8_E5M2",
        }
    }

    pub fn itemsize(self) -> usize {
        match self {
            DType::Bool | DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 => 1,
            DType::U16 | DType::I16 | DType::F16 | DType::BF16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }
}

/// IEEE-754 binary16 bits to binary32 (exact widening).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x3FF) as u32;
    let out: u32 = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half: value = mant * 2^-24. Normalize in FP32.
            let mut m = mant;
            let mut e: i32 = -14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        // Infinity or NaN (quiet the NaN payload).
        sign | 0x7F80_0000 | if mant != 0 { 0x0040_0000 | (mant << 13) } else { 0 }
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out)
}

/// BF16 bits to binary32 (exact widening).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// FP8 E4M3FN byte to binary32 (matches the reference table: only 0x7F/0xFF are NaN;
/// there is no infinity).
pub fn f8_e4m3_to_f32(v: u8) -> f32 {
    let s = if v & 0x80 != 0 { -1.0f64 } else { 1.0f64 };
    let e = ((v >> 3) & 0x0F) as i32;
    let m = (v & 0x07) as u32;
    let val = if e == 15 && m == 7 {
        f64::NAN
    } else if e == 0 {
        s * (m as f64) * pow2_f64(1 - 7 - 3)
    } else {
        s * (1.0 + (m as f64) / 8.0) * pow2_f64(e - 7)
    };
    val as f32
}

/// FP8 E5M2 byte to binary32 (matches the reference table).
pub fn f8_e5m2_to_f32(v: u8) -> f32 {
    let s = if v & 0x80 != 0 { -1.0f64 } else { 1.0f64 };
    let e = ((v >> 2) & 0x1F) as i32;
    let m = (v & 0x03) as u32;
    let val = if e == 31 {
        if m == 0 {
            s * f64::INFINITY
        } else {
            f64::NAN
        }
    } else if e == 0 {
        s * (m as f64) * pow2_f64(1 - 15 - 2)
    } else {
        s * (1.0 + (m as f64) / 4.0) * pow2_f64(e - 15)
    };
    val as f32
}

/// Convert the raw little-endian bytes of an `exact` tensor into FP32 values
/// in row-major order (same conversions as the reference `exact_to_f32`).
pub fn exact_to_f32(dtype: DType, raw: &[u8]) -> alloc::vec::Vec<f32> {
    let n = raw.len() / dtype.itemsize();
    let mut out = alloc::vec::Vec::with_capacity(n);
    match dtype {
        DType::Bool => out.extend(raw.iter().map(|&b| b as f32)),
        DType::U8 => out.extend(raw.iter().map(|&b| b as f32)),
        DType::I8 => out.extend(raw.iter().map(|&b| (b as i8) as f32)),
        DType::U16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c) as f32),
        ),
        DType::I16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c) as f32),
        ),
        DType::U32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as f32),
        ),
        DType::I32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as f32),
        ),
        DType::U64 => out.extend(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c) as f32),
        ),
        DType::I64 => out.extend(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as f32),
        ),
        DType::F16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c))),
        ),
        DType::BF16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c))),
        ),
        DType::F32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        ),
        DType::F64 => out.extend(
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c) as f32),
        ),
        DType::F8E4M3 => out.extend(raw.iter().map(|&b| f8_e4m3_to_f32(b))),
        DType::F8E5M2 => out.extend(raw.iter().map(|&b| f8_e5m2_to_f32(b))),
    }
    out
}

/// Read FP32 little-endian values from bytes.
pub fn read_f32_le(raw: &[u8]) -> alloc::vec::Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

/// Read FP16 little-endian values and widen them to FP32.
pub fn read_f16_as_f32_le(raw: &[u8]) -> alloc::vec::Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

/// Read U32 little-endian words from bytes.
pub fn read_u32_le(raw: &[u8]) -> alloc::vec::Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// LSB-first sign bits: bit `i` set means multiply by -1.
pub fn sign_bits(raw: &[u8], n: usize) -> alloc::vec::Vec<u8> {
    let words = read_u32_le(raw);
    (0..n)
        .map(|i| ((words[i / 32] >> (i % 32)) & 1) as u8)
        .collect()
}

/// Convert FP32 values to their little-endian bytes.
pub fn f32_to_le_bytes(vals: &[f32]) -> alloc::vec::Vec<u8> {
    let mut out = alloc::vec::Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Convert bytes to little-endian FP32 byte form (identity; keeps call sites readable).
pub fn bytes_as_f32_le(raw: &[u8]) -> &[u8] {
    raw
}
