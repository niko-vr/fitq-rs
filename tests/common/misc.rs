// SPDX-License-Identifier: Apache-2.0

//! Base64, SHA-256 helpers and the `fitq-golden/1` rowwise float comparison.

#![allow(dead_code)]

use fitq_rs::sha256::{hex, Sha256};

// ---- base64 ----

pub fn base64_decode(s: &str) -> Vec<u8> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    };
    let mut out = Vec::new();
    let mut acc: u32 = 0;
    let mut nbits = 0;
    for &c in s.as_bytes() {
        if c == b'=' || c == b'\n' || c == b'\r' || c == b' ' {
            continue;
        }
        let v = val(c).expect("invalid base64");
        acc = (acc << 6) | v;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
        }
    }
    out
}

// ---- SHA-256 helpers ----

pub fn sha256_f32(vals: &[f32]) -> String {
    let mut h = Sha256::new();
    for v in vals {
        h.update(&v.to_le_bytes());
    }
    h.finalize_hex()
}

pub fn sha256_i32(vals: &[i32]) -> String {
    let mut h = Sha256::new();
    for v in vals {
        h.update(&v.to_le_bytes());
    }
    h.finalize_hex()
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

// ---- float comparison (fitq-golden/1 rowwise rule) ----

/// `max_j |a - ref| <= 2^-22 * max_j |ref[r, j]|` for every row `r`; an
/// all-zero reference row must match exactly. Returns `(ok, margin)`.
pub fn rowwise_ok(a: &[f32], r: &[f32], rows: usize, cols: usize) -> (bool, f64) {
    if a.len() != r.len() || rows == 0 || cols == 0 {
        return (false, f64::INFINITY);
    }
    if a.iter().any(|v| !v.is_finite()) || r.iter().any(|v| !v.is_finite()) {
        return (false, f64::INFINITY);
    }
    let limit = 2f64.powi(-22);
    let mut margin = 0f64;
    for row in 0..rows {
        let mut d = 0f64;
        let mut m = 0f64;
        for c in 0..cols {
            let av = a[row * cols + c] as f64;
            let rv = r[row * cols + c] as f64;
            let dd = (av - rv).abs();
            if dd > d {
                d = dd;
            }
            let aa = rv.abs();
            if aa > m {
                m = aa;
            }
        }
        if m == 0.0 {
            if d > 0.0 {
                return (false, f64::INFINITY);
            }
        } else {
            let mg = d / (limit * m);
            if mg > margin {
                margin = mg;
            }
        }
    }
    (margin <= 1.0, margin)
}

pub fn f32_bits(v: f32) -> u32 {
    v.to_bits()
}

pub fn is_nan_f32(v: f32) -> bool {
    v.is_nan()
}
