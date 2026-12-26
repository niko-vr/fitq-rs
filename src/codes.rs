// SPDX-License-Identifier: Apache-2.0

//! The 15 FITQ 2.0 trellis codes (`fq0p5` .. `fq6`): parameters, ring layouts
//! and the exact bit-exact ring decoder (FORMAT.md sections 2 and 3).

use alloc::vec::Vec;

use crate::error::Error;

/// Frozen FITQ 32-bit hash constant tables (FORMAT.md section 2).
pub const K0: [u32; 4] = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423];
pub const K1: [u32; 4] = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37];

/// Coarse code family; decides how the 4-lane packed word is formed from the
/// two hash products `A` and `B`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    V16Lin,
    V16Tern,
    U4V8,
    Q2,
    Q3,
    Q4,
}

/// One of the 15 FITQ 2.0 codes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Code {
    Fq0p5,
    Fq0p75,
    Fq1,
    Fq1p25,
    Fq1p5,
    Fq1p75,
    Fq2,
    Fq2p5,
    Fq3,
    Fq3p5,
    Fq4,
    Fq4p5,
    Fq5,
    Fq5p5,
    Fq6,
}

/// Immutable properties of one code (FORMAT.md section 2 ladder).
#[derive(Clone, Copy, Debug)]
pub struct CodeSpec {
    pub code: Code,
    pub name: &'static str,
    /// Nominal rate in bits per weight.
    pub bpw: f32,
    pub family: Family,
    /// Values per step.
    pub v: usize,
    /// Coarse window length in bits.
    pub l: usize,
    /// Coarse bits per step.
    pub ks_c: usize,
    /// Vernier fine bits per value.
    pub f_bits: usize,
    /// Coarse multiplier in `q = sc * c + delta * f`.
    pub sc: u32,
    /// Fine multiplier in `q = sc * c + delta * f`.
    pub delta: u32,
    /// Stored U32 words per full 256-value ring.
    pub words: usize,
    /// Exact centre subtracted before scaling.
    pub centre: f32,
    /// Informative default encoder `unit`, as FP32 bits.
    pub default_unit_bits: u32,
}

impl CodeSpec {
    /// Effective bits per step (`kS = kS_c + V * f_bits`).
    pub fn ks(&self) -> usize {
        self.ks_c + self.v * self.f_bits
    }

    /// True when the code carries planar fine bits (split trellis).
    pub fn is_split(&self) -> bool {
        self.f_bits > 0
    }

    /// Largest dequantized code value (the `q` range upper bound).
    pub fn q_max(&self) -> u32 {
        self.sc * self.coarse_max() + self.delta * ((1u32 << self.f_bits) - 1)
    }

    fn coarse_max(&self) -> u32 {
        match self.family {
            Family::V16Lin => 3,
            Family::V16Tern => 2,
            Family::U4V8 => 15,
            Family::Q2 => 30,
            Family::Q3 => 45,
            Family::Q4 => 60,
        }
    }

    /// True for codes whose `q` values exceed 127 (`fq5`, `fq5p5`, `fq6`).
    pub fn needs_signed_i8_xor(&self) -> bool {
        self.q_max() > 127
    }

    /// `(W_c, W_f)` word counts for a ring of `ns` steps.
    pub fn ring_words(&self, ns: usize) -> (usize, usize) {
        let wc = (ns * self.ks_c).div_ceil(32);
        let wf = match self.f_bits {
            0 => 0,
            1 => ns.div_ceil(8),
            2 => ns / 4,
            3 => (3 * ns).div_ceil(8),
            4 => ns / 2,
            _ => unreachable!("f_bits is a table constant"),
        };
        (wc, wf)
    }

    /// Stored words per `packedrow` table row of width `d`: full 256-value
    /// pieces of `W` words plus an optional tail ring.
    pub fn row_words(&self, d: usize) -> usize {
        let nfull = d / 256;
        let r = d % 256;
        if r == 0 {
            nfull * self.words
        } else {
            let (wc, wf) = self.ring_words(r / self.v);
            nfull * self.words + wc + wf
        }
    }

    /// Validate `nvals` for this code and check that every coarse and fine pad
    /// bit of the ring `words` is zero (FORMAT.md section 3).
    pub fn ring_pad_bits_zero(&self, words: &[u32], nvals: usize) -> bool {
        if nvals == 0 || nvals > 256 || nvals % 32 != 0 {
            return false;
        }
        if self.v == 16 && nvals % 64 != 0 {
            return false;
        }
        let ns = nvals / self.v;
        if ns * self.ks_c < self.l || ns % 4 != 0 {
            return false;
        }
        let (wc, wf) = self.ring_words(ns);
        if words.len() != wc + wf {
            return false;
        }
        let cpad = 32 * wc - ns * self.ks_c;
        if cpad > 0 && (words[wc - 1] & ((1u32 << cpad) - 1)) != 0 {
            return false;
        }
        if self.f_bits == 1 && ns % 8 == 4 {
            if (words[wc + wf - 1] & 0xF0F0_F0F0) != 0 {
                return false;
            }
        } else if self.f_bits == 3 && ns % 8 == 4 {
            if ((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0_C0C0) != 0 {
                return false;
            }
        }
        true
    }

    /// Decode one ring of `nvals` values from `words` (`W_c + W_f` words) into
    /// `out[..nvals]` as unsigned code values `q`. Bit-exact with FORMAT.md
    /// section 2.1 / 2.2.
    pub fn decode_ring(&self, words: &[u32], nvals: usize, out: &mut [u8]) -> Result<(), Error> {
        if !self.ring_pad_bits_zero(words, nvals) {
            return Err(Error::format(alloc::format!(
                "{}: invalid ring of {} values ({} words) or non-zero pad bits",
                self.name,
                nvals,
                words.len()
            )));
        }
        if out.len() < nvals {
            return Err(Error::format("decode_ring: output slice too small"));
        }
        let ns = nvals / self.v;
        let (wc, wf) = self.ring_words(ns);
        let coarse = &words[..wc];
        let fine = &words[wc..wc + wf];
        let b_bits = ns * self.ks_c;
        for t in 0..ns {
            let state = window_bits(coarse, b_bits, t, self.ks_c, self.l);
            let ph = t & 3;
            let a = state.wrapping_mul(K0[ph]);
            let b = state.wrapping_mul(K1[ph]);
            let fl = if self.is_split() {
                fine_lanes(fine, t, self.f_bits)
            } else {
                0
            };
            let base = t * self.v;
            match self.family {
                Family::V16Lin => {
                    for q in 0..4 {
                        let cw = (a >> (2 * q)) & 0x0303_0303;
                        self.write_quad(out, base + 4 * q, cw, fl, 0);
                    }
                }
                Family::V16Tern => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    for q in 0..4 {
                        let cw = (s >> (2 * q)) & 0x0303_0303;
                        self.write_quad(out, base + 4 * q, cw, fl, 0);
                    }
                }
                Family::U4V8 => {
                    let cw0 = a & 0x0F0F_0F0F;
                    let cw1 = (a >> 4) & 0x0F0F_0F0F;
                    self.write_quad(out, base, cw0, fl, 0);
                    self.write_quad(out, base + 4, cw1, fl, 1);
                }
                Family::Q2 => {
                    let x0 = a;
                    let x1 = b;
                    let cw0 = x0.wrapping_sub(15u32.wrapping_mul((x0 >> 4) & 0x0F0F_0F0F));
                    self.write_quad(out, base, cw0, fl, 0);
                    if self.v == 8 {
                        let cw1 = x1.wrapping_sub(15u32.wrapping_mul((x1 >> 4) & 0x0F0F_0F0F));
                        self.write_quad(out, base + 4, cw1, fl, 1);
                    }
                }
                Family::Q3 => {
                    let cw = a
                        .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                        .wrapping_add(b & 0x0F0F_0F0F);
                    self.write_quad(out, base, cw, fl, 0);
                }
                Family::Q4 => {
                    let cw = a
                        .wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F))
                        .wrapping_add(b.wrapping_sub(15u32.wrapping_mul((b >> 4) & 0x0F0F_0F0F)));
                    self.write_quad(out, base, cw, fl, 0);
                }
            }
        }
        Ok(())
    }

    /// Write the four byte lanes of `cw` as `q` values, combining the four
    /// fine byte lanes of `fl` when the code is split (split codes have V=4,
    /// so a step is exactly one quad).
    #[inline]
    fn write_quad(&self, out: &mut [u8], at: usize, cw: u32, fl: u32, _quad: usize) {
        if self.is_split() {
            for e in 0..4 {
                let c = (cw >> (8 * e)) & 0xFF;
                let f = (fl >> (8 * e)) & 0xFF;
                out[at + e] = (self.sc * c + self.delta * f) as u8;
            }
        } else {
            for e in 0..4 {
                out[at + e] = ((cw >> (8 * e)) & 0xFF) as u8;
            }
        }
    }
}

impl Code {
    pub fn from_name(name: &str) -> Option<Code> {
        ALL_CODES.iter().copied().find(|c| c.spec().name == name)
    }

    pub fn name(self) -> &'static str {
        self.spec().name
    }

    pub fn spec(self) -> &'static CodeSpec {
        code_spec(self)
    }
}

/// All 15 codes in ladder order.
pub const ALL_CODES: [Code; 15] = [
    Code::Fq0p5,
    Code::Fq0p75,
    Code::Fq1,
    Code::Fq1p25,
    Code::Fq1p5,
    Code::Fq1p75,
    Code::Fq2,
    Code::Fq2p5,
    Code::Fq3,
    Code::Fq3p5,
    Code::Fq4,
    Code::Fq4p5,
    Code::Fq5,
    Code::Fq5p5,
    Code::Fq6,
];

static SPECS: [CodeSpec; 15] = [
    CodeSpec { code: Code::Fq0p5, name: "fq0p5", bpw: 0.50, family: Family::V16Lin, v: 16, l: 32, ks_c: 8, f_bits: 0, sc: 1, delta: 0, words: 4, centre: 1.5, default_unit_bits: 0x3F40_BFF2 },
    CodeSpec { code: Code::Fq0p75, name: "fq0p75", bpw: 0.75, family: Family::V16Tern, v: 16, l: 32, ks_c: 12, f_bits: 0, sc: 1, delta: 0, words: 6, centre: 1.0, default_unit_bits: 0x3FA4_3882 },
    CodeSpec { code: Code::Fq1, name: "fq1", bpw: 1.00, family: Family::U4V8, v: 8, l: 32, ks_c: 8, f_bits: 0, sc: 1, delta: 0, words: 8, centre: 7.5, default_unit_bits: 0x3E56_958A },
    CodeSpec { code: Code::Fq1p25, name: "fq1p25", bpw: 1.25, family: Family::Q2, v: 8, l: 32, ks_c: 10, f_bits: 0, sc: 1, delta: 0, words: 10, centre: 15.0, default_unit_bits: 0x3E18_AD25 },
    CodeSpec { code: Code::Fq1p5, name: "fq1p5", bpw: 1.50, family: Family::Q2, v: 8, l: 32, ks_c: 12, f_bits: 0, sc: 1, delta: 0, words: 12, centre: 15.0, default_unit_bits: 0x3E19_EED5 },
    CodeSpec { code: Code::Fq1p75, name: "fq1p75", bpw: 1.75, family: Family::Q2, v: 4, l: 32, ks_c: 7, f_bits: 0, sc: 1, delta: 0, words: 14, centre: 15.0, default_unit_bits: 0x3E24_ED9B },
    CodeSpec { code: Code::Fq2, name: "fq2", bpw: 2.00, family: Family::Q3, v: 4, l: 32, ks_c: 8, f_bits: 0, sc: 1, delta: 0, words: 16, centre: 22.5, default_unit_bits: 0x3E00_4030 },
    CodeSpec { code: Code::Fq2p5, name: "fq2p5", bpw: 2.50, family: Family::Q3, v: 4, l: 32, ks_c: 10, f_bits: 0, sc: 1, delta: 0, words: 20, centre: 22.5, default_unit_bits: 0x3E05_617A },
    CodeSpec { code: Code::Fq3, name: "fq3", bpw: 3.00, family: Family::Q2, v: 4, l: 32, ks_c: 8, f_bits: 1, sc: 1, delta: 8, words: 24, centre: 19.0, default_unit_bits: 0x3E18_A01C },
    CodeSpec { code: Code::Fq3p5, name: "fq3p5", bpw: 3.50, family: Family::Q2, v: 4, l: 24, ks_c: 6, f_bits: 2, sc: 1, delta: 4, words: 28, centre: 21.0, default_unit_bits: 0x3E14_F4B8 },
    CodeSpec { code: Code::Fq4, name: "fq4", bpw: 4.00, family: Family::Q3, v: 4, l: 32, ks_c: 8, f_bits: 2, sc: 1, delta: 4, words: 32, centre: 28.5, default_unit_bits: 0x3DF6_2ACF },
    CodeSpec { code: Code::Fq4p5, name: "fq4p5", bpw: 4.50, family: Family::Q3, v: 4, l: 32, ks_c: 10, f_bits: 2, sc: 1, delta: 4, words: 36, centre: 28.5, default_unit_bits: 0x3DFC_E181 },
    CodeSpec { code: Code::Fq5, name: "fq5", bpw: 5.00, family: Family::Q3, v: 4, l: 32, ks_c: 8, f_bits: 3, sc: 4, delta: 7, words: 40, centre: 114.5, default_unit_bits: 0x3D07_3D59 },
    CodeSpec { code: Code::Fq5p5, name: "fq5p5", bpw: 5.50, family: Family::Q3, v: 4, l: 24, ks_c: 6, f_bits: 4, sc: 3, delta: 4, words: 44, centre: 97.5, default_unit_bits: 0x3D1D_DC2B },
    CodeSpec { code: Code::Fq6, name: "fq6", bpw: 6.00, family: Family::Q4, v: 4, l: 32, ks_c: 8, f_bits: 4, sc: 3, delta: 4, words: 48, centre: 120.0, default_unit_bits: 0x3D11_6618 },
];

/// Spec of a code from the frozen table.
pub fn code_spec(code: Code) -> &'static CodeSpec {
    &SPECS[code as usize]
}

/// Decode a full 256-value ring (one `16 x 16` tile or one full `packedrow`
/// piece) into `out[..256]`.
pub fn decode_full_ring(spec: &CodeSpec, words: &[u32], out: &mut [u8]) -> Result<(), Error> {
    if words.len() != spec.words {
        return Err(Error::format(alloc::format!(
            "{}: full ring needs {} words, got {}",
            spec.name,
            spec.words,
            words.len()
        )));
    }
    spec.decode_ring(words, 256, out)
}

/// Read `l` bits (<= 32) starting at bit `start` of the MSB-first bitstream
/// `words`, without wrapping.
#[inline]
fn read_plain(words: &[u32], start: usize, l: usize) -> u32 {
    if l == 0 {
        return 0;
    }
    let wi = start >> 5;
    let off = start & 31;
    let w0 = words[wi] as u64;
    let w1 = if wi + 1 < words.len() {
        words[wi + 1] as u64
    } else {
        0u64
    };
    let comb = (w0 << 32) | w1;
    let shift = 64 - off - l;
    ((comb >> shift) & ((1u64 << l) - 1)) as u32
}

/// Extract the `l`-bit MSB-first tail-biting window for step `t` of a ring
/// with `b_bits = ns * ks_c` stream bits.
#[inline]
pub(crate) fn window_bits(words: &[u32], b_bits: usize, t: usize, ks_c: usize, l: usize) -> u32 {
    let start = ((t + 1) * ks_c + b_bits - l) % b_bits;
    window_at(words, b_bits, start, l)
}

/// Read the `l`-bit MSB-first tail-biting window starting at bit `start` of a
/// ring with `b_bits` stream bits (`0 <= start < b_bits`).
#[inline]
pub(crate) fn window_at(words: &[u32], b_bits: usize, start: usize, l: usize) -> u32 {
    if start + l <= b_bits {
        read_plain(words, start, l)
    } else {
        let first = b_bits - start;
        let hi = read_plain(words, start, first);
        let lo = read_plain(words, 0, l - first);
        (hi << (l - first)) | lo
    }
}

/// Four byte-lane fine values of step `t` (byte `e` holds lane `e`), from the
/// planar fine words `fine` (FORMAT.md section 3).
#[inline]
pub(crate) fn fine_lanes(fine: &[u32], t: usize, f_bits: usize) -> u32 {
    match f_bits {
        1 => (fine[t >> 3] >> (t & 7)) & 0x0101_0101,
        2 => (fine[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        4 => (fine[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
        3 => {
            let g = t >> 3;
            let s = t & 7;
            let u0 = fine[3 * g];
            let u1 = fine[3 * g + 1];
            let u2 = fine[3 * g + 2];
            match s {
                0 => u0 & 0x0707_0707,
                1 => (u0 >> 3) & 0x0707_0707,
                2 => u1 & 0x0707_0707,
                3 => (u1 >> 3) & 0x0707_0707,
                4 => u2 & 0x0707_0707,
                5 => (u2 >> 3) & 0x0707_0707,
                6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
            }
        }
        _ => 0,
    }
}

/// Decode every ring of a flat list of rings laid out back to back.
/// `ring_len` is the ring length in values, `ring_words` its word count.
pub fn decode_ring_slices(
    spec: &CodeSpec,
    words: &[u32],
    ring_words: usize,
    ring_len: usize,
    out: &mut [u8],
) -> Result<(), Error> {
    let n_rings = out.len() / ring_len;
    if words.len() < n_rings * ring_words {
        return Err(Error::format("decode_ring_slices: word slice too small"));
    }
    for r in 0..n_rings {
        let w = &words[r * ring_words..(r + 1) * ring_words];
        spec.decode_ring(w, ring_len, &mut out[r * ring_len..(r + 1) * ring_len])?;
    }
    Ok(())
}

/// Allocate the `q` values of a ring (helper for tests and callers).
pub fn decode_ring_vec(spec: &CodeSpec, words: &[u32], nvals: usize) -> Result<Vec<u8>, Error> {
    let mut out = alloc::vec![0u8; nvals];
    spec.decode_ring(words, nvals, &mut out)?;
    Ok(out)
}
