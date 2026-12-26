// SPDX-License-Identifier: Apache-2.0

//! Raw DEFLATE (RFC 1951) decoder used by the NPZ reader.

#![allow(dead_code)]

// ---- raw DEFLATE (RFC 1951) + ZIP/NPZ reader ----

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            bit: 0,
            nbits: 0,
        }
    }
    fn bits(&mut self, n: u32) -> Result<u32, String> {
        while self.nbits < n {
            if self.pos >= self.data.len() {
                return Err("deflate: out of input".into());
            }
            self.bit |= (self.data[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
        let v = (self.bit & ((1u64 << n) - 1)) as u32;
        self.bit >>= n;
        self.nbits -= n;
        Ok(v)
    }
    fn align_byte(&mut self) {
        self.bit = 0;
        self.nbits = 0;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        let lo = self.bits(8)? as u16;
        let hi = self.bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct Huff {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huff {
    fn build(lengths: &[u8]) -> Result<Huff, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("deflate: code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offs = [0u16; 16];
        let mut total = 0u16;
        for l in 1..16 {
            offs[l] = total;
            total += counts[l];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                symbols[offs[l as usize] as usize] = sym as u16;
                offs[l as usize] += 1;
            }
        }
        Ok(Huff { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= br.bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("deflate: invalid Huffman code".into())
    }
}

fn fixed_tables() -> (Huff, Huff) {
    let mut lit = [0u8; 288];
    for (i, v) in lit.iter_mut().enumerate() {
        *v = match i {
            0..=143 => 8,
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let dist = [5u8; 32];
    (Huff::build(&lit).unwrap(), Huff::build(&dist).unwrap())
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Inflate a raw DEFLATE stream (test helper for `np.savez_compressed`).
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut br = BitReader::new(data);
    let mut out: Vec<u8> = Vec::new();
    loop {
        let last = br.bits(1)?;
        let btype = br.bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()? as usize;
                if len != (!nlen & 0xFFFF) {
                    return Err("deflate: stored block length mismatch".into());
                }
                for _ in 0..len {
                    out.push(br.bits(8)? as u8);
                }
            }
            1 | 2 => {
                let (lit, dist) = if btype == 1 {
                    fixed_tables()
                } else {
                    let hlit = br.bits(5)? as usize + 257;
                    let hdist = br.bits(5)? as usize + 1;
                    let hclen = br.bits(4)? as usize + 4;
                    let mut cl = [0u8; 19];
                    for &idx in CL_ORDER.iter().take(hclen) {
                        cl[idx] = br.bits(3)? as u8;
                    }
                    let clh = Huff::build(&cl)?;
                    let mut lens: Vec<u8> = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let sym = clh.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().ok_or("deflate: repeat without first")?;
                                let n = br.bits(2)? as usize + 3;
                                for _ in 0..n {
                                    lens.push(prev);
                                }
                            }
                            17 => {
                                let n = br.bits(3)? as usize + 3;
                                for _ in 0..n {
                                    lens.push(0);
                                }
                            }
                            18 => {
                                let n = br.bits(7)? as usize + 11;
                                for _ in 0..n {
                                    lens.push(0);
                                }
                            }
                            _ => return Err("deflate: bad code-length symbol".into()),
                        }
                    }
                    if lens.len() != hlit + hdist {
                        return Err("deflate: code lengths overflow".into());
                    }
                    (Huff::build(&lens[..hlit])?, Huff::build(&lens[hlit..])?)
                };
                loop {
                    let sym = lit.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        if li >= 29 {
                            return Err("deflate: bad length symbol".into());
                        }
                        let len = LEN_BASE[li] as usize + br.bits(LEN_EXTRA[li])? as usize;
                        let di = dist.decode(&mut br)? as usize;
                        if di >= 30 {
                            return Err("deflate: bad distance symbol".into());
                        }
                        let d = DIST_BASE[di] as usize + br.bits(DIST_EXTRA[di])? as usize;
                        if d > out.len() {
                            return Err("deflate: distance too far".into());
                        }
                        for _ in 0..len {
                            let b = out[out.len() - d];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("deflate: invalid block type".into()),
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

pub(super) fn le16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

pub(super) fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

