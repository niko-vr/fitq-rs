// SPDX-License-Identifier: Apache-2.0

//! Minimal ZIP and NumPy `.npy`/`.npz` reader (stored and deflated entries).

#![allow(dead_code)]

use super::inflate::{inflate, le16, le32};

/// Read every member of a ZIP archive (stored or deflated) as `(name, bytes)`.
pub fn read_zip(data: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if data.len() < 22 {
        return Err("zip: too short".into());
    }
    // End of central directory: scan backwards for the signature.
    let mut eocd = None;
    let min = data.len().saturating_sub(22 + 65535);
    let mut i = data.len() - 22;
    loop {
        if le32(data, i) == 0x0605_4b50 {
            eocd = Some(i);
            break;
        }
        if i == min {
            break;
        }
        i -= 1;
    }
    let eocd = eocd.ok_or("zip: end of central directory not found")?;
    let count = le16(data, eocd + 10) as usize;
    let mut off = le32(data, eocd + 16) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        if le32(data, off) != 0x0201_4b50 {
            return Err("zip: bad central directory entry".into());
        }
        let method = le16(data, off + 10);
        let comp_size = le32(data, off + 20) as usize;
        let name_len = le16(data, off + 28) as usize;
        let extra_len = le16(data, off + 30) as usize;
        let comment_len = le16(data, off + 32) as usize;
        let local = le32(data, off + 42) as usize;
        let name = String::from_utf8_lossy(&data[off + 46..off + 46 + name_len]).into_owned();
        if le32(data, local) != 0x0403_4b50 {
            return Err("zip: bad local header".into());
        }
        let l_name = le16(data, local + 26) as usize;
        let l_extra = le16(data, local + 28) as usize;
        let start = local + 30 + l_name + l_extra;
        let raw = &data[start..start + comp_size];
        let bytes = match method {
            0 => raw.to_vec(),
            8 => inflate(raw)?,
            m => return Err(format!("zip: unsupported method {}", m)),
        };
        out.push((name, bytes));
        off += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}

/// A parsed NumPy `.npy` array: dtype code, shape and little-endian payload.
pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn parse_npy(bytes: &[u8]) -> Result<Npy, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("npy: bad magic".into());
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (le16(bytes, 8) as usize, 10usize)
    } else {
        (le32(bytes, 8) as usize, 12usize)
    };
    let hdr = std::str::from_utf8(&bytes[hdr_start..hdr_start + hdr_len]).map_err(|_| "npy: header")?;
    let field = |key: &str| -> Option<String> {
        let p = hdr.find(key)?;
        let rest = &hdr[p + key.len()..];
        let q = rest.find('\'')?;
        Some(rest[..q].trim().to_string())
    };
    let descr = field("'descr': '").ok_or("npy: no descr")?;
    let shape_txt = {
        let p = hdr.find("'shape':").ok_or("npy: no shape")?;
        let rest = &hdr[p + 8..];
        let a = rest.find('(').ok_or("npy: no shape")?;
        let b = rest.find(')').ok_or("npy: no shape")?;
        rest[a + 1..b].to_string()
    };
    let mut shape = Vec::new();
    for part in shape_txt.split(',') {
        let t = part.trim();
        if !t.is_empty() {
            shape.push(t.parse::<usize>().map_err(|_| "npy: bad shape")?);
        }
    }
    let data_start = hdr_start + hdr_len;
    Ok(Npy {
        descr,
        shape,
        data: bytes[data_start..].to_vec(),
    })
}

impl Npy {
    pub fn as_f32(&self) -> Vec<f32> {
        assert_eq!(self.descr, "<f4", "dtype");
        self.data
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    pub fn as_i32(&self) -> Vec<i32> {
        assert_eq!(self.descr, "<i4", "dtype");
        self.data
            .as_chunks::<4>().0.iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    pub fn as_i8(&self) -> Vec<i8> {
        assert_eq!(self.descr, "|i1", "dtype");
        self.data.iter().map(|&b| b as i8).collect()
    }
}

/// Open an `.npz` archive and return a lookup closure `name -> Npy`.
pub fn read_npz(path: &std::path::Path) -> Vec<(String, Npy)> {
    let bytes = std::fs::read(path).expect("read npz");
    let members = read_zip(&bytes).expect("zip");
    members
        .into_iter()
        .map(|(name, data)| {
            let npy = parse_npy(&data).expect("npy");
            (name.trim_end_matches(".npy").to_string(), npy)
        })
        .collect()
}

