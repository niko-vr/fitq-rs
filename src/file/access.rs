// SPDX-License-Identifier: Apache-2.0

//! Accessors and stored-value checks on an opened [`FitqFile`](super::FitqFile).

use super::*;

impl FitqFile {
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Raw bytes of the manifest file.
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest_bytes
    }

    /// Parsed `meta` object.
    pub fn meta(&self) -> &Json {
        &self.meta
    }

    /// Shard descriptors in manifest order.
    pub fn shards(&self) -> Vec<&ShardInfo> {
        self.shards.iter().map(|s| &s.info).collect()
    }

    /// Verified `meta.source_files` entries.
    pub fn source_files(&self) -> &BTreeMap<String, SourceFile> {
        &self.source_files
    }

    /// Tensor names in sorted order.
    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(|k| k.as_str()).collect()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorRecord> {
        self.tensors.get(name)
    }

    /// Byte slice of one stored part of a tensor (zero-copy view of the shard).
    pub fn part(&self, name: &str, part: &str) -> Result<&[u8], Error> {
        let loc = self
            .part_locs
            .get(name)
            .and_then(|m| m.get(part))
            .ok_or_else(|| {
                Error::format(format!("no part {:?} for tensor {:?}", part, name))
            })?;
        let bytes = self.shards[loc.shard].map.as_slice();
        Ok(&bytes[loc.off..loc.off + loc.len])
    }

    pub(super) fn check_values(&self, name: &str, tr: &TensorRecord) -> Result<(), Error> {
        let f = format!("tensors[{:?}]", name);
        for pn in ["s_row", "scale"] {
            if tr.parts.contains_key(pn) {
                let raw = self.part(name, pn)?;
                if pn == "s_row" {
                    let mut any_inf = false;
                    let mut any_zero = false;
                    for c in raw.chunks_exact(4) {
                        let u = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        let exp = (u >> 23) & 0xFF;
                        any_inf |= exp == 0xFF;
                        any_zero |= exp == 0;
                    }
                    if any_inf {
                        return Err(Error::refused(
                            &format!("{}.parts[{:?}]", f, pn),
                            "fp32 row scale not finite",
                        ));
                    }
                    if any_zero {
                        return Err(Error::refused(
                            &format!("{}.parts[{:?}]", f, pn),
                            "fp32 row scale zero or subnormal",
                        ));
                    }
                } else {
                    let mut any_inf = false;
                    let mut any_zero = false;
                    for c in raw.chunks_exact(2) {
                        let b = u16::from_le_bytes([c[0], c[1]]);
                        any_inf |= (b & 0x7C00) == 0x7C00;
                        any_zero |= (b & 0x7FFF) == 0;
                    }
                    if any_inf {
                        return Err(Error::refused(
                            &format!("{}.parts[{:?}]", f, pn),
                            "row scale not finite",
                        ));
                    }
                    if any_zero {
                        return Err(Error::refused(
                            &format!("{}.parts[{:?}]", f, pn),
                            "row scale zero",
                        ));
                    }
                }
            }
        }
        for pn in ["out_signs", "bits"] {
            if tr.parts.contains_key(pn) {
                let n = tr.shape[0];
                if n % 32 != 0 {
                    let raw = self.part(name, pn)?;
                    let last = &raw[raw.len() - 4..];
                    let w = u32::from_le_bytes([last[0], last[1], last[2], last[3]]);
                    if (w >> (n % 32)) != 0 {
                        return Err(Error::refused(
                            &format!("{}.parts[{:?}]", f, pn),
                            "non-zero unused sign bits",
                        ));
                    }
                }
            }
        }
        if tr.kind == Kind::PackedRow {
            let spec = code_spec(tr.code.unwrap());
            let (r, d) = (tr.shape[0], tr.shape[1]);
            let nfull = d / 256;
            let tail = d % 256;
            if tail > 0 {
                let rw = spec.row_words(d);
                let words = fp::read_u32_le(self.part(name, "streams")?);
                let (wc, wf) = spec.ring_words(tail / spec.v);
                for row in 0..r {
                    let w = &words[row * rw + nfull * spec.words..row * rw + nfull * spec.words + wc + wf];
                    if !spec.ring_pad_bits_zero(w, tail) {
                        return Err(Error::refused(
                            &format!("{}.parts['streams']", f),
                            format!(
                                "non-zero pad bits in tail piece (r={}, code={})",
                                tail, spec.name
                            ),
                        ));
                    }
                }
            }
        }
        if tr.kind == Kind::Exact && tr.dtype == Some(DType::Bool) {
            if self.part(name, "data")?.iter().any(|&b| b > 1) {
                return Err(Error::refused(
                    &format!("{}.parts['data']", f),
                    "BOOL byte other than 0 or 1",
                ));
            }
        }
        Ok(())
    }

    /// Sign bits of a `signs` tensor (`n` bits, LSB-first, 1 = -1).
    pub fn sign_bits_of(&self, name: &str) -> Result<Vec<u8>, Error> {
        let tr = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::format(format!("no tensor {:?}", name)))?;
        if tr.kind != Kind::Signs {
            return Err(Error::format(format!("{:?} is not a signs tensor", name)));
        }
        Ok(fp::sign_bits(self.part(name, "bits")?, tr.n))
    }
}
