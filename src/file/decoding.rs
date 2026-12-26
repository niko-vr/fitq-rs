// SPDX-License-Identifier: Apache-2.0

//! Full tensor decoding on an opened [`FitqFile`](super::FitqFile).

use super::*;

impl FitqFile {
    /// Decode one tensor completely: stored values, rotated-basis FP32 and
    /// original-basis FP32 (row-major, tensor shape order).
    pub fn decode(&self, name: &str) -> Result<Decoded, Error> {
        let tr = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::format(format!("no tensor {:?}", name)))?;
        let shape = tr.shape.clone();
        match tr.kind {
            Kind::Exact => {
                let raw = self.part(name, "data")?.to_vec();
                let v = fp::exact_to_f32(tr.dtype.unwrap(), &raw);
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::Exact(raw),
                    rotated: v.clone(),
                    orig: v,
                })
            }
            Kind::Signs => {
                let bits = self.sign_bits_of(name)?;
                let v: Vec<f32> = bits
                    .iter()
                    .map(|&b| if b != 0 { -1.0f32 } else { 1.0f32 })
                    .collect();
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::SignBits(bits),
                    rotated: v.clone(),
                    orig: v,
                })
            }
            Kind::Packed => {
                let (n, k) = (shape[0], shape[1]);
                let spec = code_spec(tr.code.unwrap());
                let streams = fp::read_u32_le(self.part(name, "streams")?);
                let s_row = fp::read_f32_le(self.part(name, "s_row")?);
                let mut q = vec![0u8; n * k];
                let mut rot = vec![0f32; n * k];
                decode::decode_packed_matrix(
                    spec,
                    &streams,
                    n,
                    k,
                    tr.unit.unwrap(),
                    &s_row,
                    Some(&mut q),
                    &mut rot,
                )?;
                let sig_in = match &tr.sign_in {
                    Some(s) => Some(self.sign_bits_of(s)?),
                    None => None,
                };
                let sig_out = if tr.rot_out > 1 {
                    Some(fp::sign_bits(self.part(name, "out_signs")?, n))
                } else {
                    None
                };
                let orig = decode::unrotate_matrix(
                    &rot,
                    n,
                    k,
                    tr.rot_in,
                    sig_in.as_deref(),
                    tr.rot_out,
                    sig_out.as_deref(),
                );
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::U8(q),
                    rotated: rot,
                    orig,
                })
            }
            Kind::Plain8 => {
                let (n, k) = (shape[0], shape[1]);
                let q = self.part(name, "u8")?.to_vec();
                let s_row = fp::read_f32_le(self.part(name, "s_row")?);
                let mut rot = vec![0f32; n * k];
                decode::decode_plain8_matrix(&q, n, k, &s_row, &mut rot)?;
                let sig_in = match &tr.sign_in {
                    Some(s) => Some(self.sign_bits_of(s)?),
                    None => None,
                };
                let sig_out = if tr.rot_out > 1 {
                    Some(fp::sign_bits(self.part(name, "out_signs")?, n))
                } else {
                    None
                };
                let orig = decode::unrotate_matrix(
                    &rot,
                    n,
                    k,
                    tr.rot_in,
                    sig_in.as_deref(),
                    tr.rot_out,
                    sig_out.as_deref(),
                );
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::U8(q),
                    rotated: rot,
                    orig,
                })
            }
            Kind::Int8Row => {
                let (r, d) = (shape[0], shape[1]);
                let u8_bytes = self.part(name, "u8")?;
                let scales = fp::read_f16_as_f32_le(self.part(name, "scale")?);
                let mut q = vec![0u8; r * d];
                let mut v = vec![0f32; r * d];
                decode::decode_int8row(u8_bytes, r, d, &scales, Some(&mut q), &mut v)?;
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::U8(q),
                    rotated: v.clone(),
                    orig: v,
                })
            }
            Kind::PackedRow => {
                let (r, d) = (shape[0], shape[1]);
                let spec = code_spec(tr.code.unwrap());
                let streams = fp::read_u32_le(self.part(name, "streams")?);
                let scales = fp::read_f16_as_f32_le(self.part(name, "scale")?);
                let mut q = vec![0u8; r * d];
                let mut v = vec![0f32; r * d];
                decode::decode_packedrow(
                    spec,
                    &streams,
                    r,
                    d,
                    tr.unit.unwrap(),
                    &scales,
                    Some(&mut q),
                    &mut v,
                )?;
                Ok(Decoded {
                    name: name.to_string(),
                    kind: tr.kind,
                    shape,
                    stored: Stored::U8(q),
                    rotated: v.clone(),
                    orig: v,
                })
            }
        }
    }
}
