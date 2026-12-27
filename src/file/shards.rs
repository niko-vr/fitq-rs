// SPDX-License-Identifier: Apache-2.0

//! Shard header parsing for zero-copy safetensors parts.

use super::*;

/// Shard entries (offsets relative to the data buffer) and pad spans
/// (absolute file offsets).
type ShardHeader = (BTreeMap<String, StEntry>, Vec<(usize, usize)>);

/// Read and validate one safetensors shard header; returns entries (offsets
/// relative to the data buffer), pad spans (absolute file offsets) and
/// verifies alignment, contiguity and `__metadata__`.
pub(super) fn read_shard_header(
    sp: &Path,
    sz: usize,
    label: &str,
    want_data_offset: usize,
) -> Result<ShardHeader, Error> {
    use std::io::{Read, Seek, SeekFrom};
    if sz < 8 {
        return Err(Error::refused(
            "meta.shards",
            format!("shard {:?} shorter than 8 bytes", label),
        ));
    }
    if !sz.is_multiple_of(SHARD_ALIGN) {
        return Err(Error::refused(
            "meta.shards",
            format!("shard {:?} size {} is not a multiple of {}", label, sz, SHARD_ALIGN),
        ));
    }
    let mut f = fs::File::open(sp)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    if hlen == 0 || 8 + hlen > sz {
        return Err(Error::refused(
            "meta.shards",
            format!("shard {:?} invalid safetensors header length {}", label, hlen),
        ));
    }
    let doff = 8 + hlen;
    if !doff.is_multiple_of(ALIGN) {
        return Err(Error::refused(
            "meta.shards",
            format!(
                "shard {:?} data_offset {} is not {}-byte aligned",
                label, doff, ALIGN
            ),
        ));
    }
    if doff != want_data_offset {
        return Err(Error::refused(
            "meta.shards",
            format!(
                "shard {:?} data_offset {} != manifest {}",
                label, doff, want_data_offset
            ),
        ));
    }
    let mut raw = vec![0u8; hlen];
    f.seek(SeekFrom::Start(8))?;
    f.read_exact(&mut raw)?;
    let st_hdr = json::parse(&raw)
        .map_err(|e| Error::refused("meta.shards", format!("shard {:?} invalid safetensors header JSON: {}", label, e)))?;
    let members = obj(&st_hdr, "shard header")?;
    let smeta = st_hdr
        .get("__metadata__")
        .and_then(|m| m.as_obj())
        .ok_or_else(|| {
            Error::refused(
                "meta.shards",
                format!("shard {:?} missing FITQ 2.0 __metadata__", label),
            )
        })?;
    let meta_ok = smeta.iter().any(|(k, v)| k == "format" && v.as_str() == Some("fitq"))
        && smeta
            .iter()
            .any(|(k, v)| k == "tile_order" && v.as_str() == Some("input_major"));
    if !meta_ok {
        return Err(Error::refused(
            "meta.shards",
            format!("shard {:?} missing FITQ 2.0 __metadata__", label),
        ));
    }
    let data_len = sz - doff;
    let mut entries: BTreeMap<String, StEntry> = BTreeMap::new();
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut pad_spans = Vec::new();
    for (k, v) in members {
        if k == "__metadata__" {
            continue;
        }
        let e = v.as_obj().ok_or_else(|| {
            Error::refused(
                "meta.shards",
                format!("shard {:?} entry {:?} not an object", label, k),
            )
        })?;
        let _ = e;
        let dt_name = v.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
        let dtype = DType::from_name(dt_name).ok_or_else(|| {
            Error::refused(
                "meta.shards",
                format!("shard {:?} entry {:?} invalid dtype {:?}", label, k, dt_name),
            )
        })?;
        let shape_json = v.get("shape").and_then(|x| x.as_arr()).ok_or_else(|| {
            Error::refused(
                "meta.shards",
                format!("shard {:?} entry {:?} invalid shape", label, k),
            )
        })?;
        let mut shape = Vec::with_capacity(shape_json.len());
        for s in shape_json {
            match s {
                Json::Int(d) if *d >= 0 => shape.push(*d as usize),
                _ => {
                    return Err(Error::refused(
                        "meta.shards",
                        format!("shard {:?} entry {:?} invalid shape", label, k),
                    ))
                }
            }
        }
        let offs = v.get("data_offsets").and_then(|x| x.as_arr());
        let (o0, o1) = match offs {
            Some(a) if a.len() == 2 => match (a[0].as_i64(), a[1].as_i64()) {
                (Some(x), Some(y)) if x >= 0 && x <= y && (y as usize) <= data_len => {
                    (x as usize, y as usize)
                }
                _ => {
                    return Err(Error::refused(
                        "meta.shards",
                        format!("shard {:?} entry {:?} invalid data_offsets", label, k),
                    ))
                }
            },
            _ => {
                return Err(Error::refused(
                    "meta.shards",
                    format!("shard {:?} entry {:?} invalid data_offsets", label, k),
                ))
            }
        };
        let nb = o1 - o0;
        let expect = prod(&shape)
            .and_then(|p| p.checked_mul(dtype.itemsize()))
            .ok_or_else(|| {
                Error::refused(
                    "meta.shards",
                    format!("shard {:?} entry {:?} shape overflow", label, k),
                )
            })?;
        if nb != expect {
            return Err(Error::refused(
                "meta.shards",
                format!(
                    "shard {:?} entry {:?} byte span {} != shape*itemsize",
                    label, k, nb
                ),
            ));
        }
        if is_pad_name(k) {
            if dtype != DType::U8 || shape.len() != 1 {
                return Err(Error::refused(
                    "meta.shards",
                    format!("shard {:?} pad tensor {:?} must be 1D U8", label, k),
                ));
            }
            pad_spans.push((doff + o0, doff + o1));
        } else {
            let needs_align = nb >= ALIGN || ALIGNED_SUFFIXES.iter().any(|s| k.ends_with(s));
            if needs_align && o0 % ALIGN != 0 {
                return Err(Error::refused(
                    "meta.shards",
                    format!(
                        "shard {:?} tensor {:?} offset {} not {}-byte aligned",
                        label, k, o0, ALIGN
                    ),
                ));
            }
        }
        spans.push((o0, o1, k.clone()));
        entries.insert(
            k.clone(),
            StEntry {
                dtype,
                shape,
                start: o0,
                end: o1,
            },
        );
    }
    spans.sort();
    let mut pos = 0usize;
    for (s0, s1, k) in &spans {
        if *s0 != pos {
            return Err(Error::refused(
                "meta.shards",
                format!(
                    "shard {:?} tensor {:?} offset {} != contiguous {}",
                    label, k, s0, pos
                ),
            ));
        }
        pos = *s1;
    }
    if pos != data_len {
        return Err(Error::refused(
            "meta.shards",
            format!(
                "shard {:?} tensors end at {} != data_len {}",
                label, pos, data_len
            ),
        ));
    }
    Ok((entries, pad_spans))
}
