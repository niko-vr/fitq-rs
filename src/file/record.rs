// SPDX-License-Identifier: Apache-2.0

//! Tensor record schema, part specifications and per-record validation.

use super::*;

/// Expected safetensors name, dtype, shape and byte size of one part.
pub(super) fn part_spec(name: &str, tr: &TensorRecord, pn: &str) -> Result<(String, DType, Vec<usize>, usize), Error> {
    match tr.kind {
        Kind::Exact if pn == "data" => {
            let nb = prod(&tr.shape).unwrap_or(0) * tr.dtype.unwrap().itemsize();
            Ok((name.to_string(), tr.dtype.unwrap(), tr.shape.clone(), nb))
        }
        Kind::Signs if pn == "bits" => {
            let nw = tr.n.div_ceil(32);
            Ok((format!("{}.signs", name), DType::U32, vec![nw], 4 * nw))
        }
        Kind::Packed | Kind::Plain8 if tr.shape.len() == 2 => {
            let (n, k) = (tr.shape[0], tr.shape[1]);
            match pn {
                "streams" if tr.kind == Kind::Packed => {
                    let spec = code_spec(tr.code.unwrap());
                    Ok((
                        format!("{}.streams", name),
                        DType::U32,
                        vec![k / 16, n / 16, spec.words],
                        (k / 16) * (n / 16) * spec.words * 4,
                    ))
                }
                "u8" if tr.kind == Kind::Plain8 => {
                    Ok((format!("{}.q", name), DType::U8, vec![n, k], n * k))
                }
                "s_row" => Ok((format!("{}.s_row", name), DType::F32, vec![n], 4 * n)),
                "out_signs" => {
                    let nw = n.div_ceil(32);
                    Ok((format!("{}.out_signs", name), DType::U32, vec![nw], 4 * nw))
                }
                _ => Err(Error::refused(
                    &format!("tensors[{:?}].parts[{:?}]", name, pn),
                    format!("unknown v2 part for kind {:?}", tr.kind.name()),
                )),
            }
        }
        Kind::Int8Row if tr.shape.len() == 2 => {
            let (r, d) = (tr.shape[0], tr.shape[1]);
            match pn {
                "u8" => Ok((format!("{}.q", name), DType::U8, vec![r, d], r * d)),
                "scale" => Ok((format!("{}.scales", name), DType::F16, vec![r], 2 * r)),
                _ => Err(Error::refused(
                    &format!("tensors[{:?}].parts[{:?}]", name, pn),
                    format!("unknown v2 part for kind {:?}", tr.kind.name()),
                )),
            }
        }
        Kind::PackedRow if tr.shape.len() == 2 => {
            let (r, d) = (tr.shape[0], tr.shape[1]);
            match pn {
                "streams" => {
                    let spec = code_spec(tr.code.unwrap());
                    let rw = spec.row_words(d);
                    Ok((
                        format!("{}.streams", name),
                        DType::U32,
                        vec![r, rw],
                        4 * r * rw,
                    ))
                }
                "scale" => Ok((format!("{}.scales", name), DType::F16, vec![r], 2 * r)),
                _ => Err(Error::refused(
                    &format!("tensors[{:?}].parts[{:?}]", name, pn),
                    format!("unknown v2 part for kind {:?}", tr.kind.name()),
                )),
            }
        }
        _ => Err(Error::refused(
            &format!("tensors[{:?}].parts[{:?}]", name, pn),
            format!("unknown v2 part for kind {:?}", tr.kind.name()),
        )),
    }
}

fn code_and_unit(f: &str, rec: &Json) -> Result<(Code, f32, f64, String), Error> {
    let code_name = rec
        .get("code")
        .and_then(|c| c.as_str())
        .ok_or_else(|| Error::refused(&format!("{}.code", f), "not a string"))?;
    if ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"].contains(&code_name) {
        return Err(Error::refused(
            &format!("{}.code", f),
            format!(
                "FITQ 1.0 code {:?} is illegal in container version 2 (use fq0p5..fq6)",
                code_name
            ),
        ));
    }
    let code = Code::from_name(code_name).ok_or_else(|| {
        Error::refused(
            &format!("{}.code", f),
            format!("unknown code type {:?} (known v2: fq0p5..fq6)", code_name),
        )
    })?;
    let effort = match rec.get("effort") {
        Some(Json::Str(s)) => s.clone(),
        _ => return Err(Error::refused(&format!("{}.effort", f), "not a string")),
    };
    let (unit_f64, unit_f32) = match rec.get("unit") {
        Some(Json::Real(v)) => {
            let f32v = *v as f32;
            if !v.is_finite() || *v <= 0.0 {
                return Err(Error::refused(
                    &format!("{}.unit", f),
                    format!("{} is not finite and positive", v),
                ));
            }
            if (f32v as f64) != *v {
                return Err(Error::refused(
                    &format!("{}.unit", f),
                    format!("{:?} is not exactly an fp32 value", v),
                ));
            }
            (*v, f32v)
        }
        Some(other) => {
            if matches!(other, Json::Int(_)) {
                return Err(Error::refused(&format!("{}.unit", f), "not a real"));
            }
            return Err(Error::refused(&format!("{}.unit", f), "not a real"));
        }
        None => return Err(Error::refused(&format!("{}.unit", f), "missing")),
    };
    Ok((code, unit_f32, unit_f64, effort))
}

pub(super) fn check_record(name: &str, rec: &Json, n_shards: usize) -> Result<TensorRecord, Error> {
    let f = format!("tensors[{:?}]", name);
    let members = rec.as_obj().ok_or_else(|| {
        Error::refused(&f, "record is not an object")
    })?;
    let kind_name = rec
        .get("kind")
        .and_then(|k| k.as_str())
        .ok_or_else(|| Error::refused(&format!("{}.kind", f), "not a string"))?;
    for k in COMMON_KEYS {
        if rec.get(k).is_none() {
            return Err(Error::refused(&f, format!("common key {:?} missing", k)));
        }
    }
    let layer = match rec.get("layer") {
        Some(Json::Int(v)) => *v,
        _ => return Err(Error::refused(&format!("{}.layer", f), "not an integer")),
    };
    let role = match rec.get("role") {
        Some(Json::Str(s)) => s.clone(),
        _ => return Err(Error::refused(&format!("{}.role", f), "not a string")),
    };
    let shape_json = rec
        .get("shape")
        .and_then(|s| s.as_arr())
        .ok_or_else(|| Error::refused(&format!("{}.shape", f), "not a list of integers >= 0"))?;
    let mut shape = Vec::with_capacity(shape_json.len());
    for s in shape_json {
        match s {
            Json::Int(v) if *v >= 0 => shape.push(*v as usize),
            _ => {
                return Err(Error::refused(
                    &format!("{}.shape", f),
                    format!("not a list of integers >= 0: {:?}", shape_json),
                ))
            }
        }
    }
    let parts_obj = rec
        .get("parts")
        .and_then(|p| p.as_obj())
        .ok_or_else(|| Error::refused(&format!("{}.parts", f), "not an object"))?;
    let mut parts = BTreeMap::new();
    for (pn, pv) in parts_obj {
        let s = pv.as_str().filter(|s| !s.is_empty()).ok_or_else(|| {
            Error::refused(
                &format!("{}.parts[{:?}]", f, pn),
                format!("not a non-empty safetensors name: {:?}", pv),
            )
        })?;
        parts.insert(pn.clone(), s.to_string());
    }
    let kind = Kind::from_name(kind_name).ok_or_else(|| {
        Error::refused(
            &format!("{}.kind", f),
            format!("unknown kind {:?} (known: packed, plain8, int8row, packedrow, exact, signs)", kind_name),
        )
    })?;
    // Exactly the keys defined for this kind (common + shard + kind keys).
    let mut want: Vec<&str> = COMMON_KEYS.to_vec();
    want.push("shard");
    want.extend_from_slice(kind_extra_keys(kind));
    want.sort_unstable();
    let have: Vec<&str> = members.iter().map(|(k, _)| k.as_str()).collect();
    let mut have_sorted = have.clone();
    have_sorted.sort_unstable();
    let missing: Vec<&str> = want
        .iter()
        .filter(|k| !have_sorted.contains(k))
        .copied()
        .collect();
    if !missing.is_empty() {
        return Err(Error::refused(&f, format!("keys missing {:?}", missing)));
    }
    let extra: Vec<&str> = have_sorted
        .iter()
        .filter(|k| !want.contains(k))
        .copied()
        .collect();
    if !extra.is_empty() {
        return Err(Error::refused(
            &f,
            format!("key {:?} not defined for kind {:?}", extra[0], kind_name),
        ));
    }
    if kind == Kind::Packed && rec.get("tile_order").and_then(|t| t.as_str()) != Some("input_major") {
        return Err(Error::refused(
            &format!("{}.tile_order", f),
            "not \"input_major\"",
        ));
    }
    let shard = match rec.get("shard") {
        Some(Json::Int(si)) if *si >= 0 && (*si as usize) < n_shards => *si as usize,
        other => {
            return Err(Error::refused(
                &format!("{}.shard", f),
                format!("must be int in 0..{}, got {:?}", n_shards, other),
            ))
        }
    };
    let mut tr = TensorRecord {
        name: name.to_string(),
        kind,
        layer,
        role,
        shape: shape.clone(),
        shard,
        parts,
        code: None,
        effort: None,
        unit: None,
        unit_f64: None,
        rot_in: 1,
        rot_out: 1,
        sign_in: None,
        dtype: None,
        n: 0,
        block: 0,
    };
    match kind {
        Kind::Packed | Kind::PackedRow => {
            let (code, u32v, u64v, effort) = code_and_unit(&f, rec)?;
            tr.code = Some(code);
            tr.unit = Some(u32v);
            tr.unit_f64 = Some(u64v);
            tr.effort = Some(effort);
        }
        Kind::Plain8 | Kind::Exact | Kind::Int8Row | Kind::Signs => {}
    }
    if matches!(kind, Kind::Packed | Kind::Plain8) {
        if shape.len() != 2 || shape[0] < 16 || shape[1] < 16 || shape[0] % 16 != 0 || shape[1] % 16 != 0 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("{:?} is not [N, K] with N, K positive multiples of 16", shape),
            ));
        }
        let (n, k) = (shape[0], shape[1]);
        let mut dims = [0usize; 2];
        for (side, dim) in [("rot_in", k), ("rot_out", n)] {
            let b = match rec.get(side) {
                Some(Json::Int(v)) => *v,
                other => {
                    return Err(Error::refused(
                        &format!("{}.{}", f, side),
                        format!("not an integer: {:?}", other),
                    ))
                }
            };
            if !is_pow2(b) || b <= 0 || dim % (b as usize) != 0 {
                return Err(Error::refused(
                    &format!("{}.{}", f, side),
                    format!("{} is not a power of two dividing {}", b, dim),
                ));
            }
            if side == "rot_in" {
                dims[0] = b as usize;
            } else {
                dims[1] = b as usize;
            }
        }
        tr.rot_in = dims[0];
        tr.rot_out = dims[1];
        let si = match rec.get("sign_in") {
            Some(Json::Null) | None => None,
            Some(Json::Str(s)) => Some(s.clone()),
            Some(other) => {
                return Err(Error::refused(
                    &format!("{}.sign_in", f),
                    format!("not a string or null: {:?}", other),
                ))
            }
        };
        if si.is_none() != (tr.rot_in == 1) {
            return Err(Error::refused(
                &format!("{}.sign_in", f),
                format!("{:?} with rot_in = {}", si, tr.rot_in),
            ));
        }
        tr.sign_in = si;
    }
    if kind == Kind::PackedRow {
        if shape.len() != 2 || shape[0] < 1 || shape[1] < 1 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("{:?} is not [R, d] with R, d >= 1", shape),
            ));
        }
        if shape[1] % 32 != 0 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("d = {} is not a multiple of 32", shape[1]),
            ));
        }
        let spec = code_spec(tr.code.unwrap());
        if spec.v == 16 && shape[1] % 64 != 0 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("d = {}: V=16 code {} requires d divisible by 64", shape[1], spec.name),
            ));
        }
        let tail = shape[1] % 256;
        if tail > 0 {
            let ns = tail / spec.v;
            if ns * spec.ks_c < spec.l {
                return Err(Error::refused(
                    &format!("{}.shape", f),
                    format!(
                        "tail of {} values has {} coarse bits < L={}",
                        tail,
                        ns * spec.ks_c,
                        spec.l
                    ),
                ));
            }
            if ns % 4 != 0 {
                return Err(Error::refused(
                    &format!("{}.shape", f),
                    format!("tail of {} values ({} steps) is not a multiple of 4", tail, ns),
                ));
            }
        }
    }
    if kind == Kind::Int8Row {
        if shape.len() != 2 || shape[0] < 1 || shape[1] < 1 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("{:?} is not [R, d] with R, d >= 1", shape),
            ));
        }
    }
    if kind == Kind::Exact {
        let dt_name = rec.get("dtype").and_then(|x| x.as_str()).ok_or_else(|| {
            Error::refused(&format!("{}.dtype", f), "not a string")
        })?;
        let dt = DType::from_name(dt_name).ok_or_else(|| {
            Error::refused(&format!("{}.dtype", f), format!("unknown dtype {:?}", dt_name))
        })?;
        tr.dtype = Some(dt);
        if prod(&shape).unwrap_or(0) < 1 {
            return Err(Error::refused(
                &format!("{}.shape", f),
                format!("{:?} has no element", shape),
            ));
        }
    }
    if kind == Kind::Signs {
        let n = match rec.get("n") {
            Some(Json::Int(v)) if *v >= 0 => *v as usize,
            _ => return Err(Error::refused(&format!("{}.n/.block", f), "not integers >= 0")),
        };
        let b = match rec.get("block") {
            Some(Json::Int(v)) if *v >= 0 => *v,
            _ => return Err(Error::refused(&format!("{}.n/.block", f), "not integers >= 0")),
        };
        if shape.len() != 1 || n != shape[0] || n < 1 {
            return Err(Error::refused(
                &format!("{}.n", f),
                format!("n = {} does not equal shape {:?} or is < 1", n, shape),
            ));
        }
        if !is_pow2(b) || n % (b as usize) != 0 {
            return Err(Error::refused(
                &format!("{}.block", f),
                format!("{} is not a power of two dividing {}", b, n),
            ));
        }
        tr.n = n;
        tr.block = b as usize;
    }
    // parts: exactly the parts defined for this kind, with the exact names.
    let mut want_parts: Vec<&str> = Vec::new();
    if kind == Kind::Exact {
        want_parts.push("data");
    } else if kind == Kind::Signs {
        want_parts.push("bits");
    } else if kind == Kind::Packed {
        want_parts.push("streams");
        want_parts.push("s_row");
        if tr.rot_out > 1 {
            want_parts.push("out_signs");
        }
    } else if kind == Kind::Plain8 {
        want_parts.push("u8");
        want_parts.push("s_row");
        if tr.rot_out > 1 {
            want_parts.push("out_signs");
        }
    } else if kind == Kind::Int8Row {
        want_parts.push("scale");
        want_parts.push("u8");
    } else {
        want_parts.push("scale");
        want_parts.push("streams");
    }
    let have_parts: Vec<&str> = tr.parts.keys().map(|k| k.as_str()).collect();
    for p in &want_parts {
        if !have_parts.contains(p) {
            return Err(Error::refused(
                &format!("{}.parts", f),
                format!("missing {:?}", p),
            ));
        }
    }
    for p in &have_parts {
        if !want_parts.contains(p) {
            return Err(Error::refused(
                &format!("{}.parts[{:?}]", f, p),
                format!("part not defined for kind {:?}", kind_name),
            ));
        }
    }
    for pn in &want_parts {
        let (wnm, _, _, _) = part_spec(name, &tr, pn)?;
        if tr.parts[*pn] != wnm {
            return Err(Error::refused(
                &format!("{}.parts[{:?}]", f, pn),
                format!(
                    "safetensors name {:?} != {:?}",
                    tr.parts[*pn], wnm
                ),
            ));
        }
    }
    Ok(tr)
}
