// SPDX-License-Identifier: Apache-2.0

//! Manifest loading for FITQ 2.0 folders.

use super::*;
use super::validate::resolve_manifest;

impl FitqFile {
    /// Open a FITQ 2.0 folder (or the path of its `fitq_manifest.json`).
    /// Every normative check runs here: manifest schema, shard headers and
    /// alignment, `meta.signature`, `meta.weights_sha256`, per-shard and
    /// per-tensor SHA-256, `meta.source_files`, and stored-value rules.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<FitqFile, Error> {
        Self::open_inner(path.as_ref(), true)
    }

    /// Like [`FitqFile::open`] but skips the shard / tensor SHA-256 digests
    /// (still verifies `meta.signature` and `meta.weights_sha256`).
    pub fn open_unverified<P: AsRef<Path>>(path: P) -> Result<FitqFile, Error> {
        Self::open_inner(path.as_ref(), false)
    }
    fn open_inner(path: &Path, verify_hashes: bool) -> Result<FitqFile, Error> {
        let m = read_manifest(path)?;
        let l = Self::open_layout(&m)?;
        Self::finish(m, l, verify_hashes)
    }
}

/// Read and validate the root keys, `meta` rules and shard descriptors of
/// `fitq_manifest.json`. Tensor records, shards and digests are checked later.
fn read_manifest(path: &Path) -> Result<Manifest, Error> {
        let (folder, manifest_path) = resolve_manifest(path)?;
        let bytes = fs::read(&manifest_path)?;
        let root = json::parse(&bytes)?;
        let root_obj = obj(&root, "manifest")?;
        let mut keys: Vec<&str> = root_obj.iter().map(|(k, _)| k.as_str()).collect();
        keys.sort_unstable();
        let mut want = ["format", "meta", "tensors", "tile_order", "version"];
        want.sort_unstable();
        if keys != want {
            return Err(Error::refused(
                "manifest keys",
                format!("{:?} != {:?}", keys, want),
            ));
        }
        match root.get("format") {
            Some(Json::Str(s)) if s == "FITQ" => {}
            other => return Err(Error::refused("format", format!("{:?} != \"FITQ\"", other))),
        }
        match root.get("version") {
            Some(Json::Int(2)) => {}
            other => return Err(Error::refused("version", format!("{:?} != 2", other))),
        }
        match root.get("tile_order") {
            Some(Json::Str(s)) if s == "input_major" => {}
            other => {
                return Err(Error::refused(
                    "tile_order",
                    format!("{:?} != \"input_major\"", other),
                ))
            }
        }
        let tensors_json = match root.get("tensors") {
            Some(Json::Obj(members)) if !members.is_empty() => members.clone(),
            _ => return Err(Error::refused("tensors", "missing, not an object, or empty")),
        };
        let meta = root
            .get("meta")
            .cloned()
            .ok_or_else(|| Error::refused("meta", "missing"))?;
        obj(&meta, "meta")?;

        let snapshot = match meta.get("snapshot") {
            Some(Json::Str(s)) => s.clone(),
            None => "2.0".to_string(),
            Some(other) => {
                return Err(Error::refused(
                    "meta.snapshot",
                    format!("not a string: {:?}", other),
                ))
            }
        };
        if snapshot != "2.0" && snapshot != "2.0-dev" {
            return Err(Error::refused(
                "meta.snapshot",
                format!(
                    "unsupported snapshot {:?} (expected '2.0' or '2.0-dev'; FITQ 1.0 is archived separately)",
                    snapshot
                ),
            ));
        }
        // meta.names
        let names = meta
            .get("names")
            .and_then(|n| n.as_obj())
            .ok_or_else(|| {
                Error::refused(
                    "meta.names",
                    "missing or malformed (explicit non-empty strings required for embedding, experts, head, layers)",
                )
            })?;
        let mut name_keys: Vec<&str> = names.iter().map(|(k, _)| k.as_str()).collect();
        name_keys.sort_unstable();
        if name_keys != ["embedding", "experts", "head", "layers"]
            || !names
                .iter()
                .all(|(_, v)| matches!(v, Json::Str(s) if !s.is_empty()))
        {
            return Err(Error::refused(
                "meta.names",
                "missing or malformed (explicit non-empty strings required for embedding, experts, head, layers)",
            ));
        }

        // ---- meta rules (partial, trim, a8, required_features, shards) ----
        if let Some(oe) = meta.get("optional_extensions") {
            if oe.as_obj().is_none() {
                return Err(Error::refused(
                    "meta.optional_extensions",
                    "must be a JSON object when present",
                ));
            }
        }
        if let Some(rf) = meta.get("required_features") {
            let arr = rf.as_arr().ok_or_else(|| {
                Error::refused(
                    "meta.required_features",
                    "must be a sorted list of distinct non-empty strings",
                )
            })?;
            let mut prev: Option<&str> = None;
            for item in arr {
                let s = item.as_str().ok_or_else(|| {
                    Error::refused(
                        "meta.required_features",
                        "must be a sorted list of distinct non-empty strings",
                    )
                })?;
                if s.is_empty() || prev.map(|p| p >= s).unwrap_or(false) {
                    return Err(Error::refused(
                        "meta.required_features",
                        "must be a sorted list of distinct non-empty strings",
                    ));
                }
                prev = Some(s);
            }
            if !arr.is_empty() {
                return Err(Error::refused(
                    "meta.required_features",
                    "unsupported required feature(s) for container version 2",
                ));
            }
        }
        let partial = meta.get("partial").ok_or_else(|| {
            Error::refused(
                "meta.partial",
                "missing (required in container version 2: null or {'layers': [...]})",
            )
        })?;
        if !partial.is_null() {
            let p = partial.as_obj().ok_or_else(|| {
                Error::refused("meta.partial", format!("malformed meta.partial {:?}", partial))
            })?;
            let ok = (p.len() == 1 || p.len() == 2)
                && p.iter().all(|(k, _)| k == "layers" || k == "ends")
                && partial
                    .get("layers")
                    .and_then(|l| l.as_arr())
                    .map(|layers| {
                        let mut prev: Option<i64> = None;
                        !layers.is_empty()
                            && layers.iter().all(|x| match x {
                                Json::Int(v) => {
                                    let good = *v >= 0 && prev.map(|q| q < *v).unwrap_or(true);
                                    prev = Some(*v);
                                    good
                                }
                                _ => false,
                            })
                    })
                    .unwrap_or(false)
                && matches!(partial.get("ends"), None | Some(Json::Bool(true)));
            if !ok {
                return Err(Error::refused(
                    "meta.partial",
                    format!("malformed meta.partial {:?}", partial),
                ));
            }
            // Layer-set check: every tensor with an integer layer is in the set
            // (or is a table / end tensor when "ends" is true).
            let keep: Vec<i64> = partial
                .get("layers")
                .and_then(|l| l.as_arr())
                .unwrap()
                .iter()
                .filter_map(|x| x.as_i64())
                .collect();
            let ends = matches!(partial.get("ends"), Some(Json::Bool(true)));
            for (tn, te) in &tensors_json {
                let layer = te.get("layer").and_then(|x| x.as_i64());
                if let Some(l) = layer {
                    let role = te.get("role").and_then(|x| x.as_str()).unwrap_or("");
                    let allowed = keep.contains(&l)
                        || (ends && (l == -1 || role == "table" || role == "table_const"));
                    if !allowed {
                        return Err(Error::refused(
                            "meta.partial",
                            format!(
                                "tensor {:?} (layer {}) is outside partial layers {:?}",
                                tn, l, keep
                            ),
                        ));
                    }
                }
            }
        }
        if let Some(trim) = meta.get("trim") {
            if !trim.is_null() {
                return Err(Error::refused(
                    "meta.trim",
                    format!(
                        "trimmed engine-check checkpoint ({:?}) is not a complete model",
                        trim
                    ),
                ));
            }
        }
        if let Some(a8) = meta.get("a8_block_size") {
            let ok = a8.is_null() || matches!(a8, Json::Int(v) if *v >= 16 && is_pow2(*v));
            if !ok {
                return Err(Error::refused(
                    "meta.a8_block_size",
                    format!("must be null or a power of 2 >= 16, got {:?}", a8),
                ));
            }
        }
        let shards_json = meta
            .get("shards")
            .and_then(|s| s.as_arr())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                Error::refused(
                    "meta.shards",
                    "missing (required in FITQ 2.0 manifest) or empty",
                )
            })?;
        let mut shard_infos: Vec<ShardInfo> = Vec::with_capacity(shards_json.len());
        for (idx, sm) in shards_json.iter().enumerate() {
            let f = format!("meta.shards[{}]", idx);
            let m = obj(sm, &f)?;
            for (k, _) in m {
                if !["file", "bytes", "data_offset", "sha256", "group"].contains(&k.as_str()) {
                    return Err(Error::refused(&f, format!("unknown key(s) [{}]", k)));
                }
            }
            let file = sm.get("file").and_then(|x| x.as_str()).ok_or_else(|| {
                Error::refused(
                    &format!("{}.file", f),
                    "must be a plain filename ending in '.safetensors'",
                )
            })?;
            if !is_plain_filename(file)
                || file == "."
                || file == ".."
                || !file.ends_with(".safetensors")
            {
                return Err(Error::refused(
                    &format!("{}.file", f),
                    format!("{:?} must be a plain filename ending in '.safetensors'", file),
                ));
            }
            if shard_infos.iter().any(|s| s.file == file) {
                return Err(Error::refused(
                    &format!("{}.file", f),
                    format!("duplicate shard filename {:?}", file),
                ));
            }
            let bytes = match sm.get("bytes") {
                Some(Json::Int(v)) if *v > 0 && (*v as usize).is_multiple_of(SHARD_ALIGN) => {
                    *v as usize
                }
                other => {
                    return Err(Error::refused(
                        &format!("{}.bytes", f),
                        format!(
                            "must be an integer > 0 and multiple of {}, got {:?}",
                            SHARD_ALIGN, other
                        ),
                    ))
                }
            };
            let data_offset = match sm.get("data_offset") {
                Some(Json::Int(v))
                    if *v > 0 && (*v as usize).is_multiple_of(ALIGN) && (*v as usize) < bytes =>
                {
                    *v as usize
                }
                other => {
                    return Err(Error::refused(
                        &format!("{}.data_offset", f),
                        format!(
                            "must be {}-aligned int in (0, bytes), got {:?}",
                            ALIGN, other
                        ),
                    ))
                }
            };
            let sha256 = sm.get("sha256").and_then(|x| x.as_str()).ok_or_else(|| {
                Error::refused(
                    &format!("{}.sha256", f),
                    "must be 64 lowercase hex digits",
                )
            })?;
            if !is_sha256_hex(sha256) {
                return Err(Error::refused(
                    &format!("{}.sha256", f),
                    format!("must be 64 lowercase hex digits, got {:?}", sha256),
                ));
            }
            let group = match sm.get("group") {
                None | Some(Json::Null) => None,
                Some(Json::Str(g)) if !g.is_empty() => Some(g.clone()),
                Some(other) => {
                    return Err(Error::refused(
                        &format!("{}.group", f),
                        format!("must be a non-empty string when present, got {:?}", other),
                    ))
                }
            };
            shard_infos.push(ShardInfo {
                file: file.to_string(),
                bytes,
                data_offset,
                sha256: sha256.to_string(),
                group,
            });
        }
        let raw_records: BTreeMap<String, Json> = tensors_json.into_iter().collect();
        Ok(Manifest {
            folder,
            manifest_path,
            bytes,
            meta,
            snapshot,
            raw_records,
            shard_infos,
        })
    }
