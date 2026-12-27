// SPDX-License-Identifier: Apache-2.0

//! Integrity checks (`meta.signature`, `meta.weights_sha256`, shard and tensor
//! digests, `meta.source_files`) and final assembly of an opened [`FitqFile`].

use super::*;

impl FitqFile {
    pub(super) fn finish(m: Manifest, l: Layout, verify_hashes: bool) -> Result<FitqFile, Error> {
        let Manifest { folder, manifest_path, bytes, meta, snapshot, raw_records, shard_infos: _ } = m;
        let Layout { tensors, shards, part_locs } = l;
        let raw_refs: BTreeMap<String, &Json> =
            raw_records.iter().map(|(k, v)| (k.clone(), v)).collect();
        // ---- integrity: signature, weights_sha256, shard and tensor digests ----
        for forbidden in ["sizes", "stats"] {
            if meta.get(forbidden).is_some() {
                return Err(Error::refused(
                    &format!("meta.{}", forbidden),
                    "not allowed in a FITQ 2.0 manifest",
                ));
            }
        }
        for k in ["tensor_sha256", "weights_sha256", "signature"] {
            if meta.get(k).is_none() {
                return Err(Error::refused(
                    &format!("meta.{}", k),
                    "missing integrity key",
                ));
            }
        }
        let tensor_sha_json = meta.get("tensor_sha256").unwrap();
        let ts_members = tensor_sha_json.as_obj().ok_or_else(|| {
            Error::refused("meta.tensor_sha256", "not an object")
        })?;
        let ts_keys: Vec<&str> = ts_members.iter().map(|(k, _)| k.as_str()).collect();
        let tensor_keys: Vec<&str> = tensors.keys().map(|k| k.as_str()).collect();
        if ts_keys != tensor_keys {
            return Err(Error::refused(
                "meta.tensor_sha256",
                "not an object with exactly the names of tensors",
            ));
        }
        let weights_sha256 = logical_weights_sha256(tensor_sha_json, &raw_refs)?;
        // meta.signature over the stored manifest bytes.
        let s_text_start = bytes
            .iter()
            .position(|&b| !matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            .unwrap_or(0);
        let top_spans = json::object_spans(&bytes, s_text_start)?;
        let (meta_start, _) =
            json::span_of(&top_spans, "meta").ok_or_else(|| Error::refused("meta", "missing"))?;
        let meta_spans = json::object_spans(&bytes, meta_start)?;
        let (sig_start, sig_end) = json::span_of(&meta_spans, "signature")
            .ok_or_else(|| Error::refused("meta.signature", "missing"))?;
        let sig_raw = &bytes[sig_start..sig_end];
        let sig_ok_format = sig_raw.len() == 66
            && sig_raw[0] == b'"'
            && sig_raw[65] == b'"'
            && sig_raw[1..65].iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'));
        if !sig_ok_format {
            return Err(Error::refused(
                "meta.signature",
                "not a string of 64 lowercase hex digits",
            ));
        }
        let signature = meta.get("signature").and_then(|s| s.as_str()).unwrap_or("");
        let mut h = Sha256::new();
        h.update(&bytes[..sig_start + 1]);
        h.update(&[b'0'; 64]);
        h.update(&bytes[sig_end - 1..]);
        let got_sig = h.finalize_hex();
        if signature != got_sig {
            return Err(Error::refused(
                "meta.signature",
                format!("{:?} != {}", signature, got_sig),
            ));
        }
        let declared_w = meta
            .get("weights_sha256")
            .and_then(|x| x.as_str())
            .ok_or_else(|| Error::refused("meta.weights_sha256", "not a string"))?;
        if declared_w != weights_sha256 {
            return Err(Error::refused(
                "meta.weights_sha256",
                format!(
                    "does not match the records ({:?} != {})",
                    declared_w, weights_sha256
                ),
            ));
        }
        if verify_hashes {
            for shard in &shards {
                let got = hex(&Sha256::digest(shard.map.as_slice()));
                if got != shard.info.sha256 {
                    return Err(Error::refused(
                        &format!("meta.shards[{:?}].sha256", shard.info.file),
                        format!("{:?} != {:?}", shard.info.sha256, got),
                    ));
                }
            }
            for name in tensors.keys() {
                let locs = &part_locs[name];
                let mut h = Sha256::new();
                for loc in locs.values() {
                    let s = &shards[loc.shard].map.as_slice()[loc.off..loc.off + loc.len];
                    h.update(s);
                }
                let got = h.finalize_hex();
                let want = tensor_sha_json
                    .get(name)
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                if want != got {
                    return Err(Error::refused(
                        &format!("meta.tensor_sha256[{:?}]", name),
                        format!("{:?} != {:?}", want, got),
                    ));
                }
            }
        }

        // ---- meta.source_files ----
        let mut source_files: BTreeMap<String, SourceFile> = BTreeMap::new();
        if let Some(sf) = meta.get("source_files") {
            if !sf.is_null() {
                let members = sf.as_obj().ok_or_else(|| {
                    Error::refused("meta.source_files", "not an object")
                })?;
                for (fn_, ent) in members {
                    let f = format!("meta.source_files[{:?}]", fn_);
                    if !is_plain_filename(fn_)
                        || fn_ == "."
                        || fn_ == ".."
                        || fn_ == MANIFEST_NAME
                        || fn_.ends_with(".fitq")
                        || fn_.ends_with(".safetensors")
                        || fn_.ends_with(".safetensors.index.json")
                    {
                        return Err(Error::refused(
                            &f,
                            "not a plain non-weights file name",
                        ));
                    }
                    let e = ent.as_obj().ok_or_else(|| {
                        Error::refused(&f, "not {'bytes': integer, 'sha256': 64 lowercase hex}")
                    })?;
                    let keys_ok = e.len() == 2
                        && ent.get("bytes").is_some()
                        && ent.get("sha256").is_some();
                    let nb = match ent.get("bytes") {
                        Some(Json::Int(v)) if *v >= 0 => *v as u64,
                        _ => 0,
                    };
                    let sha = ent.get("sha256").and_then(|x| x.as_str()).unwrap_or("");
                    if !keys_ok
                        || !matches!(ent.get("bytes"), Some(Json::Int(_)))
                        || !is_sha256_hex(sha)
                    {
                        return Err(Error::refused(
                            &f,
                            format!("not {{'bytes': integer, 'sha256': 64 lowercase hex}}: {:?}", ent),
                        ));
                    }
                    let p = folder.join(fn_);
                    if !p.is_file() {
                        return Err(Error::refused(
                            &f,
                            format!("file missing in {}", folder.display()),
                        ));
                    }
                    let sz = fs::metadata(&p)?.len();
                    if sz != nb {
                        return Err(Error::refused(
                            &f,
                            format!("{} bytes != {}", sz, nb),
                        ));
                    }
                    let got = sha256_file(&p)?;
                    if got != sha {
                        return Err(Error::refused(&f, "sha256 does not match"));
                    }
                    source_files.insert(fn_.clone(), SourceFile { bytes: nb, sha256: sha.to_string() });
                }
            }
        }

        let fq = FitqFile {
            folder,
            manifest_path,
            manifest_bytes: bytes,
            meta,
            snapshot,
            weights_sha256,
            tensors,
            shards,
            part_locs,
            source_files,
        };

        // ---- stored-value rules ----
        for (name, tr) in &fq.tensors {
            fq.check_values(name, tr)?;
        }
        Ok(fq)
    }
}
