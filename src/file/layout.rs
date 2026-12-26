// SPDX-License-Identifier: Apache-2.0

//! Tensor records, shard headers, memory maps, part layout and the safetensors
//! index check for FITQ 2.0 folders.

use super::*;
use super::record::{check_record, part_spec};
use super::shards::read_shard_header;

impl FitqFile {
    pub(super) fn open_layout(m: &Manifest) -> Result<Layout, Error> {
        let Manifest { folder, raw_records, shard_infos, .. } = m;
        let mut tensors: BTreeMap<String, TensorRecord> = BTreeMap::new();
        for (name, rec) in raw_records {
            let tr = check_record(name, rec, shard_infos.len())?;
            tensors.insert(name.clone(), tr);
        }
        // Reject empty shards after tensor assignment.
        for si in 0..shard_infos.len() {
            if !tensors.values().any(|t| t.shard == si) {
                return Err(Error::refused(
                    "meta.shards",
                    format!("empty shard(s) with zero assigned tensors: [{}]", si),
                ));
            }
        }
        // sign_in references (checked after all records are typed).
        for (name, tr) in &tensors {
            if tr.kind == Kind::Packed || tr.kind == Kind::Plain8 {
                if let Some(si) = &tr.sign_in {
                    let s = tensors.get(si).ok_or_else(|| {
                        Error::refused(
                            &format!("tensors[{:?}].sign_in", name),
                            format!("{:?} names no signs record", si),
                        )
                    })?;
                    if s.kind != Kind::Signs {
                        return Err(Error::refused(
                            &format!("tensors[{:?}].sign_in", name),
                            format!("{:?} names no signs record", si),
                        ));
                    }
                    let k = tr.shape[1];
                    if s.n != k || s.block != tr.rot_in {
                        return Err(Error::refused(
                            &format!("tensors[{:?}].sign_in", name),
                            format!(
                                "{:?} has n = {}, block = {}; need n = {}, block = {}",
                                si, s.n, s.block, k, tr.rot_in
                            ),
                        ));
                    }
                }
            }
        }

        // ---- open shards: header checks, padding, mmap ----
        let mut shards: Vec<Shard> = Vec::with_capacity(shard_infos.len());
        for info in shard_infos {
            let sp = folder.join(&info.file);
            if !sp.is_file() {
                return Err(Error::refused(
                    "meta.shards",
                    format!("missing shard file {:?}", info.file),
                ));
            }
            let sz = fs::metadata(&sp)?.len() as usize;
            if sz != info.bytes {
                return Err(Error::refused(
                    "meta.shards",
                    format!(
                        "shard {:?} is {} bytes, manifest declares {}",
                        info.file, sz, info.bytes
                    ),
                ));
            }
            let (st, pad_spans) = read_shard_header(&sp, sz, &info.file, info.data_offset)?;
            let map = Mapped::open(&sp)?;
            {
                let bytes = map.as_slice();
                for &(ps, pe) in &pad_spans {
                    if bytes[ps..pe].iter().any(|&b| b != 0) {
                        return Err(Error::refused(
                            "meta.shards",
                            format!("non-zero padding bytes in {:?}", info.file),
                        ));
                    }
                }
            }
            shards.push(Shard {
                info: info.clone(),
                map,
                st,
            });
        }

        // ---- layout: every part exists, matches its spec, and is claimed once ----
        let mut part_locs: BTreeMap<String, BTreeMap<String, PartLoc>> = BTreeMap::new();
        let mut expected_wm: BTreeMap<String, String> = BTreeMap::new();
        let mut st_owner: BTreeMap<String, String> = BTreeMap::new();
        let mut per_shard_keys: Vec<Vec<String>> = vec![Vec::new(); shards.len()];
        for (name, tr) in &tensors {
            let shard = &shards[tr.shard];
            let fname = &shard.info.file;
            let mut locs = BTreeMap::new();
            for (pn, st_name) in &tr.parts {
                let ent = match shard.st.get(st_name) {
                    Some(e) if !is_pad_name(st_name) => e,
                    _ => {
                        return Err(Error::refused(
                            &format!("tensors[{:?}].parts[{:?}]", name, pn),
                            format!("missing safetensors tensor {:?} in {:?}", st_name, fname),
                        ))
                    }
                };
                let (wnm, wdt, wsh, wnb) = part_spec(name, tr, pn)?;
                let nb = ent.end - ent.start;
                if *st_name != wnm || ent.dtype != wdt || ent.shape != wsh || nb != wnb {
                    return Err(Error::refused(
                        &format!("tensors[{:?}].parts[{:?}]", name, pn),
                        format!(
                            "shard has ({}, {:?}, {}B) != ({}, {:?}, {}B)",
                            ent.dtype.name(),
                            ent.shape,
                            nb,
                            wdt.name(),
                            wsh,
                            wnb
                        ),
                    ));
                }
                if let Some(owner) = st_owner.get(st_name) {
                    return Err(Error::refused(
                        &format!("tensors[{:?}].parts[{:?}]", name, pn),
                        format!(
                            "duplicate safetensors tensor name {:?} (already claimed by {})",
                            st_name, owner
                        ),
                    ));
                }
                st_owner.insert(st_name.clone(), format!("{}.{}", name, pn));
                locs.insert(
                    pn.clone(),
                    PartLoc {
                        shard: tr.shard,
                        off: shard.info.data_offset + ent.start,
                        len: nb,
                    },
                );
                per_shard_keys[tr.shard].push(st_name.clone());
                expected_wm.insert(st_name.clone(), fname.clone());
            }
            part_locs.insert(name.clone(), locs);
        }
        for (si, shard) in shards.iter().enumerate() {
            let mut actual: Vec<String> = shard
                .st
                .keys()
                .filter(|k| !is_pad_name(k))
                .cloned()
                .collect();
            let mut claimed = per_shard_keys[si].clone();
            claimed.sort();
            claimed.dedup();
            actual.sort();
            if actual != claimed {
                let missing: Vec<&String> = actual
                    .iter()
                    .filter(|k| !claimed.contains(k))
                    .take(3)
                    .collect();
                return Err(Error::refused(
                    "meta.shards",
                    format!(
                        "shard {:?} has unlisted safetensors keys {:?}",
                        shard.info.file, missing
                    ),
                ));
            }
        }
        // safetensors index: weight_map must match the manifest exactly.
        let idx_name = index_name_for_shards(&shard_infos[0].file);
        let idx_path = folder.join(&idx_name);
        if !idx_path.is_file() {
            return Err(Error::refused(
                "index",
                format!("missing {:?}", idx_name),
            ));
        }
        let idx_doc = json::parse(&fs::read(&idx_path)?)
            .map_err(|e| Error::refused("index", format!("unreadable index JSON: {}", e)))?;
        let wm_ok = idx_doc
            .get("weight_map")
            .and_then(|w| w.as_obj())
            .map(|members| {
                let got: BTreeMap<&str, &str> = members
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str().unwrap_or("\u{0}")))
                    .collect();
                got.len() == members.len()
                    && got.len() == expected_wm.len()
                    && expected_wm
                        .iter()
                        .all(|(k, v)| got.get(k.as_str()) == Some(&v.as_str()))
            })
            .unwrap_or(false);
        if !wm_ok {
            return Err(Error::refused(
                "index",
                "safetensors index weight_map does not match manifest",
            ));
        }

        Ok(Layout { tensors, shards, part_locs })
    }
}
