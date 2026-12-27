// SPDX-License-Identifier: Apache-2.0

//! Conformance against the official FITQ 2.0 test vectors `vectors_v2/`:
//! `single/` (33 tensors: all 15 codes, plain8, int8row, packedrow, exact,
//! signs) and `sharded/` (same logical tensors in 4 shards), checked against
//! `vectors_v2/EXPECTED.json` (`fitq-golden/1`).

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::*;
use fitq_rs::file::{logical_weights_sha256, weights_preimage, FitqFile, Kind, Stored};
use fitq_rs::json::{self, Json};
use fitq_rs::sha256::{hex, Sha256};

fn vectors_dir() -> PathBuf {
    common::vectors_dir()
}

fn expected() -> Json {
    json::parse(&fs::read(vectors_dir().join("EXPECTED.json")).expect("EXPECTED.json")).expect("parse EXPECTED.json")
}

/// Parsed expected float, handling the golden `"nan"` / `"inf"` / `"-inf"` spellings.
fn exp_f32(v: &Json) -> f32 {
    match v {
        Json::Real(x) => *x as f32,
        Json::Int(x) => *x as f32,
        Json::Str(s) => match s.as_str() {
            "nan" => f32::NAN,
            "inf" => f32::INFINITY,
            "-inf" => f32::NEG_INFINITY,
            other => panic!("unexpected float spelling {:?}", other),
        },
        other => panic!("unexpected number {:?}", other),
    }
}

fn same_bits(expected: &Json, got: &[f32]) -> bool {
    let arr = expected.as_arr().expect("first16 array");
    arr.len() == got.len()
        && arr.iter().zip(got).all(|(e, g)| {
            let ev = exp_f32(e);
            (ev.is_nan() && g.is_nan()) || ev.to_bits() == g.to_bits()
        })
}

#[derive(Default)]
struct Report {
    fields: usize,
    tensors: usize,
    fails: Vec<String>,
}

impl Report {
    fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.fields += 1;
        if !ok {
            self.fails.push(what());
        }
    }
}

fn check_folder(key: &str, report: &mut Report) {
    let exp_all = expected();
    let exp = exp_all.get("files").unwrap().get(key).expect("folder entry");
    let dir = vectors_dir().join(key);
    let fq = match FitqFile::open(&dir) {
        Ok(f) => f,
        Err(e) => {
            report.fails.push(format!("{}: open refused: {}", key, e));
            return;
        }
    };
    // ---- file-level expectations ----
    let manifest = dir.join("fitq_manifest.json");
    let manifest_bytes = fs::read(&manifest).unwrap();
    let exp_file_sha = exp.get("file_sha256").unwrap().as_str().unwrap();
    let got_file_sha = hex(&Sha256::digest(&manifest_bytes));
    report.check(got_file_sha == exp_file_sha, || {
        format!("{}: file_sha256 {} != {}", key, got_file_sha, exp_file_sha)
    });
    let exp_bytes = exp.get("bytes").unwrap().as_i64().unwrap() as usize;
    report.check(manifest_bytes.len() == exp_bytes, || {
        format!("{}: bytes {} != {}", key, manifest_bytes.len(), exp_bytes)
    });
    let exp_w = exp.get("weights_sha256").unwrap().as_str().unwrap();
    report.check(fq.weights_sha256 == exp_w, || {
        format!("{}: weights_sha256 {} != {}", key, fq.weights_sha256, exp_w)
    });
    // shards: file, bytes, sha256
    let exp_shards = exp.get("shards").unwrap().as_arr().unwrap();
    let got_shards = fq.shards();
    report.check(got_shards.len() == exp_shards.len(), || {
        format!("{}: shard count {} != {}", key, got_shards.len(), exp_shards.len())
    });
    for (i, es) in exp_shards.iter().enumerate() {
        let Some(gs) = got_shards.get(i) else { break };
        let f = es.get("file").unwrap().as_str().unwrap();
        let b = es.get("bytes").unwrap().as_i64().unwrap() as usize;
        let s = es.get("sha256").unwrap().as_str().unwrap();
        report.check(gs.file == f && gs.bytes == b && gs.sha256 == s, || {
            format!("{}: shard {} descriptor mismatch", key, i)
        });
        let computed = sha256_file(&dir.join(f));
        report.check(computed == s, || {
            format!("{}: shard {} sha256 mismatch", key, i)
        });
    }
    // source_files: exact map equality
    let exp_sf = exp.get("source_files").unwrap().as_obj().unwrap();
    let got_sf = fq.source_files();
    report.check(exp_sf.len() == got_sf.len(), || {
        format!("{}: source_files count {} != {}", key, exp_sf.len(), got_sf.len())
    });
    for (name, ent) in exp_sf {
        let ok = got_sf.get(name).map(|sf| {
            sf.bytes == ent.get("bytes").unwrap().as_i64().unwrap() as u64
                && sf.sha256 == ent.get("sha256").unwrap().as_str().unwrap()
        }) == Some(true);
        report.check(ok, || format!("{}: source_files[{}] mismatch", key, name));
    }
    // ---- tensor-level expectations ----
    let tensors = exp.get("tensors").unwrap().as_obj().unwrap();
    for (name, e) in tensors {
        check_tensor(&fq, name, e, report);
    }
    report.check(tensors.len() == fq.tensors.len(), || {
        format!("{}: tensor count {} != {}", key, tensors.len(), fq.tensors.len())
    });
}

fn sha256_file(path: &Path) -> String {
    hex(&Sha256::digest(&fs::read(path).unwrap()))
}

fn check_tensor(fq: &FitqFile, name: &str, e: &Json, report: &mut Report) {
    report.tensors += 1;
    let tr = fq.tensor(name);
    let Some(tr) = tr else {
        report.fails.push(format!("{}: missing in manifest", name));
        return;
    };
    let kind = e.get("kind").unwrap().as_str().unwrap();
    let dec = match fq.decode(name) {
        Ok(d) => d,
        Err(err) => {
            report.fails.push(format!("{}: decode failed: {}", name, err));
            return;
        }
    };
    report.check(tr.kind.name() == kind, || {
        format!("{}: kind {} != {}", name, tr.kind.name(), kind)
    });
    match kind {
        "packed" | "plain8" => {
            let shape_ok = e
                .get("shape")
                .and_then(|s| s.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|x| x as usize).collect::<Vec<_>>())
                == Some(dec.shape.clone());
            report.check(shape_ok, || format!("{}: shape mismatch", name));
            let rot_sha = sha256_f32(&dec.rotated);
            let exp_rot_sha = e.get("rotated_f32_sha256").unwrap().as_str().unwrap();
            report.check(rot_sha == exp_rot_sha, || {
                format!("{}: rotated_f32_sha256 {} != {}", name, rot_sha, exp_rot_sha)
            });
            report.check(same_bits(e.get("first16_rotated").unwrap(), &dec.rotated[..16]), || {
                format!("{}: first16_rotated differs", name)
            });
            let orig_sha = sha256_f32(&dec.orig);
            let exp_orig_sha = e.get("orig_f32_sha256").unwrap().as_str().unwrap();
            if orig_sha == exp_orig_sha {
                report.fields += 1;
            } else {
                // Rowwise tolerance rule of the golden format (FORMAT.md 1.3).
                let exp_b64 = e.get("orig_f32_b64").unwrap().as_str().unwrap();
                let raw = base64_decode(exp_b64);
                let exp_f: Vec<f32> = raw
                    .as_chunks::<4>().0.iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let (rows, cols) = (dec.shape[0], dec.shape[1]);
                let (ok, mg) = rowwise_ok(&dec.orig, &exp_f, rows, cols);
                report.fields += 1;
                if !ok {
                    report.fails.push(format!(
                        "{}: orig decoded weights differ beyond 2^-22 per row (margin {})",
                        name, mg
                    ));
                }
            }
            report.check(same_bits(e.get("first16_orig").unwrap(), &dec.orig[..16]), || {
                format!("{}: first16_orig differs", name)
            });
            // Stored codes are unsigned bytes in the code's `q` range.
            if kind == "packed" {
                let qmax = tr.code.unwrap().spec().q_max();
                let q_ok = matches!(&dec.stored, Stored::U8(q) if q.iter().all(|&v| v as u32 <= qmax));
                report.check(q_ok, || format!("{}: q values outside 0..={}", name, qmax));
            }
        }
        "int8row" | "packedrow" => {
            let shape_ok = e
                .get("shape")
                .and_then(|s| s.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_i64()).map(|x| x as usize).collect::<Vec<_>>())
                == Some(dec.shape.clone());
            report.check(shape_ok, || format!("{}: shape mismatch", name));
            let exp_code = e.get("code").unwrap();
            let code_ok = match exp_code {
                Json::Null => tr.code.is_none(),
                Json::Str(s) => tr.code.map(|c| c.name()) == Some(s.as_str()),
                _ => false,
            };
            report.check(code_ok, || format!("{}: code mismatch", name));
            let sha = sha256_f32(&dec.orig);
            let exp_sha = e.get("values_f32_sha256").unwrap().as_str().unwrap();
            report.check(sha == exp_sha, || {
                format!("{}: values_f32_sha256 {} != {}", name, sha, exp_sha)
            });
            report.check(same_bits(e.get("first16").unwrap(), &dec.orig[..16]), || {
                format!("{}: first16 differs", name)
            });
        }
        "exact" => {
            let exp_dtype = e.get("dtype").unwrap().as_str().unwrap();
            report.check(tr.dtype.map(|d| d.name()) == Some(exp_dtype), || {
                format!("{}: dtype mismatch", name)
            });
            let exp_shape = e.get("shape").unwrap().as_arr().unwrap();
            let shape_ok = exp_shape
                .iter()
                .filter_map(|x| x.as_i64())
                .map(|x| x as usize)
                .eq(dec.shape.iter().copied());
            report.check(shape_ok, || format!("{}: shape mismatch", name));
            let raw = fq.part(name, "data").unwrap();
            let sha = sha256_bytes(raw);
            let exp_sha = e.get("raw_sha256").unwrap().as_str().unwrap();
            report.check(sha == exp_sha, || {
                format!("{}: raw_sha256 {} != {}", name, sha, exp_sha)
            });
        }
        "signs" => {
            let exp_n = e.get("n").unwrap().as_i64().unwrap() as usize;
            let exp_b = e.get("block").unwrap().as_i64().unwrap() as usize;
            report.check(tr.n == exp_n && tr.block == exp_b, || {
                format!("{}: n/block mismatch", name)
            });
            let bits = fq.sign_bits_of(name).unwrap();
            let sha = sha256_bytes(&bits);
            let exp_sha = e.get("neg_sha256").unwrap().as_str().unwrap();
            report.check(sha == exp_sha, || {
                format!("{}: neg_sha256 {} != {}", name, sha, exp_sha)
            });
            let first: Vec<u8> = bits.iter().take(16).copied().collect();
            let exp_first: Vec<u8> = e
                .get("first16_neg")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as u8)
                .collect();
            report.check(first == exp_first, || format!("{}: first16_neg differs", name));
        }
        other => panic!("unknown golden kind {}", other),
    }
}

#[test]
fn single_and_sharded_vectors_conform() {
    let exp = expected();
    assert_eq!(exp.get("format").unwrap().as_str(), Some("fitq-golden/1"));
    let files = exp.get("files").unwrap().as_obj().unwrap();
    assert_eq!(files.len(), 2);
    let mut report = Report::default();
    for key in ["single", "sharded"] {
        check_folder(key, &mut report);
    }
    println!(
        "vectors_v2 conformance: 2 folders (single + sharded), {} tensors, {} field checks, {} failures",
        report.tensors,
        report.fields,
        report.fails.len()
    );
    assert!(report.fails.is_empty(), "failures:\n{}", report.fails.join("\n"));
    assert_eq!(report.tensors, 66);
}

#[test]
fn layout_invariance_single_vs_sharded() {
    let single = FitqFile::open(vectors_dir().join("single")).unwrap();
    let sharded = FitqFile::open(vectors_dir().join("sharded")).unwrap();
    assert_eq!(single.weights_sha256, sharded.weights_sha256);
    assert_eq!(single.weights_sha256, "7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862");
    assert_eq!(single.shards().len(), 1);
    assert_eq!(sharded.shards().len(), 4);
    assert_eq!(single.tensor_names(), sharded.tensor_names());
    // Decoded values are identical between the two layouts.
    for name in single.tensor_names() {
        let a = single.decode(name).unwrap();
        let b = sharded.decode(name).unwrap();
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.shape, b.shape);
        assert_eq!(a.stored, b.stored, "stored values differ for {}", name);
        assert_eq!(
            a.rotated.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.rotated.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rotated fp32 differs for {}",
            name
        );
        assert_eq!(
            a.orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.orig.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "orig fp32 differs for {}",
            name
        );
    }
    println!("layout invariance: single (1 shard) == sharded (4 shards), 33/33 tensors bit-identical");
}

#[test]
fn all_15_codes_covered_by_vectors() {
    let single = FitqFile::open(vectors_dir().join("single")).unwrap();
    let mut seen_packed = std::collections::BTreeSet::new();
    let mut seen_rows = std::collections::BTreeSet::new();
    for (name, tr) in &single.tensors {
        match tr.kind {
            Kind::Packed => {
                seen_packed.insert(tr.code.unwrap().name());
            }
            Kind::PackedRow => {
                seen_rows.insert(tr.code.unwrap().name());
            }
            _ => {}
        }
        println!("{:<62} {:<10} {:?}", name, tr.kind.name(), tr.shape);
    }
    for code in fitq_rs::ALL_CODES {
        assert!(seen_packed.contains(code.name()), "packed vectors missing {}", code.name());
    }
    assert_eq!(seen_packed.len(), 15);
    for name in ["fq0p5", "fq0p75", "fq1", "fq3", "fq5", "fq5p5"] {
        assert!(seen_rows.contains(name), "packedrow vectors missing {}", name);
    }
    println!("vectors_v2/single covers {} packed codes (fq0p5..fq6) and {} packedrow codes", seen_packed.len(), seen_rows.len());
}

// ---- normative v2 weights_sha256 vector (FORMAT.md section 1.2) ----

const NORM_PREIMAGE: &str = "{\"tensor_sha256\":{\"L0.in.q\":\"1111111111111111111111111111111111111111111111111111111111111111\",\"model.layers.0.self_attn.q_proj.weight\":\"2222222222222222222222222222222222222222222222222222222222222222\"},\"tensors\":{\"L0.in.q\":{\"block\":16,\"kind\":\"signs\",\"layer\":0,\"n\":16,\"role\":\"signs\",\"shape\":[16]},\"model.layers.0.self_attn.q_proj.weight\":{\"code\":\"fq0p5\",\"effort\":\"1x\",\"kind\":\"packed\",\"layer\":0,\"role\":\"attn\",\"rot_in\":16,\"rot_out\":1,\"shape\":[16,16],\"sign_in\":\"L0.in.q\",\"tile_order\":\"input_major\",\"unit\":\"3f40bff2\"}}}";
const NORM_SHA: &str = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57";

fn normative_check(sharded: bool) -> (String, String) {
    let unit = f32::from_bits(0x3F40_BFF2) as f64;
    let single = format!(
        r#"{{
          "L0.in.q": {{"block":16,"kind":"signs","layer":0,"n":16,"parts":{{"bits":"L0.in.q.signs"}},"role":"signs","shape":[16],"shard":0}},
          "model.layers.0.self_attn.q_proj.weight": {{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,"parts":{{"s_row":"model.layers.0.self_attn.q_proj.weight.s_row","streams":"model.layers.0.self_attn.q_proj.weight.streams"}},"role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major","unit":{unit:?},"shard":{sh}}}
        }}"#,
        sh = if sharded { 1 } else { 0 }
    );
    let tensors_json = json::parse(single.as_bytes()).unwrap();
    let mut map = std::collections::BTreeMap::new();
    for (k, v) in tensors_json.as_obj().unwrap() {
        map.insert(k.clone(), v);
    }
    let ts = json::parse(
        br#"{"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111","model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"}"#,
    )
    .unwrap();
    let pre = weights_preimage(&ts, &map).unwrap();
    (pre, logical_weights_sha256(&ts, &map).unwrap())
}

#[test]
fn normative_weights_sha256_vector() {
    let (pre_single, sha_single) = normative_check(false);
    let (pre_sharded, sha_sharded) = normative_check(true);
    assert_eq!(pre_single, NORM_PREIMAGE, "canonical preimage differs from FORMAT.md");
    assert_eq!(pre_sharded, NORM_PREIMAGE, "preimage must ignore parts/shard");
    assert_eq!(sha_single, NORM_SHA);
    assert_eq!(sha_sharded, NORM_SHA);
    println!("normative v2 weights_sha256 vector: preimage matches FORMAT.md, sha256 = {}", sha_single);
}
