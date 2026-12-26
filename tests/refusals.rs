// SPDX-License-Identifier: Apache-2.0

//! Negative tests: a broken checkpoint must be refused with a message that
//! names the field. Each test copies one official vector folder to a scratch
//! directory, plants one fault, and expects [`FitqFile::open`] to fail.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use fitq_rs::json;
use fitq_rs::sha256::{hex, Sha256};
use fitq_rs::FitqFile;

fn vectors_dir() -> PathBuf {
    common::vectors_dir()
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "fitq-rs-refusal-{}-{}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy_folder(src_key: &str, dest: &Path) {
    let src = vectors_dir().join(src_key);
    for ent in fs::read_dir(&src).unwrap() {
        let ent = ent.unwrap();
        fs::copy(ent.path(), dest.join(ent.file_name())).unwrap();
    }
}

fn expect_refused(fq: Result<FitqFile, fitq_rs::Error>, needle: &str) -> String {
    match fq {
        Ok(_) => panic!("expected refusal containing {:?}, but open succeeded", needle),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains(needle),
                "expected refusal containing {:?}, got: {}",
                needle,
                msg
            );
            msg
        }
    }
}

/// Recompute `meta.signature` over a modified manifest text so later checks
/// (weights_sha256, shard digests) are reached.
fn resign(manifest: &str) -> String {
    let pat = "\"signature\":\"";
    let start = manifest.find(pat).expect("signature member") + pat.len();
    let mut blanked = String::with_capacity(manifest.len());
    blanked.push_str(&manifest[..start]);
    blanked.push_str(&"0".repeat(64));
    blanked.push_str(&manifest[start + 64..]);
    let sig = hex(&Sha256::digest(blanked.as_bytes()));
    let mut out = String::with_capacity(manifest.len());
    out.push_str(&manifest[..start]);
    out.push_str(&sig);
    out.push_str(&manifest[start + 64..]);
    out
}

fn mutate_manifest(key: &str, tag: &str, f: impl FnOnce(&str) -> String) -> (PathBuf, String) {
    let dir = scratch(tag);
    copy_folder(key, &dir);
    let p = dir.join("fitq_manifest.json");
    let text = fs::read_to_string(&p).unwrap();
    let changed = f(&text);
    assert_ne!(changed, text, "mutation did not change the manifest");
    fs::write(&p, changed).unwrap();
    (dir, tag.to_string())
}

#[test]
fn refuses_corrupt_shard_payload() {
    let dir = scratch("shard-payload");
    copy_folder("single", &dir);
    let p = dir.join("model.safetensors");
    let mut bytes = fs::read(&p).unwrap();
    // Flip one byte inside the first tensor payload (after the 256-aligned header).
    bytes[10_500] ^= 0x01;
    fs::write(&p, &bytes).unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "sha256");
    println!("corrupt shard payload -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_nonzero_padding() {
    let dir = scratch("pad");
    copy_folder("single", &dir);
    let p = dir.join("model.safetensors");
    let mut bytes = fs::read(&p).unwrap();
    let last = bytes.len() - 1;
    bytes[last] = 0x80;
    fs::write(&p, &bytes).unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "padding");
    println!("non-zero shard padding -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_bad_signature() {
    let (dir, _) = mutate_manifest("single", "signature", |t| {
        let pat = "\"signature\":\"";
        let start = t.find(pat).unwrap() + pat.len();
        let mut s = t.to_string();
        let ch = if &s[start..start + 1] == "0" { "1" } else { "0" };
        s.replace_range(start..start + 1, ch);
        s
    });
    let msg = expect_refused(FitqFile::open(&dir), "meta.signature");
    println!("modified signature -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_wrong_weights_sha256_with_valid_signature() {
    let (dir, _) = mutate_manifest("single", "weights", |t| {
        // Replace the declared weights_sha256 with a different digest, then
        // re-sign so the signature check passes and the recomputation fails.
        let pat = "\"weights_sha256\":\"";
        let start = t.find(pat).unwrap() + pat.len();
        let mut s = t.to_string();
        s.replace_range(start..start + 64, &"ab".repeat(32));
        resign(&s)
    });
    let msg = expect_refused(FitqFile::open(&dir), "meta.weights_sha256");
    println!("wrong weights_sha256 (valid signature) -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_illegal_legacy_code() {
    let (dir, _) = mutate_manifest("single", "legacy-code", |t| {
        t.replace("\"code\":\"fq4\"", "\"code\":\"t4\"")
    });
    let msg = expect_refused(FitqFile::open(&dir), "illegal");
    println!("legacy t4 code -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_unknown_kind() {
    let (dir, _) = mutate_manifest("single", "unknown-kind", |t| {
        t.replacen("\"kind\":\"signs\"", "\"kind\":\"plain6\"", 1)
    });
    let msg = expect_refused(FitqFile::open(&dir), "unknown kind");
    println!("retired kind plain6 -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_malformed_a8_block_size() {
    let (dir, _) = mutate_manifest("single", "a8", |t| {
        t.replacen("\"a8_block_size\":128", "\"a8_block_size\":100", 1)
    });
    let msg = expect_refused(FitqFile::open(&dir), "meta.a8_block_size");
    println!("a8_block_size 100 -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_source_file_mismatch() {
    let dir = scratch("source-file");
    copy_folder("sharded", &dir);
    fs::write(dir.join("tokenizer.json"), b"tampered").unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "meta.source_files");
    println!("tampered source file -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_missing_index() {
    let dir = scratch("index");
    copy_folder("sharded", &dir);
    fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "index");
    println!("missing index -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_missing_shard_and_legacy_paths() {
    let dir = scratch("missing-shard");
    copy_folder("sharded", &dir);
    fs::remove_file(dir.join("model-00004-of-00004.safetensors")).unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "meta.shards");
    println!("missing shard -> {}", msg);
    let _ = fs::remove_dir_all(&dir);

    let dir = scratch("legacy");
    fs::write(dir.join("model.fitq"), b"FITQ1").unwrap();
    let msg = expect_refused(FitqFile::open(&dir), "legacy");
    println!("legacy-only folder -> {}", msg);
    let msg = expect_refused(FitqFile::open(dir.join("model.fitq")), "legacy");
    println!("legacy .fitq path -> {}", msg);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refuses_truncated_manifest_and_missing_path() {
    let (dir, _) = mutate_manifest("single", "truncated", |t| t[..t.len() - 10].to_string());
    let msg = expect_refused(FitqFile::open(&dir), "JSON");
    println!("truncated manifest -> {}", msg);
    let _ = fs::remove_dir_all(&dir);

    match FitqFile::open("/nonexistent/fitq-rs-test-dir") {
        Ok(_) => panic!("expected io error"),
        Err(e) => {
            assert!(e.to_string().starts_with("io:"), "unexpected error: {}", e);
            println!("missing path -> {}", e);
        }
    }
}

#[test]
fn round_trip_open_single_and_sharded() {
    // Sanity: the untouched copies open and list every tensor.
    for key in ["single", "sharded"] {
        let dir = scratch(&format!("ok-{}", key));
        copy_folder(key, &dir);
        let fq = FitqFile::open(&dir).unwrap();
        assert_eq!(fq.tensor_names().len(), 33);
        let m = json::parse(fq.manifest_bytes()).unwrap();
        assert_eq!(m.get("format").unwrap().as_str(), Some("FITQ"));
        let _ = fs::remove_dir_all(&dir);
    }
}
