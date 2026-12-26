// SPDX-License-Identifier: Apache-2.0

//! Official FITQ 2.0 conformance vectors `vectors_v2/` from Morrowmake/fitq,
//! pinned to a fixed upstream commit and verified by SHA-256.

#![allow(dead_code)]

use super::misc::sha256_bytes;
use std::path::{Path, PathBuf};

// ---- official FITQ 2.0 conformance vectors vectors_v2/ ----

/// Upstream Morrowmake/fitq commit the vectors are pinned to.
pub const VECTORS_COMMIT: &str = "ee2a20dc321319ad942fbe9fa86219058e3b3c4d";
/// Raw file base URL for that commit.
pub const VECTORS_URL_BASE: &str = "https://raw.githubusercontent.com/Morrowmake/fitq";

/// SHA-256 of `vectors_v2/EXPECTED.json` at the pinned commit.
pub const EXPECTED_SHA256: &str =
    "ecf55c972d4269e22948536e84e1d013ff4e75da38742658ec056c7fe836e8ff";

/// Every file of `vectors_v2/` at the pinned commit: path under `vectors_v2/` and SHA-256.
pub const VECTORS_FILES: [(&str, &str); 19] = [
    ("EXPECTED.json", "ecf55c972d4269e22948536e84e1d013ff4e75da38742658ec056c7fe836e8ff"),
    ("README.md", "3bce79233d0f83be6db2c80e5c864a156b26580b382003e28b20e8d817433fe6"),
    ("e2e_256x512/e2e_expected.json", "c2a3c4c670006881e761cfcb9f8e9485634fede25ec73423c5c84a63f48de072"),
    ("e2e_256x512/e2e_reference.npz", "201878667f99cc86a1ceaabb86dafada717afbde06aabb3b1a29f4928ea5ee5a"),
    ("e2e_256x512/fitq_manifest.json", "c98be1eae91e28c2fc971c532db83a9fe1ab06939eab50a11ab5a7f92ebc7440"),
    ("e2e_256x512/model.safetensors", "d83c162b6b44f898850ec806dab3a68aa011bed8c05b77a38b4e37843db0bb4a"),
    ("e2e_256x512/model.safetensors.index.json", "e3caa0ef4a6990d9cc5f2a989125778cb1a0ca81c1c9c8fdabbc103f29d60566"),
    ("sharded/config.json", "6c5b7e9ee1412dbb36a36dd56e65ec89c3a43715b0e8eebcac31a5dcb329cd90"),
    ("sharded/fitq_manifest.json", "57052e4b9fc05140c37bd742cf35baf30c4f307d41908795ee93b5485ca413bf"),
    ("sharded/model-00001-of-00004.safetensors", "42fb5d9d69fd1cfb5a0c501e2565c4e34abcd0ecfc0e8a3db485ec5c72371c3b"),
    ("sharded/model-00002-of-00004.safetensors", "e7ae6d0bcc778deafa9f136d0148249a8fe67074d9aca53f4d1716d1881d3673"),
    ("sharded/model-00003-of-00004.safetensors", "08f0f8b5e81647cdfc0a55870a2c63f979cb166b046169605cf4ab040ccf26b0"),
    ("sharded/model-00004-of-00004.safetensors", "ede78075ddc2f780ea18b28e1d212f2650b514c8a261f89a22cec66dace89f1b"),
    ("sharded/model.safetensors.index.json", "6e1dd9e735bd4f8f689b1a9180877287ee675d9f96e051513d173762f3b2d8cf"),
    ("sharded/tokenizer.json", "e0e77b70ca77d0be8f321590c0deb449d364cc3c4edaeaa6eef40636d56a298e"),
    ("single/fitq_manifest.json", "9b10a2d00aa3f5deece39f1da5fe48d4c16c8a503d8ab6530e5da392d94cd75a"),
    ("single/model.safetensors", "c79e642af740dca0a51a372e512165d7c5ebb282f5460c90c98225df394fff16"),
    ("single/model.safetensors.index.json", "8e13696109b2239398b8679a4ba89ae201f537df1f4d34148033346aa86d740c"),
    // 18 files above; the 19th slot is reserved for future vector additions.
    ("", ""),
];

fn verify_vectors(dir: &Path) {
    for (rel, want) in VECTORS_FILES {
        if rel.is_empty() {
            continue;
        }
        let p = dir.join(rel);
        let bytes = std::fs::read(&p).unwrap_or_else(|e| {
            panic!(
                "missing vector file {}: {} (run scripts/fetch_vectors.sh)",
                p.display(),
                e
            )
        });
        let got = sha256_bytes(&bytes);
        assert_eq!(
            got, want,
            "vector file {} does not match the pinned Morrowmake/fitq commit {}",
            rel, VECTORS_COMMIT
        );
    }
}

fn download_vectors(dest: &Path) {
    eprintln!(
        "vectors_v2/ not present in the crate; downloading the official FITQ 2.0 vectors (Morrowmake/fitq {}, Apache-2.0) into {}",
        &VECTORS_COMMIT[..12],
        dest.display()
    );
    for (rel, _) in VECTORS_FILES {
        if rel.is_empty() {
            continue;
        }
        let out = dest.join(rel);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).expect("create vectors dir");
        }
        let url = format!("{}/{}/vectors_v2/{}", VECTORS_URL_BASE, VECTORS_COMMIT, rel);
        let tmp = out.with_extension("part");
        let status = std::process::Command::new("curl")
            .args(["-fsSL", "--retry", "2", "-o"])
            .arg(&tmp)
            .arg(&url)
            .status();
        match status {
            Ok(s) if s.success() => {
                std::fs::rename(&tmp, &out).expect("rename downloaded vector");
            }
            other => {
                let _ = std::fs::remove_file(&tmp);
                panic!(
                    "could not download {} ({}). Download the official vectors manually: run scripts/fetch_vectors.sh or copy vectors_v2/ from a Morrowmake/fitq checkout at commit {} and set FITQ_RS_VECTORS.",
                    url, 
                    match other { Ok(s) => format!("curl exit status {}", s), Err(e) => format!("curl not runnable: {}", e) },
                    VECTORS_COMMIT
                );
            }
        }
    }
}

/// Directory holding the official FITQ 2.0 conformance vectors `vectors_v2/`.
///
/// Lookup order: `$FITQ_RS_VECTORS`, then `<crate>/vectors_v2/` (created by
/// `scripts/fetch_vectors.sh`), then an automatic download of the pinned
/// upstream files into `<crate>/target/fitq-vectors/`. Every file is verified
/// against the SHA-256 of the pinned commit before use.
pub fn vectors_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FITQ_RS_VECTORS") {
        let dir = PathBuf::from(p);
        verify_vectors(&dir);
        return dir;
    }
    let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors_v2");
    if local.join("EXPECTED.json").is_file() {
        verify_vectors(&local);
        return local;
    }
    let cache = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("fitq-vectors");
    if !cache.join("EXPECTED.json").is_file() {
        // Download into a per-process staging directory, then move every file
        // into place, so parallel test binaries do not race on a half-written
        // cache (the hash check below catches any damaged copy).
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let uniq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let staging =
            cache.with_file_name(format!("fitq-vectors-dl-{}-{}", std::process::id(), uniq));
        let _ = std::fs::remove_dir_all(&staging);
        download_vectors(&staging);
        for (rel, _) in VECTORS_FILES {
            if rel.is_empty() {
                continue;
            }
            let src = staging.join(rel);
            let dst = cache.join(rel);
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent).expect("create vectors cache dir");
            }
            if !dst.is_file() {
                // Ignore errors here: another test process may have won the race.
                let _ = std::fs::rename(&src, &dst);
            }
        }
        let _ = std::fs::remove_dir_all(&staging);
    }
    verify_vectors(&cache);
    cache
}
