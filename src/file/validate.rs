// SPDX-License-Identifier: Apache-2.0

//! Manifest location and file hashing helpers.

use super::*;

pub(super) fn resolve_manifest(path: &Path) -> Result<(PathBuf, PathBuf), Error> {
    let md = fs::metadata(path)
        .map_err(|e| Error::io(format!("{}: {}", path.display(), e)))?;
    if md.is_dir() {
        let folder = path.to_path_buf();
        let man = folder.join(MANIFEST_NAME);
        let legacy: Vec<String> = fs::read_dir(&folder)?
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".fitq"))
            .collect();
        if man.is_file() && !legacy.is_empty() {
            return Err(Error::refused(
                "folder",
                format!(
                    "ambiguous FITQ folder: contains both {} and legacy {:?}",
                    MANIFEST_NAME, legacy
                ),
            ));
        } else if man.is_file() {
            return Ok((folder, man));
        } else if !legacy.is_empty() {
            return Err(Error::refused(
                "format",
                format!(
                    "legacy FITQ 1.0 binary file(s) {:?} are not supported (FITQ 1.0 is archived separately); expected FITQ 2.0 {} + .safetensors",
                    legacy, MANIFEST_NAME
                ),
            ));
        }
        return Err(Error::refused(
            "folder",
            format!("no {} in {}", MANIFEST_NAME, folder.display()),
        ));
    }
    let folder = path
        .parent()
        .map(|p| if p.as_os_str().is_empty() { PathBuf::from(".") } else { p.to_path_buf() })
        .unwrap_or_else(|| PathBuf::from("."));
    if path.extension().map(|e| e == "fitq").unwrap_or(false) {
        return Err(Error::refused(
            "format",
            "legacy FITQ 1.0 .fitq binary files are not supported (FITQ 1.0 is archived separately); expected FITQ 2.0 fitq_manifest.json + .safetensors",
        ));
    }
    let man = folder.join(MANIFEST_NAME);
    let is_st = path
        .extension()
        .map(|e| e == "safetensors")
        .unwrap_or(false);
    let manifest_path = if is_st && man.is_file() {
        man
    } else {
        path.to_path_buf()
    };
    let base = manifest_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if base != MANIFEST_NAME && !base.ends_with(".json") {
        return Err(Error::refused(
            "format",
            format!(
                "expected a FITQ 2.0 model folder or {} (got {:?}); legacy FITQ 1.0 .fitq binaries are archived separately",
                MANIFEST_NAME,
                manifest_path.display().to_string()
            ),
        ));
    }
    Ok((folder, manifest_path))
}

/// SHA-256 of a whole file, read in blocks.
pub fn sha256_file(path: &Path) -> Result<String, Error> {
    use std::io::Read;
    let mut f = fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}
