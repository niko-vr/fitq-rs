// SPDX-License-Identifier: Apache-2.0

//! FITQ 2.0 container reader: sharded `safetensors` + `fitq_manifest.json`,
//! zero-copy memory maps, full container v2 validation and SHA-256 integrity
//! checks (`meta.signature`, layout-invariant `meta.weights_sha256`,
//! per-shard and per-tensor digests, `meta.source_files`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::codes::{code_spec, Code};
use crate::decode;
use crate::error::Error;
use crate::fp::{self, DType};
use crate::json::{self, is_plain_filename, is_sha256_hex, Json};
use crate::sha256::{hex, Sha256};

/// Manifest state parsed from `fitq_manifest.json`.
struct Manifest {
    folder: PathBuf,
    manifest_path: PathBuf,
    bytes: Vec<u8>,
    meta: Json,
    snapshot: String,
    raw_records: BTreeMap<String, Json>,
    shard_infos: Vec<ShardInfo>,
}

/// Shards and tensor layout opened from a parsed manifest.
struct Layout {
    tensors: BTreeMap<String, TensorRecord>,
    shards: Vec<Shard>,
    part_locs: BTreeMap<String, BTreeMap<String, PartLoc>>,
}

/// Manifest file name inside a FITQ 2.0 folder.
pub const MANIFEST_NAME: &str = "fitq_manifest.json";
/// 256-byte zero-copy alignment of the shard data buffer.
pub const ALIGN: usize = 256;
/// 16 KiB multiple of every shard file size.
pub const SHARD_ALIGN: usize = 16384;
const PAD_PREFIX: &str = "__fitq_pad_";
const SHARD_PAD: &str = "__fitq_shard_pad";
const ALIGNED_SUFFIXES: [&str; 4] = [".streams", ".q", ".s_row", ".scales"];
const COMMON_KEYS: [&str; 5] = ["kind", "layer", "role", "shape", "parts"];

/// The six orthogonal FITQ 2.0 storage kinds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Exact,
    Signs,
}

impl Kind {
    pub fn from_name(s: &str) -> Option<Kind> {
        Some(match s {
            "packed" => Kind::Packed,
            "plain8" => Kind::Plain8,
            "int8row" => Kind::Int8Row,
            "packedrow" => Kind::PackedRow,
            "exact" => Kind::Exact,
            "signs" => Kind::Signs,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Packed => "packed",
            Kind::Plain8 => "plain8",
            Kind::Int8Row => "int8row",
            Kind::PackedRow => "packedrow",
            Kind::Exact => "exact",
            Kind::Signs => "signs",
        }
    }
}

fn kind_extra_keys(kind: Kind) -> &'static [&'static str] {
    match kind {
        Kind::Packed => &["code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"],
        Kind::Plain8 => &["rot_in", "rot_out", "sign_in"],
        Kind::Int8Row => &[],
        Kind::PackedRow => &["code", "effort", "unit"],
        Kind::Exact => &["dtype"],
        Kind::Signs => &["n", "block"],
    }
}

/// Typed view of one manifest tensor record.
#[derive(Clone, Debug)]
pub struct TensorRecord {
    pub name: String,
    pub kind: Kind,
    pub layer: i64,
    pub role: String,
    pub shape: Vec<usize>,
    pub shard: usize,
    pub parts: BTreeMap<String, String>,
    pub code: Option<Code>,
    pub effort: Option<String>,
    /// Stored FP32 `unit` as a float (exact value of the JSON real).
    pub unit: Option<f32>,
    /// Stored `unit` as FP64 (used by the FP64 epilogue, like the reference).
    pub unit_f64: Option<f64>,
    pub rot_in: usize,
    pub rot_out: usize,
    pub sign_in: Option<String>,
    pub dtype: Option<DType>,
    pub n: usize,
    pub block: usize,
}

impl TensorRecord {
    pub fn is_matrix(&self) -> bool {
        matches!(self.kind, Kind::Packed | Kind::Plain8)
    }

    pub fn is_table(&self) -> bool {
        matches!(self.kind, Kind::Int8Row | Kind::PackedRow)
    }
}

/// One verified `meta.shards` entry.
#[derive(Clone, Debug)]
pub struct ShardInfo {
    pub file: String,
    pub bytes: usize,
    pub data_offset: usize,
    pub sha256: String,
    pub group: Option<String>,
}

/// One verified `meta.source_files` entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFile {
    pub bytes: u64,
    pub sha256: String,
}

// ---- zero-copy shard mapping ----

#[cfg(unix)]
mod sys {
    use core::ffi::c_void;
    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
            -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    pub const PROT_READ: i32 = 1;
    pub const MAP_PRIVATE: i32 = 2;
    pub fn map_read_only(fd: i32, len: usize) -> Option<*const u8> {
        if len == 0 {
            return None;
        }
        let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
        if p == usize::MAX as *mut c_void || p.is_null() {
            None
        } else {
            Some(p as *const u8)
        }
    }
    pub fn unmap(ptr: *const u8, len: usize) {
        unsafe {
            munmap(ptr as *mut c_void, len);
        }
    }
}

#[cfg(unix)]
struct Mapped {
    ptr: *const u8,
    len: usize,
}

#[cfg(unix)]
unsafe impl Send for Mapped {}
#[cfg(unix)]
unsafe impl Sync for Mapped {}

#[cfg(unix)]
impl Mapped {
    fn open(path: &Path) -> Result<Mapped, Error> {
        use std::os::unix::io::AsRawFd;
        let f = fs::File::open(path)?;
        let len = f.metadata()?.len() as usize;
        match sys::map_read_only(f.as_raw_fd(), len) {
            Some(ptr) => Ok(Mapped { ptr, len }),
            None => Err(Error::io(format!("mmap failed for {}", path.display()))),
        }
    }

    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

#[cfg(unix)]
impl Drop for Mapped {
    fn drop(&mut self) {
        if self.len > 0 {
            sys::unmap(self.ptr, self.len);
        }
    }
}

#[cfg(not(unix))]
struct Mapped {
    data: Vec<u8>,
}

#[cfg(not(unix))]
impl Mapped {
    fn open(path: &Path) -> Result<Mapped, Error> {
        Ok(Mapped {
            data: fs::read(path)?,
        })
    }

    fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

// ---- shard header ----

#[derive(Clone, Debug)]
struct StEntry {
    dtype: DType,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct Shard {
    info: ShardInfo,
    map: Mapped,
    st: BTreeMap<String, StEntry>,
}

#[derive(Clone, Copy, Debug)]
struct PartLoc {
    shard: usize,
    off: usize,
    len: usize,
}

/// Fully decoded tensor: stored integers/codes, rotated-basis FP32 and
/// original-basis FP32 weights, all in row-major order.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub name: String,
    pub kind: Kind,
    pub shape: Vec<usize>,
    /// `U8` for `packed`/`plain8`/`int8row`/`packedrow` (unsigned code values or
    /// bytes), `SignBits` for `signs`, `Exact` raw bytes for `exact`.
    pub stored: Stored,
    pub rotated: Vec<f32>,
    pub orig: Vec<f32>,
}

/// Stored form of a decoded tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stored {
    U8(Vec<u8>),
    SignBits(Vec<u8>),
    Exact(Vec<u8>),
}

impl Stored {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Stored::U8(v) | Stored::SignBits(v) | Stored::Exact(v) => v,
        }
    }
}

/// An opened, fully verified FITQ 2.0 checkpoint (folder or manifest file).
pub struct FitqFile {
    folder: PathBuf,
    manifest_path: PathBuf,
    manifest_bytes: Vec<u8>,
    meta: Json,
    /// `meta.snapshot` (`"2.0"` or `"2.0-dev"`).
    pub snapshot: String,
    /// Layout-invariant `meta.weights_sha256`, recomputed and verified on open.
    pub weights_sha256: String,
    /// Typed tensor records, sorted by name.
    pub tensors: BTreeMap<String, TensorRecord>,
    shards: Vec<Shard>,
    part_locs: BTreeMap<String, BTreeMap<String, PartLoc>>,
    source_files: BTreeMap<String, SourceFile>,
}

fn prod(shape: &[usize]) -> Option<usize> {
    let mut p: usize = 1;
    for &s in shape {
        p = p.checked_mul(s)?;
    }
    Some(p)
}

fn is_pow2(x: i64) -> bool {
    x >= 1 && (x & (x - 1)) == 0
}

fn is_pad_name(name: &str) -> bool {
    name == SHARD_PAD || name.starts_with(PAD_PREFIX)
}

fn index_name_for_shards(first_file: &str) -> String {
    if let Some(stem) = first_file.strip_suffix(".safetensors") {
        let b = stem.as_bytes();
        if b.len() > 15 {
            let tail = &b[b.len() - 15..];
            // "-ddddd-of-ddddd"
            if tail[0] == b'-'
                && tail[1..6].iter().all(|c| c.is_ascii_digit())
                && &tail[6..10] == b"-of-"
                && tail[10..15].iter().all(|c| c.is_ascii_digit())
            {
                return format!("{}.safetensors.index.json", &stem[..stem.len() - 15]);
            }
        }
        return format!("{}.safetensors.index.json", stem);
    }
    "model.safetensors.index.json".to_string()
}

fn obj<'a>(v: &'a Json, field: &str) -> Result<&'a [(String, Json)], Error> {
    v.as_obj()
        .ok_or_else(|| Error::Refused(format!("{}: not an object", field)))
}

mod access;
mod decoding;
mod layout;
mod open;
mod record;
mod verify;
mod shards;
mod validate;
mod weights;

pub use validate::sha256_file;
pub use weights::{logical_weights_sha256, weights_preimage};
