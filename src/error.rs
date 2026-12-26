// SPDX-License-Identifier: Apache-2.0

//! Error type shared by the container reader and the decoders.

use alloc::string::{String, ToString};
use core::fmt;

/// Anything that can go wrong while opening or decoding a FITQ 2.0 checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A checkpoint breaks a normative FITQ 2.0 rule. The text names the field.
    Refused(String),
    /// A decoding request does not match the manifest (unknown tensor, bad size).
    Format(String),
    /// The file system, a hash mismatch, or malformed JSON. Only under `std`.
    Io(String),
}

impl Error {
    pub fn refused(field: &str, why: impl AsRef<str>) -> Error {
        Error::Refused(alloc::format!("{}: {}", field, why.as_ref()))
    }

    pub fn format(why: impl AsRef<str>) -> Error {
        Error::Format(why.as_ref().to_string())
    }

    pub fn io(why: impl AsRef<str>) -> Error {
        Error::Io(why.as_ref().to_string())
    }

    /// The message without the variant prefix.
    pub fn message(&self) -> &str {
        match self {
            Error::Refused(s) | Error::Format(s) | Error::Io(s) => s,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Refused(s) => write!(f, "refused: {}", s),
            Error::Format(s) => write!(f, "format: {}", s),
            Error::Io(s) => write!(f, "io: {}", s),
        }
    }
}

impl core::error::Error for Error {}

#[cfg(feature = "std")]
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e.to_string())
    }
}
