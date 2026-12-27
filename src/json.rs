// SPDX-License-Identifier: Apache-2.0

//! Minimal, strict JSON parser and canonical ASCII serializer.
//!
//! Used for `fitq_manifest.json`, safetensors headers and `EXPECTED.json`.
//! Rules: duplicate object keys are rejected, `NaN`/`Infinity` are rejected,
//! numbers keep their exact source text so integers and reals stay distinct,
//! and non-ASCII characters are escaped as lowercase `\uXXXX`.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::error::Error;

/// A parsed JSON value. Object members keep their source order; lookups and
/// canonical output sort by key.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Real(v) => Some(*v),
            Json::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Sorted member keys when this value is an object.
    pub fn sorted_keys(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = match self {
            Json::Obj(o) => o.iter().map(|(k, _)| k.as_str()).collect(),
            _ => Vec::new(),
        };
        keys.sort_unstable();
        keys
    }
}

/// Parse a complete JSON document. Trailing non-whitespace is an error.
pub fn parse(bytes: &[u8]) -> Result<Json, Error> {
    let mut p = Parser { b: bytes, pos: 0 };
    p.skip_ws();
    let v = p.value(0)?;
    p.skip_ws();
    if p.pos != p.b.len() {
        return Err(Error::io(format!(
            "JSON: trailing bytes at offset {}",
            p.pos
        )));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    fn expect(&mut self, c: u8) -> Result<(), Error> {
        if self.peek() == Some(c) {
            self.pos += 1;
            Ok(())
        } else {
            Err(Error::io(format!(
                "JSON: expected '{}' at offset {}",
                c as char, self.pos
            )))
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, Error> {
        if depth > 64 {
            return Err(Error::io("JSON: nesting too deep"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            Some(b't') => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.object(depth),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => Err(Error::io(format!(
                "JSON: unexpected byte '{}' at offset {}",
                c as char, self.pos
            ))),
            None => Err(Error::io("JSON: unexpected end of input")),
        }
    }

    fn literal(&mut self, lit: &[u8]) -> Result<(), Error> {
        if self.b[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(Error::io(format!(
                "JSON: invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, Error> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(out));
                }
                _ => {
                    return Err(Error::io(format!(
                        "JSON: ',' or ']' expected at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, Error> {
        self.expect(b'{')?;
        let mut out: Vec<(String, Json)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(Error::io(format!(
                    "JSON: object key expected at offset {}",
                    self.pos
                )));
            }
            let key = self.string()?;
            if out.iter().any(|(k, _)| *k == key) {
                return Err(Error::io(format!("JSON: duplicate key {:?}", key)));
            }
            self.skip_ws();
            self.expect(b':')?;
            let val = self.value(depth + 1)?;
            out.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(out));
                }
                _ => {
                    return Err(Error::io(format!(
                        "JSON: ',' or '}}' expected at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn string(&mut self) -> Result<String, Error> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let c = self
                .peek()
                .ok_or_else(|| Error::io("JSON: unterminated string"))?;
            match c {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let e = self
                        .peek()
                        .ok_or_else(|| Error::io("JSON: unterminated escape"))?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let ch = if (0xD800..0xDC00).contains(&hi) {
                                if self.peek() != Some(b'\\') {
                                    return Err(Error::io("JSON: lone high surrogate"));
                                }
                                self.pos += 1;
                                if self.peek() != Some(b'u') {
                                    return Err(Error::io("JSON: lone high surrogate"));
                                }
                                self.pos += 1;
                                let lo = self.hex4()?;
                                if !(0xDC00..0xE000).contains(&lo) {
                                    return Err(Error::io("JSON: bad low surrogate"));
                                }
                                let cp =
                                    0x10000 + (((hi as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                char::from_u32(cp)
                                    .ok_or_else(|| Error::io("JSON: bad code point"))?
                            } else if (0xDC00..0xE000).contains(&hi) {
                                return Err(Error::io("JSON: lone low surrogate"));
                            } else {
                                char::from_u32(hi as u32)
                                    .ok_or_else(|| Error::io("JSON: bad code point"))?
                            };
                            out.push(ch);
                        }
                        _ => return Err(Error::io("JSON: invalid escape")),
                    }
                }
                c if c < 0x20 => return Err(Error::io("JSON: control byte in string")),
                c if c < 0x80 => {
                    out.push(c as char);
                    self.pos += 1;
                }
                _ => {
                    // Copy one UTF-8 sequence.
                    let rest = &self.b[self.pos..];
                    let len = utf8_len(rest[0]);
                    if len == 0 || rest.len() < len {
                        return Err(Error::io("JSON: invalid UTF-8 in string"));
                    }
                    let s = core::str::from_utf8(&rest[..len])
                        .map_err(|_| Error::io("JSON: invalid UTF-8 in string"))?;
                    out.push_str(s);
                    self.pos += len;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u16, Error> {
        if self.pos + 4 > self.b.len() {
            return Err(Error::io("JSON: short \\u escape"));
        }
        let mut v: u16 = 0;
        for i in 0..4 {
            let c = self.b[self.pos + i];
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => return Err(Error::io("JSON: bad \\u escape")),
            };
            v = (v << 4) | d as u16;
        }
        self.pos += 4;
        Ok(v)
    }

    fn number(&mut self) -> Result<Json, Error> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(c) if c.is_ascii_digit() => {
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(Error::io(format!("JSON: bad number at offset {}", start))),
        }
        let mut is_real = false;
        if self.peek() == Some(b'.') {
            is_real = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(Error::io(format!("JSON: bad number at offset {}", start)));
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            is_real = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(Error::io(format!("JSON: bad number at offset {}", start)));
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text = core::str::from_utf8(&self.b[start..self.pos])
            .map_err(|_| Error::io("JSON: bad number"))?;
        if is_real {
            let v: f64 = text
                .parse()
                .map_err(|_| Error::io(format!("JSON: bad number {:?}", text)))?;
            if !v.is_finite() {
                return Err(Error::io(format!("JSON: number out of range {:?}", text)));
            }
            Ok(Json::Real(v))
        } else {
            let v: i64 = text
                .parse()
                .map_err(|_| Error::io(format!("JSON: bad integer {:?}", text)))?;
            Ok(Json::Int(v))
        }
    }
}

fn utf8_len(b: u8) -> usize {
    match b {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

// ---- canonical ASCII JSON (weights_sha256 preimage) ----

/// Serialize a value as canonical ASCII JSON: object keys sorted by code point,
/// `,` and `:` separators with no whitespace, non-ASCII escaped as `\uXXXX`.
/// Real numbers are refused: standard v2 tensor records have none left once
/// `unit` is replaced by its IEEE-754 hex string.
pub fn canonical(v: &Json) -> Result<String, Error> {
    let mut out = String::new();
    write_canonical(v, &mut out)?;
    Ok(out)
}

fn write_canonical(v: &Json, out: &mut String) -> Result<(), Error> {
    match v {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Int(i) => out.push_str(&i.to_string()),
        Json::Real(_) => {
            return Err(Error::format(
                "canonical JSON: floating-point literal outside a record unit",
            ))
        }
        Json::Str(s) => write_escaped(s, out),
        Json::Arr(items) => {
            out.push('[');
            for (i, x) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out)?;
            }
            out.push(']');
        }
        Json::Obj(members) => {
            let mut sorted: Vec<&(String, Json)> = members.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            out.push('{');
            for (i, (k, x)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_escaped(k, out);
                out.push(':');
                write_canonical(x, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Write a JSON string with ASCII-only escaping (same output as Python
/// `json.dumps(..., ensure_ascii=True)`).
pub fn write_escaped(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{0009}' => out.push_str("\\t"),
            '\u{000A}' => out.push_str("\\n"),
            '\u{000C}' => out.push_str("\\f"),
            '\u{000D}' => out.push_str("\\r"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => {
                let cp = c as u32;
                if cp > 0xFFFF {
                    let v = cp - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xD800 | (v >> 10),
                        0xDC00 | (v & 0x3FF)
                    ));
                } else {
                    out.push_str(&format!("\\u{:04x}", cp));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Member name and byte span `(start, end)` of one JSON object member.
pub type MemberSpan = (String, (usize, usize));

/// Byte spans `(start, end)` of the member values of the JSON object whose
/// opening `{` is at `start` in `bytes`. Used to blank `meta.signature`
/// without re-encoding the manifest.
pub fn object_spans(bytes: &[u8], start: usize) -> Result<Vec<MemberSpan>, Error> {
    let mut p = Parser { b: bytes, pos: start };
    p.skip_ws();
    p.expect(b'{')?;
    let mut out = Vec::new();
    p.skip_ws();
    if p.peek() == Some(b'}') {
        return Ok(out);
    }
    loop {
        p.skip_ws();
        let key = p.string()?;
        p.skip_ws();
        p.expect(b':')?;
        p.skip_ws();
        let a = p.pos;
        let _ = p.value(0)?;
        let b = p.pos;
        out.push((key, (a, b)));
        p.skip_ws();
        match p.peek() {
            Some(b',') => p.pos += 1,
            Some(b'}') => return Ok(out),
            _ => return Err(Error::io("JSON: ',' or '}' expected")),
        }
    }
}

/// Find the byte span of a member value in an object given its member spans.
pub fn span_of(spans: &[MemberSpan], key: &str) -> Option<(usize, usize)> {
    spans
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, span)| *span)
}

/// True when `s` is 64 lowercase hexadecimal digits.
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// True when `s` matches `[A-Za-z0-9_.-]+`.
pub fn is_plain_filename(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

impl From<&str> for Json {
    fn from(s: &str) -> Json {
        Json::Str(s.to_owned())
    }
}
