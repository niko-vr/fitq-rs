// SPDX-License-Identifier: Apache-2.0

//! Layout-invariant `weights_sha256` preimage and digest.

use super::*;

/// Layout-invariant, float-free `weights_sha256` (FORMAT.md section 1.2 item 11).
///
/// Copies `tensors` with `parts` and `shard` removed, replaces every numeric
/// `unit` with its 8-character lowercase big-endian IEEE-754 binary32 hex
/// string, serializes `{"tensor_sha256": ..., "tensors": ...}` as canonical
/// ASCII JSON and hashes it.
pub fn logical_weights_sha256(
    tensor_sha256: &Json,
    tensors: &BTreeMap<String, &Json>,
) -> Result<String, Error> {
    let preimage = weights_preimage(tensor_sha256, tensors)?;
    Ok(hex(&Sha256::digest(preimage.as_bytes())))
}

/// The exact canonical ASCII preimage that [`logical_weights_sha256`] hashes.
pub fn weights_preimage(
    tensor_sha256: &Json,
    tensors: &BTreeMap<String, &Json>,
) -> Result<String, Error> {
    let mut logical: Vec<(String, Json)> = Vec::with_capacity(tensors.len());
    for (name, rec) in tensors {
        let members = rec.as_obj().ok_or_else(|| {
            Error::refused("meta.weights_sha256", format!("tensor record {:?} is not an object", name))
        })?;
        let mut out: Vec<(String, Json)> = Vec::new();
        for (k, v) in members {
            if k == "parts" || k == "shard" {
                continue;
            }
            let val = if k == "unit" {
                match v {
                    Json::Real(fv) => {
                        if !fv.is_finite() {
                            return Err(Error::refused(
                                "meta.weights_sha256",
                                format!("non-finite unit: {:?}", v),
                            ));
                        }
                        Json::Str(format!("{:08x}", (*fv as f32).to_bits()))
                    }
                    Json::Int(iv) => Json::Str(format!("{:08x}", (*iv as f32).to_bits())),
                    _ => v.clone(),
                }
            } else {
                v.clone()
            };
            out.push((k.clone(), val));
        }
        logical.push((name.clone(), Json::Obj(out)));
    }
    let doc = Json::Obj(vec![
        ("tensor_sha256".to_string(), tensor_sha256.clone()),
        ("tensors".to_string(), Json::Obj(logical)),
    ]);
    json::canonical(&doc)
}

