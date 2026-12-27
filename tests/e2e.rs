// SPDX-License-Identifier: Apache-2.0

//! End-to-end conformance on `vectors_v2/e2e_256x512/`: all 15 codes as
//! 256x512 matrices with real 128x128 input/output Hadamard rotations and
//! block-128 dynamic INT8 activations, checked against `e2e_expected.json`
//! and `e2e_reference.npz` (`fitq-e2e-golden/1`).

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::*;
use fitq_rs::codes::{code_spec, Code};
use fitq_rs::decode::{
    a8_quantize_block128, block_dot_s8_from_u8, block_dot_s8_xor, block_dot_u8,
    factored_centre_epilogue, matmul_f64_to_f32, unrotate_output,
};
use fitq_rs::fp::read_f32_le;
use fitq_rs::hadamard::fwht_rows_f64;
use fitq_rs::json;
use fitq_rs::{FitqFile, Stored};

fn e2e_dir() -> PathBuf {
    common::vectors_dir().join("e2e_256x512")
}

const CODES: [Code; 15] = [
    Code::Fq0p5,
    Code::Fq0p75,
    Code::Fq1,
    Code::Fq1p25,
    Code::Fq1p5,
    Code::Fq1p75,
    Code::Fq2,
    Code::Fq2p5,
    Code::Fq3,
    Code::Fq3p5,
    Code::Fq4,
    Code::Fq4p5,
    Code::Fq5,
    Code::Fq5p5,
    Code::Fq6,
];

struct Check {
    fields: usize,
    fails: Vec<String>,
}

impl Check {
    fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.fields += 1;
        if !ok {
            self.fails.push(what());
        }
    }
}

#[test]
fn e2e_256x512_all_15_codes() {
    let dir = e2e_dir();
    let exp = json::parse(&fs::read(dir.join("e2e_expected.json")).expect("e2e_expected.json")).unwrap();
    assert_eq!(exp.get("format").unwrap().as_str(), Some("fitq-e2e-golden/1"));
    let n = exp.get("shape").unwrap().as_arr().unwrap()[0].as_i64().unwrap() as usize;
    let k = exp.get("shape").unwrap().as_arr().unwrap()[1].as_i64().unwrap() as usize;
    let m = exp.get("batch").unwrap().as_i64().unwrap() as usize;
    let rot_in = exp.get("rot_in").unwrap().as_i64().unwrap() as usize;
    let rot_out = exp.get("rot_out").unwrap().as_i64().unwrap() as usize;
    let a8_block = exp.get("a8_block_size").unwrap().as_i64().unwrap() as usize;
    assert_eq!((n, k, m, rot_in, rot_out, a8_block), (256, 512, 4, 128, 128, 128));

    let npz_path = dir.join(exp.get("reference_npz").unwrap().as_str().unwrap());
    let npz: BTreeMap<String, Npy> = read_npz(&npz_path).into_iter().collect();

    let fq = match FitqFile::open(&dir) {
        Ok(f) => f,
        Err(e) => panic!("e2e_256x512 refused: {}", e),
    };

    let mut c = Check {
        fields: 0,
        fails: Vec::new(),
    };
    c.check(
        fq.weights_sha256 == exp.get("weights_sha256").unwrap().as_str().unwrap(),
        || "weights_sha256 mismatch".into(),
    );
    let npz_sha = sha256_file(&npz_path);
    c.check(
        npz_sha == exp.get("reference_npz_sha256").unwrap().as_str().unwrap(),
        || format!("reference_npz_sha256 {} mismatch", npz_sha),
    );

    // ---- input activation reference: X_rot, X_q, X_scale, X_block_sum ----
    let x = npz.get("X").expect("X").as_f32();
    let x_rot_ref = npz.get("X_rot").expect("X_rot").as_f32();
    assert_eq!(x.len(), m * k);
    let sig_in_name = exp.get("sign_in").unwrap().as_str().unwrap();
    let sig_in = fq.sign_bits_of(sig_in_name).expect("sign_in");
    let s_in: Vec<f64> = sig_in.iter().map(|&b| if b != 0 { -1.0 } else { 1.0 }).collect();
    let mut x_rot64 = vec![0f64; m * k];
    for mi in 0..m {
        for ki in 0..k {
            x_rot64[mi * k + ki] = (x[mi * k + ki] as f64) * s_in[ki];
        }
    }
    fwht_rows_f64(&mut x_rot64, m, k, rot_in);
    let x_rot: Vec<f32> = x_rot64.iter().map(|&v| v as f32).collect();
    let x_rot_exact = x_rot.iter().zip(&x_rot_ref).all(|(a, b)| a.to_bits() == b.to_bits());
    c.check(x_rot_exact, || "X_rot is not bit-identical to the reference".into());
    let (ok, mg) = rowwise_ok(&x_rot, &x_rot_ref, m, k);
    c.check(ok, || format!("X_rot rowwise margin {}", mg));

    let a8 = a8_quantize_block128(&x_rot, m, k, a8_block).expect("A8");
    let x_q_ref = npz.get("X_q").expect("X_q").as_i8();
    let x_scale_ref = npz.get("X_scale").expect("X_scale").as_f32();
    let x_bsum_ref = npz.get("X_block_sum").expect("X_block_sum").as_i32();
    let q_ok = a8.q == x_q_ref;
    c.check(q_ok, || "X_q differs from the reference".into());
    let scale_ok = a8
        .scale
        .iter()
        .zip(&x_scale_ref)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    c.check(scale_ok, || "X_scale differs from the reference".into());
    let bsum_ok = a8.block_sum == x_bsum_ref;
    c.check(bsum_ok, || "X_block_sum differs from the reference".into());

    let nb = k / a8_block;
    let mut codes_checked = 0usize;
    let mut y_a8_bit_exact = 0usize;
    let mut y_fp32_bit_exact = 0usize;
    let mut dot_s8_checked = 0usize;

    for code in CODES {
        let spec = code_spec(code);
        let code_meta = exp
            .get("codes")
            .and_then(|cs| cs.get(spec.name))
            .unwrap_or_else(|| panic!("missing code {} in e2e_expected.json", spec.name));
        let tname = code_meta.get("tensor").unwrap().as_str().unwrap();
        let tr = fq.tensor(tname).unwrap_or_else(|| panic!("missing tensor {}", tname));
        assert_eq!(tr.code, Some(code));
        assert_eq!(tr.shape, vec![n, k]);
        assert_eq!(tr.rot_in, rot_in);
        assert_eq!(tr.rot_out, rot_out);

        let dec = fq.decode(tname).unwrap_or_else(|e| panic!("decode {}: {}", tname, e));
        let q_ref_meta = code_meta;
        // centre / bits / signed-i8 flags as written in the golden file
        let centre_f64 = q_ref_meta.get("centre").unwrap().as_f64().unwrap();
        c.check(centre_f64 == spec.centre as f64, || {
            format!("{}: centre {} != {}", spec.name, centre_f64, spec.centre)
        });
        c.check(
            q_ref_meta.get("signed_i8_xor").unwrap().as_bool() == Some(spec.needs_signed_i8_xor()),
            || format!("{}: signed_i8_xor flag mismatch", spec.name),
        );
        let unit_f64 = tr.unit_f64.unwrap();

        let q: Vec<u8> = match &dec.stored {
            Stored::U8(v) => v.clone(),
            other => panic!("{}: unexpected stored form {:?}", tname, other),
        };
        assert_eq!(q.len(), n * k);
        let s_row = read_f32_le(fq.part(tname, "s_row").unwrap());
        let sig_out = fitq_rs::fp::sign_bits(fq.part(tname, "out_signs").unwrap(), n);

        // integer block dot sums
        let dot_u8 = block_dot_u8(&a8.q, &q, m, n, k, a8_block);
        let ref_dot = npz
            .get(&format!("dot_u8__{}", spec.name))
            .unwrap_or_else(|| panic!("npz missing dot_u8__{}", spec.name))
            .as_i32();
        c.check(dot_u8 == ref_dot, || format!("{}: dot_u8 mismatch", spec.name));
        let dot_sha = sha256_i32(&dot_u8);
        c.check(
            dot_sha == q_ref_meta.get("dot_u8_sha256").unwrap().as_str().unwrap(),
            || format!("{}: dot_u8_sha256 {} mismatch", spec.name, dot_sha),
        );

        if spec.needs_signed_i8_xor() {
            let dot_s8 = block_dot_s8_xor(&a8.q, &q, m, n, k, a8_block);
            let ref_s8 = npz
                .get(&format!("dot_s8__{}", spec.name))
                .unwrap_or_else(|| panic!("npz missing dot_s8__{}", spec.name))
                .as_i32();
            c.check(dot_s8 == ref_s8, || {
                format!("{}: dot_s8 mismatch", spec.name)
            });
            let identity = block_dot_s8_from_u8(&dot_u8, &a8.block_sum, m, nb);
            c.check(dot_s8 == identity, || {
                format!("{}: signed-i8 XOR identity failed", spec.name)
            });
            dot_s8_checked += 1;
        }

        // factored-centre epilogue and output unrotation
        let y_rot_a8 = factored_centre_epilogue(
            &dot_u8,
            &a8.scale,
            &a8.block_sum,
            &s_row,
            unit_f64,
            centre_f64,
            m,
            n,
            nb,
        );
        let ref_y_rot = npz
            .get(&format!("y_rot_a8__{}", spec.name))
            .unwrap()
            .as_f32();
        let (ok, mg) = rowwise_ok(&y_rot_a8, &ref_y_rot, m, n);
        c.check(ok, || format!("{}: y_rot_a8 rowwise margin {}", spec.name, mg));

        let y_a8 = unrotate_output(&y_rot_a8, m, n, rot_out, Some(&sig_out));
        let ref_y_a8 = npz.get(&format!("y_a8__{}", spec.name)).unwrap().as_f32();
        let (ok, mg) = rowwise_ok(&y_a8, &ref_y_a8, m, n);
        c.check(ok, || format!("{}: y_a8 rowwise margin {}", spec.name, mg));
        let y_a8_sha = sha256_f32(&y_a8);
        if y_a8_sha == q_ref_meta.get("y_a8_sha256").unwrap().as_str().unwrap() {
            y_a8_bit_exact += 1;
        }

        let y_fp32 = matmul_f64_to_f32(&x, &dec.orig, m, n, k);
        let ref_y_fp32 = npz.get(&format!("y_fp32__{}", spec.name)).unwrap().as_f32();
        let (ok, mg) = rowwise_ok(&y_fp32, &ref_y_fp32, m, n);
        c.check(ok, || format!("{}: y_fp32 rowwise margin {}", spec.name, mg));
        let y_fp32_sha = sha256_f32(&y_fp32);
        if y_fp32_sha == q_ref_meta.get("y_fp32_sha256").unwrap().as_str().unwrap() {
            y_fp32_bit_exact += 1;
        }

        // A8 vs FP32 relative L2 error must stay below 5% (golden rule).
        let mut num = 0f64;
        let mut den = 0f64;
        for i in 0..m * n {
            let d = y_a8[i] as f64 - y_fp32[i] as f64;
            num += d * d;
            let r = y_fp32[i] as f64;
            den += r * r;
        }
        let rel_err = num.sqrt() / 1e-12f64.max(den.sqrt());
        c.check(rel_err.is_finite() && rel_err < 0.05, || {
            format!("{}: A8 vs FP32 relative L2 error too large ({})", spec.name, rel_err)
        });
        codes_checked += 1;
    }

    println!(
        "e2e_256x512: {}/15 codes checked ({}x{}, rot_in={}, rot_out={}, A8 block={}); \
         X_q/X_scale/X_block_sum exact; dot_u8 15/15 exact; dot_s8 {}/3 exact; \
         y_a8 bit-exact {}/15; y_fp32 bit-exact {}/15 (rowwise margin allowed); \
         {} field checks, {} failures",
        codes_checked,
        n,
        k,
        rot_in,
        rot_out,
        a8_block,
        dot_s8_checked,
        y_a8_bit_exact,
        y_fp32_bit_exact,
        c.fields,
        c.fails.len()
    );
    assert!(c.fails.is_empty(), "failures:\n{}", c.fails.join("\n"));
    assert_eq!(codes_checked, 15);
}

fn sha256_file(path: &Path) -> String {
    sha256_bytes(&fs::read(path).unwrap())
}
