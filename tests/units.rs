// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the zero-dependency pieces: code table invariants, ring
//! layout and pad-bit rules, SHA-256, canonical JSON, FP conversions, the
//! block-128 A8 quantizer, and the software `sqrt` fallback.

use fitq_rs::codes::{code_spec, Code, ALL_CODES};
use fitq_rs::decode::{a8_quantize_block128, q_to_weight_value};
use fitq_rs::fp::{bf16_to_f32, f16_to_f32, f8_e4m3_to_f32, f8_e5m2_to_f32};
use fitq_rs::json::{canonical, parse, Json};
use fitq_rs::math::{round_ties_even_f32, sqrt_f64_soft};
use fitq_rs::sha256::Sha256;

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        Sha256::digest(b"").iter().map(|b| format!("{:02x}", b)).collect::<String>(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        Sha256::digest(b"abc").iter().map(|b| format!("{:02x}", b)).collect::<String>(),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        Sha256::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect::<String>(),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    // Incremental updates equal a one-shot hash across block boundaries.
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 31 + 7) as u8).collect();
    let one = Sha256::digest(&data);
    let mut h = Sha256::new();
    for chunk in data.chunks(7) {
        h.update(chunk);
    }
    assert_eq!(one, h.finalize());
    // 55/56/64-byte padding edge cases.
    for n in [54usize, 55, 56, 57, 63, 64, 65, 119, 120, 128] {
        let d = vec![0xA5u8; n];
        let mut h = Sha256::new();
        for b in &d {
            h.update(&[*b]);
        }
        assert_eq!(h.finalize(), Sha256::digest(&d), "len {}", n);
    }
}

#[test]
fn code_table_invariants() {
    assert_eq!(ALL_CODES.len(), 15);
    for code in ALL_CODES {
        let s = code_spec(code);
        assert_eq!(Code::from_name(s.name), Some(code));
        // Full 256-value ring word count equals W.
        let ns = 256 / s.v;
        let (wc, wf) = s.ring_words(ns);
        assert_eq!(wc + wf, s.words, "{}: W mismatch", s.name);
        assert_eq!(ns % 4, 0, "{}: ns must be a multiple of 4", s.name);
        assert!(ns * s.ks_c >= s.l, "{}: coarse bits < L", s.name);
        assert!(s.q_max() <= 240, "{}: q range exceeds 240", s.name);
        assert!(s.centre.fract() == 0.0 || s.centre.fract() == 0.5, "{}", s.name);
        assert_eq!(s.bpw, s.ks() as f32 / s.v as f32, "{}: bits/weight", s.name);
        // Default unit is a positive finite fp32.
        let u = f32::from_bits(s.default_unit_bits);
        assert!(u.is_finite() && u > 0.0, "{}", s.name);
        // Full ring pad bits of all-zero words are valid.
        assert!(s.ring_pad_bits_zero(&vec![0u32; s.words], 256), "{}", s.name);
        // Row word counts: a full piece uses W words.
        assert_eq!(s.row_words(256), s.words, "{}", s.name);
        assert_eq!(s.row_words(512), 2 * s.words, "{}", s.name);
        let tail = s.row_words(96);
        let (twc, twf) = s.ring_words(96 / s.v);
        assert_eq!(tail, twc + twf, "{}", s.name);
    }
    // q ranges of the ladder (FORMAT.md section 2 table).
    let expect_qmax = |name: &str| -> u32 {
        Code::from_name(name).unwrap().spec().q_max()
    };
    assert_eq!(expect_qmax("fq0p5"), 3);
    assert_eq!(expect_qmax("fq0p75"), 2);
    assert_eq!(expect_qmax("fq1"), 15);
    assert_eq!(expect_qmax("fq1p25"), 30);
    assert_eq!(expect_qmax("fq1p5"), 30);
    assert_eq!(expect_qmax("fq1p75"), 30);
    assert_eq!(expect_qmax("fq2"), 45);
    assert_eq!(expect_qmax("fq2p5"), 45);
    assert_eq!(expect_qmax("fq3"), 38);
    assert_eq!(expect_qmax("fq3p5"), 42);
    assert_eq!(expect_qmax("fq4"), 57);
    assert_eq!(expect_qmax("fq4p5"), 57);
    assert_eq!(expect_qmax("fq5"), 229);
    assert_eq!(expect_qmax("fq5p5"), 195);
    assert_eq!(expect_qmax("fq6"), 240);
    let signed: Vec<&str> = ALL_CODES
        .iter()
        .filter(|c| c.spec().needs_signed_i8_xor())
        .map(|c| c.name())
        .collect();
    assert_eq!(signed, vec!["fq5", "fq5p5", "fq6"]);
}

#[test]
fn ring_pad_bits_are_enforced() {
    // Ring lengths must be multiples of 32 values; for fq3p5 a 32-value tail
    // ring has ns = 8 steps: 48 coarse bits in 2 words (16 pad bits) + 2 fine words.
    let s = code_spec(Code::Fq3p5);
    let (wc, wf) = s.ring_words(8);
    assert_eq!((wc, wf), (2, 2));
    let mut words = vec![0u32; wc + wf];
    assert!(s.ring_pad_bits_zero(&words, 32));
    assert!(s.decode_ring(&words, 32, &mut [0u8; 32]).is_ok());
    words[1] = 1 << 15; // a coarse pad bit inside word W_c - 1
    assert!(!s.ring_pad_bits_zero(&words, 32));
    assert!(s.decode_ring(&words, 32, &mut [0u8; 32]).is_err());

    // Wrong ring sizes.
    assert!(!s.ring_pad_bits_zero(&[0u32; 4], 0));
    assert!(!s.ring_pad_bits_zero(&[0u32; 4], 15));
    assert!(!s.ring_pad_bits_zero(&[0u32; 3], 32));
    assert!(!s.ring_pad_bits_zero(&[0u32; 5], 32));
    assert!(!s.ring_pad_bits_zero(&[0u32; 4], 264));

    // V=16 codes require nvals to be a multiple of 64 (ns a multiple of 4).
    let v16 = code_spec(Code::Fq0p5);
    assert!(v16.ring_pad_bits_zero(&vec![0u32; 4], 256));
    assert!(v16.ring_pad_bits_zero(&vec![0u32; 1], 64));
    assert!(!v16.ring_pad_bits_zero(&vec![0u32; 2], 32));
    assert!(!v16.ring_pad_bits_zero(&vec![0u32; 3], 96));

    // f_bits=3 tail ring of 32 values: ns = 8 steps -> 2 coarse + 3 fine words.
    let fq5 = code_spec(Code::Fq5);
    let (wc, wf) = fq5.ring_words(8);
    assert_eq!((wc, wf), (2, 3));
    assert!(fq5.ring_pad_bits_zero(&vec![0u32; wc + wf], 32));
    assert!(fq5.decode_ring(&vec![0u32; wc + wf], 32, &mut [0u8; 32]).is_ok());
    assert!(fq5.decode_ring(&vec![0u32; wc + wf - 1], 32, &mut [0u8; 32]).is_err());
}

#[test]
fn fp_conversions() {
    assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
    assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0x0400), 2f32.powi(-14));
    assert_eq!(f16_to_f32(0x3555), 0.33325195f32);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
    assert!(f16_to_f32(0x7E00).is_nan());

    assert_eq!(bf16_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_to_f32(0xC020), -2.5);
    assert_eq!(bf16_to_f32(0x0000), 0.0);

    // FP8 tables from the reference.
    assert_eq!(f8_e4m3_to_f32(0x00), 0.0);
    assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
    assert_eq!(f8_e4m3_to_f32(0x7E), 448.0);
    assert!(f8_e4m3_to_f32(0x7F).is_nan());
    assert!(f8_e4m3_to_f32(0xFF).is_nan());
    assert_eq!(f8_e4m3_to_f32(0x04), 4.0 * 2f32.powi(-9)); // subnormal: m * 2^(1-7-3)
    assert_eq!(f8_e4m3_to_f32(0x04), 2f32.powi(-7));
    assert_eq!(f8_e5m2_to_f32(0x3C), 1.0);
    assert_eq!(f8_e5m2_to_f32(0x7B), 57344.0);
    assert!(f8_e5m2_to_f32(0x7C).is_infinite());
    assert!(f8_e5m2_to_f32(0x7D).is_nan());
    assert_eq!(f8_e5m2_to_f32(0x01), 2f32.powi(-16));
}

#[test]
fn a8_block128_ties_and_floor() {
    // Ties-to-even: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2, -2.5 -> -2.
    let mut x = vec![0f32; 128];
    x[0] = 0.5;
    x[1] = 1.5;
    x[2] = 2.5;
    x[3] = -1.5;
    x[4] = -2.5;
    x[5] = 127.4;
    x[6] = -127.4;
    let a8 = a8_quantize_block128(&x, 1, 128, 128).unwrap();
    // amax = 127.4 -> s_inv = 127/127.4 = 0.99686; values 0.5 etc. scale below ties.
    assert_eq!(a8.scale.len(), 1);
    assert_eq!(a8.scale[0].to_bits(), (127.4f32 / 127.0f32).to_bits());
    assert_eq!(a8.q[5], 127);
    assert_eq!(a8.q[6], -127);
    assert_eq!(a8.block_sum[0], a8.q.iter().map(|&v| v as i32).sum::<i32>());

    // Exact ties: use amax = 2.5 -> s_inv = 127/2.5 = 50.8; pick x = 0.5/50.8? Not exact.
    // Use x = [2.0, 1.0, 0.5] with amax=2.0 -> s_inv=63.5: 2.0->127, 1.0->63.5 (tie -> 64),
    // 0.5->31.75 -> 32. And 0.25 -> 15.875 -> 16.
    let mut y = vec![0f32; 128];
    y[0] = 2.0;
    y[1] = 1.0;
    y[2] = 0.5;
    y[3] = -1.0;
    y[4] = -0.5;
    y[5] = -0.25;
    let a8 = a8_quantize_block128(&y, 1, 128, 128).unwrap();
    assert_eq!(&a8.q[..6], &[127, 64, 32, -64, -32, -16]);

    // Zero block: amax floor 1e-8, scale = 1e-8 / 127, all q = 0.
    let z = vec![0f32; 128];
    let a8 = a8_quantize_block128(&z, 1, 128, 128).unwrap();
    assert_eq!(a8.scale[0].to_bits(), (1e-8f32 / 127.0f32).to_bits());
    assert!(a8.q.iter().all(|&v| v == 0));
    assert_eq!(a8.block_sum[0], 0);

    // Two blocks per row, K = 256.
    let mut w = vec![0f32; 256];
    w[0] = 1.0;
    w[200] = -4.0;
    let a8 = a8_quantize_block128(&w, 1, 256, 128).unwrap();
    assert_eq!(a8.scale.len(), 2);
    assert_eq!(a8.q[0], 127);
    assert_eq!(a8.q[200], -127);
    assert_eq!(a8.q[1], 0);

    // Ties-to-even helper directly.
    assert_eq!(round_ties_even_f32(0.5), 0.0);
    assert_eq!(round_ties_even_f32(1.5), 2.0);
    assert_eq!(round_ties_even_f32(2.5), 2.0);
    assert_eq!(round_ties_even_f32(-1.5), -2.0);
    assert_eq!(round_ties_even_f32(-2.5), -2.0);
    assert_eq!(round_ties_even_f32(3.5), 4.0);
    assert_eq!(round_ties_even_f32(-0.5), 0.0);
    assert_eq!(round_ties_even_f32(8388608.0), 8388608.0);

    // Invalid K for the block size.
    assert!(a8_quantize_block128(&vec![0f32; 130], 1, 130, 128).is_err());
}

#[test]
fn dequantization_chain_is_fp32_ordered() {
    let spec = code_spec(Code::Fq4);
    let unit = f32::from_bits(spec.default_unit_bits);
    let s_row = 0.0625f32;
    for q in 0..=spec.q_max() as u8 {
        let got = q_to_weight_value(q, spec.centre, unit, s_row);
        let want = ((q as f32 - 28.5f32) * unit) * s_row;
        assert_eq!(got.to_bits(), want.to_bits());
    }
    assert_eq!(
        q_to_weight_value(0, spec.centre, unit, s_row),
        q_to_weight_value(0, spec.centre, unit, s_row)
    );
}

#[test]
fn json_parser_and_canonical_writer() {
    // Canonical escaping matches Python json.dumps(ensure_ascii=True).
    let v = parse(br#"{"b":[1,-2,null,true,false],"a":"x\"y\\z\n\u0001\u00e9\ud83d\ude00"}"#).unwrap();
    let c = canonical(&v).unwrap();
    assert_eq!(
        c,
        r#"{"a":"x\"y\\z\n\u0001\u00e9\ud83d\ude00","b":[1,-2,null,true,false]}"#
    );
    // Real numbers are refused by the canonical writer (v2 preimage has none).
    let err = canonical(&parse(b"1.5").unwrap()).unwrap_err();
    assert!(err.to_string().contains("floating-point"));

    // duplicate keys and non-JSON constants are rejected
    assert!(parse(br#"{"a":1,"a":2}"#).is_err());
    assert!(parse(b"NaN").is_err());
    assert!(parse(b"[Infinity]").is_err());
    // integers and reals stay distinct
    assert!(matches!(parse(b"2").unwrap(), Json::Int(2)));
    assert!(matches!(parse(b"2.0").unwrap(), Json::Real(x) if x == 2.0));
    assert!(matches!(parse(b"1e3").unwrap(), Json::Real(x) if x == 1000.0));
    // trailing garbage is rejected
    assert!(parse(b"{} x").is_err());
    // byte spans find the signature value
    let text: &[u8] = br#"{ "meta" : {"signature" : "abcdef", "x": 1}, "z": null }"#;
    let top = fitq_rs::json::object_spans(text, 0).unwrap();
    let (m0, _) = fitq_rs::json::span_of(&top, "meta").unwrap();
    let meta = fitq_rs::json::object_spans(text, m0).unwrap();
    let (s0, s1) = fitq_rs::json::span_of(&meta, "signature").unwrap();
    assert_eq!(&text[s0..s1], b"\"abcdef\"");
}

#[test]
fn soft_sqrt_matches_hardware() {
    // Normal values across the exponent range.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        state
    };
    for _ in 0..20_000 {
        let bits = (next() & 0x7FEF_FFFF_FFFF_FFFF) | 0x0100_0000_0000_0000; // positive finite normals
        let x = f64::from_bits(bits);
        assert!(!x.is_nan());
        assert_eq!(sqrt_f64_soft(x).to_bits(), x.sqrt().to_bits(), "sqrt({:e})", x);
    }
    for &x in &[
        1.0f64,
        2.0,
        128.0,
        256.0,
        0.5,
        f64::MAX,
        f64::MIN_POSITIVE,
        2f64.powi(-1074), // smallest subnormal
        2f64.powi(-1073),
        1e-310,
    ] {
        assert_eq!(sqrt_f64_soft(x).to_bits(), x.sqrt().to_bits(), "sqrt({:e})", x);
    }
    assert_eq!(sqrt_f64_soft(0.0).to_bits(), 0.0f64.to_bits());
    assert!(sqrt_f64_soft(f64::INFINITY).is_infinite());
    assert!(sqrt_f64_soft(f64::NAN).is_nan());
    assert!(sqrt_f64_soft(-1.0).is_nan());
}
