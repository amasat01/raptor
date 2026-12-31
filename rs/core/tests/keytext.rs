//! The key text of a value (the key text rule in docs/content/concepts.md) against an independent reference: the text Python's `repr` gives the same
//! value. Oracle: `tests/data/keytext.txt`, frozen; its header says how it was recorded. Strings are compared under the Unicode
//! table the core pins (17.0.0), which the recording interpreter shares.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use rcore::keytext::{float_repr, py_str, text, V};

const DATA: &str = include_str!("data/keytext.txt");

/// The recorded rows of one kind: (field one, field two).
fn rows(kind: &str) -> Vec<(&'static str, &'static str)> {
    DATA.lines()
        .filter_map(|l| l.strip_prefix(kind)?.strip_prefix('\t'))
        .map(|rest| rest.split_once('\t').unwrap())
        .collect()
}

#[test]
fn every_recorded_float_reads_as_python_repr_does() {
    let rows = rows("F");
    assert!(rows.len() >= 5000, "{} floats", rows.len());
    for (bits, want) in rows {
        let x = f64::from_bits(u64::from_str_radix(bits, 16).unwrap());
        assert_eq!(float_repr(x), want, "bits {bits}");
        assert_eq!(text(&V::Float(x)), want, "bits {bits}");
    }
}

#[test]
fn the_recording_spans_the_float_classes() {
    let rows = rows("F");
    let has = |want: &str| rows.iter().any(|(_, t)| *t == want);
    for want in [
        "0.0",
        "-0.0",
        "inf",
        "-inf",
        "nan",
        "5e-324",
        "1.7976931348623157e+308",
        "9007199254740992.0",
        "1e+16",
        "0.0001",
        "1e-05",
    ] {
        assert!(has(want), "the recording lacks {want}");
    }
    let sub = rows
        .iter()
        .filter(|(b, _)| u64::from_str_radix(b, 16).unwrap() & 0x7ff0_0000_0000_0000 == 0)
        .count();
    assert!(sub >= 1000, "{sub} subnormals and zeros");
    let nans = rows.iter().filter(|(_, t)| *t == "nan").count();
    assert!(nans >= 4, "{nans} NaN payloads");
}

#[test]
fn every_recorded_integer_is_written_in_decimal() {
    let rows = rows("I");
    assert!(rows.len() >= 15);
    for (dec, want) in rows {
        assert_eq!(text(&V::Int(dec.parse().unwrap())), want);
    }
}

#[test]
fn every_recorded_string_is_quoted_and_escaped_as_python_does() {
    let rows = rows("S");
    assert!(rows.len() >= 2000, "{} strings", rows.len());
    for (cps, want) in rows {
        let s: String = cps
            .split(',')
            .filter(|c| !c.is_empty())
            .map(|c| char::from_u32(u32::from_str_radix(c, 16).unwrap()).unwrap())
            .collect();
        assert_eq!(py_str(&s), want, "code points {cps}");
        assert_eq!(text(&V::Str(s)), want, "code points {cps}");
    }
}

#[test]
fn tuples_lists_booleans_and_none_follow_python_repr() {
    let t = |v: V| text(&v);
    assert_eq!(t(V::None), "None");
    assert_eq!(t(V::Bool(true)), "True");
    assert_eq!(t(V::Tuple(vec![])), "()");
    assert_eq!(t(V::Tuple(vec![V::Int(1)])), "(1,)");
    assert_eq!(t(V::Tuple(vec![V::Int(1), V::Int(2)])), "(1, 2)");
    assert_eq!(t(V::Tuple(vec![V::Tuple(vec![])])), "((),)");
    assert_eq!(t(V::List(vec![])), "[]");
    assert_eq!(t(V::List(vec![V::Int(1)])), "[1]");
    let mixed = V::Tuple(vec![
        V::Int(1),
        V::Str("a".into()),
        V::None,
        V::Float(2.5),
        V::Tuple(vec![V::Bool(true)]),
    ]);
    assert_eq!(t(mixed), "(1, 'a', None, 2.5, (True,))");
    let pairs = V::List(vec![
        V::Tuple(vec![V::Int(1), V::Str("x".into())]),
        V::Tuple(vec![V::Int(2), V::Str("y".into())]),
    ]);
    assert_eq!(t(pairs), "[(1, 'x'), (2, 'y')]");
    assert_eq!(
        t(V::Tuple(vec![
            V::Float(0.0),
            V::Float(-0.0),
            V::Float(1e-7)
        ])),
        "(0.0, -0.0, 1e-07)"
    );
}
