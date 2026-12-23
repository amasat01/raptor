//! The 64-bit integers of the type rules: the unsigned 64-bit plane dtype `uint64` computes only with itself, and a cast
//! reaches it and the 64-bit index dtype `i64`. Oracle: the integer table's rows (a plane row never mixes without a cast)
//! and the cast rule (a rank-0 number of any dtype but bool converts to every target).
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use raptor_ir::record::Fault;
use raptor_ir::typing::{compute, TT};
use raptor_ir::value::Val;

/// A rank-0 type of `dtype`.
fn scalar(dtype: &str) -> TT {
    TT {
        shape: vec![],
        dtype: dtype.into(),
        tag: None,
    }
}

/// The refusal text of a fault.
fn refusal(f: Fault) -> String {
    match f {
        Fault::Refused(m) | Fault::BadArg(m) => m,
        _ => "absent or truncated".into(),
    }
}

/// The refusal of a type rule that was expected to refuse.
fn refused(typed: Result<TT, Fault>) -> String {
    match typed {
        Ok(t) => panic!("typed as {} where a refusal was expected", t.dtype),
        Err(f) => refusal(f),
    }
}

/// The dtype a cast of a rank-0 `from` to `target` gives, or its refusal.
fn cast(from: &str, target: &str) -> Result<String, String> {
    compute("cast", &[scalar(from)], &Val::Str(target.into()))
        .map(|t| t.dtype)
        .map_err(refusal)
}

#[test]
fn a_cast_to_i64_takes_every_rank_0_number_and_refuses_a_bool() {
    for from in ["f64", "f32", "i32", "i64", "int32", "uint32", "uint64"] {
        assert_eq!(cast(from, "i64").as_deref(), Ok("i64"), "{from}");
    }
    let bool_refused = cast("bool", "i64").unwrap_err();
    assert!(
        bool_refused.contains("a bool is not a number"),
        "{bool_refused}"
    );
    let vector = refused(compute(
        "cast",
        &[TT {
            shape: vec![3],
            dtype: "f64".into(),
            tag: None,
        }],
        &Val::Str("i64".into()),
    ));
    assert!(vector.contains("converts a rank-0 number"), "{vector}");
}

#[test]
fn a_cast_reaches_the_uint64_plane_and_still_refuses_an_unknown_target() {
    for from in ["f64", "i32", "i64", "uint32"] {
        assert_eq!(cast(from, "uint64").as_deref(), Ok("uint64"), "{from}");
    }
    let unknown = cast("f64", "int64").unwrap_err();
    assert!(
        unknown.contains("('int32', 'uint32', 'uint64', 'i32', 'i64', 'f64')"),
        "{unknown}"
    );
}

#[test]
fn a_uint64_plane_value_computes_with_itself_in_the_ops_a_plane_allows() {
    let wide = [scalar("uint64"), scalar("uint64")];
    for kind in ["add", "mul", "min", "band", "shr", "floordiv"] {
        assert_eq!(
            compute(kind, &wide, &Val::None).unwrap().dtype,
            "uint64",
            "{kind}"
        );
    }
    assert_eq!(compute("eq", &wide, &Val::None).unwrap().dtype, "bool");
    let refusal = refused(compute("div", &wide, &Val::None));
    assert!(
        refusal.contains("not defined on an uint64 value"),
        "{refusal}"
    );
}

#[test]
fn a_uint32_and_a_uint64_operand_pair_is_refused_by_name_without_a_cast() {
    for kind in ["add", "min", "eq", "band"] {
        for pair in [["uint32", "uint64"], ["uint64", "uint32"]] {
            let refusal = refused(compute(
                kind,
                &[scalar(pair[0]), scalar(pair[1])],
                &Val::None,
            ));
            assert!(
                refusal.contains("[mixed scalar types]")
                    && refusal.contains("uint32")
                    && refusal.contains("uint64"),
                "{kind} {pair:?}: {refusal}"
            );
        }
    }
}

#[test]
fn a_uint64_plane_value_meets_the_sample_index_only_through_a_cast() {
    for index in ["i32", "i64"] {
        let refusal = refused(compute(
            "eq",
            &[scalar("uint64"), scalar(index)],
            &Val::None,
        ));
        assert!(
            refusal.contains("[mixed scalar types]"),
            "{index}: {refusal}"
        );
    }
    let sample = cast("i64", "uint64").unwrap();
    assert_eq!(
        compute("eq", &[scalar(&sample), scalar("uint64")], &Val::None)
            .unwrap()
            .dtype,
        "bool"
    );
}
