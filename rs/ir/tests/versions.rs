//! A wing manifest and an IR dump state the IR contract they are written for, and a build reads only its own. Reference: the
//! core manifest's `contract`, 3, and the refusal texts written out below, which a reader of a refusal matches on.
use raptor_ir::door::{rx_ctx_free, rx_ctx_new, rx_last_error};
use raptor_ir::dump::{rx_dump, rx_load};
use raptor_ir::record::{Ctx, Fault};
use std::ffi::CStr;

/// A manifest of the wing `demo` with one kind, stating `head` before its kinds.
fn manifest(head: &str) -> String {
    format!(
        r#"{{"name":"demo",{head}"kinds":[{{"name":"demo.k","family":"expr","operands":{{"min":1,"max":1}},"result":["same_as",0]}}]}}"#
    )
}

/// The refusal of declaring `manifest`, or a mark that it was accepted.
fn declared(manifest: &str) -> String {
    match Ctx::new().unwrap().declare_dialect(manifest, "()") {
        Ok(()) => "accepted".into(),
        Err(Fault::Refused(why)) => why,
        Err(other) => panic!("not a refusal: {other:?}"),
    }
}

#[test]
fn the_core_contract_is_three() {
    assert_eq!(rcore::CONTRACT, 3);
}

#[test]
fn a_manifest_of_this_contract_is_declared() {
    assert_eq!(declared(&manifest(r#""contract":3,"#)), "accepted");
}

#[test]
fn a_manifest_of_contract_two_or_four_is_refused_naming_both_numbers() {
    for n in [2, 4] {
        assert_eq!(
            declared(&manifest(&format!(r#""contract":{n},"#))),
            format!("manifest 'demo': written for IR contract {n}, this build reads 3")
        );
    }
}

#[test]
fn a_manifest_without_a_contract_or_with_a_text_one_is_refused() {
    for head in ["", r#""contract":"3","#] {
        assert_eq!(
            declared(&manifest(head)),
            "manifest 'demo': `contract` is required, the IR contract it is written for (this build reads 3)"
        );
    }
}

#[test]
fn a_manifest_with_a_member_no_wing_manifest_states_is_refused_naming_it() {
    let why = declared(&manifest(r#""contract":3,"version":"0","#));
    assert!(
        why.starts_with(
            "manifest 'demo': unknown member 'version'; a wing manifest states family, name,"
        ),
        "{why}"
    );
}

/// The answer to loading the dump `text`: the error text, or a mark that it was loaded.
fn loaded(text: &str) -> String {
    let c = rx_ctx_new();
    let (mut roots, mut n) = ([0u32; 4], 0usize);
    // SAFETY: `c` is the live context just made; the text and the buffers outlive the call.
    let status = unsafe {
        rx_load(
            c,
            text.as_ptr().cast(),
            text.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &mut n,
        )
    };
    // SAFETY: the context is live; its error text is a NUL-terminated string it owns.
    let answer = if status == 0 {
        "loaded".into()
    } else {
        unsafe { CStr::from_ptr(rx_last_error(c)) }
            .to_string_lossy()
            .into_owned()
    };
    // SAFETY: `c` is the live context made above, freed once.
    unsafe { rx_ctx_free(c) };
    answer
}

/// The dump of one constant, as this build writes it.
fn written() -> String {
    let mut c = Ctx::new().unwrap();
    let k = c
        .make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
        .unwrap();
    let (mut buf, mut len) = (vec![0u8; 256], 0usize);
    // SAFETY: the context and the buffers outlive the call; the capacity is the buffer's length.
    let status = unsafe { rx_dump(&mut c, &k, 1, buf.as_mut_ptr().cast(), buf.len(), &mut len) };
    assert_eq!(status, 0);
    String::from_utf8(buf[..len].to_vec()).unwrap()
}

#[test]
fn a_dump_states_the_contract_of_this_build_in_its_header_and_loads() {
    let text = written();
    assert!(text.starts_with("raptor.ir.dump/3\n"), "{text}");
    assert_eq!(loaded(&text), "loaded");
}

#[test]
fn a_dump_of_contract_two_or_four_is_refused_naming_both_numbers() {
    let body = written();
    let nodes = body.split_once('\n').unwrap().1;
    for n in [2, 4] {
        let why = loaded(&format!("raptor.ir.dump/{n}\n{nodes}"));
        assert!(
            why.ends_with(&format!(
                "line 1: an IR dump of contract {n}; this build reads contract 3"
            )),
            "{why}"
        );
    }
}
