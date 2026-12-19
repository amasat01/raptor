//! Each form a header may hold is declared, and every other form is refused by name, never skipped.
use raptor_door_gen::declarations;

/// The declarations of one header text named t.h.
fn of(text: &str) -> Result<String, String> {
    declarations(&[("t.h", text)])
}

#[test]
fn a_prototype_of_pointers_and_fixed_width_integers_is_declared_with_its_comment() {
    let text = "typedef struct x_ctx x_ctx;\ntypedef uint32_t x_node;\n/* Reads it. */\nint x_read(const x_ctx* ctx, x_node loop, char out65[65], int64_t* n);\nvoid x_free(x_ctx* ctx);\nx_ctx* x_new(void);\n";
    let out = of(text).expect("declared");
    assert!(out.contains("    /// Reads it.\n    pub fn x_read(ctx: *const x_ctx, r#loop: x_node, out65: *mut c_char, n: *mut i64) -> c_int;"), "{out}");
    assert!(out.contains("pub fn x_free(ctx: *mut x_ctx);"), "{out}");
    assert!(out.contains("pub fn x_new() -> *mut x_ctx;"), "{out}");
    assert!(out.contains("pub type x_node = u32;"), "{out}");
}

#[test]
fn an_enum_and_a_struct_of_arrays_take_the_constants_declared_before_them() {
    let out = of(
        "enum { X_CAP = 4, X_LOW = -1 };\ntypedef struct { int kind; char text[X_CAP]; } x_part;\n",
    )
    .expect("declared");
    assert!(
        out.contains("pub const X_CAP: c_int = 4;") && out.contains("pub const X_LOW: c_int = -1;"),
        "{out}"
    );
    assert!(out.contains("pub text: [c_char; 4],"), "{out}");
}

#[test]
fn a_configuration_section_has_no_declaration_and_an_integer_define_is_a_constant() {
    let text = "#ifndef X_H\n#define X_H\n#define X_BITS 32\n#ifndef X_WIDTH\n#define X_WIDTH 32\n#endif\n#if X_WIDTH == 32\ntypedef uint32_t x_t;\n#else\n#error \"no\"\n#endif\n#define X_BYTES (X_WIDTH / 8)\n#endif\n";
    let out = of(text).expect("declared");
    assert!(out.contains("pub const X_BITS: c_int = 32;"), "{out}");
    assert!(
        !out.contains("x_t") && !out.contains("X_WIDTH") && !out.contains("X_BYTES"),
        "{out}"
    );
}

#[test]
fn every_other_form_is_refused_by_name() {
    let refused = [
        ("union u { int a; };", "union"),
        ("int (*x_hook)(int);", "x_hook"),
        ("int x_f(unknown_t a);", "unknown_t"),
        ("#define X_NAME \"text\"", "X_NAME"),
        ("#pragma once", "#pragma"),
        ("enum { X_A = X_B };", "X_A"),
        ("typedef struct { int a : 3; } x_bits;", "x_bits"),
        ("int x_g(int a, ...);", "x_g"),
        ("int x_h(int a)", "ends inside"),
        ("#endif", "closes no block"),
    ];
    for (text, named) in refused {
        let e = of(text).expect_err(text);
        assert!(e.contains(named), "{text}: {e}");
        assert!(e.starts_with("t.h: "), "{text}: {e}");
    }
}
