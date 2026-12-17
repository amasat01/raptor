//! The integer dtypes of the IR: width, sign and arithmetic of each, the address type, the narrowest-type rules and the
//! text of the C header every unit and every reader includes. The rows are generated from the `integers` block of
//! rs/core/data/core.json by build.rs: that block is the only place a width is written.
use std::ffi::{c_char, c_int, CStr};

/// How an integer dtype computes with the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    /// Promotes by rank and mixes with a real.
    Index,
    /// Never mixes with another dtype without a cast.
    Plane,
}

/// One integer dtype.
#[derive(Debug)]
pub struct Integer {
    /// The dtype name.
    pub dtype: &'static str,
    /// The width in bits.
    pub bits: u32,
    /// Whether the dtype is signed.
    pub signed: bool,
    /// How the dtype computes with the others.
    pub arithmetic: Arithmetic,
}

include!(concat!(env!("OUT_DIR"), "/integers.rs"));

/// The row of an integer dtype; `None` for any other dtype name.
pub fn of(dtype: &str) -> Option<&'static Integer> {
    INTEGERS.iter().find(|r| r.dtype == dtype)
}

/// The smallest and largest value an integer row holds.
fn span(row: &Integer) -> (i128, i128) {
    if row.signed {
        (-(1i128 << (row.bits - 1)), (1i128 << (row.bits - 1)) - 1)
    } else {
        (0, (1i128 << row.bits) - 1)
    }
}

/// The smallest and largest value of an integer dtype; `None` for any other dtype name.
pub fn range(dtype: &str) -> Option<(i128, i128)> {
    of(dtype).map(span)
}

/// The narrowest index dtype holding every value of `[lo, hi]`; the widest one when none does (the caller refuses a bound
/// past it by name).
pub fn index_dtype_for(lo: i128, hi: i128) -> &'static str {
    let mut index: Vec<&Integer> = INTEGERS
        .iter()
        .filter(|r| r.arithmetic == Arithmetic::Index)
        .collect();
    index.sort_by_key(|r| r.bits);
    let holds = |r: &Integer| {
        let (min, max) = span(r);
        min <= lo && hi <= max
    };
    let widest = index.last().copied();
    index
        .into_iter()
        .find(|r| holds(r))
        .or(widest)
        .map_or("", |r| r.dtype)
}

/// The width of the address type a request of `max_elements` elements needs: the default width when the count itself is
/// a value of the address type, the wide width otherwise.
pub fn address_bits_for(max_elements: u64) -> u32 {
    if u128::from(max_elements) < 1u128 << ADDRESS_BITS {
        ADDRESS_BITS
    } else {
        WIDE_ADDRESS_BITS
    }
}

/// Fills `row` for an integer dtype and returns 0; returns 1 for any other dtype name, a null name or a null row, and
/// leaves `row` untouched. `row` is the three 32-bit fields of `rx_integer_row` in raptor_integers.h, in its order: bits,
/// is_signed, is_plane.
///
/// # Safety
/// `dtype` is null or a NUL-terminated string, and `row` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn rx_integer(dtype: *const c_char, row: *mut [u32; 3]) -> c_int {
    if dtype.is_null() || row.is_null() {
        return 1;
    }
    let Ok(name) = CStr::from_ptr(dtype).to_str() else {
        return 1;
    };
    let Some(found) = of(name) else {
        return 1;
    };
    *row = [
        found.bits,
        u32::from(found.signed),
        u32::from(found.arithmetic == Arithmetic::Plane),
    ];
    0
}

/// The C type name of a row: `raptor_` and the dtype.
fn type_name(row: &Integer) -> String {
    format!("raptor_{}", row.dtype)
}

/// The text of `raptor_integers.h`: one definition of every integer type for C and C++, generated from the rows. The
/// committed file is this text.
pub fn c_header() -> String {
    let mut h = String::from(
        "/* The integer types of the IR, generated from the integer table of the contract: never edited by hand. */\n\
#ifndef RAPTOR_INTEGERS_H\n#define RAPTOR_INTEGERS_H\n#include <stdint.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n\
typedef struct {\n  uint32_t bits;\n  int32_t is_signed;\n  int32_t is_plane;\n} rx_integer_row;\n\n\
/* 0 and *row filled for an integer dtype; 1 for any other dtype name, a null name or a null row (row untouched). */\n\
int rx_integer(const char* dtype, rx_integer_row* row);\n\n#ifdef __cplusplus\n}\n#endif\n\n",
    );
    for r in INTEGERS {
        h.push_str(&format!(
            "#define RAPTOR_{}_BITS {}\n",
            r.dtype.to_uppercase(),
            r.bits
        ));
    }
    for r in INTEGERS {
        let unsigned = if r.signed { "" } else { "u" };
        h.push_str(&format!(
            "typedef {unsigned}int{}_t {};\n",
            r.bits,
            type_name(r)
        ));
    }
    h.push_str(&format!(
        "\n#ifndef RAPTOR_ADDRESS_BITS\n#define RAPTOR_ADDRESS_BITS {ADDRESS_BITS}\n#endif\n\
#if RAPTOR_ADDRESS_BITS == {ADDRESS_BITS}\ntypedef uint{ADDRESS_BITS}_t raptor_address_t;\n\
#elif RAPTOR_ADDRESS_BITS == {WIDE_ADDRESS_BITS}\ntypedef uint{WIDE_ADDRESS_BITS}_t raptor_address_t;\n\
#else\n#error \"RAPTOR_ADDRESS_BITS is {ADDRESS_BITS} or {WIDE_ADDRESS_BITS}\"\n#endif\n\
#define RAPTOR_ADDRESS_BYTES (RAPTOR_ADDRESS_BITS / 8)\n\n#endif\n"
    ));
    h
}
