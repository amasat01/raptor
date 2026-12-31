//! The integer dtypes of the IR: width, sign and arithmetic of each, the address type, the narrowest-type rules and the
//! text of the C header every unit and every reader includes. The rows are generated from the `integers` block of
//! rs/core/data/core.json by build.rs: that block is the only place a width is written.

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

/// A kernel's stated index width: the bits of its sample index and of the planes that hold a sample number (the winner sample of
/// an element, the count of finished samples). Every derivative kernel states its parent's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexWidth {
    /// The stated bits.
    bits: u32,
    /// The unsigned plane dtype of the same bits.
    sample_plane: &'static str,
}

impl IndexWidth {
    /// The width of `bits`, which a signed index row and an unsigned plane row both have; any other number is refused by name.
    pub fn of_bits(bits: i64) -> Result<Self, String> {
        let sample_plane = |b: u32| {
            let index = INTEGERS
                .iter()
                .any(|r| r.arithmetic == Arithmetic::Index && r.bits == b);
            INTEGERS
                .iter()
                .find(|r| r.arithmetic == Arithmetic::Plane && !r.signed && r.bits == b)
                .filter(|_| index)
        };
        let stated = u32::try_from(bits).ok().and_then(sample_plane);
        match stated {
            Some(row) => Ok(Self {
                bits: row.bits,
                sample_plane: row.dtype,
            }),
            None => {
                let mut allowed: Vec<String> = INTEGERS
                    .iter()
                    .filter(|r| sample_plane(r.bits).is_some() && r.arithmetic == Arithmetic::Index)
                    .map(|r| r.bits.to_string())
                    .collect();
                allowed.sort();
                Err(format!(
                    "index width {bits}: a kernel states one of {} bits",
                    allowed.join(", ")
                ))
            }
        }
    }

    /// The stated bits.
    pub fn bits(self) -> u32 {
        self.bits
    }

    /// The dtype of a plane that holds a sample number at this width: the unsigned plane row of the same bits.
    pub fn sample_plane_dtype(self) -> &'static str {
        self.sample_plane
    }
}

/// The C type name of a row: `raptor_` and the dtype.
fn type_name(row: &Integer) -> String {
    format!("raptor_{}", row.dtype)
}

/// The text of `raptor_integers.h`: one definition of every integer type for C and C++, generated from the rows. The
/// committed file is this text.
pub fn c_header() -> String {
    let mut h = String::from(
        "/** The integer types of the IR, generated from the integer table of the contract: never edited by hand. */\n\
#ifndef RAPTOR_INTEGERS_H\n#define RAPTOR_INTEGERS_H\n#include <stdint.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n\
/** One integer dtype of the IR: its width in bits, 1 in is_signed for a signed type, 1 in is_plane for a plane dtype (one that never mixes with another dtype without a cast) and 0 for an index dtype. */\n\
typedef struct {\n  uint32_t bits; /**< The width in bits. */\n  int32_t is_signed; /**< 1 for a signed type, 0 for an unsigned one. */\n  int32_t is_plane; /**< 1 for a plane dtype, 0 for an index dtype. */\n} rx_integer_row;\n\n\
/** 0 and *row filled for an integer dtype; 1 for any other dtype name, a null name or a null row (row untouched). */\n\
int rx_integer(const char* dtype, rx_integer_row* row);\n\n#ifdef __cplusplus\n}\n#endif\n\n",
    );
    for r in INTEGERS {
        h.push_str(&format!(
            "/** The width in bits of the dtype {}. */\n#define RAPTOR_{}_BITS {}\n",
            r.dtype,
            r.dtype.to_uppercase(),
            r.bits
        ));
    }
    for r in INTEGERS {
        let unsigned = if r.signed { "" } else { "u" };
        h.push_str(&format!(
            "/** The C type of the dtype {}. */\ntypedef {unsigned}int{}_t {};\n",
            r.dtype,
            r.bits,
            type_name(r)
        ));
    }
    h.push_str(&format!(
        "\n/** The width in bits of raptor_address_t, {ADDRESS_BITS} unless the including unit defines it as {WIDE_ADDRESS_BITS} before this header. */\n\
#ifndef RAPTOR_ADDRESS_BITS\n#define RAPTOR_ADDRESS_BITS {ADDRESS_BITS}\n#endif\n\
/** The unsigned type that holds an element address or count: RAPTOR_ADDRESS_BITS wide. */\n\
#if RAPTOR_ADDRESS_BITS == {ADDRESS_BITS}\ntypedef uint{ADDRESS_BITS}_t raptor_address_t;\n\
#elif RAPTOR_ADDRESS_BITS == {WIDE_ADDRESS_BITS}\n/** The unsigned type that holds an element address or count when RAPTOR_ADDRESS_BITS is {WIDE_ADDRESS_BITS}: {WIDE_ADDRESS_BITS} bits wide. */\ntypedef uint{WIDE_ADDRESS_BITS}_t raptor_address_t;\n\
#else\n#error \"RAPTOR_ADDRESS_BITS is {ADDRESS_BITS} or {WIDE_ADDRESS_BITS}\"\n#endif\n\
/** The size in bytes of raptor_address_t. */\n\
#define RAPTOR_ADDRESS_BYTES (RAPTOR_ADDRESS_BITS / 8)\n\n#endif\n"
    ));
    h
}
