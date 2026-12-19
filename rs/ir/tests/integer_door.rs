//! The C door of the integer table: `rx_integer` answers the row of an integer dtype and leaves any other request alone.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use raptor_ir::consts::rx_integer;

#[test]
fn rx_integer_fills_a_row_for_an_integer_dtype_and_leaves_any_other_alone() {
    let mut row = [7u32; 3];
    let found = unsafe { rx_integer(c"uint32".as_ptr(), &mut row) };
    assert_eq!((found, row), (0, [32, 0, 1]));
    for (dtype, expected) in [
        (c"int32", [32, 1, 1]),
        (c"i64", [64, 1, 0]),
        (c"i32", [32, 1, 0]),
        (c"uint64", [64, 0, 1]),
    ] {
        assert_eq!(unsafe { rx_integer(dtype.as_ptr(), &mut row) }, 0);
        assert_eq!(row, expected, "{dtype:?}");
    }
    row = [32, 0, 1];
    let other = unsafe { rx_integer(c"f64".as_ptr(), &mut row) };
    assert_eq!((other, row), (1, [32, 0, 1]));
}

#[test]
fn rx_integer_answers_1_for_a_null_name_or_a_null_row() {
    let mut row = [7u32; 3];
    let no_name = unsafe { rx_integer(std::ptr::null(), &mut row) };
    assert_eq!((no_name, row), (1, [7, 7, 7]));
    let no_row = unsafe { rx_integer(c"i32".as_ptr(), std::ptr::null_mut()) };
    assert_eq!(no_row, 1);
}
