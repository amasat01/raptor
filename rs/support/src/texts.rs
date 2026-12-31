//! The text forms of a node's type and fields as the front end writes them, for the tests that compare texts. They read
//! the context's records directly: they are tools of the tests, not functions of the door.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use raptor_ir::door::{guard, put, Node};
use raptor_ir::record::{Ctx, Fault};
use raptor_ir::value::{lift_refs, ttype_val};
use rcore::keytext::text_val;
use std::ffi::{c_char, c_int};

/// The field name a caller passed as a C string.
fn field_name<'a>(name: *const c_char) -> Result<&'a str, Fault> {
    if name.is_null() {
        return Err(Fault::BadArg("name is NULL".into()));
    }
    unsafe { std::ffi::CStr::from_ptr(name) }
        .to_str()
        .map_err(|_| Fault::BadArg("name is not UTF-8".into()))
}

/// The text form of a node's type (`TensorType(shape=(), dtype='f64', tag=None)`), through the two-call text protocol.
pub fn rx_ttype(ctx: *mut Ctx, h: Node, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int {
    guard(ctx, |c| {
        let n = c.node(h)?;
        put(
            buf,
            cap,
            len,
            &text_val(&ttype_val(&n.dtype, &n.shape, n.tag.as_deref())),
        )
    })
}

/// The text form of a node's field (quotes and reprs as the front end writes them), through the two-call text protocol.
pub fn rx_field(
    ctx: *mut Ctx,
    h: Node,
    name: *const c_char,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let v = c.field(h, field_name(name)?)?;
        put(buf, cap, len, &text_val(&v))
    })
}

/// The text form of a node's field with each node reference written `#i`, the i-th entry of the array returned beside it.
#[allow(clippy::too_many_arguments)] // the argument list of the two-call protocol the tools use
pub fn rx_field2(
    ctx: *mut Ctx,
    h: Node,
    name: *const c_char,
    kt: *mut c_char,
    cap: usize,
    len: *mut usize,
    refs: *mut Node,
    rcap: usize,
    nrefs: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        if len.is_null() || nrefs.is_null() {
            return Err(Fault::BadArg("len or nrefs is NULL".into()));
        }
        let v = c.field(h, field_name(name)?)?;
        let mut r: Vec<u32> = vec![];
        let t = text_val(&lift_refs(v, &mut r));
        unsafe {
            *len = t.len();
            *nrefs = r.len()
        }
        if cap < t.len() + 1 || kt.is_null() || rcap < r.len() || (refs.is_null() && !r.is_empty())
        {
            return Err(Fault::Truncated);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(t.as_ptr(), kt as *mut u8, t.len());
            *kt.add(t.len()) = 0;
            std::ptr::copy_nonoverlapping(r.as_ptr(), refs, r.len());
        }
        Ok(())
    })
}
