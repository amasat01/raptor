//! The slot code of the warp form: how a kernel's values are held across the lanes of a warp, and which values every lane of
//! a warp reads alike.
pub mod slice;
pub mod warp;
