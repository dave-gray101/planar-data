//! Planar (structure-of-arrays) data: one `Vec` for each field of a struct, instead of one struct for each element.
//!
//! This crate is the part of that which needs no engine and no GPU API:
//!
//! * [`shared::SharedPlane`]: a plane that is shared by cloning and copied only when written to while shared. Writing is a named operation
//!   ([`shared::SharedPlane::write`], [`shared::SharedPlane::push`] and the other length changes), not `plane[i] = x`, because a write to a shared plane copies the whole plane.
//! * [`dirty::PlanarDirty`]: the element ranges written in each plane since they were last sent somewhere (a GPU buffer, a file), merged and sorted,
//!   and [`dirty::plane_range`], the bytes of such a range widened to the whole words a buffer write takes.
//! * [`layout::PlaneLayout`]: where each plane sits when planes share GPU buffers (one buffer each, all in one, or grouped), and [`layout::plan`], which chooses
//!   the grouping from the device's limits and from which planes a pass reads and writes. Generic over the data: it knows only element sizes.
//! * [`patch::PatchList`]: written ranges kept as bytes until the layer that sends them can, and when holding them costs more than a whole upload.
//! * [`region::Region`]: a plane as a byte range of a buffer, whether it has a buffer of its own or shares one; generic over what a buffer is.
//! * [`revision::Revision`]: identifies the contents of a copy of the planes, so that work derived from them can tell when it is out of date.
//! * [`traits::Planar`] and [`traits::Packed`], and `#[derive(Planar)]` on a packed struct, which generates its planar twin: one `SharedPlane` for each
//!   field, conversions to and from the packed elements, a builder, `from_planes`, and a writer for each plane that marks what it wrote dirty.
//!
//! # Visibility
//!
//! What the derive generates is as visible as what it is generated from: the planar struct as the packed struct, each plane and its writer as its
//! field. A public field has a public writer:
//!
//! ```
//! mod shapes {
//!     #[derive(Clone, Default, planar_data::Packed, planar_data::Planar)]
//!     pub struct Dot { pub x: f32, id: u32 }
//! }
//! let mut dots = shapes::PlanarDot::default();
//! let _ = dots.x_mut(0..0);
//! ```
//!
//! and a private one does not:
//!
//! ```compile_fail,E0624
//! mod shapes {
//!     #[derive(Clone, Default, planar_data::Packed, planar_data::Planar)]
//!     pub struct Dot { pub x: f32, id: u32 }
//! }
//! let mut dots = shapes::PlanarDot::default();
//! let _ = dots.id_mut(0..0);
//! ```
//!
//! Writing marks what was written. The layer that keeps a copy in step (a renderer, for one) takes the dirty ranges and sends them. Nothing here knows
//! what that layer is.

pub mod dirty;
pub mod layout;
pub mod patch;
pub mod region;
pub mod revision;
pub mod shared;
pub mod traits;
pub mod usage;

/// serde, for the code `#[planar(serde)]` generates: it refers to serde through this path, so the crate that uses the derive needs no serde dependency
/// of its own. Not part of the API.
#[cfg(feature = "serde")]
#[doc(hidden)]
pub use serde as __serde;

/// rayon, for the `par_iter()` the derive generates with the `rayon` feature, by the same path and for the same reason as serde. Not part of the API.
#[cfg(feature = "rayon")]
#[doc(hidden)]
pub use rayon as __rayon;

// the traits and the derives, under the same names at the root, as serde does: a trait and a derive macro live in different namespaces, so
// `use planar_data::Planar` brings both. The traits are also at `traits::`, for a crate that wants the trait alone whatever features other
// crates in the build turn on.
pub use traits::{IndexOutOfBounds, LengthMismatch, Packed, Planar, RenderOnly};
#[cfg(feature = "derive")]
pub use planar_data_macros::{Packed, Planar};
