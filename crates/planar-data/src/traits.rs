//! The traits a planar struct and its packed element implement.

use std::{borrow::Cow, ops::Range};

use crate::dirty::{PlanarDirty, PlaneDirty};

/// An index given to [`Planar::subset`] is past the end: there are `len` elements and `index` was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct IndexOutOfBounds {
    /// The index asked for.
    pub index: usize,
    /// How many elements there are.
    pub len: usize,
}

impl IndexOutOfBounds {
    /// The error for `index` among `len` elements. (The type is `#[non_exhaustive]`, so a derive in another crate builds it here.)
    pub const fn new(index: usize, len: usize) -> Self {
        Self { index, len }
    }
}

impl ::core::fmt::Display for IndexOutOfBounds {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        write!(f, "index {} is past the end of {} elements", self.index, self.len)
    }
}

impl ::std::error::Error for IndexOutOfBounds {}

/// A packed element, one struct for each element: what a planar struct is made from. Derived with `#[derive(Packed)]`.
pub trait Packed {
    /// The size in bytes of each field, in order: the smallest a storage binding of that field's plane can be for one element.
    fn min_binding_sizes() -> &'static [usize];
}

/// The planes of a planar struct were given with different lengths: `plane` has `found` elements where the first plane has `expected`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LengthMismatch {
    /// The name of the plane that is not as long as the first.
    pub plane: &'static str,
    /// The length of the first plane.
    pub expected: usize,
    /// The length of `plane`.
    pub found: usize,
}

impl LengthMismatch {
    /// The error for `plane`, which has `found` elements where the first plane has `expected`. (The type is `#[non_exhaustive]`, so a derive in another crate builds it here.)
    pub const fn new(plane: &'static str, expected: usize, found: usize) -> Self {
        Self { plane, expected, found }
    }
}

impl ::core::fmt::Display for LengthMismatch {
    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        write!(f, "the planes are not all as long as each other: `{}` has {} elements, the first plane has {}", self.plane, self.found, self.expected)
    }
}

impl ::std::error::Error for LengthMismatch {}

/// A planar struct: one [`SharedPlane`](crate::shared::SharedPlane) for each field of the packed element. Derived with `#[derive(Planar)]` on the
/// packed element, which also generates the planar struct, `from_planes`, a builder, and a writer for each plane.
pub trait Planar {
    /// The packed element this struct holds the planes of.
    type PackedType;

    /// The element at `index`, gathered from the planes, or `None` if `index` is past the end (as `slice::get`).
    fn get(&self, index: usize) -> Option<Self::PackedType>;

    /// Whether the planes hold no elements.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// How many elements the planes hold. 0 for a struct whose planes have been moved out (see [`RenderOnly`]).
    fn len(&self) -> usize;

    /// How many planes there are.
    fn plane_count() -> usize
    where
        Self: Sized;

    /// The name this struct is recorded by outside the program, in a saved scene for one: the module it is declared in and its name, as in
    /// `my_crate::shapes::PlanarDot`. The derive writes it from the source, so unlike [`std::any::type_name`] it does not depend on the compiler.
    /// It changes when the struct is renamed or moved. Two structs of the same name declared inside different functions of one module have the same
    /// one, so declare a struct that is saved at module level.
    fn stable_type_path() -> &'static str
    where
        Self: Sized;

    /// The names of the planes, in order: the names of the packed element's fields.
    fn plane_names() -> &'static [&'static str]
    where
        Self: Sized;

    /// The bytes of `elements` of plane number `plane` and the byte offset they start at (see [`plane_range`](crate::dirty::plane_range)), or `None`
    /// if there is no such plane or range.
    fn plane_bytes(&self, plane: usize, elements: Range<usize>) -> Option<(u64, Cow<'_, [u8]>)>;

    /// What was written to plane number `plane` since it was last taken, borrowed from the plane's own dirty set (nothing is copied), or `None` if there is no
    /// such plane. The struct's own writing methods mark it as part of the write; there is no other way to write a plane's elements. To ask only whether anything
    /// changed, use [`is_dirty`](Planar::is_dirty).
    fn plane_dirty(&self, plane: usize) -> Option<&PlaneDirty>;

    /// Whether anything was written or any length changed since it was last taken. Does not gather a snapshot.
    fn is_dirty(&self) -> bool;

    /// Takes what was written, leaving none dirty. Only the layer that sends the writes to a copy of the planes (a GPU buffer, a file) should call this,
    /// and it must send what it gets: ranges taken and dropped leave the copy out of date with no error, which is why the result is `#[must_use]`. If
    /// [`PlanarDirty::resized`] is set the copy has to be replaced whole.
    #[must_use = "dirty ranges that are taken and not sent leave a copy out of date"]
    fn take_dirty(&mut self) -> PlanarDirty;

    /// Writes the element at `index` in every plane, and marks it dirty. `false` (and nothing written) if `index` is past the end.
    #[must_use = "false means the index was past the end and nothing was written"]
    fn set(&mut self, index: usize, value: Self::PackedType) -> bool;

    /// Every element, gathered from the planes into packed form.
    fn to_packed(&self) -> Vec<Self::PackedType>;

    /// The planar struct of `packed`, in the same order.
    fn from_packed(packed: Vec<Self::PackedType>) -> Self
    where
        Self: Sized;

    /// The elements at `indices`, in that order, as a new struct, or the first index that is past the end.
    fn subset(&self, indices: &[usize]) -> Result<Self, IndexOutOfBounds>
    where
        Self: Sized;
}

/// A planar struct that can be made render-only: its planes move to wherever they are sent (a GPU buffer), and it keeps none, only how many there were. Most
/// structs never enter this mode, so it is a trait of its own; the derive implements it with [`Planar`] (see [`PlanarUsage`](crate::usage::PlanarUsage)).
pub trait RenderOnly: Planar {
    /// How many elements the planes have where they were moved to. Equal to [`Planar::len`], except for a struct whose planes have been
    /// moved out: `len()` is 0 then and this is the count they had. Whatever sizes a copy of the planes uses this.
    fn render_len(&self) -> usize {
        self.len()
    }

    /// What the struct is for, and whether its planes have moved elsewhere (see [`PlanarUsage`](crate::usage::PlanarUsage)).
    fn usage(&self) -> crate::usage::PlanarUsage;

    /// This struct for being sent on only: the planes move to wherever they are sent, and this struct is left with none (see
    /// [`PlanarUsage::RenderOnly`](crate::usage::PlanarUsage::RenderOnly)). A struct whose planes have moved already is returned as it is.
    fn into_render_only(self) -> Self
    where
        Self: Sized;

    /// Moves the planes into a new struct and leaves this one with none, remembering how many elements they had (`PlanarUsage::Moved`), for a
    /// layer that keeps the data somewhere else (a render-only asset's upload). `None` if they were moved already.
    #[must_use = "the planes are moved out of this struct: dropping the result loses them"]
    fn take_planes(&mut self) -> Option<Self>
    where
        Self: Sized;
}

/// The bytes of every plane of `planar` for its first `count` elements, whole and in plane order: borrowed from the planes, except for a plane whose tail
/// is padded to a whole word (see [`Planar::plane_bytes`]). A plane that is not there (the planes moved out) is empty. What a copy of the planes (a
/// GPU buffer, a file) is made from.
pub fn all_plane_bytes<P: Planar>(planar: &P, count: usize) -> Vec<Cow<'_, [u8]>> {
    (0..P::plane_count()).map(|plane| planar.plane_bytes(plane, 0..count).map_or(Cow::Borrowed(&[][..]), |(_, bytes)| bytes)).collect()
}
