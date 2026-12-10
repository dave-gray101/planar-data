//! A plane of a planar asset that can be shared.
//!
//! A planar asset is one `Vec` a field. Cloning the asset copies every one of them: a renderer that extracts the asset into its own world,
//! or a save that works from a snapshot, copies every plane. [`SharedPlane`] is a `Vec` behind an [`Arc`], so a clone of the asset
//! shares its planes, and a plane is copied only when someone writes to it while another holds it.
//!
//! It reads like a `Vec` (it derefs to one) and has no `DerefMut`: a write is a named operation, because a write to a shared plane copies it
//! whole, and an element write that costs a megabyte must not look like `plane[i] = x`. [`SharedPlane::write`] writes a range of elements
//! and marks it dirty in the plane's own dirty set; [`push`](SharedPlane::push), [`truncate`](SharedPlane::truncate), [`extend`](SharedPlane::extend), [`insert`](SharedPlane::insert), [`remove`](SharedPlane::remove), [`swap_remove`](SharedPlane::swap_remove) and [`clear`](SharedPlane::clear) change the length, and record that too, so that a copy is replaced whole. There is no raw `&mut Vec`. Both make the plane
//! unique first, which copies it only if it is shared at that moment, and say so in the log when the copy is large.

use std::{
    ops::{Deref, Range},
    sync::Arc,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::dirty::PlaneDirty;

/// A `Vec<T>` that is shared by cloning and copied when written to while shared.
///
/// It is not reflected here: an engine that reflects a planar struct reflects its planes through a wrapper of its own.
#[expect(clippy::rc_buffer, reason = "a plane grows and shrinks (`vec_mut`), which `Arc<[T]>` cannot, and `Arc::make_mut` on the `Vec` copies on write")]
pub struct SharedPlane<T> {
    data: Arc<Vec<T>>,
    /// What was written to this plane since it was last taken. Not shared with the plane's clones' storage: each handle keeps its own, and a clone copies it.
    dirty: PlaneDirty,
}

impl<T> SharedPlane<T> {
    /// An empty plane.
    pub fn new() -> Self {
        Self { data: Arc::new(Vec::new()), dirty: PlaneDirty::default() }
    }

    /// Whether `self` and `other` are the same plane in memory (a clone of one another, written to by neither since).
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    /// How many handles share this plane's storage.
    pub fn share_count(&self) -> usize {
        Arc::strong_count(&self.data)
    }

    /// Whether another handle holds this plane, so that a write would copy it first.
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.data) > 1
    }

    /// The plane as a shared `Vec`, for a reader that wants to keep it past the asset.
    pub fn shared(&self) -> Arc<Vec<T>> {
        Arc::clone(&self.data)
    }
}

impl<T> Default for SharedPlane<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Clone for SharedPlane<T> {
    /// Shares the plane: no element is copied. The pending dirty set is copied, so only the copy that is sent should be uploaded.
    fn clone(&self) -> Self {
        Self { data: Arc::clone(&self.data), dirty: self.dirty.clone() }
    }
}

impl<T> Deref for SharedPlane<T> {
    type Target = Vec<T>;

    fn deref(&self) -> &Vec<T> {
        &self.data
    }
}

/// A copy of at least this many bytes is reported when a write makes a shared plane unique.
const COPY_REPORT_BYTES: usize = 1 << 20;

impl<T: Clone> SharedPlane<T> {
    /// The elements in `elements`, to write to, or `None` if the range is not inside the plane. The range is marked dirty in this plane's own dirty set as part
    /// of the call: this is the only way to write a plane's elements, and it cannot be done without marking it. The plane is made unique first, which
    /// copies it if another handle holds it (and logs a warning if that copy is large).
    pub fn write(&mut self, elements: Range<usize>) -> Option<&mut [T]> {
        if elements.start > elements.end || elements.end > self.data.len() {
            return None;
        }
        self.dirty.mark(elements.clone());
        self.unique().get_mut(elements)
    }

    /// The plane as a `Vec`, for a write that changes its length. This records, in the plane's dirty set, that the length changed ([`PlaneDirty::resized`]): ranges
    /// cannot describe that, so whoever sends the planes to a copy sees the flag and replaces the copy whole. The plane is made unique first. Private: the
    /// public operations below are the changes of length a plane allows, and each leaves the flag set exactly when the length changed.
    fn vec_mut(&mut self) -> &mut Vec<T> {
        self.dirty.mark_resized();
        self.unique()
    }

    /// Appends one element.
    pub fn push(&mut self, value: T) {
        self.vec_mut().push(value);
    }

    /// Cuts the plane to at most `len` elements. A plane already that short is left as it is, and not marked.
    pub fn truncate(&mut self, len: usize) {
        if len < self.data.len() {
            self.vec_mut().truncate(len);
        }
    }

    /// Appends the elements of an iterator. Nothing is marked if it gives none.
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, elements: I) {
        let mut elements = elements.into_iter().peekable();
        if elements.peek().is_some() {
            self.vec_mut().extend(elements);
        }
    }

    /// Inserts an element at `index`, moving the rest up. `false` (and nothing changed) if `index` is past the end.
    #[must_use = "false means the index was past the end and nothing was inserted"]
    pub fn insert(&mut self, index: usize, value: T) -> bool {
        if index > self.data.len() {
            return false;
        }
        self.vec_mut().insert(index, value);
        true
    }

    /// Removes and returns the element at `index`, moving the rest down. `None` (and nothing changed) if `index` is past the end.
    pub fn remove(&mut self, index: usize) -> Option<T> {
        if index >= self.data.len() {
            return None;
        }
        Some(self.vec_mut().remove(index))
    }

    /// Removes and returns the element at `index`, putting the last element in its place. `None` (and nothing changed) if `index` is past the end.
    pub fn swap_remove(&mut self, index: usize) -> Option<T> {
        if index >= self.data.len() {
            return None;
        }
        Some(self.vec_mut().swap_remove(index))
    }

    /// Removes every element. An empty plane is left as it is, and not marked.
    pub fn clear(&mut self) {
        if !self.data.is_empty() {
            self.vec_mut().clear();
        }
    }

    /// Makes room for `additional` more elements. The length does not change, so nothing is marked (the plane is made unique first, which copies it if shared).
    pub fn reserve(&mut self, additional: usize) {
        self.unique().reserve(additional);
    }

    /// What was written since the dirty set was last taken.
    pub fn dirty(&self) -> &PlaneDirty {
        &self.dirty
    }

    /// Takes what was written, leaving none dirty. Only the layer that sends the writes to a copy should call this, and it must send what it gets.
    #[must_use = "dirty ranges that are taken and not sent leave a copy out of date"]
    pub fn take_dirty(&mut self) -> PlaneDirty {
        std::mem::take(&mut self.dirty)
    }

    fn unique(&mut self) -> &mut Vec<T> {
        let bytes = self.data.len() * size_of::<T>();
        if bytes >= COPY_REPORT_BYTES && self.is_shared() {
            log::warn!(
                "a write to a planar asset copied a plane of {} KiB because {} other handle(s) share it (a clone of the asset, or the renderer's extraction still holds it)",
                bytes >> 10,
                Arc::strong_count(&self.data) - 1
            );
        }
        Arc::make_mut(&mut self.data)
    }
}

impl<T> From<Vec<T>> for SharedPlane<T> {
    fn from(plane: Vec<T>) -> Self {
        Self { data: Arc::new(plane), dirty: PlaneDirty::default() }
    }
}

impl<T> FromIterator<T> for SharedPlane<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self { data: Arc::new(iter.into_iter().collect()), dirty: PlaneDirty::default() }
    }
}

impl<'a, T> IntoIterator for &'a SharedPlane<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for SharedPlane<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.data.fmt(f)
    }
}

impl<T: PartialEq> PartialEq for SharedPlane<T> {
    fn eq(&self, other: &Self) -> bool {
        // the same storage is equal without a look at its elements; the pending dirty set is bookkeeping, not contents
        Arc::ptr_eq(&self.data, &other.data) || self.data == other.data
    }
}

#[cfg(feature = "serde")]
impl<T: Serialize> Serialize for SharedPlane<T> {
    /// A plane serializes as the sequence of its elements, as a `Vec` does.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Deserialize<'de>> Deserialize<'de> for SharedPlane<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Vec::<T>::deserialize(deserializer).map(Self::from)
    }
}

#[cfg(test)]
#[expect(clippy::single_range_in_vec_init, reason = "the tests compare the dirty ranges with arrays of ranges")]
mod tests {
    use super::*;

    #[test]
    fn a_clone_shares_the_plane_and_a_write_separates_them() {
        let mut a: SharedPlane<u32> = vec![1, 2, 3].into();
        let b = a.clone();
        assert!(a.ptr_eq(&b) && a.share_count() == 2 && a.is_shared(), "a clone copies nothing");

        a.write(1..2).expect("inside")[0] = 20;
        assert!(!a.ptr_eq(&b), "the write copied the plane for the writer");
        assert_eq!(*a, vec![1, 20, 3]);
        assert_eq!(*b, vec![1, 2, 3], "the other holder still sees the plane as it was");
        assert_eq!(b.share_count(), 1);
        assert!(!a.is_shared() && !b.is_shared());
    }

    #[test]
    fn a_write_marks_its_range_dirty_and_cannot_be_made_without_marking() {
        let mut a: SharedPlane<u32> = vec![1, 2, 3, 4].into();
        a.write(1..3).expect("inside").fill(0);
        assert_eq!(*a, vec![1, 0, 0, 4]);
        assert_eq!(a.dirty().ranges(), [1..3]);

        let mut b: SharedPlane<u32> = vec![1, 2, 3, 4].into();
        assert!(b.write(3..5).is_none(), "past the end: no slice");
        let (start, end) = (3, 2);
        assert!(b.write(start..end).is_none(), "backwards: no slice");
        assert!(b.dirty().is_empty(), "and nothing is marked dirty for a range that was not written");
    }

    #[test]
    fn writing_to_an_unshared_plane_copies_nothing() {
        let mut a: SharedPlane<u32> = vec![1, 2, 3].into();
        a.write(0..1).expect("inside")[0] = 9;
        // a length change is recorded in the plane's dirty set
        assert!(!a.dirty().resized());
        a.push(4);
        assert!(a.dirty().resized() && !a.dirty().is_empty());
        assert_eq!(*a, vec![9, 2, 3, 4]);
        assert_eq!(a.share_count(), 1, "no second plane was made");
    }

    #[test]
    fn a_change_of_length_marks_the_plane_resized_only_when_the_length_changed() {
        let mut a: SharedPlane<u32> = vec![1, 2, 3].into();
        a.truncate(5);
        a.extend(std::iter::empty());
        a.reserve(100);
        assert!(!a.dirty().resized(), "nothing changed: nothing marked");
        assert!(!a.insert(4, 9) && a.remove(3).is_none() && a.swap_remove(3).is_none(), "past the end: refused, and nothing marked");
        assert!(!a.dirty().resized());
        assert!(a.insert(1, 7));
        assert_eq!(*a, vec![1, 7, 2, 3]);
        assert_eq!(a.remove(0), Some(1));
        assert_eq!(a.swap_remove(0), Some(7));
        assert_eq!(*a, vec![3, 2]);
        a.extend([5, 6]);
        a.truncate(3);
        assert_eq!(*a, vec![3, 2, 5]);
        assert!(a.dirty().resized());
        let mut empty: SharedPlane<u32> = SharedPlane::new();
        empty.clear();
        assert!(!empty.dirty().resized());
        a.clear();
        assert!(a.is_empty());
    }

    #[test]
    fn taking_the_dirty_set_leaves_none_and_a_clone_copies_it() {
        let mut a: SharedPlane<u32> = vec![1, 2, 3].into();
        a.write(0..1).expect("inside");
        let b = a.clone();
        assert_eq!(b.dirty().ranges(), [0..1], "a clone has the pending ranges");
        let taken = a.take_dirty();
        assert_eq!(taken.ranges(), [0..1]);
        assert!(a.dirty().is_empty());
        assert!(!b.dirty().is_empty(), "the clone's own is its own");
        assert_eq!(a, b, "the dirty set is not part of equality");
    }

    #[cfg(feature = "serde")]
    #[test]
    fn it_serializes_as_the_sequence_it_replaces() {
        let plane: SharedPlane<u32> = vec![1, 2, 3].into();
        let json = serde_json::to_string(&plane).expect("serializes");
        assert_eq!(json, "[1,2,3]");
        let back: SharedPlane<u32> = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, plane);
    }

    #[test]
    fn equal_planes_compare_by_content() {
        let a: SharedPlane<u32> = vec![1, 2].into();
        let b: SharedPlane<u32> = vec![1, 2].into();
        assert!(!a.ptr_eq(&b));
        assert_eq!(a, b);
    }
}
