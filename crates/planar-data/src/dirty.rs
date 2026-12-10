//! Which elements of which planes were written since they were last taken, so that only those are sent to a copy (a GPU buffer, a file).

use std::{borrow::Cow, ops::Range};

/// More ranges than this in a plane are replaced by the one range that covers them: past that, the writes are many and scattered, and one
/// copy of the span costs less than many small ones.
const MAX_RANGES: usize = 64;

/// What was written to one plane since its dirty set was last taken: element ranges, sorted, disjoint and not adjacent, and whether its length changed.
///
/// A plane owns its own (see [`SharedPlane`](crate::shared::SharedPlane)): a write marks it as part of the write, so a write that is not marked cannot be made.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlaneDirty {
    ranges: Vec<Range<usize>>,
    resized: bool,
}

impl PlaneDirty {
    /// Marks `elements` as written (dirty). Ranges that overlap or touch are merged.
    pub(crate) fn mark(&mut self, elements: Range<usize>) {
        if elements.is_empty() {
            return;
        }
        let ranges = &mut self.ranges;
        // the first range that ends at or after the start, and the last one that starts at or before the end, merge with the new one
        let first = ranges.partition_point(|range| range.end < elements.start);
        let last = ranges.partition_point(|range| range.start <= elements.end);
        let merged = if first < last {
            ranges[first].start.min(elements.start)..ranges[last - 1].end.max(elements.end)
        } else {
            elements
        };
        ranges.splice(first..last, [merged]);
        if ranges.len() > MAX_RANGES {
            let covering = ranges[0].start..ranges[ranges.len() - 1].end;
            *ranges = vec![covering];
        }
    }

    /// Records that the plane changed length.
    pub(crate) fn mark_resized(&mut self) {
        self.resized = true;
    }

    /// The written ranges.
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }

    /// Whether the plane changed length: its ranges then say nothing about elements that were added or cut, and a copy must be replaced whole.
    pub fn resized(&self) -> bool {
        self.resized
    }

    /// Whether nothing was written and the length did not change.
    pub fn is_empty(&self) -> bool {
        !self.resized && self.ranges.is_empty()
    }
}

/// The dirty sets of the planes of a planar struct, by plane: the element ranges written in each since they were last taken. Sorted, disjoint and not
/// adjacent in each plane.
///
/// A change of a plane's length cannot be described as ranges, so it is recorded as a flag, [`PlanarDirty::resized`]: whoever sends the planes to a copy
/// must replace the copy whole when it is set, and the ranges are then of no use.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanarDirty {
    planes: Vec<PlaneDirty>,
}

impl PlanarDirty {
    /// The dirty set of a planar struct from the dirty sets of its planes, in plane order.
    pub fn from_planes(planes: impl IntoIterator<Item = PlaneDirty>) -> Self {
        Self { planes: planes.into_iter().collect() }
    }

    #[cfg(test)]
    fn mark(&mut self, plane: usize, elements: Range<usize>) {
        if self.planes.len() <= plane {
            self.planes.resize_with(plane + 1, PlaneDirty::default);
        }
        self.planes[plane].mark(elements);
    }

    /// The written ranges of `plane`.
    pub fn ranges(&self, plane: usize) -> &[Range<usize>] {
        self.planes.get(plane).map_or(&[], PlaneDirty::ranges)
    }

    /// Whether any plane changed length since the dirty set was last taken. A copy of the planes must then be replaced whole.
    pub fn resized(&self) -> bool {
        self.planes.iter().any(PlaneDirty::resized)
    }

    /// How many planes this holds the dirty sets of.
    pub fn plane_count(&self) -> usize {
        self.planes.len()
    }

    /// Whether nothing was written and no length changed.
    pub fn is_empty(&self) -> bool {
        self.planes.iter().all(PlaneDirty::is_empty)
    }
}

/// The bytes of `elements` of a plane and the byte offset they start at, or `None` if the range is not inside the plane. The bytes are
/// widened outward to whole 4-byte words, which is what a buffer write takes (`wgpu::COPY_BUFFER_ALIGNMENT`). A plane whose size is not a
/// multiple of 4 bytes ends in a partial word: the GPU buffer is padded with zeros to a whole word, so the last range is padded the same way
/// (an owned copy; every other range borrows the plane).
pub fn plane_range<T: bytemuck::NoUninit>(plane: &[T], elements: Range<usize>) -> Option<(u64, Cow<'_, [u8]>)> {
    plane.get(elements.clone())?;
    let bytes: &[u8] = bytemuck::cast_slice(plane);
    let start = (elements.start * size_of::<T>()) & !3;
    let end = (elements.end * size_of::<T>()).next_multiple_of(4);
    match bytes.get(start..end) {
        Some(inside) => Some((start as u64, Cow::Borrowed(inside))),
        None => {
            let mut padded = bytes.get(start..)?.to_vec();
            padded.resize(end - start, 0);
            Some((start as u64, Cow::Owned(padded)))
        }
    }
}

#[cfg(test)]
#[expect(clippy::single_range_in_vec_init, reason = "the tests compare the dirty ranges with arrays of ranges")]
mod tests {
    use super::*;

    fn ranges(dirty: &PlanarDirty, plane: usize) -> Vec<Range<usize>> {
        dirty.ranges(plane).to_vec()
    }

    #[test]
    fn separate_ranges_stay_separate_and_sorted() {
        let mut dirty = PlanarDirty::default();
        dirty.mark(0, 20..30);
        dirty.mark(0, 0..5);
        dirty.mark(0, 10..12);
        assert_eq!(ranges(&dirty, 0), [0..5, 10..12, 20..30]);
    }

    #[test]
    fn touching_and_overlapping_ranges_merge() {
        let mut dirty = PlanarDirty::default();
        dirty.mark(0, 0..5);
        dirty.mark(0, 5..8);
        assert_eq!(ranges(&dirty, 0), [0..8]);
        dirty.mark(0, 20..30);
        dirty.mark(0, 6..25);
        assert_eq!(ranges(&dirty, 0), [0..30]);
    }

    #[test]
    fn a_range_inside_another_changes_nothing() {
        let mut dirty = PlanarDirty::default();
        dirty.mark(1, 0..100);
        dirty.mark(1, 10..20);
        assert_eq!(ranges(&dirty, 1), [0..100]);
        assert!(dirty.ranges(0).is_empty());
    }

    #[test]
    fn empty_ranges_are_ignored_and_planes_are_independent() {
        let mut dirty = PlanarDirty::default();
        dirty.mark(0, 7..7);
        assert!(dirty.is_empty());
        dirty.mark(0, 4..6);
        dirty.mark(2, 4..6);
        assert_eq!(dirty.plane_count(), 3);
        assert_eq!(ranges(&dirty, 2), [4..6]);
        assert!(dirty.ranges(1).is_empty());
    }

    #[test]
    fn many_scattered_ranges_collapse_to_the_span() {
        let mut dirty = PlanarDirty::default();
        for index in 0..=MAX_RANGES {
            dirty.mark(0, index * 10..index * 10 + 1);
        }
        assert_eq!(ranges(&dirty, 0), [0..MAX_RANGES * 10 + 1]);
    }

    #[test]
    fn plane_range_widens_to_whole_words_inside_the_plane() {
        let plane = [0u8; 16];
        let (offset, bytes) = plane_range(&plane, 5..7).expect("inside");
        assert_eq!((offset, bytes.len()), (4, 4));
        let (offset, bytes) = plane_range(&plane, 3..9).expect("inside");
        assert_eq!((offset, bytes.len()), (0, 12));
        // the plane's own end is a whole word here
        assert!(plane_range(&plane, 15..16).is_some());
        // a plane that does not end on a word: the last range is padded with zeros to the word the GPU buffer is padded to
        let (offset, bytes) = plane_range(&[1u8; 6], 5..6).expect("inside");
        assert_eq!((offset, bytes.as_ref()), (4, &[1u8, 1, 0, 0][..]));
        assert!(plane_range(&[1u8; 6], 5..7).is_none(), "outside the plane");
    }

    #[test]
    fn plane_range_checks_bounds_and_gives_byte_offsets() {
        let plane = [1u32, 2, 3, 4];
        let (offset, bytes) = plane_range(&plane, 1..3).expect("inside");
        assert_eq!((offset, bytes.len()), (4, 8));
        assert!(plane_range(&plane, 3..5).is_none());
    }
}
