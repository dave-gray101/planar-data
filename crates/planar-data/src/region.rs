//! A region of a buffer: the buffer, the byte offset where the region starts, and its size in bytes.
//!
//! This is how code that takes a plane sees it, whether the plane has a buffer of its own (offset 0, the whole buffer) or shares one with others. The
//! buffer is whatever the caller's API calls one (a `wgpu::Buffer`, an engine's wrapper, an index into a list of them: [`Placement`](crate::layout::Placement)
//! is a region of buffer *numbers*), so the arithmetic of regions (bounds, sub-ranges, whether a region is the whole of its buffer) lives here once and
//! needs no GPU API.

use std::ops::Range;

/// A byte range of a buffer `B`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region<B> {
    /// The buffer.
    pub buffer: B,
    /// The first byte of the region inside the buffer.
    pub offset: u64,
    /// The bytes in the region.
    pub size: u64,
}

impl<B> Region<B> {
    /// The region of `size` bytes of `buffer` that starts at byte `offset`.
    pub fn new(buffer: B, offset: u64, size: u64) -> Self {
        Self { buffer, offset, size }
    }

    /// The byte past the last one of the region, in the buffer. `None` if it does not fit in 64 bits.
    pub fn end(&self) -> Option<u64> {
        self.offset.checked_add(self.size)
    }

    /// The bytes of the buffer the region covers.
    pub fn range(&self) -> Option<Range<u64>> {
        Some(self.offset..self.end()?)
    }

    /// Whether the region is the whole of a buffer of `buffer_bytes` bytes: it starts at the start and has at least the buffer's bytes. A whole-buffer
    /// region can be bound without a size, so that a binding of it does not depend on the size the buffer was rounded to.
    pub fn is_whole(&self, buffer_bytes: u64) -> bool {
        self.offset == 0 && self.size >= buffer_bytes
    }

    /// `len` bytes starting `from` bytes into the region, as a region of the same buffer. `None` if they run past the region.
    pub fn sub(&self, from: u64, len: u64) -> Option<Self>
    where
        B: Clone,
    {
        if from.checked_add(len)? > self.size {
            return None;
        }
        Some(Self { buffer: self.buffer.clone(), offset: self.offset + from, size: len })
    }

    /// The same region of another handle of the buffer.
    pub fn map<C>(self, f: impl FnOnce(B) -> C) -> Region<C> {
        Region { buffer: f(self.buffer), offset: self.offset, size: self.size }
    }

    /// The same region of a borrowed handle.
    pub fn as_ref(&self) -> Region<&B> {
        Region { buffer: &self.buffer, offset: self.offset, size: self.size }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_knows_its_end_its_range_and_whether_it_is_whole() {
        let region = Region::new("b", 256, 100);
        assert_eq!(region.end(), Some(356));
        assert_eq!(region.range(), Some(256..356));
        assert!(!region.is_whole(1000));
        assert!(Region::new("b", 0, 1000).is_whole(1000));
        assert!(!Region::new("b", 4, 1000).is_whole(1000));
        assert_eq!(Region::new("b", u64::MAX, 2).end(), None);
    }

    #[test]
    fn a_sub_region_stays_inside() {
        let region = Region::new("b", 256, 100);
        assert_eq!(region.sub(10, 20), Some(Region::new("b", 266, 20)));
        assert_eq!(region.sub(90, 10), Some(Region::new("b", 346, 10)));
        assert_eq!(region.sub(90, 11), None);
        assert_eq!(region.sub(u64::MAX, 2), None);
        assert_eq!(region.map(str::len), Region::new(1, 256, 100));
    }
}
