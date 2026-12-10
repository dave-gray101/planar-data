//! Where the planes of a planar struct sit in GPU buffers, without knowing what they hold.
//!
//! A planar struct has one plane per field. On a GPU each plane can be a buffer of its own (**separate**), or all the planes can share one buffer
//! with each plane at an offset (**merged**), or some of each (**grouped**). Merging cuts the number of storage bindings a shader needs, which is
//! limited (WebGPU's default is 8 per stage); separating keeps each plane independently sized, written and bound read-only or writable.
//!
//! This module is the arithmetic of that choice and nothing else: it takes the *size of one element of each plane* (what
//! [`Packed::min_binding_sizes`](crate::Packed::min_binding_sizes) gives), a capacity in elements, and an alignment, and answers where each plane
//! starts. It is generic over the data: no field names, no types, no GPU API. A layer that owns buffers (`planar-wgpu`) builds them from a
//! [`PlaneLayout`], and a shader reads a plane through the offset it is given ([`PlaneLayout::offsets_in`]).
//!
//! [`plan`] chooses a [`Grouping`] from what the device allows and from which planes the passes read and write: a buffer that a pass reads
//! and writes at once is a usage conflict, so planes written by a pass are kept out of the buffer of the planes it reads.

use std::fmt;

/// The most alignment a plane's start needs on any backend: a storage binding's offset must be a multiple of the device's
/// `min_storage_buffer_offset_alignment` (at most 256), and a `vec4` element wants 16.
pub const DEFAULT_ALIGNMENT: u64 = 256;

/// Where one plane sits: which buffer, at what byte offset, and how many bytes it is given (its capacity, rounded up to the alignment).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The buffer's index, in [`PlaneLayout`]'s buffer order.
    pub buffer: usize,
    /// The plane's first byte inside that buffer. A multiple of the layout's alignment.
    pub offset: u64,
    /// The bytes reserved for the plane: its capacity in elements times the element size, rounded up to the alignment.
    pub bytes: u64,
}

/// Which planes share a buffer: one list of plane indices for each buffer, in buffer order. Every plane is in exactly one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grouping(Vec<Vec<usize>>);

impl Grouping {
    /// One buffer for each of `planes` planes.
    pub fn separate(planes: usize) -> Self {
        Self((0..planes).map(|plane| vec![plane]).collect())
    }

    /// One buffer for all of `planes` planes.
    pub fn merged(planes: usize) -> Self {
        Self(if planes == 0 { Vec::new() } else { vec![(0..planes).collect()] })
    }

    /// The groups as given: each inner list is one buffer's planes. `None` unless every plane `0..planes` is in exactly one group and no group is
    /// empty.
    pub fn new(groups: Vec<Vec<usize>>, planes: usize) -> Option<Self> {
        let mut seen = vec![false; planes];
        for plane in groups.iter().flatten() {
            let slot = seen.get_mut(*plane)?;
            if std::mem::replace(slot, true) {
                return None;
            }
        }
        (seen.iter().all(|s| *s) && groups.iter().all(|g| !g.is_empty())).then_some(Self(groups))
    }

    /// The planes of each buffer.
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.0
    }

    /// How many buffers.
    pub fn buffer_count(&self) -> usize {
        self.0.len()
    }

    /// How many planes in all.
    pub fn plane_count(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }
}

/// Where every plane sits, for a capacity in elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    element_bytes: Vec<usize>,
    placements: Vec<Placement>,
    buffer_bytes: Vec<u64>,
    capacity: usize,
    alignment: u64,
}

/// Why a layout or a plan could not be made.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutError {
    /// The alignment is zero or not a power of two.
    BadAlignment(u64),
    /// The grouping does not hold exactly the planes given.
    BadGrouping,
    /// One plane alone is larger than a binding may be.
    PlaneTooLarge {
        /// The plane's index.
        plane: usize,
        /// Its bytes, at the capacity asked for.
        bytes: u64,
        /// The most a binding holds.
        limit: u64,
    },
    /// A buffer that holds planes together is larger than a binding may be (more elements than the grouping was planned for).
    BufferTooLarge {
        /// The buffer's index.
        buffer: usize,
        /// Its bytes.
        bytes: u64,
        /// The most a binding holds.
        limit: u64,
    },
    /// No grouping fits in the buffers the budget allows.
    TooManyBuffers {
        /// How many buffers the best grouping found needs.
        needed: usize,
        /// How many the budget allows.
        allowed: usize,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadAlignment(a) => write!(f, "an alignment of {a} is not a power of two"),
            Self::BadGrouping => write!(f, "the grouping does not hold each plane exactly once"),
            Self::PlaneTooLarge { plane, bytes, limit } => write!(f, "plane {plane} needs {bytes} bytes, and a binding holds {limit}"),
            Self::BufferTooLarge { buffer, bytes, limit } => write!(f, "buffer {buffer} needs {bytes} bytes for the planes it holds, and a binding holds {limit}"),
            Self::TooManyBuffers { needed, allowed } => write!(f, "the planes need {needed} buffers, and {allowed} are allowed"),
        }
    }
}

impl std::error::Error for LayoutError {}

fn round_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

impl PlaneLayout {
    /// The layout of planes whose elements are `element_bytes` each (in plane order), grouped as `grouping`, with room for `capacity` elements in
    /// each plane. Every plane starts at a multiple of `alignment` (a power of two) inside its buffer. A plane is given room for at least one element,
    /// whatever the capacity, so that no buffer is empty.
    pub fn new(element_bytes: &[usize], capacity: usize, grouping: &Grouping, alignment: u64) -> Result<Self, LayoutError> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(LayoutError::BadAlignment(alignment));
        }
        if grouping.plane_count() != element_bytes.len() || Grouping::new(grouping.0.clone(), element_bytes.len()).is_none() {
            return Err(LayoutError::BadGrouping);
        }
        Ok(Self::build(element_bytes, capacity, grouping, alignment))
    }

    /// The layout of planes whose sizes are given in bytes, not by an element size and a capacity: for planes some pass made at sizes of its own (a
    /// placeholder plane that holds nothing, planes with room for more elements than they hold). `element_bytes` is still what each plane's binding
    /// promises, and `capacity` how many elements the layout accepts. [`Self::with_capacity`] on it computes the planes from the elements again.
    pub fn with_plane_bytes(element_bytes: &[usize], plane_bytes: &[u64], capacity: usize, grouping: &Grouping, alignment: u64) -> Result<Self, LayoutError> {
        if plane_bytes.len() != element_bytes.len() {
            return Err(LayoutError::BadGrouping);
        }
        // checked as `new` checks (the alignment and the grouping)
        Self::new(element_bytes, capacity, grouping, alignment)?;
        Ok(Self::build_with(element_bytes, Some(plane_bytes), capacity, grouping, alignment))
    }

    /// The layout, for a grouping and an alignment already checked.
    fn build(element_bytes: &[usize], capacity: usize, grouping: &Grouping, alignment: u64) -> Self {
        Self::build_with(element_bytes, None, capacity, grouping, alignment)
    }

    fn build_with(element_bytes: &[usize], plane_bytes: Option<&[u64]>, capacity: usize, grouping: &Grouping, alignment: u64) -> Self {
        let mut placements = vec![Placement { buffer: 0, offset: 0, bytes: 0 }; element_bytes.len()];
        let mut buffer_bytes = Vec::with_capacity(grouping.buffer_count());
        for (buffer, planes) in grouping.groups().iter().enumerate() {
            let mut at = 0u64;
            for &plane in planes {
                let size = match plane_bytes {
                    Some(sizes) => sizes.get(plane).copied().unwrap_or(0),
                    None => (element_bytes.get(plane).copied().unwrap_or(0) as u64) * capacity as u64,
                };
                // never less than one element: a storage binding cannot be empty, and an asset with no elements is still bound
                let element = element_bytes.get(plane).copied().unwrap_or(0).max(1) as u64;
                let bytes = round_up(size.max(element), alignment);
                if let Some(placement) = placements.get_mut(plane) {
                    *placement = Placement { buffer, offset: at, bytes };
                }
                at += bytes;
            }
            buffer_bytes.push(at);
        }
        Self { element_bytes: element_bytes.to_vec(), placements, buffer_bytes, capacity, alignment }
    }

    /// One buffer for each plane, each exactly its bytes rounded up to a 4-byte word (what a buffer write takes), with no alignment between buffers to
    /// keep. It cannot fail.
    pub fn words(element_bytes: &[usize], capacity: usize) -> Self {
        Self::build(element_bytes, capacity, &Grouping::separate(element_bytes.len()), 4)
    }

    /// One buffer for each plane, at the alignment given.
    pub fn separate(element_bytes: &[usize], capacity: usize, alignment: u64) -> Result<Self, LayoutError> {
        Self::new(element_bytes, capacity, &Grouping::separate(element_bytes.len()), alignment)
    }

    /// One buffer for all the planes.
    pub fn merged(element_bytes: &[usize], capacity: usize, alignment: u64) -> Result<Self, LayoutError> {
        Self::new(element_bytes, capacity, &Grouping::merged(element_bytes.len()), alignment)
    }

    /// The same planes and grouping at another capacity (the planes grew or shrank past this one): the offsets change, so the buffers are made again.
    pub fn with_capacity(&self, capacity: usize) -> Self {
        // the grouping and the alignment came from a layout that was valid
        Self::build(&self.element_bytes, capacity, &self.grouping(), self.alignment)
    }

    /// The grouping this layout has.
    pub fn grouping(&self) -> Grouping {
        let mut groups = vec![Vec::new(); self.buffer_bytes.len()];
        let mut order: Vec<usize> = (0..self.placements.len()).collect();
        order.sort_by_key(|plane| self.placements[*plane].offset);
        for plane in order {
            groups[self.placements[plane].buffer].push(plane);
        }
        Grouping(groups)
    }

    /// Whether the planes sit in the same places in the same buffers as in `other`, whatever count each was made for: what decides that the contents of one
    /// can be written into the buffers of the other.
    pub fn same_placement(&self, other: &Self) -> bool {
        self.placements == other.placements && self.buffer_bytes == other.buffer_bytes
    }

    /// How many planes.
    pub fn plane_count(&self) -> usize {
        self.placements.len()
    }

    /// How many buffers.
    pub fn buffer_count(&self) -> usize {
        self.buffer_bytes.len()
    }

    /// How many elements each plane has room for.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The alignment every plane starts on.
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Whether `count` elements fit in every plane without the layout changing.
    pub fn fits(&self, count: usize) -> bool {
        count <= self.capacity
    }

    /// Where plane `plane` sits.
    pub fn placement(&self, plane: usize) -> Option<&Placement> {
        self.placements.get(plane)
    }

    /// The size in bytes of buffer `buffer`.
    pub fn buffer_bytes(&self, buffer: usize) -> Option<u64> {
        self.buffer_bytes.get(buffer).copied()
    }

    /// The size in bytes of each element of plane `plane`.
    pub fn element_bytes(&self, plane: usize) -> Option<usize> {
        self.element_bytes.get(plane).copied()
    }

    /// The byte offset, inside its buffer, of element `element` of plane `plane`. `None` if there is no such plane or `element` is greater than the capacity (the capacity itself gives the end of the plane).
    pub fn byte_offset(&self, plane: usize, element: usize) -> Option<u64> {
        if element > self.capacity {
            return None;
        }
        let placement = self.placements.get(plane)?;
        Some(placement.offset + (self.element_bytes[plane] as u64) * element as u64)
    }

    /// The start of each plane in units of `unit` bytes, for a shader that reads one buffer as an array of `unit`-byte elements (16 for a
    /// `vec4`, 4 for a word). `None` if a plane does not start on a multiple of `unit` or an offset does not fit in 32 bits.
    pub fn offsets_in(&self, unit: u64) -> Option<Vec<u32>> {
        if unit == 0 {
            return None;
        }
        self.placements.iter().map(|p| if p.offset % unit == 0 { u32::try_from(p.offset / unit).ok() } else { None }).collect()
    }

    /// Plane `plane` as a region of the buffer `buffers[placement.buffer]`: `buffers` are the buffers this layout describes, in its buffer order (whatever the
    /// caller's buffer type is). `None` if there is no such plane or the list is shorter than the layout's.
    pub fn region<'b, B>(&self, plane: usize, buffers: &'b [B]) -> Option<crate::region::Region<&'b B>> {
        let placement = self.placements.get(plane)?;
        Some(crate::region::Region::new(buffers.get(placement.buffer)?, placement.offset, placement.bytes))
    }

    /// Where `len` bytes at `offset` inside plane `plane` are: the buffer and the byte offset in that buffer. `None` if the plane does not exist or the
    /// range runs past the room the plane has.
    pub fn locate(&self, plane: usize, offset: u64, len: u64) -> Option<(usize, u64)> {
        let placement = self.placements.get(plane)?;
        if offset.checked_add(len)? > placement.bytes {
            return None;
        }
        Some((placement.buffer, placement.offset + offset))
    }

    /// The bytes of each buffer: the planes' bytes (one slice for each plane, whole) at their offsets, zero between and after. `None` if the number of
    /// planes is not the layout's, or a plane has more bytes than its room.
    pub fn assemble(&self, planes: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
        if planes.len() != self.plane_count() {
            return None;
        }
        let mut contents: Vec<Vec<u8>> = self.buffer_bytes.iter().map(|bytes| vec![0u8; usize::try_from(*bytes).unwrap_or(0)]).collect();
        for (plane, bytes) in planes.iter().enumerate() {
            let placement = self.placements.get(plane)?;
            let start = usize::try_from(placement.offset).ok()?;
            contents.get_mut(placement.buffer)?.get_mut(start..start.checked_add(bytes.len())?)?.copy_from_slice(bytes);
        }
        Some(contents)
    }
}

/// The bytes of one element of each plane, from the planes' real lengths in bytes: a plane whose element size is not fixed (a plane of a variable number of floats for each element) has the size its bytes give, and with no elements every plane takes the smallest size its binding allows (`min_sizes`).
pub fn element_bytes_from_lengths(plane_bytes: &[usize], count: usize, min_sizes: &[usize]) -> Vec<usize> {
    plane_bytes
        .iter()
        .enumerate()
        .map(|(plane, bytes)| if count == 0 { min_sizes.get(plane).copied().unwrap_or(4) } else { bytes.div_ceil(count) })
        .collect()
}

/// What a pass does with planes, for the planner: it reads some and writes some, in one dispatch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassUse {
    /// The planes the pass only reads.
    pub reads: Vec<usize>,
    /// The planes the pass writes (it may read them too).
    pub writes: Vec<usize>,
}

/// What the device allows the planes, after everything else in the shader's stage has taken its share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The most storage buffers the planes may use. At least the number of planes means no merging is needed.
    pub max_buffers: usize,
    /// The most bytes one storage binding holds (`max_storage_buffer_binding_size`).
    pub max_binding_bytes: u64,
}

/// How to choose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Strategy {
    /// Separate when the budget allows (each plane keeps its own buffer, size and access), merged only as far as it must be.
    #[default]
    Auto,
    /// Always one buffer for each plane (an error if the budget forbids it).
    Separate,
    /// As few buffers as the conflicts and the binding size allow, whatever the budget.
    Fewest,
}

/// Chooses which planes share a buffer.
///
/// A pass that writes a plane and reads another cannot have both in one buffer (a buffer is bound read-only or writable in a dispatch), so the planes of
/// each pass's `writes` are kept out of the buffers of the same pass's `reads`. Within that, planes are packed first-fit, largest first, into buffers of
/// at most `budget.max_binding_bytes`. `Auto` keeps the planes separate when `budget.max_buffers` allows it.
pub fn plan(element_bytes: &[usize], capacity: usize, passes: &[PassUse], budget: Budget, strategy: Strategy, alignment: u64) -> Result<Grouping, LayoutError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(LayoutError::BadAlignment(alignment));
    }
    let planes = element_bytes.len();
    let bytes: Vec<u64> = element_bytes.iter().map(|e| round_up((*e as u64) * capacity as u64, alignment)).collect();
    let separate_fits = planes <= budget.max_buffers;
    // a plane alone in a buffer is as large as its data is, whatever it was planned for: only a grouping that puts planes together is checked
    match strategy {
        Strategy::Separate if !separate_fits => return Err(LayoutError::TooManyBuffers { needed: planes, allowed: budget.max_buffers }),
        Strategy::Separate => return Ok(Grouping::separate(planes)),
        Strategy::Auto if separate_fits => return Ok(Grouping::separate(planes)),
        Strategy::Auto | Strategy::Fewest => {}
    }
    if let Some((plane, b)) = bytes.iter().enumerate().find(|(_, b)| **b > budget.max_binding_bytes) {
        return Err(LayoutError::PlaneTooLarge { plane, bytes: *b, limit: budget.max_binding_bytes });
    }
    // a plane a pass writes cannot share a buffer with a plane the same pass reads; two planes written in one pass are both bound writable
    let mut conflict = vec![vec![false; planes]; planes];
    for pass in passes {
        for &w in &pass.writes {
            for &r in &pass.reads {
                if w != r && w < planes && r < planes {
                    conflict[w][r] = true;
                    conflict[r][w] = true;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..planes).collect();
    order.sort_by_key(|plane| std::cmp::Reverse(bytes[*plane]));
    let mut groups: Vec<(Vec<usize>, u64)> = Vec::new();
    for plane in order {
        let slot = groups.iter().position(|(members, total)| *total + bytes[plane] <= budget.max_binding_bytes && members.iter().all(|m| !conflict[plane][*m]));
        match slot {
            Some(i) => {
                groups[i].0.push(plane);
                groups[i].1 += bytes[plane];
            }
            None => groups.push((vec![plane], bytes[plane])),
        }
    }
    if groups.len() > budget.max_buffers && strategy == Strategy::Auto {
        return Err(LayoutError::TooManyBuffers { needed: groups.len(), allowed: budget.max_buffers });
    }
    let mut groups: Vec<Vec<usize>> = groups.into_iter().map(|(mut members, _)| {
        members.sort_unstable();
        members
    }).collect();
    groups.sort_by_key(|members| members[0]);
    Grouping::new(groups, planes).ok_or(LayoutError::BadGrouping)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: [usize; 4] = [16, 16, 16, 192];

    #[test]
    fn assemble_puts_each_plane_at_its_offset_and_locate_checks_the_room() {
        let layout = PlaneLayout::merged(&[4, 8], 3, 16).unwrap();
        let a = [1u8; 12];
        let b = [2u8; 24];
        let buffers = layout.assemble(&[&a, &b]).unwrap();
        assert_eq!(buffers.len(), 1);
        let at = layout.placement(1).unwrap().offset as usize;
        assert_eq!(&buffers[0][..12], &a);
        assert_eq!(&buffers[0][12..at], &vec![0u8; at - 12][..]);
        assert_eq!(&buffers[0][at..at + 24], &b);
        assert!(layout.assemble(&[&a]).is_none());
        assert!(layout.assemble(&[&[0u8; 100], &b]).is_none());
        assert_eq!(layout.locate(1, 8, 16), Some((0, at as u64 + 8)));
        assert!(layout.locate(1, 8, 100).is_none());
        assert!(layout.locate(5, 0, 1).is_none());
    }

    #[test]
    fn a_plane_resolves_to_a_region_of_its_buffer() {
        let layout = PlaneLayout::merged(&[4, 8], 3, 16).unwrap();
        let buffers = ["only"];
        let region = layout.region(1, &buffers).unwrap();
        assert_eq!((*region.buffer, region.offset), ("only", layout.placement(1).unwrap().offset));
        assert!(layout.region(2, &buffers).is_none());
        assert!(layout.region(0, &[] as &[&str]).is_none());
    }

    #[test]
    fn a_layout_of_plane_bytes_gives_each_plane_what_it_has() {
        let layout = PlaneLayout::with_plane_bytes(&[16, 4], &[1600, 16], 100, &Grouping::merged(2), 256).unwrap();
        assert_eq!(layout.placement(0).unwrap().bytes, 1792);
        assert_eq!(layout.placement(1).unwrap().offset, 1792);
        assert_eq!(layout.placement(1).unwrap().bytes, 256);
        assert!(layout.fits(100) && !layout.fits(101));
    }

    #[test]
    fn element_sizes_come_from_the_bytes_or_the_minimums_when_empty() {
        assert_eq!(element_bytes_from_lengths(&[40, 192], 10, &[16, 16]), vec![4, 20]);
        assert_eq!(element_bytes_from_lengths(&[0, 0], 0, &[16, 192]), vec![16, 192]);
    }

    #[test]
    fn a_separate_layout_gives_each_plane_a_buffer_at_zero() {
        let layout = PlaneLayout::separate(&SIZES, 100, 256).unwrap();
        assert_eq!(layout.buffer_count(), 4);
        for plane in 0..4 {
            assert_eq!(layout.placement(plane).unwrap().offset, 0);
            assert_eq!(layout.placement(plane).unwrap().buffer, plane);
        }
        assert_eq!(layout.buffer_bytes(3), Some(19_200));
    }

    #[test]
    fn a_merged_layout_puts_each_plane_on_an_aligned_offset_in_one_buffer() {
        let layout = PlaneLayout::merged(&SIZES, 100, 256).unwrap();
        assert_eq!(layout.buffer_count(), 1);
        let offsets: Vec<u64> = (0..4).map(|p| layout.placement(p).unwrap().offset).collect();
        // 1600 bytes rounds to 1792; three of them, then the 19,200-byte plane
        assert_eq!(offsets, [0, 1792, 3584, 5376]);
        assert!(offsets.iter().all(|o| o % 256 == 0));
        assert_eq!(layout.buffer_bytes(0), Some(5376 + 19_200));
        assert_eq!(layout.byte_offset(1, 3), Some(1792 + 48));
        assert_eq!(layout.byte_offset(1, 101), None);
    }

    #[test]
    fn offsets_are_given_in_the_units_a_shader_indexes() {
        let layout = PlaneLayout::merged(&SIZES, 100, 256).unwrap();
        assert_eq!(layout.offsets_in(16), Some(vec![0, 112, 224, 336]));
        assert_eq!(layout.offsets_in(4), Some(vec![0, 448, 896, 1344]));
        assert_eq!(layout.offsets_in(0), None);
    }

    #[test]
    fn a_layout_with_a_new_capacity_keeps_its_grouping() {
        let layout = PlaneLayout::new(&SIZES, 10, &Grouping::new(vec![vec![0, 3], vec![1, 2]], 4).unwrap(), 16).unwrap();
        let grown = layout.with_capacity(1000);
        assert_eq!(grown.grouping(), layout.grouping());
        assert_eq!(grown.capacity(), 1000);
        assert!(grown.fits(1000) && !grown.fits(1001));
    }

    #[test]
    fn a_grouping_must_hold_each_plane_once() {
        assert!(Grouping::new(vec![vec![0, 1], vec![1, 2]], 3).is_none());
        assert!(Grouping::new(vec![vec![0], vec![2]], 3).is_none());
        assert!(Grouping::new(vec![vec![0], vec![]], 1).is_none());
        assert!(PlaneLayout::new(&SIZES, 1, &Grouping::separate(3), 16).is_err());
        assert!(PlaneLayout::separate(&SIZES, 1, 24).is_err());
    }

    fn budget(max_buffers: usize) -> Budget {
        Budget { max_buffers, max_binding_bytes: 128 << 20 }
    }

    #[test]
    fn auto_keeps_the_planes_separate_when_the_budget_allows() {
        let grouping = plan(&SIZES, 100, &[], budget(4), Strategy::Auto, 256).unwrap();
        assert_eq!(grouping, Grouping::separate(4));
    }

    #[test]
    fn auto_merges_when_the_budget_is_short() {
        let grouping = plan(&SIZES, 100, &[], budget(1), Strategy::Auto, 256).unwrap();
        assert_eq!(grouping.buffer_count(), 1);
    }

    #[test]
    fn a_pass_that_writes_one_plane_and_reads_another_keeps_them_apart() {
        // a deform reads the rest planes 0 and 1 and writes plane 2 (and reads nothing else)
        let passes = [PassUse { reads: vec![0, 1], writes: vec![2] }];
        let grouping = plan(&SIZES, 100, &passes, budget(2), Strategy::Auto, 256).unwrap();
        assert_eq!(grouping.buffer_count(), 2);
        let together = |a: usize, b: usize| grouping.groups().iter().any(|g| g.contains(&a) && g.contains(&b));
        assert!(together(0, 1));
        assert!(!together(0, 2) && !together(1, 2));
    }

    #[test]
    fn too_few_buffers_for_the_conflicts_is_an_error_not_a_bad_layout() {
        let passes = [PassUse { reads: vec![0, 1], writes: vec![2] }];
        let error = plan(&SIZES, 100, &passes, budget(1), Strategy::Auto, 256).unwrap_err();
        assert_eq!(error, LayoutError::TooManyBuffers { needed: 2, allowed: 1 });
        // `Fewest` ignores the budget and says what it found
        assert_eq!(plan(&SIZES, 100, &passes, budget(1), Strategy::Fewest, 256).unwrap().buffer_count(), 2);
    }

    #[test]
    fn the_binding_size_splits_a_buffer() {
        // 100 elements of 16 bytes round to 1,792; two fit in 4,000 bytes, three do not
        let tight = Budget { max_buffers: 1, max_binding_bytes: 4000 };
        let error = plan(&[16, 16, 16], 100, &[], tight, Strategy::Auto, 256).unwrap_err();
        assert_eq!(error, LayoutError::TooManyBuffers { needed: 2, allowed: 1 });
        let grouping = plan(&[16, 16, 16], 100, &[], Budget { max_buffers: 2, ..tight }, Strategy::Auto, 256).unwrap();
        assert_eq!(grouping.buffer_count(), 2);
    }

    #[test]
    fn a_plane_larger_than_a_binding_is_named_when_planes_must_share() {
        // with room for a buffer each there is nothing to refuse: a plane alone is as large as its data, and no grouping changes that
        let alone = plan(&SIZES, 1_000_000, &[], Budget { max_buffers: 8, max_binding_bytes: 128 << 20 }, Strategy::Auto, 256).unwrap();
        assert_eq!(alone.buffer_count(), 4);
        let error = plan(&SIZES, 1_000_000, &[], Budget { max_buffers: 2, max_binding_bytes: 128 << 20 }, Strategy::Auto, 256).unwrap_err();
        assert_eq!(error, LayoutError::PlaneTooLarge { plane: 3, bytes: 192_000_000, limit: 128 << 20 });
    }

    #[test]
    fn separate_strategy_refuses_a_short_budget() {
        assert!(plan(&SIZES, 10, &[], budget(3), Strategy::Separate, 16).is_err());
    }
}
