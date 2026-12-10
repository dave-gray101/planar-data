//! Planes placed in buffers by a [`PlaneLayout`]: one buffer each, all in one, or grouped.
//!
//! [`PlacedBuffers`] is the general form (one buffer per plane is the layout of [`Grouping::separate`]): it makes the buffers a
//! [`planar_data::layout::PlaneLayout`] describes, writes each plane at its offset, sends dirty ranges to the right place, and binds each *buffer*
//! once (so a merged layout is one storage binding however many planes it holds). The shader reads plane `p` at the offset the layout gives
//! ([`offset_table`]); the planes themselves are not interpreted.
//!
//! Nothing here knows what the planes hold. The buffers are `STORAGE | COPY_DST | COPY_SRC`, like [`PLANE_USAGES`].

use planar_data::dirty::PlanarDirty;
use planar_data::layout::{Grouping, PlaneLayout};
use planar_data::region::Region;
use planar_data::revision::Revision;

use crate::{Error, PLANE_USAGES, bind_entry, layout_entry};

/// How many planes the offset table of a shared layout holds (a uniform `array<vec4<u32>, 2>`); a layout of more planes cannot share buffers.
pub const OFFSET_TABLE_PLANES: usize = 8;

/// The unit the offset table counts in: a shader reads a shared buffer as `array<vec4<f32>>` (16 bytes), and a plane starts on a multiple of it.
pub const OFFSET_UNIT: u64 = 16;

/// Whether any buffer of `layout` holds more than one plane, so that a shader needs the offset table.
pub fn is_shared(layout: &PlaneLayout) -> bool {
    layout.buffer_count() < layout.plane_count()
}

/// The offset table of a shared `layout`: where each plane starts in units of [`OFFSET_UNIT`] bytes, zero-padded to [`OFFSET_TABLE_PLANES`]. `None` if
/// the layout is not shared, has more planes than the table holds, or a plane does not start on a multiple of the unit.
pub fn offset_table(layout: &PlaneLayout) -> Option<[u32; OFFSET_TABLE_PLANES]> {
    if !is_shared(layout) {
        return None;
    }
    let offsets = layout.offsets_in(OFFSET_UNIT)?;
    let mut table = [0u32; OFFSET_TABLE_PLANES];
    table.get_mut(..offsets.len())?.copy_from_slice(&offsets);
    Some(table)
}

/// One plane as a region of a wgpu buffer: [`planar_data::region::Region`] of a `&wgpu::Buffer`, with what needs wgpu (binding, copying). Code that takes
/// planes takes these, so it works whether each plane has a buffer of its own (offset 0) or planes share buffers.
#[derive(Clone, Copy, Debug)]
pub struct PlaneRef<'a> {
    /// The buffer that holds the plane.
    pub buffer: &'a wgpu::Buffer,
    /// The plane's first byte in the buffer.
    pub offset: u64,
    /// The plane's size in bytes.
    pub size: u64,
}

impl<'a> From<Region<&'a wgpu::Buffer>> for PlaneRef<'a> {
    fn from(region: Region<&'a wgpu::Buffer>) -> Self {
        Self { buffer: region.buffer, offset: region.offset, size: region.size }
    }
}

impl<'a> PlaneRef<'a> {
    /// A buffer that is one whole plane.
    pub fn whole(buffer: &'a wgpu::Buffer) -> Self {
        Self { buffer, offset: 0, size: buffer.size() }
    }

    /// The region, without the wgpu methods.
    pub fn region(&self) -> Region<&'a wgpu::Buffer> {
        Region::new(self.buffer, self.offset, self.size)
    }

    /// `len` bytes starting `from` bytes into the plane, as a region of the same buffer (`None` if they run past it).
    pub fn sub(&self, from: u64, len: u64) -> Option<Self> {
        self.region().sub(from, len).map(Self::from)
    }

    /// The plane as a bindable range of its buffer: the whole buffer when it is alone in it.
    pub fn binding(&self) -> wgpu::BufferBinding<'a> {
        let size = if self.region().is_whole(self.buffer.size()) { None } else { std::num::NonZeroU64::new(self.size) };
        wgpu::BufferBinding { buffer: self.buffer, offset: self.offset, size }
    }

    /// The plane as a resource of a bind group entry.
    pub fn resource(&self) -> wgpu::BindingResource<'a> {
        wgpu::BindingResource::Buffer(self.binding())
    }

    /// Copies `size` bytes (the rest of the plane when `None`) starting `from` bytes into this plane to `to` bytes into `destination`.
    pub fn copy_to(&self, encoder: &mut wgpu::CommandEncoder, from: u64, destination: &wgpu::Buffer, to: u64, size: Option<u64>) {
        let size = size.unwrap_or(self.size.saturating_sub(from));
        encoder.copy_buffer_to_buffer(self.buffer, self.offset + from, destination, to, size);
    }

    /// Copies bytes from `source` (starting `from` bytes into it) into this plane at `to` bytes into it.
    pub fn copy_from(&self, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer, from: u64, to: u64, size: u64) {
        encoder.copy_buffer_to_buffer(source, from, self.buffer, self.offset + to, size);
    }

    /// Writes `bytes` at `at` bytes into the plane; `None` if they would run past it.
    pub fn write(&self, queue: &wgpu::Queue, at: u64, bytes: &[u8]) -> Option<()> {
        self.sub(at, bytes.len() as u64)?;
        queue.write_buffer(self.buffer, self.offset + at, bytes);
        Some(())
    }
}

/// The buffers a layout describes, with the count of elements and the revision of their contents.
#[derive(Debug, Clone)]
pub struct PlacedBuffers {
    buffers: Vec<wgpu::Buffer>,
    /// The offset table, when planes share a buffer: a uniform of [`OFFSET_TABLE_PLANES`] offsets in units of [`OFFSET_UNIT`] bytes (see [`offset_table`]).
    offsets: Option<wgpu::Buffer>,
    layout: PlaneLayout,
    count: usize,
    revision: Revision,
}

/// Why placed buffers could not be made or written.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlacedError {
    /// The planes and the layout do not agree: a different number of planes, or more elements than the layout has room for.
    Mismatch,
    /// A write failed (see [`Error`]).
    Write(Error),
}

impl std::fmt::Display for PlacedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Mismatch => write!(f, "the planes do not match the layout (their number, or more elements than it has room for)"),
            Self::Write(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PlacedError {}

impl From<Error> for PlacedError {
    fn from(error: Error) -> Self {
        Self::Write(error)
    }
}

/// The visibility of planes bound as storage: WebGPU forbids a writable storage buffer in the vertex stage (a native device made with WebGPU's limits
/// rejects it too), so writable planes are for compute alone on every target.
pub fn plane_visibility(read_only: bool) -> wgpu::ShaderStages {
    if read_only { wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE } else { wgpu::ShaderStages::COMPUTE }
}

/// The layout entries of planes whose bindings promise `min_sizes`, grouped as `grouping`: each buffer once, at the buffer's index. `None` if the grouping
/// does not hold exactly those planes.
pub fn grouping_entries(min_sizes: &[usize], grouping: &Grouping, read_only: bool) -> Option<Vec<wgpu::BindGroupLayoutEntry>> {
    let layout = PlaneLayout::new(min_sizes, 1, grouping, wgpu::COPY_BUFFER_ALIGNMENT).ok()?;
    Some(layout_entries(&layout, plane_visibility(read_only), read_only))
}

/// The names of a layout's buffers: a buffer of one plane is named for it, a shared one for the planes it holds.
pub fn buffer_labels(layout: &PlaneLayout, plane_names: &[&str]) -> Vec<String> {
    layout
        .grouping()
        .groups()
        .iter()
        .map(|planes| match planes.as_slice() {
            [only] => plane_names.get(*only).copied().unwrap_or("plane").to_string(),
            _ => "planar planes".to_string(),
        })
        .collect()
}

/// Bind groups kept for one set of buffers, one for each layout asked for. A bind group names buffers, not their contents, so it stays valid while the
/// buffers are these; clones of the cache share it, as clones of the buffers share the buffers. Generic over the layout and group types so that an
/// engine with its own wrappers keeps their identities.
#[derive(Debug)]
pub struct BindGroupCache<L = wgpu::BindGroupLayout, G = wgpu::BindGroup> {
    groups: std::sync::Arc<std::sync::Mutex<Vec<(L, G)>>>,
}

impl<L, G> Clone for BindGroupCache<L, G> {
    fn clone(&self) -> Self {
        Self { groups: std::sync::Arc::clone(&self.groups) }
    }
}

impl<L, G> Default for BindGroupCache<L, G> {
    fn default() -> Self {
        Self { groups: std::sync::Arc::default() }
    }
}

impl<L: Clone + PartialEq, G: Clone> BindGroupCache<L, G> {
    /// How many groups are kept: a layout made again (a pipeline rebuilt) leaves its old group here, so a handful is kept and a longer list starts over.
    const MAX: usize = 8;

    /// The group made for `layout`, or the one `make` builds, which is then kept.
    pub fn get_or_make(&self, layout: &L, make: impl FnOnce() -> G) -> G {
        // a poisoned lock only means a thread panicked while holding it: the cache is still a list of groups
        let mut groups = self.groups.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, group)) = groups.iter().find(|(made_for, _)| made_for == layout) {
            return group.clone();
        }
        let group = make();
        if groups.len() >= Self::MAX {
            groups.clear();
        }
        groups.push((layout.clone(), group.clone()));
        group
    }
}

/// The layout entries that bind each buffer of `layout` once, at bindings `0..buffers`, as storage (`read_only` or writable) for the stages in
/// `visibility`. The smallest binding is the plane's element size for a buffer of one plane, and none for a shared buffer, which the shader reads in whatever unit it indexes by.
pub fn layout_entries(layout: &PlaneLayout, visibility: wgpu::ShaderStages, read_only: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
    let ty = wgpu::BufferBindingType::Storage { read_only };
    let grouping = layout.grouping();
    let mut entries: Vec<wgpu::BindGroupLayoutEntry> = grouping
        .groups()
        .iter()
        .enumerate()
        .map(|(buffer, planes)| {
            // a buffer of one plane can promise that plane's element size; a shared buffer is read as whatever unit the shader indexes it by, so it
            // promises nothing (a minimum of the smallest plane's element would reject a shader that reads it as `vec4`s)
            let min = match planes.as_slice() {
                [only] => layout.element_bytes(*only).unwrap_or(0) as u64,
                _ => 0,
            };
            layout_entry(buffer as u32, ty, visibility, min)
        })
        .collect();
    if is_shared(layout) {
        // the offset table, after the buffers
        entries.push(layout_entry(grouping.buffer_count() as u32, wgpu::BufferBindingType::Uniform, visibility, (OFFSET_TABLE_PLANES * 4) as u64));
    }
    entries
}

/// The uniform buffer holding the offset table of `layout`: `None` when planes do not share a buffer, an error when they do and the table cannot hold them.
fn make_offsets(device: &wgpu::Device, layout: &PlaneLayout) -> Result<Option<wgpu::Buffer>, PlacedError> {
    use wgpu::util::DeviceExt;
    if !is_shared(layout) {
        return Ok(None);
    }
    let table = offset_table(layout).ok_or(PlacedError::Mismatch)?;
    Ok(Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("planar offset table"),
        contents: bytemuck::cast_slice(&table),
        usage: wgpu::BufferUsages::UNIFORM,
    })))
}

impl PlacedBuffers {
    /// Buffers for `layout`, filled with `planes` (each plane's bytes, in plane order), for `count` elements. `labels` name the buffers.
    pub fn new(device: &wgpu::Device, labels: &[&str], layout: PlaneLayout, planes: &[&[u8]], count: usize) -> Result<Self, PlacedError> {
        if !layout.fits(count) || planes.len() != layout.plane_count() {
            return Err(PlacedError::Mismatch);
        }
        let contents = layout.assemble(planes).ok_or(PlacedError::Mismatch)?;
        let buffers = contents
            .iter()
            .enumerate()
            .map(|(index, bytes)| {
                use wgpu::util::DeviceExt;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: labels.get(index).copied(), contents: bytes, usage: PLANE_USAGES })
            })
            .collect();
        let offsets = make_offsets(device, &layout)?;
        Ok(Self { buffers, offsets, layout, count, revision: Revision::next() })
    }

    /// One buffer for each plane, made from the planes' bytes (each plane's label and bytes), for `count` elements: the layout a plane with a buffer
    /// of its own has. The element size of a plane is what its bytes give.
    pub fn separate(device: &wgpu::Device, planes: &[(&str, &[u8])], count: usize) -> Result<Self, PlacedError> {
        let sizes: Vec<u64> = planes.iter().map(|(_, bytes)| bytes.len() as u64).collect();
        let layout = separate_layout(&sizes, count);
        let labels: Vec<&str> = planes.iter().map(|(name, _)| *name).collect();
        let bytes: Vec<&[u8]> = planes.iter().map(|(_, bytes)| *bytes).collect();
        Self::new(device, &labels, layout, &bytes, count)
    }

    /// Zero-filled buffers, one for each plane, of the sizes given (a label and a size in bytes for each plane), for `count` elements. A buffer may
    /// be larger than `count` elements need: it is a capacity, and [`Self::fits`] says whether another set of sizes can be written into it.
    pub fn separate_zeroed(device: &wgpu::Device, sizes: &[(&str, u64)], count: usize) -> Result<Self, PlacedError> {
        let bytes: Vec<u64> = sizes.iter().map(|(_, size)| *size).collect();
        let labels: Vec<&str> = sizes.iter().map(|(name, _)| *name).collect();
        Self::zeroed(device, &labels, separate_layout(&bytes, count), count)
    }

    /// Whether planes that need `needed` bytes each (in plane order) can be written into these buffers: the same number of planes, each placed with at
    /// least that many bytes, and every buffer writable. The elements past the count are not read by a shader that indexes below the count.
    pub fn fits(&self, needed: &[u64]) -> bool {
        self.layout.plane_count() == needed.len()
            && needed.iter().enumerate().all(|(plane, bytes)| self.capacity(plane).is_some_and(|capacity| capacity >= *bytes))
            && self.buffers.iter().all(|buffer| buffer.usage().contains(wgpu::BufferUsages::COPY_DST))
    }

    /// The bytes placed for plane `plane`, or `None` if there is no such plane.
    pub fn capacity(&self, plane: usize) -> Option<u64> {
        Some(self.layout.placement(plane)?.bytes)
    }

    /// How many planes there are.
    pub fn plane_count(&self) -> usize {
        self.layout.plane_count()
    }

    /// Zero-filled buffers for `layout`, for `count` elements (fill them with a compute pass or [`Self::write_ranges`]).
    pub fn zeroed(device: &wgpu::Device, labels: &[&str], layout: PlaneLayout, count: usize) -> Result<Self, PlacedError> {
        if !layout.fits(count) {
            return Err(PlacedError::Mismatch);
        }
        let buffers = (0..layout.buffer_count())
            .map(|index| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: labels.get(index).copied(),
                    size: layout.buffer_bytes(index).unwrap_or(0).max(wgpu::COPY_BUFFER_ALIGNMENT),
                    usage: PLANE_USAGES,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let offsets = make_offsets(device, &layout)?;
        Ok(Self { buffers, offsets, layout, count, revision: Revision::next() })
    }

    /// The layout the buffers have.
    pub fn layout(&self) -> &PlaneLayout {
        &self.layout
    }

    /// Whether the buffers can take a whole rewrite of planes laid out as `layout` with `count` elements, in place: the same layout and count, and every
    /// buffer the size, and with the usage, a write needs (a buffer made by other means, a pass's output, can be another size).
    pub fn can_rewrite(&self, layout: &PlaneLayout, count: usize) -> bool {
        self.count == count
            && self.layout == *layout
            && self.buffers.iter().enumerate().all(|(index, buffer)| {
                buffer.size() == layout.buffer_bytes(index).unwrap_or(0).max(wgpu::COPY_BUFFER_ALIGNMENT) && buffer.usage().contains(wgpu::BufferUsages::COPY_DST)
            })
    }

    /// Writes `bytes` at byte `offset` inside plane `plane`, wherever the layout put the plane. Does not touch the revision (see [`Self::bump_revision`]).
    pub fn write(&self, queue: &wgpu::Queue, plane: usize, offset: u64, bytes: &[u8]) -> Result<(), PlacedError> {
        let (buffer, at) = self.layout.locate(plane, offset, bytes.len() as u64).ok_or(PlacedError::Mismatch)?;
        let buffer = self.buffers.get(buffer).ok_or(PlacedError::Mismatch)?;
        crate::write_plane(queue, plane, buffer, at, bytes)?;
        Ok(())
    }

    /// The same buffers with a new count and layout, for buffers a caller made and filled by other means.
    /// `offsets` is the offset table's uniform when the layout is shared (see [`Self::offsets`]).
    pub fn from_buffers(buffers: Vec<wgpu::Buffer>, offsets: Option<wgpu::Buffer>, layout: PlaneLayout, count: usize) -> Self {
        Self { buffers, offsets, layout, count, revision: Revision::next() }
    }

    /// The offset table's uniform, when planes share a buffer: bound after the buffers (at binding `buffers.len()`), it tells a shader where each plane starts.
    pub fn offsets(&self) -> Option<&wgpu::Buffer> {
        self.offsets.as_ref()
    }

    /// Plane `plane` as a binding of its own: its bytes in whatever buffer holds it (the whole buffer when it is alone in one). A pass that reads or
    /// writes the plane with a shader written for one buffer per plane binds this, and works unchanged when planes share buffers; it still takes one
    /// binding per plane, so a pass short of storage bindings reads the shared buffer through the offset table instead (see [`Self::bind_entries`]).
    pub fn plane_binding(&self, plane: usize) -> Option<wgpu::BufferBinding<'_>> {
        Some(self.plane_ref(plane)?.binding())
    }

    /// Plane `plane` as a region of its buffer.
    pub fn plane_ref(&self, plane: usize) -> Option<PlaneRef<'_>> {
        self.layout.region(plane, &self.buffers).map(PlaneRef::from)
    }

    /// The bind group entries of every plane as a binding of its own, plane `i` at binding `i`: the form of a layout with one entry for each plane
    /// (see [`grouping_entries`] with [`Grouping::separate`]).
    pub fn plane_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        (0..self.layout.plane_count())
            .filter_map(|plane| Some(wgpu::BindGroupEntry { binding: plane as u32, resource: wgpu::BindingResource::Buffer(self.plane_binding(plane)?) }))
            .collect()
    }

    /// The bind group entries for all of this: each buffer at its index, then the offset table when the layout is shared. Matches [`layout_entries`].
    pub fn bind_entries(&self) -> Vec<wgpu::BindGroupEntry<'_>> {
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = self.buffers.iter().enumerate().map(|(binding, buffer)| bind_entry(binding as u32, buffer)).collect();
        if let Some(offsets) = &self.offsets {
            entries.push(bind_entry(self.buffers.len() as u32, offsets));
        }
        entries
    }

    /// The buffers, in the layout's buffer order.
    pub fn buffers(&self) -> &[wgpu::Buffer] {
        &self.buffers
    }

    /// The buffer that holds plane `plane` and the plane's first byte in it. A plane in a buffer of its own is at offset 0.
    pub fn plane(&self, plane: usize) -> Option<(&wgpu::Buffer, u64)> {
        let placement = self.layout.placement(plane)?;
        Some((self.buffers.get(placement.buffer)?, placement.offset))
    }

    /// How many elements each plane holds.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Says that the planes now hold `count` elements (written in place, as by a pass), and that the contents changed. `false` if the layout has no room.
    pub fn set_count(&mut self, count: usize) -> bool {
        if !self.layout.fits(count) {
            return false;
        }
        self.count = count;
        self.bump_revision();
        true
    }

    /// Identifies the contents of the buffers: [`Self::rewrite`], [`Self::write_patches`], [`Self::write_ranges`] and [`Self::set_count`] change it. A
    /// write through [`Self::write`], a [`PlaneRef`] or a GPU pass does not: call [`Self::bump_revision`] after those.
    pub fn revision(&self) -> Revision {
        self.revision
    }

    /// Says that the contents changed, for a write made by other means.
    pub fn bump_revision(&mut self) {
        self.revision = Revision::next();
    }

    /// Writes every plane whole in place (`planes` are their bytes, one slice for each) and bumps the revision. Nothing is written unless every plane
    /// fits its placement.
    pub fn rewrite(&mut self, queue: &wgpu::Queue, planes: &[&[u8]]) -> Result<(), PlacedError> {
        if planes.len() != self.layout.plane_count() || self.buffers.len() != self.layout.buffer_count() {
            return Err(PlacedError::Mismatch);
        }
        let mut writes = Vec::with_capacity(planes.len());
        for (plane, bytes) in planes.iter().enumerate() {
            let placement = self.layout.placement(plane).filter(|placement| bytes.len() as u64 <= placement.bytes).ok_or(PlacedError::Mismatch)?;
            writes.push((self.buffers.get(placement.buffer).ok_or(PlacedError::Mismatch)?, placement.offset, bytes));
        }
        for (buffer, offset, bytes) in writes {
            queue.write_buffer(buffer, offset, bytes);
        }
        self.bump_revision();
        Ok(())
    }

    /// Writes `patches` (bytes of ranges of planes, see [`planar_data::patch`]) in place, and bumps the revision if any was written. A patch that does not
    /// fit its plane (the planes were resized since) is skipped and returned in the list of errors; the whole upload has its data.
    pub fn write_patches(&mut self, queue: &wgpu::Queue, patches: &[planar_data::patch::Patch]) -> Vec<(usize, PlacedError)> {
        let mut skipped = Vec::new();
        let mut written = false;
        for patch in patches {
            match self.write(queue, patch.plane, patch.offset, &patch.bytes) {
                Ok(()) => written = true,
                Err(error) => skipped.push((patch.plane, error)),
            }
        }
        if written {
            self.bump_revision();
        }
        skipped
    }

    /// Sends the ranges of `dirty` (in elements) of `planes`, each at its plane's offset, and bumps the revision if any was sent. A dirty set that says a
    /// plane changed length is refused ([`Error::Resized`]). A range outside its plane's placement is an error, and nothing after it is sent.
    pub fn write_ranges<T: bytemuck::NoUninit>(&mut self, queue: &wgpu::Queue, planes: &[&[T]], dirty: &PlanarDirty) -> Result<(), PlacedError> {
        if dirty.resized() {
            return Err(Error::Resized.into());
        }
        let mut written = false;
        let mut send = || {
            for (plane, data) in planes.iter().enumerate() {
                for range in dirty.ranges(plane) {
                    if let Some((offset, bytes)) = planar_data::dirty::plane_range(data, range.clone()) {
                        let size = self.capacity(plane).ok_or(PlacedError::Mismatch)?;
                        let end = offset + bytes.len() as u64;
                        if end > size {
                            return Err(PlacedError::Write(Error::OutOfBounds { plane, end, size }));
                        }
                        self.write(queue, plane, offset, &bytes)?;
                        written = true;
                    }
                }
            }
            Ok(())
        };
        let result = send();
        if written {
            self.bump_revision();
        }
        result
    }

    /// The layout of the bind group: each buffer once, at bindings `0..buffers`.
    pub fn bind_group_layout(&self, device: &wgpu::Device, label: &str, visibility: wgpu::ShaderStages, read_only: bool) -> wgpu::BindGroupLayout {
        let entries = layout_entries(&self.layout, visibility, read_only);
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &entries })
    }

    /// The buffers bound whole, buffer `i` at binding `i`, to a layout made by [`Self::bind_group_layout`].
    pub fn bind_group(&self, device: &wgpu::Device, label: &str, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &self.bind_entries() })
    }
}

/// The layout of one buffer for each plane, the planes being `plane_bytes` bytes (the element size of each is what that gives for `count`).
fn separate_layout(plane_bytes: &[u64], count: usize) -> PlaneLayout {
    let lengths: Vec<usize> = plane_bytes.iter().map(|bytes| usize::try_from(*bytes).unwrap_or(usize::MAX)).collect();
    let elements = planar_data::layout::element_bytes_from_lengths(&lengths, count, &vec![4; lengths.len()]);
    PlaneLayout::with_plane_bytes(&elements, plane_bytes, count, &Grouping::separate(plane_bytes.len()), wgpu::COPY_BUFFER_ALIGNMENT)
        .unwrap_or_else(|_| PlaneLayout::words(&elements, count))
}
