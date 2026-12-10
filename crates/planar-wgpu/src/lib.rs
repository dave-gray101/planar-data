//! Planar data on the GPU, for wgpu, with no engine.
//!
//! [`placed::PlacedBuffers`] holds a set of planes in GPU buffers, one buffer each or sharing buffers as a [`planar_data::layout::PlaneLayout`] says, with the
//! count of elements and a [`planar_data::revision::Revision`] that identifies their contents (see [`placed::PlacedBuffers::revision`] for which writes change it). [`placed::PlacedBuffers::separate`] makes the
//! one-buffer-per-plane form from the planes' bytes. [`placed::PlaneRef`] is a plane wherever it sits. [`placed::PlacedBuffers::write_ranges`] sends the ranges a
//! `PlanarDirty` holds, in place.
//!
//! This crate keeps buffers in step with planes; it marks nothing. What was written is `planar-data`'s dirty ranges, and when to send it is the
//! caller's (an engine's render-asset step, or a loop of your own).

pub mod asset;
pub mod placed;
pub mod policy;

/// What the buffers of a plane must allow for it to be written in place and read back.
pub const PLANE_USAGES: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

/// Why planes could not be sent.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A write does not fit its plane's buffer: the planes were resized, and the buffers must be made again ([`placed::PlacedBuffers::new`]).
    OutOfBounds {
        /// The plane's index.
        plane: usize,
        /// The end of the write, in bytes.
        end: u64,
        /// The buffer's size, in bytes.
        size: u64,
    },
    /// The dirty set says a plane changed length ([`planar_data::dirty::PlanarDirty::resized`]): ranges cannot be sent, the buffers must be made again.
    Resized,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Resized => write!(f, "a plane changed length: its ranges cannot be sent, the planes are sent whole"),
            Self::OutOfBounds { plane, end, size } => {
                write!(f, "a write to plane {plane} ends at byte {end}, past its buffer's {size} bytes: the planes were resized")
            }
        }
    }
}

impl std::error::Error for Error {}

/// The layout entry of a buffer binding: `ty` (storage, read-only or not, or uniform), the stages that see it, and the smallest binding in bytes
/// (zero for no minimum). Single-sourced here so that the planes' layout, a lookup table's and a compute pass's are built the same way.
pub fn layout_entry(binding: u32, ty: wgpu::BufferBindingType, visibility: wgpu::ShaderStages, min_binding_size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: wgpu::BufferSize::new(min_binding_size) },
        count: None,
    }
}

/// The bind group entry of the whole of `buffer` at `binding`.
pub fn bind_entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }
}

/// Writes `bytes` into `buffer` (plane number `plane`, for the error) at byte `offset`, if they fit inside it. These free functions take
/// `&wgpu::Buffer`, so an engine's buffer type that dereferences to one (Bevy's `Buffer`) is used as it is, and keeps its identity.
pub fn write_plane(queue: &wgpu::Queue, plane: usize, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) -> Result<(), Error> {
    let end = offset + bytes.len() as u64;
    if end > buffer.size() {
        return Err(Error::OutOfBounds { plane, end, size: buffer.size() });
    }
    queue.write_buffer(buffer, offset, bytes);
    Ok(())
}
