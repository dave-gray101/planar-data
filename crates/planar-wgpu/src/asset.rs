//! The GPU side of one planar asset: its placed planes, and the step that keeps them in step with the
//! asset when it is prepared again. No engine: an engine's render-asset step (Bevy's, say) calls [`PlanarBuffers::prepare`] and wraps what it gets.

use planar_data::layout::{LayoutError, PlaneLayout, element_bytes_from_lengths};

use crate::placed::{PlacedBuffers, PlacedError, is_shared};
use crate::policy::PlacementPolicy;

/// What [`PlanarBuffers::prepare`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preparation {
    /// The planes were written into the buffers there were: no allocation, and the bind groups made from the buffers are still valid. Only the
    /// revision is new.
    Rewritten,
    /// New buffers were made: whatever was made from the old ones (bind groups) is stale.
    Created,
}

/// The layout the planes of an asset take: where `policy` puts them on a device with `limits`, or one word-aligned buffer each without a policy.
/// `plane_bytes` is each plane's real length in bytes (see [`element_bytes_from_lengths`]), `min_sizes` what each plane's binding promises. The error,
/// if any, says why the planes could not be placed as the policy asked (the layout is then one buffer each); the caller logs it.
pub fn layout_for(
    policy: Option<&PlacementPolicy>,
    min_sizes: &[usize],
    plane_bytes: &[usize],
    count: usize,
    limits: &wgpu::Limits,
) -> (PlaneLayout, Option<LayoutError>) {
    let element_bytes = element_bytes_from_lengths(plane_bytes, count, min_sizes);
    match policy {
        Some(policy) => policy.layout(min_sizes, &element_bytes, count, limits),
        None => (PlaneLayout::words(&element_bytes, count), None),
    }
}

/// The placed planes of an asset. What is drawn from them, and any buffer that goes with them (the arguments of an indirect draw, say), is the
/// renderer's: it keeps those in step by [`Preparation`] and by the planes' revision.
#[derive(Debug, Clone)]
pub struct PlanarBuffers {
    placed: PlacedBuffers,
}

impl PlanarBuffers {
    /// Buffers for `slices` (each plane's bytes, in plane order) laid out as `layout`, reusing those of `previous` when they can take the planes whole:
    /// the same layout and count, and buffers that allow writes. Then the planes are written into them. Otherwise new buffers are made.
    pub fn prepare(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        previous: Option<&Self>,
        plane_names: &[&str],
        slices: &[&[u8]],
        layout: PlaneLayout,
        count: usize,
    ) -> Result<(Self, Preparation), PlacedError> {
        // A modified asset of the same length is written into the buffers it already has. The queue runs the writes in submission order, so work already
        // submitted finishes against the old contents. What must be told is the consumers that cache by contents, by revision.
        if let Some(previous) = previous
            && previous.placed.can_rewrite(&layout, count)
        {
            let mut placed = previous.placed.clone();
            if placed.rewrite(queue, slices).is_ok() {
                return Ok((Self { placed }, Preparation::Rewritten));
            }
        }
        let names = crate::placed::buffer_labels(&layout, plane_names);
        let labels: Vec<&str> = names.iter().map(String::as_str).collect();
        let placed = PlacedBuffers::new(device, &labels, layout, slices, count)?;
        Ok((Self { placed }, Preparation::Created))
    }

    /// Buffers some pass made and filled: `placed` as it is.
    pub fn from_placed(placed: PlacedBuffers) -> Self {
        Self { placed }
    }

    /// The placed planes.
    pub fn placed(&self) -> &PlacedBuffers {
        &self.placed
    }

    /// The placed planes, to write or give a new revision.
    pub fn placed_mut(&mut self) -> &mut PlacedBuffers {
        &mut self.placed
    }

    /// The index of the buffer that is plane number `plane` whole: `None` when the plane shares its buffer with others (the buffer is not the plane) or
    /// there is no such plane.
    pub fn sole_buffer(&self, plane: usize) -> Option<usize> {
        let placement = self.placed.layout().placement(plane)?;
        let alone = self.placed.layout().grouping().groups().get(placement.buffer).is_some_and(|group| group.len() == 1);
        alone.then_some(placement.buffer)
    }

    /// The index of the buffer that holds plane number `plane`, alone or shared.
    pub fn holder_index(&self, plane: usize) -> Option<usize> {
        Some(self.placed.layout().placement(plane)?.buffer)
    }

    /// Whether any buffer holds more than one plane.
    pub fn is_shared(&self) -> bool {
        is_shared(self.placed.layout())
    }
}
