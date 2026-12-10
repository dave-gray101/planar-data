//! How the planes of an asset are placed in buffers on a device: one buffer each, or sharing buffers so a shader needs fewer storage bindings.
//!
//! A shader stage may use only so many storage buffers (WebGPU's default is 8; a desktop adapter often offers 16 or more), and the planes are only some of
//! the buffers a pass binds. [`PlacementPolicy`] says how many bindings the *rest* of the pass takes and which planes each pass reads and writes; with the
//! device's limits it gives a [`Grouping`]: separate when there is room (nothing changes), merged only as far as it must be. It takes the planes' element
//! sizes, not the data.
//!
//! An engine wraps this in its own resource type (the policy itself needs no engine).

use planar_data::layout::{Budget, Grouping, LayoutError, PassUse, PlaneLayout, Strategy, plan};

/// The bytes planes are aligned to in a shared buffer at least: a `vec4` element is read at 16.
const MIN_SHARED_ALIGNMENT: u64 = 16;

/// What an app tells the planes' placement about itself. The default places each plane in its own buffer unless the device cannot bind that many.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PlacementPolicy {
    /// Separate when the device allows, merged only as far as it must be ([`Strategy::Auto`]); or always separate, or always as few buffers as possible.
    pub strategy: Strategy,
    /// How many storage bindings the pass that uses the most takes *besides* the planes (an index buffer, a table of records, a lookup table, ..).
    pub reserved_bindings: usize,
    /// Which planes each pass reads and writes, so that a plane a pass writes is not put in a buffer with one it reads.
    pub passes: Vec<PassUse>,
    /// How many elements the grouping is checked to hold against the device's binding size. More elements than that in a merged layout is refused by the device.
    pub nominal_capacity: usize,
}

impl Default for PlacementPolicy {
    fn default() -> Self {
        Self { strategy: Strategy::Auto, reserved_bindings: 0, passes: Vec::new(), nominal_capacity: 4 << 20 }
    }
}

impl PlacementPolicy {
    /// The policy with `strategy` (see [`Strategy`]).
    #[must_use]
    pub fn with_strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// The policy with `reserved_bindings` storage bindings kept for the pass that uses the most besides the planes.
    #[must_use]
    pub fn with_reserved_bindings(mut self, reserved_bindings: usize) -> Self {
        self.reserved_bindings = reserved_bindings;
        self
    }

    /// The policy with the planes each pass reads and writes.
    #[must_use]
    pub fn with_passes(mut self, passes: Vec<PassUse>) -> Self {
        self.passes = passes;
        self
    }

    /// The policy with the element count the grouping is checked to hold against the device's binding size.
    #[must_use]
    pub fn with_nominal_capacity(mut self, nominal_capacity: usize) -> Self {
        self.nominal_capacity = nominal_capacity;
        self
    }
}

impl PlacementPolicy {
    /// The grouping of planes whose elements are `element_bytes` each, on a device with `limits`.
    pub fn grouping(&self, element_bytes: &[usize], limits: &wgpu::Limits) -> Result<Grouping, LayoutError> {
        let storage = limits.max_storage_buffers_per_shader_stage as usize;
        let budget = Budget { max_buffers: storage.saturating_sub(self.reserved_bindings), max_binding_bytes: limits.max_storage_buffer_binding_size };
        // planes that share a buffer are planned for as many elements as the device holds in one binding, up to the nominal capacity: an asset whose elements are
        // wide has fewer, and the planner would refuse a grouping for elements it could never hold
        let per_element: u64 = element_bytes.iter().map(|bytes| *bytes as u64).sum::<u64>().max(1);
        let holds = usize::try_from(limits.max_storage_buffer_binding_size / per_element).unwrap_or(usize::MAX);
        plan(element_bytes, self.nominal_capacity.min(holds).max(1), &self.passes, budget, self.strategy, alignment(limits, true))
    }

    /// The layout for `count` elements of planes whose elements are `element_bytes` each (`min_sizes` is what each plane's binding promises, which the
    /// grouping is planned from). Planes that share a buffer start on the device's storage alignment; a plane alone is as large as it needs.
    ///
    /// When the planes cannot be placed as asked the answer is the layout of one buffer each, and the error says why, for the caller to log.
    pub fn layout(&self, min_sizes: &[usize], element_bytes: &[usize], count: usize, limits: &wgpu::Limits) -> (PlaneLayout, Option<LayoutError>) {
        let chosen = self.grouping(min_sizes, limits).and_then(|grouping| layout_of(&grouping, element_bytes, count, limits)).and_then(|layout| fits_a_binding(layout, limits));
        match chosen {
            Ok(layout) => (layout, None),
            Err(error) => (PlaneLayout::words(element_bytes, count), Some(error)),
        }
    }
}

impl PlacementPolicy {
    /// The grouping every pipeline binds the planes with: this policy's, or one buffer each when it cannot place them as asked (as [`Self::layout`] falls back).
    pub fn grouping_or_separate(&self, min_sizes: &[usize], limits: &wgpu::Limits) -> Grouping {
        self.grouping(min_sizes, limits).unwrap_or_else(|_| Grouping::separate(min_sizes.len()))
    }

    /// The layout of planes some pass made at sizes of its own: `plane_bytes` is each plane's size in bytes, `min_sizes` what its binding promises (the
    /// grouping is planned from those), and `count` how many elements the layout accepts. As [`Self::layout`], the layout of one buffer each when the
    /// planes cannot be placed as asked.
    pub fn layout_of_bytes(&self, min_sizes: &[usize], plane_bytes: &[u64], count: usize, limits: &wgpu::Limits) -> (PlaneLayout, Option<LayoutError>) {
        let chosen = self.grouping(min_sizes, limits).and_then(|grouping| {
            let shared = grouping.groups().iter().any(|group| group.len() > 1);
            PlaneLayout::with_plane_bytes(min_sizes, plane_bytes, count, &grouping, alignment(limits, shared))
        }).and_then(|layout| fits_a_binding(layout, limits));
        match chosen {
            Ok(layout) => (layout, None),
            Err(error) => (PlaneLayout::with_plane_bytes(min_sizes, plane_bytes, count, &Grouping::separate(min_sizes.len()), 4).unwrap_or_else(|_| PlaneLayout::words(min_sizes, count)), Some(error)),
        }
    }
}

/// The layout of `grouping` for `count` elements on a device with `limits`.
pub fn layout_of(grouping: &Grouping, element_bytes: &[usize], count: usize, limits: &wgpu::Limits) -> Result<PlaneLayout, LayoutError> {
    let shared = grouping.groups().iter().any(|group| group.len() > 1);
    PlaneLayout::new(element_bytes, count, grouping, alignment(limits, shared))
}

/// The alignment planes start on: the device's storage-offset alignment (at least 16) when they share a buffer, and the 4 bytes of a buffer write when each
/// has its own.
pub fn alignment(limits: &wgpu::Limits, shared: bool) -> u64 {
    if shared { u64::from(limits.min_storage_buffer_offset_alignment).max(MIN_SHARED_ALIGNMENT) } else { wgpu::COPY_BUFFER_ALIGNMENT }
}

/// The layout, if every buffer that holds planes together fits a binding on the device: an asset with more elements than the grouping was planned for is refused here, not
/// by the device's validation.
fn fits_a_binding(layout: PlaneLayout, limits: &wgpu::Limits) -> Result<PlaneLayout, LayoutError> {
    let limit = limits.max_storage_buffer_binding_size;
    let shared = layout.grouping();
    for (buffer, planes) in shared.groups().iter().enumerate() {
        let bytes = layout.buffer_bytes(buffer).unwrap_or(0);
        if planes.len() > 1 && bytes > limit {
            return Err(LayoutError::BufferTooLarge { buffer, bytes, limit });
        }
    }
    Ok(layout)
}
