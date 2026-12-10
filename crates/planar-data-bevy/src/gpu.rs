//! The planes of a planar asset on the GPU.

use std::marker::PhantomData;

use bevy::{
    asset::{AssetId, RenderAssetUsages},
    ecs::system::{SystemParamItem, lifetimeless::SRes},
    render::{
        render_asset::{AssetExtractionError, PrepareAssetError, RenderAsset},
        render_resource::{BindGroup, BindGroupLayout, Buffer},
        renderer::{RenderDevice, RenderQueue},
    },
};
use planar_data::layout::{Grouping, Placement, PlaneLayout};
use planar_data::revision::Revision;
use planar_data::traits::{Packed, Planar, RenderOnly, all_plane_bytes};
use planar_data::usage::PlanarUsage;
use planar_wgpu::asset::{PlanarBuffers, Preparation, layout_for};
use planar_wgpu::placed::{BindGroupCache, PlacedBuffers, grouping_entries};

use crate::asset::{PlanarAsset, PlanarData};
use crate::policy::PlaneBufferPolicy;

/// The GPU planes of a planar asset `P`.
///
/// A thin host of [`PlanarBuffers`], which does the work (placing, writing in place, the revision); this adds Bevy's buffer types, the asset lifecycle and
/// the bind groups. Where the planes sit is a [`PlaneLayout`]: by default one storage buffer for each plane, in the order of `P`'s planes; on a device that
/// cannot bind that many, planes share buffers, each at an offset the layout gives (see [`PlaneBufferPolicy`]). A shader that reads a shared buffer is told
/// the offsets.
///
/// A modified asset of the same length and layout is written into the buffers it has, and ranged writes patch them in place; otherwise new buffers are
/// made. Its revision changes whenever any byte of any plane does.
#[derive(Debug)]
pub struct PlanarGpu<P> {
    planes: PlanarBuffers,
    /// The placed buffers in Bevy's wrapper, one for each, so that their ids are stable while they are these.
    buffers: Vec<Buffer>,
    groups: BindGroupCache<BindGroupLayout, BindGroup>,
    phantom: PhantomData<fn() -> P>,
}

// not derived: `P` itself need not be cloneable
impl<P> Clone for PlanarGpu<P> {
    fn clone(&self) -> Self {
        Self {
            planes: self.planes.clone(),
            buffers: self.buffers.clone(),
            groups: self.groups.clone(),
            phantom: PhantomData,
        }
    }
}

impl<P: PlanarData> RenderAsset for PlanarGpu<P> {
    type SourceAsset = PlanarAsset<P>;
    type Param = (SRes<RenderDevice>, SRes<RenderQueue>, Option<SRes<PlaneBufferPolicy<P>>>);

    fn prepare_asset(
        source: Self::SourceAsset,
        _: AssetId<Self::SourceAsset>,
        param: &mut SystemParamItem<Self::Param>,
        previous: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let (render_device, render_queue, policy) = param;
        let count = source.len();
        let planes = all_plane_bytes(&source, count);
        let slices: Vec<&[u8]> = planes.iter().map(|bytes| &**bytes).collect();

        // where the planes sit: one buffer each unless the device cannot bind that many (the policy says how many bindings the planes may take)
        let lengths: Vec<usize> = slices.iter().map(|bytes| bytes.len()).collect();
        let (layout, error) = layout_for(policy.as_deref().map(|policy| &policy.policy), <P::PackedType as Packed>::min_binding_sizes(), &lengths, count, &render_device.limits());
        if let Some(error) = error {
            bevy::log::error!("the planes of {} cannot be shared between buffers on this device: {error}; each gets a buffer of its own", std::any::type_name::<P>());
        }

        let wgpu_planes = previous.map(|previous| &previous.planes);
        match PlanarBuffers::prepare(render_device.wgpu_device(), render_queue, wgpu_planes, P::plane_names(), &slices, layout, count) {
            // the buffers of the last preparation, in their wrappers: the ids stay, and so do the bind groups made from them
            Ok((planes, Preparation::Rewritten)) => match previous {
                Some(previous) => Ok(Self { planes, buffers: previous.buffers.clone(), groups: previous.groups.clone(), phantom: PhantomData }),
                None => Err(PrepareAssetError::RetryNextUpdate(source)),
            },
            Ok((planes, Preparation::Created)) => Ok(Self::wrap(planes)),
            Err(error) => {
                bevy::log::error!("the planes of {} could not be placed in buffers: {error}", std::any::type_name::<P>());
                drop(planes);
                Err(PrepareAssetError::RetryNextUpdate(source))
            }
        }
    }

    fn asset_usage(source: &Self::SourceAsset) -> RenderAssetUsages {
        match source.usage() {
            PlanarUsage::Editable => RenderAssetUsages::default(),
            PlanarUsage::RenderOnly | PlanarUsage::Moved { .. } => RenderAssetUsages::RENDER_WORLD,
        }
    }

    /// A render-only asset: the planes move to the render world, and the main world's asset keeps none, only how many there were
    /// (`Planar::render_len`). Once they are gone there is nothing to upload again, so a modification is an error.
    fn take_gpu_data(source: &mut Self::SourceAsset, previous: Option<&Self>) -> Result<Self::SourceAsset, AssetExtractionError> {
        if previous.is_some() {
            return Err(AssetExtractionError::AlreadyExtracted);
        }
        source.take_planes().ok_or(AssetExtractionError::AlreadyExtracted)
    }
}

impl<P: PlanarData> PlanarGpu<P> {
    /// The Bevy wrappers of freshly made buffers, with a bind group cache of their own.
    fn wrap(planes: PlanarBuffers) -> Self {
        let buffers = planes.placed().buffers().iter().cloned().map(Buffer::from).collect();
        Self { planes, buffers, groups: BindGroupCache::default(), phantom: PhantomData }
    }

    /// A GPU asset made from buffers a caller filled by other means (expanded on the GPU, say), with a revision of its own. `buffers` are the planes,
    /// in the order of `P`'s planes, one each.
    pub fn from_buffers(buffers: Vec<Buffer>, count: usize) -> Self {
        let sizes: Vec<usize> = buffers.iter().map(|buffer| usize::try_from(buffer.size()).unwrap_or(usize::MAX).div_ceil(count.max(1))).collect();
        let placed = PlacedBuffers::from_buffers(buffers.iter().map(|buffer| (**buffer).clone()).collect(), None, PlaneLayout::words(&sizes, count), count);
        let planes = PlanarBuffers::from_placed(placed);
        Self { planes, buffers, groups: BindGroupCache::default(), phantom: PhantomData }
    }

    /// A GPU asset over buffers some pass already placed and filled (an expansion that wrote straight into the planes' shared buffers, say). The
    /// buffers are the placed ones' own, not copies; `placed` must have been laid out as this asset's policy lays out its planes, or the passes that bind the
    /// asset will refuse it (see [`Self::layout`]).
    pub fn from_placed(placed: PlacedBuffers) -> Self {
        let buffers = placed.buffers().iter().cloned().map(Buffer::from).collect();
        let planes = PlanarBuffers::from_placed(placed);
        Self { planes, buffers, groups: BindGroupCache::default(), phantom: PhantomData }
    }

    /// Writes patches (see [`planar_data::patch`]) into the planes in place, giving them a new revision if any was written. Returns those that did not fit.
    pub fn write_patches(&mut self, queue: &RenderQueue, patches: &[planar_data::patch::Patch]) -> Vec<(usize, planar_wgpu::placed::PlacedError)> {
        self.planes.placed_mut().write_patches(queue, patches)
    }

    /// The placed buffers: the layout-aware operations (writing a plane, the offset table) are theirs.
    pub fn placed(&self) -> &PlacedBuffers {
        self.planes.placed()
    }

    /// The buffer that is plane number `plane`, whole: `None` when the plane shares its buffer with others, because then the buffer is not the plane. Code
    /// that binds or copies a plane as a buffer of its own takes this, and so skips (rather than misreads) an asset whose planes share buffers; code that is
    /// ready for that takes [`Self::plane_ref`] or [`Self::holder`].
    pub fn plane(&self, plane: usize) -> Option<&Buffer> {
        self.buffers.get(self.planes.sole_buffer(plane)?)
    }

    /// The buffer that holds plane number `plane`, which with other planes may be shared: the plane starts at [`Self::placement`]'s offset in it.
    pub fn holder(&self, plane: usize) -> Option<&Buffer> {
        self.buffers.get(self.planes.holder_index(plane)?)
    }

    /// Plane number `plane` as a buffer, an offset and a size, wherever it is.
    pub fn plane_ref(&self, plane: usize) -> Option<planar_wgpu::placed::PlaneRef<'_>> {
        self.planes.placed().plane_ref(plane)
    }

    /// Where plane number `plane` sits: its buffer, byte offset and byte size.
    pub fn placement(&self, plane: usize) -> Option<&Placement> {
        self.planes.placed().layout().placement(plane)
    }

    /// Where the planes sit.
    pub fn layout(&self) -> &PlaneLayout {
        self.planes.placed().layout()
    }

    /// Whether any buffer holds more than one plane.
    pub fn is_shared(&self) -> bool {
        self.planes.is_shared()
    }

    /// The buffers, in the layout's order: one for each plane unless they share.
    pub fn buffers(&self) -> &[Buffer] {
        &self.buffers
    }

    /// How many elements each plane holds.
    pub fn len(&self) -> usize {
        self.planes.placed().count()
    }

    /// Whether the planes hold no elements.
    pub fn is_empty(&self) -> bool {
        self.planes.placed().count() == 0
    }

    /// Identifies the contents of the planes: it changes whenever any byte of any plane changes, and no two preparations of any asset in the
    /// process share one. A cache of work derived from the planes (a sort, a bind group) is valid while the revision is the one it was made for.
    /// The buffers can stay the same across revisions, so a buffer id is not a substitute.
    pub fn revision(&self) -> Revision {
        self.planes.placed().revision()
    }

    /// Gives the planes a new revision, one no other has had: they were written in place, and a cache of work derived from their contents is no
    /// longer valid. There is no way to give a revision that was used before.
    pub fn bump_revision(&mut self) {
        self.planes.placed_mut().bump_revision();
    }

    /// The planes bound one binding each, plane `i` at binding `i`, to a layout made by [`Self::bind_group_layout`]: a plane in a shared buffer is bound at
    /// its offset, so a shader written for one buffer per plane works whether planes share buffers or not. The group is made the first time a layout is
    /// asked for and kept: a pass that binds the planes every frame (a simulation step, a blend of two assets, a generator) makes it once, not each frame.
    pub fn bind_group(&self, render_device: &RenderDevice, layout: &BindGroupLayout) -> BindGroup {
        self.groups.get_or_make(layout, || render_device.create_bind_group("planar storage bind group", layout, &self.planes.placed().plane_entries()))
    }

    /// The buffers bound whole, buffer `i` at binding `i`, then the offset table when planes share a buffer, to a layout made by
    /// [`Self::bind_group_layout_for`] with this asset's grouping: the form of a shader that reads planes through the table, which takes one binding for all
    /// the planes of a buffer. Kept like [`Self::bind_group`]'s.
    pub fn buffer_bind_group(&self, render_device: &RenderDevice, layout: &BindGroupLayout) -> BindGroup {
        self.groups.get_or_make(layout, || render_device.create_bind_group("planar storage bind group", layout, &self.planes.placed().bind_entries()))
    }

    /// The layout of the bind group for planes grouped as `grouping` (see [`PlacementPolicy::grouping`](planar_wgpu::policy::PlacementPolicy::grouping)):
    /// each buffer once, at the buffer's index. `None` if the grouping does not hold exactly the planes of `P`.
    pub fn bind_group_layout_for(render_device: &RenderDevice, grouping: &Grouping, read_only: bool) -> Option<BindGroupLayout> {
        let entries = grouping_entries(<P::PackedType as Packed>::min_binding_sizes(), grouping, read_only)?;
        Some(render_device.create_bind_group_layout(Some("planar storage bind group layout"), &entries))
    }

    /// One storage buffer for each plane of `P`, at the plane's index. This is the layout when no plane shares a buffer; see [`Self::bind_group_layout_for`].
    pub fn bind_group_layout(render_device: &RenderDevice, read_only: bool) -> BindGroupLayout {
        let separate = Grouping::separate(P::plane_count());
        // a separate grouping holds exactly the planes of `P`
        let entries = grouping_entries(<P::PackedType as Packed>::min_binding_sizes(), &separate, read_only).unwrap_or_default();
        render_device.create_bind_group_layout(Some("planar storage bind group layout"), &entries)
    }
}
