//! The plugin that keeps a planar asset's GPU planes in step with it.

use std::marker::PhantomData;

use bevy::prelude::*;
use planar_data::patch::{PatchQueue, Taken};
use planar_data::traits::Planar;

use crate::asset::{PlanarAsset, PlanarData, PlanarHandle};
use crate::gpu::PlanarGpu;

/// Makes `PlanarAsset<P>` an asset of the app, with its GPU planes ([`PlanarGpu`]), their bind group on every entity with a
/// [`PlanarHandle`], and ranged writes sent in place.
#[derive(Debug)]
pub struct PlanarPlugin<P> {
    phantom: PhantomData<fn() -> P>,
}

impl<P> Default for PlanarPlugin<P> {
    fn default() -> Self {
        Self {
            phantom: PhantomData,
        }
    }
}

impl<P: PlanarData> Plugin for PlanarPlugin<P> {
    fn build(&self, app: &mut App) {
        app.init_asset::<PlanarAsset<P>>();
        app.register_type::<PlanarHandle<P>>();

        app.add_plugins(bevy::render::render_asset::RenderAssetPlugin::<PlanarGpu<P>>::default());
        app.add_plugins(bevy::render::sync_component::SyncComponentPlugin::<PlanarHandle<P>>::default());

        // an app with no renderer has the asset and no GPU side
        let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) else {
            return;
        };
        render_app.init_resource::<PlanarPatches<P>>();
        // how the planes are placed in buffers: a host that needs fewer storage bindings inserts its own before the app finishes
        render_app.init_resource::<crate::policy::PlaneBufferPolicy<P>>();
        render_app.add_systems(
            bevy::render::ExtractSchedule,
            (
                extract_planar_handles::<P>,
                // after the whole-asset extraction, whose list of assets it reads
                extract_planar_patches::<P>.after(bevy::render::render_asset::AssetExtractionSystems),
            ),
        );
        // after the whole-asset preparation of the same frame, so a patch lands on the planes that preparation made
        render_app.add_systems(
            bevy::render::Render,
            apply_planar_patches::<P>.in_set(bevy::render::RenderSystems::Prepare),
        );
        render_app.add_systems(
            bevy::render::Render,
            queue_gpu_storage_buffers::<P>.in_set(bevy::render::RenderSystems::PrepareBindGroups),
        );
    }

    fn finish(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.init_resource::<PlanarStorageLayouts<P>>();
        }
    }
}

/// The layout of the read-only planes of `P`, and the grouping of planes it was made for.
///
/// With the default policy this is one binding for each plane. When the policy puts planes in shared buffers it is one binding for each buffer and the
/// offset table, and a shader that reads through the table is the one to bind it ([`PlanarGpu::buffer_bind_group`]).
#[derive(bevy::prelude::Resource, Debug)]
pub struct PlanarStorageLayouts<P: PlanarData> {
    /// The read-only layout of the planes.
    pub bind_group_layout: bevy::render::render_resource::BindGroupLayout,
    /// Which planes share a buffer in that layout.
    pub grouping: planar_data::layout::Grouping,
    phantom: PhantomData<fn() -> P>,
}

impl<P: PlanarData> FromWorld for PlanarStorageLayouts<P> {
    fn from_world(world: &mut World) -> Self {
        let render_device = world.resource::<bevy::render::renderer::RenderDevice>();

        let read_only = true;
        // the layout every pipeline binds the planes with: from the policy's grouping, so that a pipeline and the assets it draws agree
        let min_sizes = <P::PackedType as planar_data::traits::Packed>::min_binding_sizes();
        let grouping = world
            .get_resource::<crate::policy::PlaneBufferPolicy<P>>()
            .map(|policy| policy.grouping_or_separate(min_sizes, &render_device.limits()))
            .unwrap_or_else(|| planar_data::layout::Grouping::separate(min_sizes.len()));
        let bind_group_layout = PlanarGpu::<P>::bind_group_layout_for(render_device, &grouping, read_only)
            .unwrap_or_else(|| PlanarGpu::<P>::bind_group_layout(render_device, read_only));

        Self { bind_group_layout, grouping, phantom: PhantomData }
    }
}

/// An entity's planes bound to [`PlanarStorageLayouts`].
#[derive(bevy::prelude::Component, Clone, Debug)]
pub struct PlanarStorageBindGroup<P: PlanarData> {
    /// The bind group of the planes.
    pub bind_group: bevy::render::render_resource::BindGroup,
    phantom: PhantomData<fn() -> P>,
}

fn extract_planar_handles<P: PlanarData>(
    mut commands: Commands,
    mut main_world: ResMut<bevy::render::MainWorld>,
) {
    let mut planar_handles_query =
        main_world.query::<(bevy::render::sync_world::RenderEntity, &PlanarHandle<P>)>();

    for (entity, planar_handle) in planar_handles_query.iter(&main_world) {
        if let Ok(mut entity_commands) = commands.get_entity(entity) {
            entity_commands.insert(planar_handle.clone());
        }
    }
}

/// An entity with a handle, and the bind group it has if it has one.
type BoundEntity<P> = (Entity, &'static PlanarHandle<P>, Option<&'static PlanarStorageBindGroup<P>>);

/// Keeps the bind group of every entity with a handle in step with the planes it names. The group is the one the GPU asset holds for the layout: it
/// is the same while the asset's buffers are, and another one after they are replaced or the entity is given another handle.
fn queue_gpu_storage_buffers<P: PlanarData>(
    mut commands: Commands,
    render_device: Res<bevy::render::renderer::RenderDevice>,
    gpu_planars: Res<bevy::render::render_asset::RenderAssets<PlanarGpu<P>>>,
    layouts: Res<PlanarStorageLayouts<P>>,
    entities: Query<BoundEntity<P>>,
) {
    for (entity, planar_handle, bound) in &entities {
        let bind_group = gpu_planars.get(planar_handle.handle()).and_then(|gpu_planar| {
            // the planes were placed as the layout expects (they are not when the placement fell back to a buffer each: the bind group would not fit)
            if gpu_planar.layout().grouping() != layouts.grouping {
                bevy::log::error!("the planes of an asset of {} are placed differently from the layout the pipelines were made for; its bind group is not made", std::any::type_name::<P>());
                return None;
            }
            Some(gpu_planar.buffer_bind_group(&render_device, &layouts.bind_group_layout))
        });

        match bind_group {
            Some(bind_group) if bound.is_none_or(|bound| bound.bind_group.id() != bind_group.id()) => {
                commands.entity(entity).insert(PlanarStorageBindGroup::<P> { bind_group, phantom: PhantomData });
            }
            // there are no planes to bind: a group left from before would name another asset's, or buffers that were replaced
            None if bound.is_some() => {
                commands.entity(entity).remove::<PlanarStorageBindGroup<P>>();
            }
            _ => {}
        }
    }
}

/// The writes extracted from the main world's assets that the GPU planes have not taken yet, by asset. They wait here for an asset whose
/// GPU planes are not made yet (the whole-asset upload makes them; the asset it uploads may be the copy from before the write).
#[derive(Resource, Debug)]
struct PlanarPatches<P: PlanarData> {
    pending: PatchQueue<AssetId<PlanarAsset<P>>>,
}

impl<P: PlanarData> Default for PlanarPatches<P> {
    fn default() -> Self {
        Self { pending: Default::default() }
    }
}

/// Takes what was written in the main world since the last extraction, in the same step that clears it there (so it is sent once, and a write
/// made at any point before the extraction, in any schedule or between updates, is not missed). Clearing goes through `get_mut_untracked`: it
/// is not a modification of the asset.
///
/// * An asset that the whole-asset path extracted this frame (it was borrowed with `get_mut`, or is new) is uploaded whole with these writes in
///   it, so its ranges are dropped.
/// * The others are copied, range by range, into the render world's queue. A change of length is not among them: it is recorded as a resize
///   (`PlanarDirty::resized`), which this system answers by flagging the asset, so it is uploaded whole a frame later (an asset borrowed with `get_mut` was
///   flagged already, and is in the first case).
fn extract_planar_patches<P: PlanarData>(
    mut main_world: ResMut<bevy::render::MainWorld>,
    extracted: Res<bevy::render::render_asset::ExtractedAssets<PlanarGpu<P>>>,
    mut patches: ResMut<PlanarPatches<P>>,
) {
    let whole: bevy::platform::collections::HashSet<_> = extracted.extracted.iter().map(|(id, _)| *id).collect();
    let mut assets = main_world.resource_mut::<Assets<PlanarAsset<P>>>();
    // an asset that is gone takes its writes with it, and one that is uploaded whole has them all: waiting patches would land older bytes over it
    patches.pending.retain_keys(|id| assets.contains(*id) && !whole.contains(id));
    let written: Vec<_> = assets.iter().filter(|(_, asset)| asset.is_dirty()).map(|(id, _)| id).collect();
    for id in written {
        let Some(asset) = assets.get_mut_untracked(id) else {
            continue;
        };
        match patches.pending.take(id, asset, whole.contains(&id)) {
            Taken::Queued { outside } => {
                for (plane, range) in outside {
                    // a range that was inside the plane when it was written and is not now: the plane was replaced since, which takes the borrow
                    // that flags the asset, so the whole upload has the data
                    bevy::log::debug!("planar asset {id:?}: the range {range:?} of plane {plane} is outside the plane; left to the whole upload");
                }
            }
            Taken::UploadWhole => {
                bevy::log::debug!("planar asset {id:?}: its length changed, or more bytes of writes are waiting than the asset has; uploading it whole");
                if let Some(flagged) = assets.get_mut(id) {
                    flagged.into_inner();
                }
            }
            Taken::Nothing | Taken::CoveredByWholeUpload => {}
        }
    }
}

/// Writes the pending ranges into the GPU planes of their assets, and gives those assets a new revision. A range that does not fit the
/// plane (the asset was resized since: the whole-asset upload replaced the planes) is dropped; the whole-asset upload has the data.
fn apply_planar_patches<P: PlanarData>(
    mut patches: ResMut<PlanarPatches<P>>,
    mut gpu_planars: ResMut<bevy::render::render_asset::RenderAssets<PlanarGpu<P>>>,
    render_queue: Res<bevy::render::renderer::RenderQueue>,
) {
    patches.pending.drain_with(|id, list| {
        let Some(gpu) = gpu_planars.get_mut(*id) else {
            return false;
        };
        for (plane, error) in gpu.write_patches(&render_queue, list.patches()) {
            // the GPU plane is shorter than the asset's: the asset was resized, and the whole-asset upload replaces the planes
            bevy::log::debug!("planar asset {id:?}: plane {plane}: {error}; left to the whole upload");
        }
        true
    });
}
