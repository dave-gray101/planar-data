//! The synchronization of a planar asset with its GPU planes, on a real adapter: the first upload, a whole re-upload in place, a ranged write, the
//! ordering of the two paths in one frame, a removal with a write pending, a change of length, writes made in a schedule of their own every
//! frame, and render-only planes. Each reads the GPU planes back and compares them with the asset.
//!
//! Needs a GPU adapter (the tests fail, and say so, without one: a Bevy `RenderPlugin` cannot start). The tests share the adapter, so they take a
//! lock; run with `cargo test -p planar-data-bevy`.

#![allow(clippy::expect_used, reason = "a test's helpers fail the test as the test does")]

use std::{
    sync::{Mutex, MutexGuard},
    time::{Duration, Instant},
};

use bevy::{
    asset::AssetEvent,
    prelude::*,
    render::{
        RenderApp,
        render_asset::RenderAssets,
        render_resource::{BindGroupId, Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType},
        renderer::{RenderDevice, RenderQueue},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use planar_data::revision::Revision;
use planar_data::traits::{Planar as _, RenderOnly as _};
use planar_data_bevy::{
    asset::{PlanarAsset, PlanarHandle},
    gpu::PlanarGpu,
    plugin::{PlanarPlugin, PlanarStorageBindGroup},
};

#[derive(Clone, Debug, Default, PartialEq, Eq, planar_data::Packed, planar_data::Planar)]
pub struct Cell {
    pub a: u32,
    pub b: [u32; 4],
}

type Asset = PlanarAsset<PlanarCell>;
type Gpu = PlanarGpu<PlanarCell>;

const WAIT: Duration = Duration::from_secs(60);

static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cells(count: usize) -> Asset {
    PlanarAsset(PlanarCell::from_packed((0..count as u32).map(|index| Cell { a: index, b: [index, index + 1, index + 2, index + 3] }).collect()))
}

/// How the planes are placed: one buffer each by default; `PLANAR_TEST_STRATEGY=fewest` runs every test with the planes sharing a buffer.
fn strategy_from_env() -> planar_data::layout::Strategy {
    match std::env::var("PLANAR_TEST_STRATEGY").as_deref() {
        Ok("fewest") => planar_data::layout::Strategy::Fewest,
        _ => planar_data::layout::Strategy::Auto,
    }
}

fn app() -> App {
    app_with(strategy_from_env())
}

fn app_with(strategy: planar_data::layout::Strategy) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
            .disable::<WinitPlugin>(),
    );
    app.add_plugins(PlanarPlugin::<PlanarCell>::default());
    app.sub_app_mut(RenderApp).insert_resource(planar_data_bevy::policy::PlaneBufferPolicy::<PlanarCell>::new(planar_wgpu::policy::PlacementPolicy::default().with_strategy(strategy)));
    app.init_resource::<ModifiedCount>();
    app.add_systems(Update, count_modified);
    app.finish();
    app.cleanup();
    app.update();
    app
}

#[derive(Resource, Default)]
struct ModifiedCount(usize);

fn count_modified(mut events: MessageReader<AssetEvent<Asset>>, mut count: ResMut<ModifiedCount>) {
    count.0 += events.read().filter(|event| matches!(event, AssetEvent::Modified { .. })).count();
}

fn add(app: &mut App, asset: Asset) -> Handle<Asset> {
    app.world_mut().resource_mut::<Assets<Asset>>().add(asset)
}

fn run_until(app: &mut App, what: &str, done: impl Fn(&mut App) -> bool) {
    let started = Instant::now();
    loop {
        app.update();
        assert!(app.should_exit().is_none(), "the app exited while waiting for {what}: most likely a render validation error");
        if done(app) {
            return;
        }
        assert!(started.elapsed() < WAIT, "timed out waiting for {what}");
    }
}

fn gpu_state(app: &App, id: AssetId<Asset>) -> Option<(Revision, usize, usize)> {
    let planes = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id)?;
    Some((planes.revision(), planes.len(), planes.buffers().len()))
}

fn on_gpu(app: &mut App, id: AssetId<Asset>) {
    run_until(app, "the planes are on the GPU", |app| gpu_state(app, id).is_some());
    for _ in 0..3 {
        app.update();
    }
}

fn read_buffer(world: &World, buffer: &Buffer, size: u64) -> Vec<u8> {
    let device = world.resource::<RenderDevice>();
    let queue = world.resource::<RenderQueue>();
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("generic_gpu readback"),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(MapMode::Read, |result| assert!(result.is_ok(), "the readback did not map"));
    device.poll(PollType::Wait { submission_index: None, timeout: Some(WAIT) }).expect("the readback finishes");
    let data = slice.get_mapped_range().expect("mapped range").to_vec();
    staging.unmap();
    data
}

/// The GPU planes hold exactly the asset's planes.
fn planes_match_the_asset(app: &mut App, id: AssetId<Asset>, what: &str) {
    let (a, b) = {
        let asset = app.world().resource::<Assets<Asset>>().get(id).expect("the CPU asset");
        (bytemuck::cast_slice::<_, u8>(asset.a.as_slice()).to_vec(), bytemuck::cast_slice::<_, u8>(asset.b.as_slice()).to_vec())
    };
    let world = app.sub_app_mut(RenderApp).world_mut();
    let planes = world.resource::<RenderAssets<Gpu>>().get(id).expect("the GPU planes").clone();
    for (plane, want, name) in [(0, &a, "a"), (1, &b, "b")] {
        let placement = *planes.placement(plane).expect("placed");
        let buffer = planes.holder(plane).expect("the plane's buffer");
        let bytes = read_buffer(world, buffer, buffer.size());
        let at = placement.offset as usize;
        assert_eq!(&bytes[at..at + want.len()], want.as_slice(), "{what}: plane {name} differs from the asset");
    }
}

fn write_a(app: &mut App, id: AssetId<Asset>, elements: std::ops::Range<usize>, value: u32) {
    let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
    let asset = assets.get_mut_untracked(id).expect("the asset");
    // `a_mut` is `PlanarCell`'s, reached through the asset
    asset.a_mut(elements).expect("inside the plane").fill(value);
}

fn dirty_is_empty(app: &App, id: AssetId<Asset>) -> bool {
    !app.world().resource::<Assets<Asset>>().get(id).expect("the asset").is_dirty()
}

#[test]
fn the_planes_are_uploaded_and_read_back() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(3000));
    on_gpu(&mut app, handle.id());
    let (_, count, planes) = gpu_state(&app, handle.id()).expect("the planes");
    let expected = if strategy_from_env() == planar_data::layout::Strategy::Fewest { 1 } else { 2 };
    assert_eq!((count, planes), (3000, expected));
    planes_match_the_asset(&mut app, handle.id(), "the first upload");
}

/// A ranged write goes in place: the same buffers, a new revision, the asset's bytes, and no `Modified` event (so no re-extraction).
#[test]
fn a_ranged_write_goes_in_place_without_a_modified_event() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let id = handle.id();
    on_gpu(&mut app, id);
    let modified = app.world().resource::<ModifiedCount>().0;
    let (mut revision, ..) = gpu_state(&app, id).expect("the planes");
    let buffer = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id).expect("planes").holder(0).expect("a").clone();

    for (round, (elements, value)) in [(100..200, 7u32), (4000..4003, 8), (0..5000, 9)].into_iter().enumerate() {
        write_a(&mut app, id, elements, value);
        run_until(&mut app, "the range is on the GPU", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
        revision = gpu_state(&app, id).expect("the planes").0;
        let same = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id).expect("planes").holder(0).expect("a").clone();
        assert!(same.id() == buffer.id(), "round {round}: the buffer is the one it was");
        planes_match_the_asset(&mut app, id, &format!("round {round}"));
    }
    assert_eq!(app.world().resource::<ModifiedCount>().0, modified, "a ranged write does not flag the asset");
    app.update();
    assert!(dirty_is_empty(&app, id), "what was sent is no longer dirty");
}

/// A tracked borrow (flagged modified, uploaded whole into the buffers it has) and a ranged write in one frame agree.
#[test]
fn a_tracked_borrow_and_a_ranged_write_in_one_frame_agree() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let id = handle.id();
    on_gpu(&mut app, id);
    let (revision, ..) = gpu_state(&app, id).expect("the planes");
    {
        let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
        let mut asset = assets.get_mut(&handle).expect("the asset");
        asset.a_mut(10..20).expect("inside").fill(5);
        asset.b_mut(30..40).expect("inside").fill([6; 4]);
    }
    write_a(&mut app, id, 50..60, 7);
    run_until(&mut app, "the whole asset is on the GPU", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
    for _ in 0..3 {
        app.update();
    }
    planes_match_the_asset(&mut app, id, "a tracked borrow and a range in one frame");
    assert!(dirty_is_empty(&app, id));
}

/// A change of length takes the resizer, made from a tracked borrow: the asset is uploaded whole, into new buffers.
#[test]
fn a_change_of_length_through_the_resizer_reaches_the_gpu() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let id = handle.id();
    on_gpu(&mut app, id);
    {
        let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
        let asset = assets.get_mut(&handle).expect("the asset").into_inner();
        let mut resizer = PlanarCellResizer::new(&mut asset.0).expect("an asset with planes");
        resizer.push(Cell { a: 1, b: [1; 4] });
    }
    run_until(&mut app, "the longer asset is on the GPU", |app| gpu_state(app, id).is_some_and(|(_, count, _)| count == 5001));
    planes_match_the_asset(&mut app, id, "a push through the resizer");
}

/// A change of length through the borrow that flags nothing is not lost: the plugin sees it in the dirty set and uploads the asset whole, a frame later.
#[test]
fn a_change_of_length_through_the_untracked_borrow_still_reaches_the_gpu() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let id = handle.id();
    on_gpu(&mut app, id);
    {
        let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
        let asset = assets.get_mut_untracked(&handle).expect("the asset");
        let mut resizer = PlanarCellResizer::new(&mut asset.0).expect("an asset with planes");
        resizer.push(Cell { a: 2, b: [2; 4] });
        resizer.push(Cell { a: 3, b: [3; 4] });
    }
    run_until(&mut app, "the longer asset is on the GPU", |app| gpu_state(app, id).is_some_and(|(_, count, _)| count == 5002));
    planes_match_the_asset(&mut app, id, "a push through the untracked borrow");
}

/// A render-only asset: the planes move to the GPU, the main world's asset keeps only the count.
#[test]
fn a_render_only_asset_moves_its_planes() {
    let _gpu = gpu_lock();
    let mut app = app();
    let asset = PlanarAsset(cells(2000).0.into_render_only());
    let handle = add(&mut app, asset);
    let id = handle.id();
    on_gpu(&mut app, id);
    let main = app.world().resource::<Assets<Asset>>().get(id).expect("the asset's metadata stays");
    assert_eq!(main.len(), 0, "the planes moved out of the main world's asset");
    assert_eq!(main.render_len(), 2000);
    assert_eq!(gpu_state(&app, id).expect("planes").1, 2000);
}

/// A write made before the planes exist is in the first upload, and its dirty ranges are cleared, so no patch lands over the upload later.
#[test]
fn a_write_before_the_first_upload_is_in_it() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(3000));
    let id = handle.id();
    write_a(&mut app, id, 10..20, 99);
    on_gpu(&mut app, id);
    planes_match_the_asset(&mut app, id, "a write before the first upload");
    assert!(dirty_is_empty(&app, id));
}

/// An asset removed while a write to it is waiting: nothing is applied to an asset that is gone, the app keeps running, and one added afterwards
/// is uploaded and written as usual.
#[test]
fn an_asset_removed_with_a_pending_write_is_forgotten() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let gone = handle.id();
    on_gpu(&mut app, gone);
    write_a(&mut app, gone, 10..20, 3);
    app.world_mut().resource_mut::<Assets<Asset>>().remove(gone);
    drop(handle);
    for _ in 0..10 {
        app.update();
        assert!(app.should_exit().is_none(), "the app exited: a write to a removed asset was applied");
    }

    let handle = add(&mut app, cells(3000));
    let id = handle.id();
    on_gpu(&mut app, id);
    let (revision, ..) = gpu_state(&app, id).expect("the planes");
    write_a(&mut app, id, 5..15, 4);
    run_until(&mut app, "the write is on the GPU", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
    planes_match_the_asset(&mut app, id, "an asset added after a removal");
}

/// A system in the last schedule of every frame writes a range, so a write lands at every point between one extraction and the next: after all of
/// them, once the writes stop, the GPU planes equal the asset. None is lost to the order of the extraction and the clearing.
#[test]
fn writes_in_the_last_schedule_every_frame_are_all_sent() {
    let _gpu = gpu_lock();

    #[derive(Resource)]
    struct Writer {
        id: AssetId<Asset>,
        frame: u32,
        until: u32,
    }
    fn write_every_frame(mut writer: ResMut<Writer>, mut assets: ResMut<Assets<Asset>>) {
        if writer.frame >= writer.until {
            return;
        }
        let start = (writer.frame as usize * 37) % 4000;
        let value = 1000 + writer.frame;
        if let Some(asset) = assets.get_mut_untracked(writer.id)
            && let Some(slice) = asset.a_mut(start..start + 20)
        {
            slice.fill(value);
        }
        writer.frame += 1;
    }

    let mut app = app();
    let handle = add(&mut app, cells(5000));
    let id = handle.id();
    on_gpu(&mut app, id);
    app.insert_resource(Writer { id, frame: 0, until: 120 });
    app.add_systems(Last, write_every_frame);
    for _ in 0..140 {
        app.update();
        assert!(app.should_exit().is_none(), "the app exited");
    }
    // the writes have stopped: whatever is still on its way arrives
    run_until(&mut app, "the last write is on the GPU", |app| dirty_is_empty(app, id));
    for _ in 0..5 {
        app.update();
    }
    planes_match_the_asset(&mut app, id, "writes in the last schedule every frame");
}

/// An entity with the handle gets the planes' bind group in the render world.
#[test]
fn an_entity_with_the_handle_gets_the_planes_bound() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(100));
    app.world_mut().spawn(PlanarHandle(handle));
    run_until(&mut app, "the bind group", |app| {
        let world = app.sub_app_mut(RenderApp).world_mut();
        world.query::<&PlanarStorageBindGroup<PlanarCell>>().iter(world).count() == 1
    });
}

/// The id of the bind group on the one entity that has one, in the render world.
fn bound(app: &mut App) -> Option<BindGroupId> {
    let world = app.sub_app_mut(RenderApp).world_mut();
    world.query::<&PlanarStorageBindGroup<PlanarCell>>().iter(world).next().map(|group| group.bind_group.id())
}

fn frames(app: &mut App) {
    for _ in 0..5 {
        app.update();
    }
}

/// A change of length replaces the buffers, so the entity is bound again; a rewrite in place keeps the buffers, and the bind group with them.
#[test]
fn the_bind_group_follows_the_buffers_of_the_asset() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(100));
    let id = handle.id();
    app.world_mut().spawn(PlanarHandle(handle.clone()));
    run_until(&mut app, "the bind group", |app| bound(app).is_some());
    let first = bound(&mut app);

    let (revision, ..) = gpu_state(&app, id).expect("the planes");
    app.world_mut().resource_mut::<Assets<Asset>>().get_mut(&handle).expect("the asset").a_mut(0..10).expect("inside").fill(1);
    run_until(&mut app, "the rewrite", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
    frames(&mut app);
    assert_eq!(bound(&mut app), first, "the buffers are the same, and so is the bind group");

    {
        let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
        let asset = assets.get_mut(&handle).expect("the asset").into_inner();
        PlanarCellResizer::new(&mut asset.0).expect("an asset with planes").push(Cell { a: 1, b: [1; 4] });
    }
    run_until(&mut app, "the longer asset", |app| gpu_state(app, id).is_some_and(|(_, count, _)| count == 101));
    frames(&mut app);
    let second = bound(&mut app);
    assert!(second.is_some() && second != first, "the entity is bound to the new buffers");
}

/// An entity given another handle is bound to that asset's planes, and one that loses its handle loses the bind group.
#[test]
fn the_bind_group_follows_the_handle_of_the_entity() {
    let _gpu = gpu_lock();
    let mut app = app();
    let one = add(&mut app, cells(100));
    let other = add(&mut app, cells(200));
    on_gpu(&mut app, other.id());
    let entity = app.world_mut().spawn(PlanarHandle(one)).id();
    run_until(&mut app, "the bind group", |app| bound(app).is_some());
    let first = bound(&mut app);

    app.world_mut().entity_mut(entity).insert(PlanarHandle(other));
    run_until(&mut app, "the bind group of the other asset", |app| bound(app).is_some_and(|now| Some(now) != first));

    app.world_mut().entity_mut(entity).remove::<PlanarHandle<PlanarCell>>();
    frames(&mut app);
    assert_eq!(bound(&mut app), None, "no handle, no bind group");
}

/// An asset with no elements, from the start or cut down to none, is bound without a validation error and can grow again.
#[test]
fn an_empty_asset_is_bound_and_can_grow() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(0));
    let id = handle.id();
    app.world_mut().spawn(PlanarHandle(handle.clone()));
    run_until(&mut app, "the bind group of an empty asset", |app| bound(app).is_some());
    frames(&mut app);
    assert!(app.should_exit().is_none(), "the app exited");

    for (length, what) in [(3, "grown"), (0, "emptied"), (2, "grown again")] {
        {
            let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
            let asset = assets.get_mut(&handle).expect("the asset").into_inner();
            let mut resizer = PlanarCellResizer::new(&mut asset.0).expect("an asset with planes");
            resizer.clear();
            resizer.extend((0..length).map(|a| Cell { a, b: [a; 4] }));
        }
        run_until(&mut app, what, |app| gpu_state(app, id).is_some_and(|(_, count, _)| count == length as usize) && bound(app).is_some());
        frames(&mut app);
        assert!(app.should_exit().is_none(), "the app exited: {what}");
    }
}

/// The writable layout and a bind group on it are accepted by the device.
#[test]
fn the_planes_bind_for_writing() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(100));
    let id = handle.id();
    on_gpu(&mut app, id);
    let world = app.sub_app_mut(RenderApp).world_mut();
    let device = world.resource::<RenderDevice>().clone();
    let planes = world.resource::<RenderAssets<Gpu>>().get(id).expect("the planes").clone();
    let scope = device.wgpu_device().push_error_scope(wgpu::ErrorFilter::Validation);
    for read_only in [true, false] {
        // a binding for each plane, whether or not they share a buffer
        let layout = Gpu::bind_group_layout(&device, read_only);
        let _per_plane = planes.bind_group(&device, &layout);
        // a binding for each buffer (and the offset table when planes share one)
        let layout = Gpu::bind_group_layout_for(&device, &planes.layout().grouping(), read_only).expect("the grouping is the planes'");
        let _per_buffer = planes.buffer_bind_group(&device, &layout);
    }
    let error = bevy::tasks::block_on(scope.pop());
    assert!(error.is_none(), "{error:?}");
}

/// With the planes sharing one buffer: one buffer, both planes at aligned offsets, a ranged write in place at the plane's offset, and a whole
/// re-upload into the same buffer.
#[test]
fn planes_that_share_a_buffer_upload_patch_and_rewrite_in_place() {
    let _gpu = gpu_lock();
    let mut app = app_with(planar_data::layout::Strategy::Fewest);
    let handle = add(&mut app, cells(3000));
    let id = handle.id();
    on_gpu(&mut app, id);
    let (revision, count, buffers) = gpu_state(&app, id).expect("the planes");
    assert_eq!((count, buffers), (3000, 1), "one buffer holds both planes");
    {
        let gpu = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id).expect("planes");
        assert!(gpu.is_shared());
        let (a, b) = (gpu.placement(0).expect("a"), gpu.placement(1).expect("b"));
        assert_eq!((a.buffer, b.buffer), (0, 0));
        assert!(a.offset % 4 == 0 && b.offset % 4 == 0 && a.offset != b.offset);
    }
    planes_match_the_asset(&mut app, id, "the first upload");
    let buffer = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id).expect("planes").holder(0).expect("a").clone();

    write_a(&mut app, id, 100..200, 7);
    run_until(&mut app, "the range is on the GPU", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
    planes_match_the_asset(&mut app, id, "a ranged write");

    {
        let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
        let mut asset = assets.get_mut(&handle).expect("the asset");
        asset.b_mut(0..50).expect("inside").fill([3; 4]);
    }
    let revision = gpu_state(&app, id).expect("the planes").0;
    run_until(&mut app, "the whole rewrite is on the GPU", |app| gpu_state(app, id).is_some_and(|(now, ..)| now != revision));
    for _ in 0..3 {
        app.update();
    }
    planes_match_the_asset(&mut app, id, "a whole rewrite");
    let same = app.sub_app(RenderApp).world().resource::<RenderAssets<Gpu>>().get(id).expect("planes").holder(0).expect("a").clone();
    assert!(same.id() == buffer.id(), "the rewrite went into the buffer it had");
}

/// What a GPU asset says about its planes, and an asset made from buffers or from placed buffers a pass filled.
#[test]
fn the_gpu_asset_answers_for_its_planes_and_can_be_made_from_buffers() {
    let _gpu = gpu_lock();
    let mut app = app();
    let handle = add(&mut app, cells(100));
    on_gpu(&mut app, handle.id());
    let render = app.sub_app(RenderApp).world();
    let device = render.resource::<RenderDevice>();
    let queue = render.resource::<RenderQueue>();
    let gpu = render.resource::<RenderAssets<Gpu>>().get(handle.id()).expect("the planes");

    assert_eq!((gpu.len(), gpu.is_empty(), gpu.buffers().is_empty()), (100, false, false));
    assert_eq!(gpu.layout().plane_count(), 2);
    assert!(gpu.placement(0).is_some() && gpu.placement(2).is_none());
    assert!(gpu.holder(0).is_some() && gpu.holder(2).is_none());
    assert!(gpu.plane_ref(1).is_some() && gpu.plane_ref(2).is_none());
    assert_eq!(gpu.placed().count(), 100);
    assert_eq!(gpu.plane(0).is_some(), !gpu.is_shared(), "a plane is a buffer of its own only when it does not share one");
    let layout = Gpu::bind_group_layout(device, true);
    let _group = gpu.bind_group(device, &layout);
    if !gpu.is_shared() {
        let _group = gpu.buffer_bind_group(device, &layout);
    }
    assert!(Gpu::bind_group_layout_for(device, &gpu.layout().grouping(), true).is_some());

    // an asset made from buffers a caller filled
    let buffer = |size| device.create_buffer(&BufferDescriptor { label: Some("made by a pass"), size, usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC, mapped_at_creation: false });
    let mut made = Gpu::from_buffers(vec![buffer(16), buffer(64)], 4);
    assert_eq!((made.len(), made.buffers().len()), (4, 2));
    let before = made.revision();
    made.bump_revision();
    assert_ne!(made.revision(), before);

    // and from placed buffers, which take patches in place: one that fits, one that does not
    let placed = planar_wgpu::placed::PlacedBuffers::separate(device.wgpu_device(), &[("a", &[0u8; 16]), ("b", &[0u8; 16])], 4).expect("placed");
    let mut from_placed = Gpu::from_placed(placed);
    assert_eq!(from_placed.len(), 4);
    let patches = [planar_data::patch::Patch { plane: 0, offset: 0, bytes: vec![1, 2, 3, 4] }, planar_data::patch::Patch { plane: 0, offset: 64, bytes: vec![1, 2, 3, 4] }];
    let skipped = from_placed.write_patches(queue, &patches);
    assert_eq!(skipped.len(), 1, "the patch past the plane is returned");
}
