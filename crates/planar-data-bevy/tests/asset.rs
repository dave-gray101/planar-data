//! The asset and its handle without a GPU.

#![allow(clippy::expect_used, reason = "a test's helpers fail the test as the test does")]

use bevy::{prelude::*, render::render_asset::RenderAsset};
use planar_data::traits::{Planar, RenderOnly};
use planar_data::usage::PlanarUsage;
use planar_data_bevy::{
    asset::{PlanarAsset, PlanarHandle},
    gpu::PlanarGpu,
};

#[derive(Clone, Debug, Default, PartialEq, planar_data::Packed, planar_data::Planar)]
#[planar(serde)]
pub struct Point {
    pub x: f32,
    pub y: u32,
}

type Asset = PlanarAsset<PlanarPoint>;

fn points(count: usize) -> Asset {
    (0..count as u32).map(|i| Point { x: i as f32, y: i }).collect()
}

#[test]
fn the_asset_is_stored_as_the_planar_struct_is() {
    let asset = points(3);
    let json = serde_json::to_string(&asset).expect("serializes");
    assert_eq!(json, serde_json::to_string(&asset.0).expect("serializes"));
    assert_eq!(serde_json::from_str::<Asset>(&json).expect("deserializes"), asset);
}

#[test]
fn a_change_of_length_through_the_flagging_borrow_is_recorded_and_flags_the_asset() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default())).init_asset::<Asset>();
    let handle = app.world_mut().resource_mut::<Assets<Asset>>().add(points(10));

    let mut assets = app.world_mut().resource_mut::<Assets<Asset>>();
    let asset = assets.get_mut(&handle).expect("the asset").into_inner();
    let mut resizer = PlanarPointResizer::new(&mut asset.0).expect("an asset with planes");
    resizer.push(Point { x: 1.0, y: 1 });
    resizer.truncate(5);

    assert_eq!(assets.get(&handle).expect("the asset").len(), 5);
    assert!(assets.get(&handle).expect("the asset").plane_dirty(0).expect("a plane").resized());
}

#[test]
fn render_only_planes_move_once() {
    let mut asset = PlanarAsset(points(10).0.into_render_only());
    assert_eq!(asset.usage(), PlanarUsage::RenderOnly);

    let for_the_gpu = PlanarGpu::<PlanarPoint>::take_gpu_data(&mut asset, None).expect("the first extraction");
    assert_eq!(for_the_gpu.len(), 10, "the planes moved to what goes to the GPU");
    assert_eq!((asset.len(), asset.render_len()), (0, 10), "the asset has none, and remembers how many there were");
    assert_eq!(asset.usage(), PlanarUsage::Moved { len: 10 });
    assert!(asset.x_mut(0..1).is_none(), "there is nothing to write");
    assert!(PlanarGpu::<PlanarPoint>::take_gpu_data(&mut asset, None).is_err(), "a moved asset cannot move again");
}

#[test]
fn the_handle_is_reflected_as_a_component() {
    let registry = bevy::reflect::TypeRegistry::new();
    let mut registry = registry;
    registry.register::<PlanarHandle<PlanarPoint>>();
    let registration = registry.get(std::any::TypeId::of::<PlanarHandle<PlanarPoint>>()).expect("registered");
    assert!(registration.data::<ReflectComponent>().is_some());
    // the path a saved scene records: written from the source, so the same with every compiler
    let info = registration.type_info();
    assert_eq!(info.type_path(), "planar_data_bevy::asset::PlanarHandle<asset::PlanarPoint>");
    assert_eq!(info.type_path_table().short_path(), "PlanarHandle<PlanarPoint>");
    // and what `type_name` gives today, so a scene saved with a path made from that still loads
    assert_eq!(PlanarPoint::stable_type_path(), std::any::type_name::<PlanarPoint>());
}

#[test]
#[expect(clippy::single_range_in_vec_init, reason = "the dirty ranges are compared with an array of ranges")]
fn the_asset_forwards_every_planar_method_to_its_struct() {
    let mut asset = points(4);
    assert_eq!((Planar::len(&asset), Planar::is_empty(&asset), asset.render_len(), asset.usage()), (4, false, 4, PlanarUsage::Editable));
    assert_eq!(asset.get(2), Some(Point { x: 2.0, y: 2 }));
    assert_eq!((Asset::plane_count(), Asset::plane_names()), (2, &["x", "y"][..]));
    assert_eq!(Asset::stable_type_path(), "asset::PlanarPoint");
    assert_eq!(asset.plane_bytes(0, 0..2).expect("inside").1.len(), 8);
    // a write goes through the struct's own method and is seen by the trait's
    assert!(!asset.is_dirty());
    assert!(Planar::set(&mut asset, 1, Point { x: 9.0, y: 9 }));
    assert!(!Planar::set(&mut asset, 9, Point::default()), "past the end: refused");
    assert!(asset.is_dirty());
    assert_eq!(asset.plane_dirty(0).expect("plane 0").ranges(), [1..2]);
    assert!(asset.plane_dirty(2).is_none());
    assert!(!asset.take_dirty().is_empty());
    assert!(!asset.is_dirty());
    // conversions and a subset
    let packed = asset.to_packed();
    assert_eq!(packed.len(), 4);
    assert_eq!(Asset::from_packed(packed.clone()), asset);
    assert_eq!(asset.subset(&[3, 0]).expect("inside").to_packed(), vec![packed[3].clone(), packed[0].clone()]);
    // render-only: the planes move out and the asset remembers how many there were
    let mut render_only = asset.clone().into_render_only();
    assert_eq!(render_only.usage(), PlanarUsage::RenderOnly);
    let moved = render_only.take_planes().expect("the first move");
    assert_eq!((moved.len(), render_only.len(), render_only.render_len()), (4, 0, 4));
    assert!(render_only.take_planes().is_none());
}

#[test]
fn a_handle_and_a_policy_are_cloned_and_defaulted_without_asking_the_struct_for_more() {
    let handle = PlanarHandle::<PlanarPoint>::default();
    assert_eq!(handle.clone().handle(), handle.handle());
    let policy = planar_data_bevy::policy::PlaneBufferPolicy::<PlanarPoint>::default();
    let cloned = policy.clone();
    assert_eq!(cloned.strategy, policy.strategy, "the clone has the policy's options, and derefs to them");
    use bevy::reflect::TypePath;
    assert_eq!(PlanarHandle::<PlanarPoint>::type_ident(), Some("PlanarHandle"));
    assert_eq!(PlanarHandle::<PlanarPoint>::crate_name(), Some("planar_data_bevy"));
    assert!(PlanarHandle::<PlanarPoint>::module_path().is_some_and(|m| m.starts_with("planar_data_bevy::")));
    assert!(Asset::type_path().contains("PlanarAsset"));
}

/// An app with no renderer (a server, a tool) can use the plugin for its assets.
#[test]
fn the_plugin_builds_without_a_render_app() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()));
    app.add_plugins(planar_data_bevy::plugin::PlanarPlugin::<PlanarPoint>::default());
    app.finish();
    app.update();
}
