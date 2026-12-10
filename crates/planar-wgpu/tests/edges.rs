//! The small public functions of `planar-wgpu`: error messages, the policy's builders and its fallbacks, the free functions on buffers, `PlaneRef`,
//! `PlacedBuffers` accessors and `PlanarBuffers` preparation. The ones that need a device are skipped, and say so, with no adapter.

#![expect(clippy::expect_used, reason = "an integration test: a failed expectation is what it is for")]

use planar_data::layout::{LayoutError, PassUse, PlaneLayout, Strategy};
use planar_wgpu::asset::{PlanarBuffers, Preparation, layout_for};
use planar_wgpu::placed::{BindGroupCache, PlacedBuffers, PlacedError, PlaneRef, is_shared, offset_table};
use planar_wgpu::policy::PlacementPolicy;
use planar_wgpu::{Error, bind_entry, layout_entry, write_plane};

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("planar-wgpu edges"), ..Default::default() })).ok()
}

macro_rules! device_or_skip {
    () => {
        match device() {
            Some(pair) => pair,
            None => {
                eprintln!("skipped: no wgpu adapter");
                return;
            }
        }
    };
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor { label: Some("staging"), size: buffer.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("mapped"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("polled");
    let bytes = staging.slice(..).get_mapped_range().expect("mapped range").to_vec();
    staging.unmap();
    bytes
}

fn words(range: std::ops::Range<u32>) -> Vec<u8> {
    bytemuck::cast_slice(&range.collect::<Vec<u32>>()).to_vec()
}

#[test]
fn the_errors_say_what_went_wrong() {
    assert!(Error::Resized.to_string().contains("changed length"));
    assert!(Error::OutOfBounds { plane: 1, end: 90, size: 64 }.to_string().contains("ends at byte 90, past its buffer's 64 bytes"));
    assert!(PlacedError::Mismatch.to_string().contains("do not match the layout"));
    assert_eq!(PlacedError::Write(Error::Resized).to_string(), Error::Resized.to_string());
    assert_eq!(PlacedError::from(Error::Resized), PlacedError::Write(Error::Resized));
}

#[test]
fn a_policy_is_built_by_its_options_and_falls_back_to_a_buffer_each() {
    let passes = vec![PassUse { reads: vec![0], writes: vec![1] }];
    let policy = PlacementPolicy::default().with_strategy(Strategy::Fewest).with_reserved_bindings(2).with_passes(passes.clone()).with_nominal_capacity(1000);
    assert_eq!((policy.strategy, policy.reserved_bindings, policy.passes.clone(), policy.nominal_capacity), (Strategy::Fewest, 2, passes, 1000));

    // a device that binds only 64 bytes: three planes of 1000 elements cannot be merged, so the layout is a buffer each and the error is returned
    let limits = wgpu::Limits { max_storage_buffer_binding_size: 64, ..wgpu::Limits::default() };
    let merging = PlacementPolicy::default().with_strategy(Strategy::Fewest).with_nominal_capacity(4);
    let (layout, error) = merging.layout(&[4, 4, 4], &[4, 4, 4], 1000, &limits);
    assert_eq!(layout.plane_count(), 3);
    assert!(matches!(error, Some(LayoutError::PlaneTooLarge { .. } | LayoutError::BufferTooLarge { .. } | LayoutError::TooManyBuffers { .. })), "{error:?}");
    let (layout, error) = merging.layout_of_bytes(&[4, 4, 4], &[4000, 4000, 4000], 1000, &limits);
    assert_eq!(layout.plane_count(), 3);
    assert!(error.is_some());
    let grouping = merging.grouping_or_separate(&[4, 4, 4], &limits);
    assert_eq!(grouping.plane_count(), 3);

    // with room, the layout is as asked and there is no error
    let (_, error) = PlacementPolicy::default().layout(&[4, 4], &[4, 4], 16, &wgpu::Limits::default());
    assert_eq!(error, None);
    let (_, error) = PlacementPolicy::default().layout_of_bytes(&[4, 4], &[64, 64], 16, &wgpu::Limits::default());
    assert_eq!(error, None);
    // without a policy, the planes get a word-aligned buffer each
    let (layout, error) = layout_for(None, &[4, 4], &[64, 64], 16, &wgpu::Limits::default());
    assert_eq!((layout.buffer_count(), error), (2, None));
}

#[test]
fn a_shared_layout_has_an_offset_table_and_a_separate_one_has_none() {
    let separate = PlaneLayout::words(&[4, 4], 8);
    assert!(!is_shared(&separate));
    assert_eq!(offset_table(&separate), None);
    let merged = PlaneLayout::merged(&[4, 4], 8, 256).expect("merged");
    assert!(is_shared(&merged));
    assert!(offset_table(&merged).is_some());
}

#[test]
fn the_cache_keeps_a_group_for_each_layout_and_starts_over_when_full() {
    let cache: BindGroupCache<u32, String> = BindGroupCache::default();
    assert_eq!(cache.get_or_make(&1, || "one".to_string()), "one");
    assert_eq!(cache.get_or_make(&1, || unreachable!("kept")), "one");
    let clone = cache.clone();
    assert_eq!(clone.get_or_make(&1, || unreachable!("shared with the clone")), "one");
    for layout in 2..=9 {
        let _ = cache.get_or_make(&layout, || format!("group {layout}"));
    }
    assert_eq!(cache.get_or_make(&1, || "made again".to_string()), "made again", "past eight, the list started over");
}

#[test]
fn buffers_are_written_in_place_and_refuse_what_does_not_fit() {
    let (device, queue) = device_or_skip!();
    let buffers = PlacedBuffers::separate(&device, &[("a", &words(0..8)), ("b", &words(100..108))], 8).expect("placed");
    let a = &buffers.buffers()[0];
    // a write inside, and one past the end
    write_plane(&queue, 0, a, 4, &words(50..52)).expect("inside");
    assert_eq!(write_plane(&queue, 0, a, 28, &words(0..2)), Err(Error::OutOfBounds { plane: 0, end: 36, size: 32 }));
    let _ = (layout_entry(0, wgpu::BufferBindingType::Uniform, wgpu::ShaderStages::COMPUTE, 0), bind_entry(0, a));
}

#[test]
fn a_plane_ref_is_a_region_of_a_buffer_that_can_be_bound_copied_and_written() {
    let (device, queue) = device_or_skip!();
    let buffers = PlacedBuffers::separate(&device, &[("a", &words(0..8))], 8).expect("placed");
    let whole = PlaneRef::whole(&buffers.buffers()[0]);
    assert_eq!(whole.region().size, 32);
    let tail = whole.sub(16, 16).expect("inside");
    assert!(whole.sub(24, 16).is_none(), "past the end");
    assert_eq!(tail.binding().offset, 16);
    assert!(tail.binding().size.is_some(), "a part of a buffer is bound with its size");
    assert!(whole.binding().size.is_none(), "a whole buffer is bound whole");
    assert!(matches!(whole.resource(), wgpu::BindingResource::Buffer(_)));
    // a write, then copies out of the plane and into it
    assert_eq!(tail.write(&queue, 0, &words(70..72)), Some(()));
    assert_eq!(tail.write(&queue, 12, &words(70..72)), None, "it would run past the plane");
    let target = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    tail.copy_to(&mut encoder, 0, &target, 0, None);
    whole.copy_from(&mut encoder, &target, 0, 0, 16);
    queue.submit([encoder.finish()]);
    let after = read(&device, &queue, &buffers.buffers()[0]);
    assert_eq!(&after[..8], &words(70..72)[..], "the first two words are what the tail held");
}

#[test]
fn placed_buffers_answer_for_their_planes_and_can_be_rewritten_and_patched() {
    let (device, queue) = device_or_skip!();
    let mut placed = PlacedBuffers::separate(&device, &[("a", &words(0..8)), ("b", &words(10..18))], 8).expect("placed");
    assert_eq!((placed.plane_count(), placed.capacity(0), placed.capacity(5), placed.count()), (2, Some(32), None, 8));
    assert!(placed.fits(&[32, 16]) && !placed.fits(&[33, 16]) && !placed.fits(&[32]));
    assert!(placed.can_rewrite(&placed.layout().clone(), 8) && !placed.can_rewrite(&placed.layout().clone(), 7));
    assert!(placed.offsets().is_none());
    assert!(placed.plane_binding(1).is_some() && placed.plane_binding(2).is_none());
    assert!(placed.plane_ref(0).is_some() && placed.plane_ref(2).is_none());
    assert_eq!((placed.plane_entries().len(), placed.bind_entries().len()), (2, 2));
    assert!(placed.plane(0).is_some() && placed.plane(2).is_none());
    // the count: within the room, then past it
    assert!(placed.set_count(4));
    assert!(!placed.set_count(9));
    placed.set_count(8);
    // rewriting whole, with the wrong number of planes, and writing at a place that is not there
    let before = placed.revision();
    placed.rewrite(&queue, &[&words(20..28), &words(30..38)]).expect("rewritten");
    assert_ne!(placed.revision(), before);
    assert_eq!(placed.rewrite(&queue, &[&words(0..8)]), Err(PlacedError::Mismatch));
    assert_eq!(placed.write(&queue, 9, 0, &[0; 4]), Err(PlacedError::Mismatch));
    // patches: one that fits, one past the plane (skipped and returned)
    let patches = vec![planar_data::patch::Patch { plane: 0, offset: 0, bytes: words(1..2) }, planar_data::patch::Patch { plane: 0, offset: 64, bytes: words(1..2) }];
    let skipped = placed.write_patches(&queue, &patches);
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].0, 0);
    assert_eq!(read(&device, &queue, &placed.buffers()[0])[..4], words(1..2)[..]);
    // bind group layout and group, then the same buffers made zeroed and from buffers
    let layout = placed.bind_group_layout(&device, "edges", wgpu::ShaderStages::COMPUTE, true);
    let _group = placed.bind_group(&device, "edges", &layout);
    let zeroed = PlacedBuffers::separate_zeroed(&device, &[("z", 16)], 4).expect("zeroed");
    assert!(read(&device, &queue, &zeroed.buffers()[0]).iter().all(|b| *b == 0));
    assert_eq!(PlacedBuffers::zeroed(&device, &["z"], PlaneLayout::words(&[4], 2), 3).err(), Some(PlacedError::Mismatch), "3 elements do not fit a layout for 2");
    let rebuilt = PlacedBuffers::from_buffers(zeroed.buffers().to_vec(), None, zeroed.layout().clone(), 4);
    assert_eq!(rebuilt.count(), 4);
    let _ = PlanarBuffers::from_placed(rebuilt);
}

#[test]
fn preparing_buffers_reuses_those_that_can_take_the_planes_and_makes_new_ones_otherwise() {
    let (device, queue) = device_or_skip!();
    let layout = PlaneLayout::words(&[4, 4], 8);
    let (a, b) = (words(0..8), words(10..18));
    let (first, how) = PlanarBuffers::prepare(&device, &queue, None, &["a", "b"], &[&a, &b], layout.clone(), 8).expect("made");
    assert_eq!(how, Preparation::Created);
    assert!(!first.is_shared());
    assert_eq!((first.sole_buffer(0), first.holder_index(1), first.sole_buffer(2), first.holder_index(2)), (Some(0), Some(1), None, None));
    let (_, again) = PlanarBuffers::prepare(&device, &queue, Some(&first), &["a", "b"], &[&a, &b], layout, 8).expect("made");
    assert_eq!(again, Preparation::Rewritten, "the same layout and count: written in place");
    let grown = PlaneLayout::words(&[4, 4], 16);
    let (_, other) = PlanarBuffers::prepare(&device, &queue, Some(&first), &["a", "b"], &[&words(0..16), &words(0..16)], grown, 16).expect("made");
    assert_eq!(other, Preparation::Created, "a larger layout needs new buffers");
}
