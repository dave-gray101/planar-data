//! The buffers follow the planes: made from them, written in place by the dirty ranges, and bound. Skipped, and says so, with no adapter.

#![expect(clippy::expect_used, reason = "an integration test: a failed expectation is what it is for")]

use planar_data::dirty::PlanarDirty;
use planar_data::shared::SharedPlane;
use planar_wgpu::Error;
use planar_wgpu::placed::{PlacedBuffers, PlacedError};

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("planar-wgpu test"), ..Default::default() })).ok()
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
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    staging.slice(..).get_mapped_range().expect("mapped range").to_vec()
}

fn plane(values: impl IntoIterator<Item = u32>) -> SharedPlane<u32> {
    values.into_iter().collect()
}

#[test]
fn the_ranges_written_are_the_bytes_the_buffer_holds() {
    let (device, queue) = device_or_skip!();
    let mut a = plane(0..100);
    let mut b = plane(1000..1100);

    let mut buffers = PlacedBuffers::separate(&device, &[("a", bytemuck::cast_slice(&a)), ("b", bytemuck::cast_slice(&b))], 100).expect("placed");
    let first = buffers.revision();
    assert_eq!(read(&device, &queue, buffers.plane(0).expect("plane 0").0), bytemuck::cast_slice::<u32, u8>(&a));

    a.write(10..20).expect("in range").fill(7);
    a.write(90..100).expect("in range").fill(8);
    b.write(50..51).expect("in range").fill(9);
    let dirty = PlanarDirty::from_planes([a.take_dirty(), b.take_dirty()]);
    buffers.write_ranges(&queue, &[&a, &b], &dirty).expect("fits");

    assert_ne!(buffers.revision(), first, "a write is a change");
    assert_eq!(read(&device, &queue, buffers.plane(0).expect("plane 0").0), bytemuck::cast_slice::<u32, u8>(&a));
    assert_eq!(read(&device, &queue, buffers.plane(1).expect("plane 1").0), bytemuck::cast_slice::<u32, u8>(&b));
}

#[test]
fn no_ranges_is_no_change() {
    let (device, queue) = device_or_skip!();
    let a = plane(0..8);
    let mut buffers = PlacedBuffers::separate(&device, &[("a", bytemuck::cast_slice(&a))], 8).expect("placed");
    let before = buffers.revision();
    buffers.write_ranges(&queue, &[&a], &PlanarDirty::default()).expect("nothing to send");
    assert_eq!(buffers.revision(), before);
}

#[test]
fn a_range_past_the_buffer_is_an_error_and_the_planes_are_to_be_made_again() {
    let (device, queue) = device_or_skip!();
    let mut a = plane(0..8);
    let mut buffers = PlacedBuffers::separate(&device, &[("a", bytemuck::cast_slice(&a))], 8).expect("placed");
    // the plane grew: a set of dirty ranges cannot say so, and the buffer is the old size. When the growth is in the dirty set, the ranges are refused as such
    a.extend(8..16);
    a.write(12..16).expect("in range");
    let resized = PlanarDirty::from_planes([a.take_dirty()]);
    assert!(resized.resized());
    assert!(matches!(buffers.write_ranges(&queue, &[&a], &resized), Err(PlacedError::Write(Error::Resized))));
    // and when a caller lost the flag, the range is still checked against the buffer
    a.write(12..16).expect("in range");
    let dirty = PlanarDirty::from_planes([a.take_dirty()]);
    assert!(!dirty.resized());
    assert!(matches!(buffers.write_ranges(&queue, &[&a], &dirty), Err(PlacedError::Write(Error::OutOfBounds { plane: 0, .. }))));
    assert!(!buffers.can_rewrite(&buffers.layout().with_capacity(16), 16), "the size differs: new buffers, not a rewrite");
}

#[test]
fn a_rewrite_replaces_every_plane_in_place_and_checks_before_it_writes() {
    let (device, queue) = device_or_skip!();
    let a = plane(0..8);
    let b = plane(100..108);
    let mut buffers = PlacedBuffers::separate(&device, &[("a", bytemuck::cast_slice(&a)), ("b", bytemuck::cast_slice(&b))], 8).expect("placed");
    let first = buffers.revision();

    let a2 = plane(10..18);
    let b2 = plane(200..208);
    let planes: [&[u8]; 2] = [bytemuck::cast_slice(&a2), bytemuck::cast_slice(&b2)];
    assert!(buffers.can_rewrite(buffers.layout(), 8));
    buffers.rewrite(&queue, &planes).expect("fits");
    assert_ne!(buffers.revision(), first);
    assert_eq!(read(&device, &queue, buffers.plane(1).expect("plane 1").0), bytemuck::cast_slice::<u32, u8>(&b2));

    // the second plane is too long: the first must not have been written
    let long = plane(0..9);
    let before = buffers.revision();
    let bad: [&[u8]; 2] = [bytemuck::cast_slice(&a), bytemuck::cast_slice(&long)];
    assert!(matches!(buffers.rewrite(&queue, &bad), Err(PlacedError::Mismatch)));
    assert_eq!(buffers.revision(), before);
    assert_eq!(read(&device, &queue, buffers.plane(0).expect("plane 0").0), bytemuck::cast_slice::<u32, u8>(&a2), "nothing half written");
}

#[test]
fn the_planes_bind_in_order() {
    let (device, _queue) = device_or_skip!();
    let a = plane(0..8);
    let b = plane(0..8);
    let buffers = PlacedBuffers::separate(&device, &[("a", bytemuck::cast_slice(&a)), ("b", bytemuck::cast_slice(&b))], 8).expect("placed");
    let layout = buffers.bind_group_layout(&device, "layout", wgpu::ShaderStages::COMPUTE, true);
    // a validation error would surface when the device is polled or dropped; the bind group must be creatable against the layout
    let _group = buffers.bind_group(&device, "group", &layout);
    assert_eq!(buffers.plane_count(), 2);
    assert_eq!(buffers.count(), 8);
}

#[test]
fn zeroed_buffers_with_room_to_spare_fit_smaller_planes_and_say_what_does_not() {
    let (device, queue) = device_or_skip!();
    let mut buffers = PlacedBuffers::separate_zeroed(&device, &[("a", 400), ("b", 1600)], 100).expect("placed");
    assert_eq!(read(&device, &queue, buffers.plane(0).expect("plane 0").0), vec![0u8; 400], "zero filled");
    assert!(buffers.fits(&[400, 1600]), "the same sizes fit");
    assert!(buffers.fits(&[40, 160]), "smaller planes fit in the capacity");
    assert!(!buffers.fits(&[401, 1600]), "a plane that is a byte larger does not");
    assert!(!buffers.fits(&[400]), "a different number of planes does not");
    assert_eq!(buffers.capacity(1), Some(1600));

    let before = buffers.revision();
    buffers.set_count(10);
    assert_eq!(buffers.count(), 10);
    assert_ne!(buffers.revision(), before, "a new count is a change");
    assert_eq!(buffers.buffers().len(), 2);
}

#[test]
fn prepare_writes_into_the_buffers_it_has_and_makes_new_ones_when_the_count_changes() {
    use planar_data::layout::PlaneLayout;
    use planar_wgpu::asset::{PlanarBuffers, Preparation, layout_for};

    let (device, queue) = device_or_skip!();
    let limits = device.limits();
    let prepare = |previous: Option<&PlanarBuffers>, values: &[u32]| {
        let bytes: &[u8] = bytemuck::cast_slice(values);
        let (layout, error) = layout_for(None, &[4], &[bytes.len()], values.len(), &limits);
        assert!(error.is_none());
        assert_eq!(layout, PlaneLayout::words(&[4], values.len()));
        PlanarBuffers::prepare(&device, &queue, previous, &["a"], &[bytes], layout, values.len()).expect("prepared")
    };

    let (first, how) = prepare(None, &[1, 2, 3, 4]);
    assert_eq!(how, Preparation::Created);
    let (second, how) = prepare(Some(&first), &[5, 6, 7, 8]);
    assert_eq!(how, Preparation::Rewritten, "same count and layout: written in place");
    assert!(second.placed().buffers()[0] == first.placed().buffers()[0]);
    assert_ne!(second.placed().revision(), first.placed().revision());
    assert_eq!(read(&device, &queue, &second.placed().buffers()[0]), bytemuck::cast_slice::<u32, u8>(&[5, 6, 7, 8]));
    assert_eq!(second.sole_buffer(0), Some(0));
    assert!(!second.is_shared());

    let (third, how) = prepare(Some(&second), &[1, 2, 3, 4, 5, 6]);
    assert_eq!(how, Preparation::Created, "another count: new buffers");
    assert!(third.placed().buffers()[0] != second.placed().buffers()[0]);
    assert_eq!(third.placed().count(), 6);
}
