//! Planes placed in one buffer by a layout: written at their offsets, patched in place, and read by a shader through the offset table.
//! Skipped, with a message, when no adapter is present.
#![allow(clippy::chunks_exact_to_as_chunks, clippy::expect_used, clippy::indexing_slicing, clippy::panic, reason = "an integration test: a failed expectation is what it is for")]

use planar_data::dirty::PlanarDirty;
use planar_data::layout::{Grouping, PlaneLayout};
use planar_wgpu::placed::PlacedBuffers;

fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, buffer: &wgpu::Buffer) -> Vec<u8> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: buffer.size(), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("maps"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    staging.slice(..).get_mapped_range().expect("mapped").to_vec()
}

/// Three planes of 16-byte elements and one of 4.
const SIZES: [usize; 4] = [16, 16, 16, 4];

fn plane_bytes(plane: usize, count: usize) -> Vec<u8> {
    (0..count * SIZES[plane]).map(|i| (i % 251) as u8 ^ (plane as u8 * 61)).collect()
}

#[test]
fn a_merged_layout_holds_each_plane_at_its_offset_and_patches_in_place() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    let count = 50;
    let layout = PlaneLayout::merged(&SIZES, count, 256).expect("layout");
    let planes: Vec<Vec<u8>> = (0..4).map(|p| plane_bytes(p, count)).collect();
    let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
    let mut placed = PlacedBuffers::new(&device, &["planes"], layout.clone(), &refs, count).expect("buffers");
    assert_eq!(placed.buffers().len(), 1);

    let check = |placed: &PlacedBuffers, planes: &[Vec<u8>]| {
        let bytes = read(&device, &queue, &placed.buffers()[0]);
        for (plane, want) in planes.iter().enumerate() {
            let at = layout.placement(plane).expect("placed").offset as usize;
            assert_eq!(&bytes[at..at + want.len()], want.as_slice(), "plane {plane}");
        }
    };
    check(&placed, &planes);

    // a dirty range of plane 2 is sent at plane 2's offset, and nothing else changes
    let mut planes = planes;
    let mut u32_planes: Vec<planar_data::shared::SharedPlane<u32>> = Vec::new();
    for plane in &planes {
        let words: Vec<u32> = plane.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let shared: planar_data::shared::SharedPlane<u32> = words.into();
        u32_planes.push(shared);
    }
    u32_planes[2].write(8..16).expect("inside").fill(0xDEAD_BEEF);
    let dirty = PlanarDirty::from_planes(u32_planes.iter_mut().map(|plane| plane.take_dirty()));
    planes[2] = bytemuck::cast_slice(&u32_planes[2][..]).to_vec();
    let slices: Vec<&[u32]> = u32_planes.iter().map(|p| &p[..]).collect();
    let before = placed.revision();
    placed.write_ranges(&queue, &slices, &dirty).expect("write");
    assert_ne!(before, placed.revision());
    check(&placed, &planes);
}

#[test]
fn a_shader_reads_a_plane_through_the_offset_table() {
    let Some((device, queue)) = device() else {
        eprintln!("no adapter: skipped");
        return;
    };
    let count = 40;
    let layout = PlaneLayout::new(&SIZES, count, &Grouping::merged(4), 256).expect("layout");
    let planes: Vec<Vec<u8>> = (0..4).map(|p| plane_bytes(p, count)).collect();
    let refs: Vec<&[u8]> = planes.iter().map(Vec::as_slice).collect();
    let placed = PlacedBuffers::new(&device, &["planes"], layout, &refs, count).expect("buffers");
    assert!(placed.offsets().is_some(), "a shared layout has its offset table");
    let out = device.create_buffer(&wgpu::BufferDescriptor { label: Some("out"), size: (count * 16) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    // plane 1, read as vec4s from the merged buffer at plane 1's offset, copied out
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            "@group(0) @binding(0) var<storage, read> planes: array<vec4<u32>>;
             @group(0) @binding(1) var<uniform> offsets: array<vec4<u32>, 2>;
             @group(0) @binding(2) var<storage, read_write> out: array<vec4<u32>>;
             @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                 if (id.x < 40u) { out[id.x] = planes[offsets[0].y + id.x]; }
             }"
            .into(),
        ),
    });
    let layout_entries = {
        let mut entries = planar_wgpu::placed::layout_entries(placed.layout(), wgpu::ShaderStages::COMPUTE, true);
        entries.push(planar_wgpu::layout_entry(2, wgpu::BufferBindingType::Storage { read_only: false }, wgpu::ShaderStages::COMPUTE, 0));
        entries
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &layout_entries });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: Some(&pl), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &bgl,
        entries: &[planar_wgpu::bind_entry(0, &placed.buffers()[0]), planar_wgpu::bind_entry(1, placed.offsets().expect("table")), planar_wgpu::bind_entry(2, &out)],
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    queue.submit([encoder.finish()]);
    assert_eq!(read(&device, &queue, &out), planes[1]);
}
