# planar-data-bevy

Bevy for [`planar-data`](https://crates.io/crates/planar-data): a planar struct as an asset, with one storage buffer on the GPU for each of its planes. The planar struct
is derived where there need be no Bevy at all.

```rust,ignore
#[derive(Clone, Default, planar_data::Packed, planar_data::Planar)]
pub struct Particle { pub position: [f32; 4], pub velocity: [f32; 4] }

app.add_plugins(PlanarPlugin::<PlanarParticle>::default());

let handle = assets.add(PlanarAsset::<PlanarParticle>::from(particles));
commands.spawn(PlanarHandle(handle));
```

| Module | What is in it |
|---|---|
| `asset` | `PlanarAsset<P>` (the asset; it dereferences to `P`), `PlanarHandle<P>` (the component) |
| `gpu` | `PlanarGpu<P>`: the planes in buffers (one each by default), a revision, the bind groups and their layouts |
| `plugin` | `PlanarPlugin<P>`: the upload, ranged writes in place, and the bind group of every entity with a handle |
| `policy` | `PlaneBufferPolicy<P>`: how the planes are placed on a device that cannot bind one buffer for each |

What is here needs Bevy's types: the systems that extract and prepare in Bevy's schedules, the `RenderAsset` impl, Bevy's `Buffer` and `BindGroup` wrappers (their ids stay stable across in-place writes), the asset and handle types, and flagging an asset modified. The decisions (placement, rewrite or create, the queue of pending writes) are in `planar-wgpu` and `planar-data`; see [the architecture document](https://github.com/dave-gray101/planar-data/blob/HEAD/docs/architecture.md).

A modified asset of the same length is written into the buffers it has. A write through a plane's writer from `Assets::get_mut_untracked` sends
only the range written. An entity's bind group follows its handle and the asset's buffers: it is made again when either is replaced. The buffers are Bevy's own (so that a consumer keeps their ids), written through `planar-wgpu`'s checked functions.

Follows Bevy's releases: this version is for Bevy 0.20 and needs Rust 1.97.1.

## Licence and origin

MIT; see `LICENSE`. This crate grew out of [mosure's `bevy_interleave`](https://github.com/mosure/bevy_interleave) (MIT).
