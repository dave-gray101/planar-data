# planar-data

Planar (structure-of-arrays) data: one array, a *plane*, for each field of a struct; planes shared by cloning; the element ranges written in them; and revisions that say when a copy elsewhere (a GPU buffer, a file) is out of date. No engine and no GPU dependency; builds for `wasm32-unknown-unknown`.

`#[derive(Packed, Planar)]` on a struct generates its planar form (the `derive` feature, on by default). The `serde` and `rayon` features are off by default.

Put the planes on a GPU with [`planar-wgpu`](https://crates.io/crates/planar-wgpu), or in a Bevy asset with [`planar-data-bevy`](https://crates.io/crates/planar-data-bevy). For an example, the terms and the design, see the [repository](https://github.com/dave-gray101/planar-data).

MIT; see `LICENSE`. The traits are derived from [mosure's `bevy_interleave`](https://github.com/mosure/bevy_interleave) (MIT).
