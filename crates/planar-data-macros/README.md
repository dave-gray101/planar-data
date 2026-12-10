# planar-data-macros

`#[derive(Packed)]` and `#[derive(Planar)]` for [`planar-data`](https://crates.io/crates/planar-data). `Packed` describes one element struct (the size of each field); `Planar` generates the struct of planes for it, with conversions between the two.

Use these through `planar-data`, which re-exports them; the generated code refers to it.

MIT; see `LICENSE`. The derives began as those of [mosure's `bevy_interleave`](https://github.com/mosure/bevy_interleave) (MIT).
