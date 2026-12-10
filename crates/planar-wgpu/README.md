# planar-wgpu

Planar data on a wgpu device, without an engine: one storage buffer per plane (or planes placed in shared buffers), their bind group, and writing only the ranges of a plane that changed, in place, with bounds checked. `asset::PlanarBuffers::prepare` is the step an engine's render-asset hook calls when an asset is prepared again: it writes into the buffers it has when it can and makes new ones when it cannot. Works in the browser (WebGPU): a writable plane is visible to compute only.

Follows wgpu's releases (the version is pinned to the one Bevy uses); depends on [`planar-data`](https://crates.io/crates/planar-data).

MIT; see `LICENSE`.
