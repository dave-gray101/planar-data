//! Bevy for planar data: a planar struct from `planar-data` as an asset, with one storage buffer on the GPU for each of its planes.
//!
//! The planar struct needs no Bevy of its own. Add [`plugin::PlanarPlugin<P>`], put an [`asset::PlanarHandle<P>`] of an
//! [`asset::PlanarAsset<P>`] on an entity, and the render world has its [`gpu::PlanarGpu<P>`] and, on the entity, the planes' bind group.
//!
//! A name is reached through the module it is defined in.

pub mod asset;
pub mod gpu;
pub mod plugin;
pub mod policy;
