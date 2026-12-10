//! The placement policy of one planar type as a Bevy resource. The policy itself, and everything it decides, is [`planar_wgpu::policy`]; this is only the
//! resource a host inserts into the render world to give the placement of the planes of `P` its needs.
//!
//! One for each type: a planar type whose shaders read planes through the offset table can share buffers, and another whose shaders do not keeps a buffer
//! for each plane.

use std::marker::PhantomData;

use bevy::prelude::Resource;
use planar_wgpu::policy::PlacementPolicy;

/// How the planes of every asset of type `P` are placed in buffers: see [`PlacementPolicy`]. A host that needs fewer storage bindings inserts its own into
/// the render app before the app finishes; without one each plane has its own buffer.
#[derive(Resource, Debug)]
pub struct PlaneBufferPolicy<P> {
    /// The policy the planes of `P` are placed by.
    pub policy: PlacementPolicy,
    phantom: PhantomData<fn() -> P>,
}

impl<P> PlaneBufferPolicy<P> {
    /// The resource holding `policy`.
    pub fn new(policy: PlacementPolicy) -> Self {
        Self { policy, phantom: PhantomData }
    }
}

impl<P> Default for PlaneBufferPolicy<P> {
    fn default() -> Self {
        Self::new(PlacementPolicy::default())
    }
}

impl<P> Clone for PlaneBufferPolicy<P> {
    fn clone(&self) -> Self {
        Self::new(self.policy.clone())
    }
}

impl<P> std::ops::Deref for PlaneBufferPolicy<P> {
    type Target = PlacementPolicy;

    fn deref(&self) -> &PlacementPolicy {
        &self.policy
    }
}
