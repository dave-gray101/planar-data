//! A planar struct as a Bevy asset, and the component that names one.
//!
//! A planar struct made where there is no Bevy (`planar-data`'s derive, in a crate with no engine) cannot be an `Asset` where it is defined, and
//! cannot be made one here either (a foreign trait for a foreign type). [`PlanarAsset<P>`] is the way: it is generic over any such struct `P` and
//! local to this crate, so it can implement Bevy's traits. It dereferences to `P`, so the planes and the writers are used through it as through `P`.
//!
//! # Writing a planar asset
//!
//! A write to the elements of a plane goes through the planar struct's own writers (`x_mut(range)`, `set`), which mark what they wrote dirty, so that
//! only those bytes are sent to the GPU. They work from any borrow of the asset, `Assets::get_mut_untracked` included.
//!
//! A write that changes the length of a plane cannot be sent as a range: the GPU planes are replaced, so the asset is uploaded whole. The resizer
//! (`Planar<Name>Resizer::new`) records the change in the asset's dirty set (`PlanarDirty::resized`), and the plugin sees it, so it cannot be forgotten:
//!
//! ```
//! # use bevy::prelude::*;
//! # use planar_data::traits::Planar as _;
//! # use planar_data_bevy::asset::PlanarAsset;
//! # #[derive(Clone, Debug, Default, PartialEq, planar_data::Packed, planar_data::Planar)]
//! # pub struct Point { pub x: f32 }
//! fn grow(assets: &mut Assets<PlanarAsset<PlanarPoint>>, id: AssetId<PlanarAsset<PlanarPoint>>) {
//!     if let Some(asset) = assets.get_mut(id) {
//!         if let Some(mut resizer) = PlanarPointResizer::new(&mut asset.into_inner().0) {
//!             resizer.push(Point { x: 1.0 });
//!         }
//!     }
//! }
//! # fn main() {}
//! ```
//!
//! # When the new length reaches the GPU
//!
//! Through `Assets::get_mut` the borrow flags the asset modified at once, so the next extraction uploads it whole. Through `Assets::get_mut_untracked` nothing
//! is flagged, and the plugin flags the asset when it next sees the change in the dirty set: the same upload, one frame later. Use `get_mut` for a change of
//! length that must show on the next frame, and `get_mut_untracked` when a frame of delay does not matter (it also avoids flagging an asset that was not
//! otherwise modified).

use std::{borrow::Cow, ops::Range};

use bevy::{
    asset::{Asset, UntypedAssetId, VisitAssetDependencies},
    prelude::*,
    reflect::{TypePath, utility::GenericTypePathCell},
    render::{RenderApp, sync_component::SyncComponent},
};
use planar_data::dirty::{PlanarDirty, PlaneDirty};
use planar_data::traits::{IndexOutOfBounds, Packed, Planar, RenderOnly};
use planar_data::usage::PlanarUsage;

/// What a planar struct needs to be an asset here: planar, with a packed element whose planes are known, cloneable, and shareable between threads.
/// Every such struct is one.
pub trait PlanarData: RenderOnly<PackedType: Packed> + Clone + Default + Send + Sync + 'static {}

impl<P: RenderOnly<PackedType: Packed> + Clone + Default + Send + Sync + 'static> PlanarData for P {}

// ---- the asset

/// A planar struct `P` as a Bevy asset. It dereferences to `P`: `asset.x`, `asset.x_mut(range)` and
/// the rest of `P`'s own methods work as they do on `P`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deref, DerefMut)]
pub struct PlanarAsset<P>(pub P);

// the packed elements make an asset directly: `vec.into()`, `iter.collect()`, as the planar struct does
impl<P: Planar> From<Vec<P::PackedType>> for PlanarAsset<P> {
    fn from(packed: Vec<P::PackedType>) -> Self {
        Self(P::from_packed(packed))
    }
}

impl<P: Planar> FromIterator<P::PackedType> for PlanarAsset<P> {
    fn from_iter<I: IntoIterator<Item = P::PackedType>>(elements: I) -> Self {
        Self(P::from_packed(elements.into_iter().collect()))
    }
}

// the stored form is the wrapped struct's, as if the wrapper were not there
impl<P: serde::Serialize> serde::Serialize for PlanarAsset<P> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de, P: serde::Deserialize<'de>> serde::Deserialize<'de> for PlanarAsset<P> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        P::deserialize(deserializer).map(Self)
    }
}

/// `TypePath` for a wrapper generic over a type `P` that is not itself `TypePath`: Bevy's derive adds that bound to every parameter, so it cannot be used
/// here. The path is built from [`Planar::stable_type_path`] when it is first asked for, so `P` does not have to implement `TypePath`, and a saved scene
/// names the same type whichever compiler made the program.
macro_rules! type_path_of_wrapper {
    ($wrapper:ident<$p:ident $(: $bound:path)?>, $module:literal) => {
        impl<$p: $($bound +)? Planar + Send + Sync + 'static> TypePath for $wrapper<$p> {
            fn type_path() -> &'static str {
                static CELL: GenericTypePathCell = GenericTypePathCell::new();
                CELL.get_or_insert::<Self, _>(|| format!(concat!("planar_data_bevy::", $module, "::", stringify!($wrapper), "<{}>"), <$p as Planar>::stable_type_path()))
            }

            fn short_type_path() -> &'static str {
                static CELL: GenericTypePathCell = GenericTypePathCell::new();
                CELL.get_or_insert::<Self, _>(|| {
                    let full = <$p as Planar>::stable_type_path();
                    format!(concat!(stringify!($wrapper), "<{}>"), full.rsplit("::").next().unwrap_or(full))
                })
            }

            fn type_ident() -> Option<&'static str> {
                Some(stringify!($wrapper))
            }

            fn crate_name() -> Option<&'static str> {
                Some("planar_data_bevy")
            }

            fn module_path() -> Option<&'static str> {
                Some(concat!("planar_data_bevy::", $module))
            }
        }
    };
}

type_path_of_wrapper!(PlanarAsset<P>, "asset");

impl<P: PlanarData> VisitAssetDependencies for PlanarAsset<P> {
    fn visit_dependencies(&self, _visit: &mut impl FnMut(UntypedAssetId)) {}
}

impl<P: PlanarData> Asset for PlanarAsset<P> {}

// the planar traits are the wrapped struct's
impl<P: RenderOnly> RenderOnly for PlanarAsset<P> {
    fn render_len(&self) -> usize {
        self.0.render_len()
    }

    fn usage(&self) -> PlanarUsage {
        self.0.usage()
    }

    fn into_render_only(self) -> Self {
        Self(self.0.into_render_only())
    }

    fn take_planes(&mut self) -> Option<Self> {
        self.0.take_planes().map(Self)
    }
}

impl<P: Planar> Planar for PlanarAsset<P> {
    type PackedType = P::PackedType;

    fn get(&self, index: usize) -> Option<Self::PackedType> {
        self.0.get(index)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn plane_count() -> usize {
        P::plane_count()
    }

    fn stable_type_path() -> &'static str {
        P::stable_type_path()
    }

    fn plane_names() -> &'static [&'static str] {
        P::plane_names()
    }

    fn plane_bytes(&self, plane: usize, elements: Range<usize>) -> Option<(u64, Cow<'_, [u8]>)> {
        self.0.plane_bytes(plane, elements)
    }

    fn plane_dirty(&self, plane: usize) -> Option<&PlaneDirty> {
        self.0.plane_dirty(plane)
    }

    fn is_dirty(&self) -> bool {
        self.0.is_dirty()
    }

    fn take_dirty(&mut self) -> PlanarDirty {
        self.0.take_dirty()
    }

    fn set(&mut self, index: usize, value: Self::PackedType) -> bool {
        self.0.set(index, value)
    }

    fn to_packed(&self) -> Vec<Self::PackedType> {
        self.0.to_packed()
    }

    fn from_packed(packed: Vec<Self::PackedType>) -> Self {
        Self(P::from_packed(packed))
    }

    fn subset(&self, indices: &[usize]) -> Result<Self, IndexOutOfBounds> {
        self.0.subset(indices).map(Self)
    }
}

// ---- the handle

/// The component an entity carries to be drawn from the planar asset `P`. [`PlanarPlugin`](crate::plugin::PlanarPlugin) registers its reflection.
#[derive(Component, Reflect, Debug, PartialEq, Eq)]
#[reflect(Component, type_path = false)]
#[require(Transform, Visibility)]
pub struct PlanarHandle<P: PlanarData>(pub Handle<PlanarAsset<P>>);

impl<P: PlanarData> PlanarHandle<P> {
    /// The asset's handle.
    pub fn handle(&self) -> &Handle<PlanarAsset<P>> {
        &self.0
    }
}

// not derived: a derive would ask `P` for more than the handle needs
impl<P: PlanarData> Clone for PlanarHandle<P> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<P: PlanarData> Default for PlanarHandle<P> {
    fn default() -> Self {
        Self(Handle::default())
    }
}

type_path_of_wrapper!(PlanarHandle<P: PlanarData>, "asset");

// what leaves the render entity when the handle is removed: the handle, and the bind group made for it
impl<P: PlanarData> SyncComponent<RenderApp> for PlanarHandle<P> {
    type Target = (Self, crate::plugin::PlanarStorageBindGroup<P>);
}
