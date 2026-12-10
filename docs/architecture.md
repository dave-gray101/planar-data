# planar-data: architecture

`planar-data` is a Rust workspace about one idea: keeping a collection of structs as **planes** (one array for each field) instead of as an array of
structs, and keeping a copy of those planes somewhere else (a GPU buffer, a file) in step with them cheaply. It knows nothing about any particular
data. Only the optional `planar-wgpu` depends on a GPU API, and only the optional `planar-data-bevy` on an engine.

Contents

1. [The idea: planar and packed](#1-the-idea-planar-and-packed)
2. [The crates](#2-the-crates)
3. [`planar-data-bevy`: planar data in Bevy](#3-planar-data-bevy-planar-data-in-bevy)
4. [A worked example](#4-a-worked-example)
5. [The concepts in `planar-data`](#5-the-concepts-in-planar-data)
6. [What the derive generates](#6-what-the-derive-generates)
7. [Keeping a copy in step](#7-keeping-a-copy-in-step)
8. [`planar-wgpu`: the same planes on a GPU](#8-planar-wgpu-the-same-planes-on-a-gpu)
9. [Design decisions](#9-design-decisions)
10. [Features, lints, and testing](#10-features-lints-and-testing)
11. [Limits and origin](#11-limits-and-origin)

## 1. The idea: planar and packed

Take a struct with three fields:

```rust
struct Sample { position: [f32; 4], id: u32, flag: u8 }
```

A collection of them can be stored two ways.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 14, "wrappingWidth": 340}, "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif"}}}%%
flowchart LR
    subgraph packed["Packed"]
        direction LR
        s0["Sample 0<br/>position<br/>id<br/>flag"]
        s1["Sample 1<br/>position<br/>id<br/>flag"]
        s2["Sample 2<br/>position<br/>id<br/>flag"]
        s0 --- s1 --- s2
    end
    subgraph planar["Planar"]
        direction TB
        pp["position plane<br/>p0, p1, p2"]
        ip["id plane<br/>i0, i1, i2"]
        fp["flag plane<br/>f0, f1, f2"]
    end
```

On the left, each element keeps its fields together and the elements follow one another: an array of structs. On the right, each field has a plane of its
own: a struct of arrays. `to_packed` and `from_packed` convert between the two.

* **Packed** (the fields of one element sit together, and the elements are laid end to end), is how a `Vec<Sample>`
  is stored. Reading one whole element touches one place.
* **Planar** (structure-of-arrays) keeps one **plane** per field. Reading one field of every element is a straight run of memory, a plane can be
  sent to a GPU buffer as it is, a plane can be left out or sent alone, and a shader binds one storage buffer per plane.

This crate calls the struct that describes one element the **packed element** (`Sample`) and the generated collection the **planar struct**
(`PlanarSample`).

Neither layout is better in general. A planar struct exists for the cases where fields are read or sent separately: a GPU that wants one buffer
for each attribute, an editor that changes one field of a thousand elements and should send only that, a file format that stores each field as an
image.

## 2. The crates

Four crates, in a workspace where every crate is under `crates/`.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 14, "wrappingWidth": 340}, "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif"}}}%%
flowchart TB
    subgraph pure["no engine, no GPU API"]
        macros["planar-data-macros<br/>#[derive(Planar, Packed)] (proc-macro)"]
        pdata["planar-data<br/>SharedPlane, PlanarDirty, Revision,<br/>PlaneLayout, PatchQueue,<br/>the traits, the derive"]
    end
    subgraph gpu["wgpu, no engine"]
        pwgpu["planar-wgpu<br/>placed buffers, bind entries,<br/>in-place and ranged writes"]
    end
    subgraph engine["Bevy"]
        pbevy["planar-data-bevy<br/>asset, handle, GPU asset, plugin"]
    end
    wgpu["wgpu<br/>(pinned to Bevy's)"]

    macros -. "derive" .-> pdata
    pdata --> pwgpu
    wgpu --> pwgpu
    pdata --> pbevy
    pwgpu --> pbevy
```

| Crate | One line | Depends on |
|---|---|---|
| `planar-data` | The data: planes that are shared by cloning, the dirty ranges and pending patches, revisions, where planes sit in shared buffers, the traits, and the derive | `bytemuck`, `log`; optional: `planar-data-macros`, `serde`, `rayon` |
| `planar-data-macros` | The proc-macro crate of `#[derive(Planar)]` and `#[derive(Packed)]` | `proc-macro2`, `quote`, `syn` |
| `planar-wgpu` | The planes in storage buffers on a wgpu device, their bind group, and writing the dirty ranges in place | `planar-data` (without its derive), `wgpu`, `bytemuck` |
| `planar-data-bevy` | A planar struct as a Bevy asset, with its planes on the GPU | `planar-data`, `planar-wgpu`, `bevy` |

The derive is a crate of its own because a proc-macro crate can export nothing but macros. `planar-data` re-exports the
traits and the derive macros at the crate root under the same names, as `serde` does (`use planar_data::Planar` brings both; the derive is behind the `derive` feature). The traits are also at `planar_data::traits`, and the other items are reached through their modules.

The workspace is a *virtual* workspace (the root has no package). `cargo build` and `cargo test` at the root cover `planar-data` and
`planar-data-macros`; `planar-wgpu` and `planar-data-bevy` are built with `-p`. Package fields (edition, MSRV, licence), dependency versions, and lints are set once in the root
`Cargo.toml` and inherited.

## 3. `planar-data-bevy`: planar data in Bevy

A planar struct made by the derive, in a crate with no Bevy in it, cannot be a Bevy `Asset` where it is defined, and cannot be made one by a crate that
did not define it (a foreign trait for a foreign type). `planar-data-bevy` wraps it, in types generic over any planar struct `P` and local to
that crate:

| Type | What it is |
|---|---|
| `PlanarAsset<P>` | the asset; it dereferences to `P`, so planes are read and written through it as through `P` |
| `PlanarHandle<P>` | the component an entity carries, reflected so that a saved scene keeps it |
| `PlanarGpu<P>` | the GPU asset: a `RenderAsset` holding the planes in Bevy buffers (one each by default), a count and a revision; its bind groups and layouts |
| `PlanarPlugin<P>` | the plugin: the upload, the ranged writes, and the bind group of every entity with a handle |

None costs anything at run time beyond what a type written for one `P` would: they are monomorphized, the dereference is a field access, and the
planes are buffers indexed by plane number. This is how a crate with no engine defines its planar types, and a Bevy renderer draws them.

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 14, "wrappingWidth": 340}, "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif"}}}%%
sequenceDiagram
    participant Sys as a Bevy system
    participant Asset as PlanarAsset<P>
    participant Plugin as PlanarPlugin<P>
    participant Gpu as PlanarGpu<P> (Bevy buffers)

    Sys->>Asset: get_mut_untracked(id).field_mut(range)
    Note over Asset: planar-data marks the range dirty
    Plugin->>Asset: take_dirty()   (planar-data)
    Plugin->>Gpu: write_patches(...)   (planar-wgpu)
    Note over Gpu: new revision
```

`planar-data` supplies the data, the dirty ranges and the queue of pending writes; `planar-wgpu` places the planes in buffers and does the checked
writes; `planar-data-bevy` says when each step runs, for which asset and in which world, and wraps each buffer in Bevy's `Buffer`, whose id Bevy's
bind-group cache keys on.

A write through `Assets::get_mut_untracked` is sent by range, with no `Modified` event. A modified asset of the same length is written into the
buffers it has. A change of length cannot be recorded as a range, so the resizer records it in the asset's dirty set (`PlanarDirty::resized`) and the plugin uploads the
asset whole. Through `get_mut` that is the next frame; through `get_mut_untracked` the plugin flags the asset when it sees the flag, a frame later. Both are
tested.

### Which to use

| You have | Use |
|---|---|
| A Bevy application with planar data on the GPU | `planar-data` for the derive, and `planar-data-bevy` |
| A program with no engine that wants planar data and the dirty ranges | `planar-data` |
| A wgpu renderer without Bevy that wants plane buffers and in-place writes | `planar-data` and `planar-wgpu` |
| An engine other than Bevy | `planar-data`, `planar-wgpu` for wgpu, and your own thin layer: what `planar-data-bevy` is, for your engine |

### Names that look alike

* **The derive and the trait of the same name are not about the same type, by design.** Rust's convention is that a derive is named for the trait it adds to the type it is applied to: `#[derive(Packed)]` adds `Packed` to the packed element. `#[derive(Planar)]` is the other kind. It generates a companion type, the planar struct, and the `Planar` trait is implemented on that companion, not on the packed element. A derive that generates a companion is named for the pattern (as `derive_builder`'s `Builder` generates `FooBuilder`), so `Planar` names the pattern and the trait names what the companion implements. Do not read `Sample: Planar` into the shared name. `Planar::PackedType` names the element the planar struct gathers.
* **"Stable type path".** `Planar::stable_type_path()` is the name a planar struct is saved by: its module and name, written by the derive. Bevy's
  `TypePath` of `PlanarAsset<P>` and `PlanarHandle<P>` is built from it, so a saved scene does not depend on the compiler. Renaming or moving the
  struct changes it, and scenes saved before no longer name it.
* **"Layout".** A `PlaneLayout` says where each plane sits in which buffer. `layout_entry` and `bind_group_layout` mean a wgpu bind-group
  layout, which is a different thing: the first is placement arithmetic, the second an API object.
* **"Dirty" is the one name for what was written.** The type is `PlanarDirty`, the accessors are `plane_dirty(i)` (borrowed), `is_dirty()` and `take_dirty`, the writing method is
  `mark` (crate-private), and the prose says "dirty ranges" and "marks". "Record" is not used for this.
* **"Copy" and "synchronizer".** A copy is whatever holds planes outside the struct (a GPU buffer, a file). A synchronizer is the layer that sends the dirty ranges
  to a copy. "Renderer" is one synchronizer; `planar-data` never uses the word for itself.
* **"Count", "len" and "render_len".** `len()` is the elements the planes hold, which is 0 once they have moved; `render_len()` is the count a copy uses
  (what `Moved { len }` remembers); `PlacedBuffers::count()` and `PlanarGpu::len()` are the count of a set of buffers. `PlanarUsage::Moved` is a state; `RenderOnly` is a mode.

### What stays in `planar-data-bevy`, and why

Everything that decides something is in `planar-data` or `planar-wgpu` (the placement, the rewrite-or-create choice, the patch queue and its budget, the grouping the pipelines bind with). What is left is the glue, and each part of it
needs a Bevy type that no lower crate may name:

* **The extraction and prepare systems** (`extract_planar_handles`, `extract_planar_patches`, `apply_planar_patches`, `queue_gpu_storage_buffers`). They are Bevy systems: their inputs are system parameters
  (`MainWorld`, `Assets<..>`, `ExtractedAssets`, `Commands`, `RenderQueue`, queries) and they run in Bevy's schedules (`ExtractSchedule`, the `Render` sets) at the points where the main world and the render world may be touched.
  A function that takes none of those cannot be a system, and one that does cannot be below the engine. Each system only gathers its inputs and calls the lower function (`PatchQueue::take`, `drain_with`, `PlanarGpu::write_patches`, `PlanarGpu::buffer_bind_group`).
* **The `RenderAsset` impl** (`PlanarGpu<P>`). The trait is Bevy's: it defines when an asset is prepared, what Bevy keeps of the source (`asset_usage`, `take_gpu_data` for a render-only asset), and what an error means (`PrepareAssetError::RetryNextUpdate` hands the
  source back to be prepared again next frame). Its body is a call to `PlanarBuffers::prepare` and a mapping of the result onto those types; the choice is not made here.
* **The `Buffer`, `BindGroup` and `BindGroupLayout` wrappers.** Bevy's types carry an id, and Bevy's own caches (bind groups, pipelines) are keyed by it. Wrapping a `wgpu::Buffer` makes a new id, so the wrappers are made once and kept
  across in-place rewrites; that is what lets a consumer's bind group stay valid. Only the wrapping is Bevy's: the cache of bind groups by layout is generic (`planar_wgpu::placed::BindGroupCache<L, G>`) and the entries are `planar_wgpu`'s.
* **The asset and handle types.** `PlanarAsset<P>` implements Bevy's `Asset`, `TypePath` and `VisitAssetDependencies`, and `PlanarHandle<P>` is a `Component` (reflected, requiring `Transform` and `Visibility`, synchronised to the render world). `P` is defined in another
  crate, which cannot implement a Bevy trait for it either (the orphan rule), so a local wrapper is the only form. They also need `Handle`, `AssetId` and the ECS.
* **Flagging an asset as modified** (`PatchQueue`'s `UploadWhole` answer, acted on by `Assets::get_mut`). Bevy decides that an asset changed from the borrow `Assets::get_mut` returns (its drop raises the modified event, which makes the
  render world extract the asset again). The lower layers can only state the need (`PlanarDirty::resized`, `Taken::UploadWhole`); raising Bevy's flag is Bevy's.
* **Two small resources:** `PlaneBufferPolicy<P>` (a `Resource` holding a lower crate's `PlacementPolicy`) and `PlanarStorageLayouts<P>` (a `Resource` made from the render device).

## 4. A worked example

```rust
use planar_data::{Packed, Planar};          // the traits and the derives, under one name each

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
pub struct Sample {
    pub position: [f32; 4],
    pub id: u32,
    pub flag: u8,
}

// build planes from packed elements, read them back, and write some
let mut planes = PlanarSample::from_packed((0..1000).map(make_sample).collect());
assert_eq!(planes.len(), 1000);
assert_eq!(planes.get(7), Some(make_sample(7)));      // one element, gathered from the planes
let ids: &Vec<u32> = &planes.id;                        // a plane reads like a Vec

planes.id_mut(10..20).expect("inside").fill(0);        // write a range of the `id` plane; the range is marked dirty
assert_eq!(planes.plane_dirty(1).unwrap().ranges(), [10..20]);        // what a synchronizer would send, and only that
```

`Sample` here is the packed element; `PlanarSample` is generated. Its fields are the planes (`position`, `id`, `flag`, each a
`SharedPlane<_>`), plus the usage as private bookkeeping. Each plane keeps its own dirty ranges.

## 5. The concepts in `planar-data`

### 5.1 `SharedPlane<T>`: a plane that is shared by cloning

A planar asset is passed around: a renderer extracts a copy of it into its own world, a save works from a snapshot. If a plane were a `Vec`, every
clone would copy every plane. `SharedPlane` is a `Vec` behind an `Arc`: cloning the asset shares its planes, and a plane is copied only when
someone writes to it while another holds it.

It dereferences to `&Vec<T>`, so every read works as it does on a `Vec`, and it has **no `DerefMut`**. A write is a named operation:

* `write(range)` gives the elements of a range to write to, and **marks** the range dirty in the plane's own dirty set (`PlaneDirty`).
* `push`, `truncate`, `extend`, `insert`, `remove`, `swap_remove` and `clear` change the length (there is no raw `&mut Vec`; `reserve` makes room and marks nothing). Each marks the plane resized only if the length changed. A change of length cannot be described as a range, so it sets the plane's
  `resized` flag: whoever sends the planes sees it and replaces the copy whole.

Both make the plane unique first, which copies it only if it is shared at that moment, and a copy of 1 MiB or more is logged as a warning: it is the
silent cost of writing to a shared plane, so it is made visible. Because there is no way to write a plane except through these, a write cannot
happen without being marked dirty, so the planes can be public fields: writing one directly marks it too. The struct's `plane_dirty(i)` lends a plane's own dirty set (nothing is copied), `is_dirty()` asks whether any is set, and `take_dirty` takes them all as a `PlanarDirty`.

### 5.2 `PlanarDirty`: what was written

`PlanarDirty` is the element ranges written in each plane since they were last sent somewhere. Ranges that overlap or touch are merged and kept
sorted; more than 64 ranges in one plane collapse into the one range that covers them, since many scattered writes cost more as many small
transfers than as one copy of the span. `plane_range` turns a range into the bytes to send: widened outward to whole 4-byte words (what a GPU
buffer write takes), and padded with zeros at the tail if the plane's size is not a multiple of four.

Only a plane's own writing and length-changing operations add to it (the methods that mark are crate-private); a synchronizer reads it and takes it.

### 5.3 `Revision`: is this copy current?

A `Revision` identifies the contents of a copy of the planes (a GPU asset's, say). It is made only by `Revision::next`, a process-wide counter, so no
two are ever equal unless one is a copy of the other. Work derived from the planes (a depth sort, a tile list) is valid while the revision is the one
it was made for. A copy's revision changes whenever any byte of any plane changes, including by an in-place write.

### 5.4 `PlanarUsage`: what the struct is for

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 14, "wrappingWidth": 340}, "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif"}}}%%
stateDiagram-v2
    [*] --> Editable
    Editable --> RenderOnly: into_render_only()
    RenderOnly --> Moved: take_planes(), planes sent
    Editable --> Moved: take_planes(), planes sent
    Moved --> [*]
    note right of Editable
        The planes stay after they are sent,
        and a changed struct is sent again.
    end note
    note right of Moved
        The planes live only in the copy (no second one is kept).
        Moved { len } remembers how many elements there were.
        It cannot be written.
    end note
```

A **render-only** struct is for data that is large and is not edited after it is sent: the planes are *moved* to the copy, so the data is held once.

### 5.5 Who may do what

A change of length and taking what is to be sent are the two places where a copy could silently fall out of step:

* **A change of length** goes through the plane's length operations (the derived resizer calls them on every plane at once, so the planes stay the
  same length), which set the plane's `resized` flag, shown in `PlanarDirty::resized`. The flag is data: it travels with the dirty set to whoever
  sends, who replaces the copy whole. A length change cannot be made without it. (`PlacedBuffers::write_ranges` refuses a dirty set with the flag,
  with `Error::Resized`.)
* **Taking the dirty ranges or the planes** (`take_dirty`, `take_planes`) is `#[must_use]`: ranges taken and dropped leave a copy out of date with no
  error, and planes taken and dropped are lost. Only the layer that sends should call them; the type system cannot say who that is, so the contract is
  documented and the results must be used.

### 5.6 The traits

* `Packed` is implemented on the **packed element**. It says how big each field is, in order
  (`min_binding_sizes`, in bytes), which is what a GPU binding layout needs of each plane.
* `Planar` is implemented on the **planar struct**. Its `PackedType` is the element. It reads (`get`, `len`, `is_empty`, `plane_count`,
  `plane_names`, `plane_bytes`, `to_packed`, `subset`), writes one element (`set`, which marks dirty), builds (`from_packed`), and exposes
  the synchronizer's side (`plane_dirty`, `is_dirty`, `take_dirty`).
* `RenderOnly` (a subtrait of `Planar`) is the render-only mode: `usage`, `into_render_only`, `take_planes` and `render_len`.

## 6. What the derive generates

`#[derive(Packed)]` on the packed struct generates the `Packed` impl. `#[derive(Planar)]` generates, for a struct `Name`:

| Generated | What it is |
|---|---|
| `PlanarName` | The planar struct: a `SharedPlane<T>` for each field, as visible as the field, and the private usage. The struct, builder and resizer are as visible as `Name`. It is `Clone`, `Debug`, `Default`, `PartialEq`, and with `#[planar(serde)]` (and the `serde` feature) serializable: the bookkeeping is left out of the serialized form, which is the sequence of planes, and the crate that derives needs no serde dependency of its own, since the derive reaches serde through `planar-data`'s re-export |
| `name_mut(range)` | One writer for each plane: the elements of a range, `None` if the range is outside the plane; it marks the range dirty. The **only** way to write a plane's elements |
| `from_planes(...)` | A planar struct from planes made elsewhere, or a `LengthMismatch` if they are not all the same length |
| `PlanarNameBuilder` | An append-only builder (`push`, `resize`, `reserve`, `build`, and `Extend`/`FromIterator` for the rest): how a decoder fills the planes as it reads, without a packed `Vec` first |
| `PlanarNameResizer` | Changes the length of every plane together (`push`, `truncate`, `insert`, `remove`, `swap_remove`, `clear`, `reserve`, and `Extend`); it sets the dirty set's `resized` flag. `PlanarNameResizer::new` gives `None` for planes that have moved |
| `impl Planar`, `impl RenderOnly` | The traits above |
| `From<Vec<Name>>`, `FromIterator<Name>`, `iter()` | Conversions with the packed elements: build a planar struct from a `Vec` or any iterator of packed elements, and iterate the packed elements (by value, gathered from the planes) with an exact length |
| `usage()`, `into_render_only()`, `builder()` | What the struct is for; and conveniences |

## 7. Keeping a copy in step

`planar-data` marks writes and describes them; it does not send. A **synchronizer** is the layer that does: it takes the dirty ranges and sends them. The lifecycle of
an edit:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "padding": 14, "wrappingWidth": 340}, "themeVariables": {"fontFamily": "Segoe UI, Helvetica, Arial, sans-serif"}}}%%
sequenceDiagram
    participant App as application
    participant Planes as planar struct (SharedPlane + PlanarDirty)
    participant Sync as synchronizer
    participant Copy as the copy (GPU buffer, file)

    App->>Planes: planes.field_mut(range) writes
    Note over Planes: the range is marked dirty, a shared plane is copied first
    Sync->>Planes: take_dirty()
    Planes-->>Sync: the ranges written, merged
    Sync->>Planes: plane_bytes(plane, range)
    Planes-->>Sync: (byte offset, bytes), widened to 4-byte words
    Sync->>Copy: write only those bytes, in place
    Sync->>Sync: a new Revision for the copy
```

What the synchronizer chooses between, from cheapest to dearest:

1. **Send the ranges** (there are dirty ranges and the length did not change): only the written bytes.
2. **Send everything into the buffers that exist** (the planes have the same sizes): no allocation, so what is bound to the buffers stays valid.
3. **Send everything into new buffers** (the length changed): the old ones are replaced.
4. **Move the planes** (render-only): the copy takes them; the struct keeps only the count.

A change of length takes the third path, and says so by the `resized` flag of the dirty set: a set of dirty ranges cannot say "the plane is longer now".

## 8. `planar-wgpu`: the same planes on a GPU

`planar-wgpu` is the synchronizer's half for plain wgpu, with no engine. It adds no state of its own beyond what a buffer needs.

* **Free functions over `&wgpu::Buffer`** (so an engine's buffer type that dereferences to one, Bevy's, is used as it is and keeps its identity):
  `write_plane` (write bytes at an offset, checked to fit; an
  error, not a device validation failure, if it does not), `layout_entry` and
  `bind_entry` (a buffer binding's entries), and `PLANE_USAGES` (storage, copy-in, copy-out: a plane can be written in place and read back).
* **`PlacedBuffers`**: the buffers of a `PlaneLayout` (one buffer for each plane, or planes sharing buffers), with a count, a revision, and a **capacity**.
  `separate` and `separate_zeroed` make the one-buffer-per-plane form from bytes or sizes; `new` and `zeroed` take any layout. `fits` says whether planes of
  other sizes can be written into them (each placed with at least that many bytes, buffers writable), so a set made with room to spare is reused by a
  smaller one; `set_count` sets the new count and a new revision; `write`, `write_ranges` and `rewrite` write in place wherever the layout put each plane;
  `plane_entries` binds each plane as a binding of its own (a sub-range of a shared buffer), `bind_entries` binds each buffer and the offset table. A plane
  wherever it sits is a `PlaneRef` (`planar_data::region::Region` of a `&wgpu::Buffer`, with `binding`, `resource`, `copy_to`, `copy_from`, `write`): code
  that takes planes takes these. `policy::PlacementPolicy` turns the device's limits into the layout. `write_patches` writes a list of patches in place.
* **`asset::PlanarBuffers`**: the placed planes of one asset, and `prepare`, the step an engine's render-asset hook calls each time the
  asset is prepared: write the planes into the buffers there are when the layout and count are the same (`Preparation::Rewritten`), otherwise make new ones
  (`Created`). `asset::layout_for` chooses the layout from a policy and the device's limits, and `PlacementPolicy::grouping_or_separate` the grouping the pipelines bind with. With these, `planar-data-bevy`'s `PlanarGpu` is only the Bevy
  wrappers of the buffers (their ids), the bind group cache, and the `RenderAsset` glue.
* **`planar_data::patch`** (in `planar-data`): `PatchList` keeps written ranges as bytes until the layer that sends them can; `PatchQueue` holds them for many assets and decides, per asset, between queueing the ranges, covering them by a whole upload, and asking for a whole upload because they outweigh the planes.

`planar-wgpu` builds without the derive's crates: it takes `planar-data` with default features off. A test (`tests/no_macro_stack.rs`) asks
`cargo tree` and fails if building `planar-wgpu` alone pulls in `planar-data-macros`. `wgpu` is pinned to the version Bevy
resolves, because two wgpu versions have incompatible types; so this crate's releases follow wgpu's, which `planar-data`'s do not.

## 9. Design decisions

* **Why a plane has no `DerefMut`.** A write that is not marked dirty never reaches the copy, and a write to a shared plane copies it whole. Both are easy
  to do by accident with `plane[i] = x`. A named write that marks its range dirty makes the first impossible and the second visible. (A type that is `Deref` but not
  `DerefMut` also makes the wrong code a compile error, not a runtime bug.)
* **Why ranges, and why merge them.** Sending a megabyte to change a few elements is the cost to remove. The dirty ranges are kept merged and bounded
  at 64 per plane, so a burst of scattered writes becomes one transfer.
* **Why a change of length is separate.** A range cannot say a plane grew. It needs the resizer, which sets the dirty set's `resized` flag, so
  a write through any borrow, tracked or not, cannot change a length and leave the copy a different size from the planes: the sender sees the flag and
  uploads whole (`planar-data-bevy` tests both borrows).
* **Why `Revision`.** Anything derived from the planes needs to know when it is out of date, and comparing contents is far too dear. A revision that
  can only be made fresh, and changes with every write, is a cheap and sound answer.
* **Why the derive feature, and why `planar-wgpu` leaves it off.** The pure derive is what most users want, so it is on by default (as in `serde`). A
  crate that only uses the GPU layer should not build a code generator, so the workspace's own dependency has defaults off, and a crate that wants the
  derive says so. (Cargo unifies features across a build, so one crate asking for the derive turns it on for every user of `planar-data` in that
  build; so a second derive of the same name in an application would clash.)

## 10. Features, lints, and testing

| Feature | On | What it does |
|---|---|---|
| `derive` | by default | `#[derive(Planar)]` and `#[derive(Packed)]` (pulls in `planar-data-macros`) |
| `rayon` | no | `par_iter()` on the planar struct: a parallel iterator over the packed elements (indexed, in order), as `iter()` is the serial one. rayon is reached through this crate's re-export, so a crate that derives needs no rayon dependency of its own. The packed element must be `Send` and the planar struct `Sync` |
| `serde` | no | `Serialize` and `Deserialize` for `SharedPlane` (a plane serializes as the sequence it holds), and `#[planar(serde)]` on the derive. Off, `planar-data` (and `planar-wgpu`, which never turns it on) builds no serde |

* **Lints.** Every crate opts into the workspace lints (`[lints] workspace = true`): no `unwrap`, `expect`, or `panic` in library code (a failure is
  an error value), `Arc::clone(&x)` so a reader can tell a share from a copy, no redundant clones, documented unsafe, and lint attributes with
  reasons. `clippy.toml` holds what clippy reads as configuration (the test exemptions). Lint levels are in the root `Cargo.toml`; there is no overlap.
* **Tests.** `planar-data`: the derive and the traits (`tests/derive.rs`: round trips, writers mark ranges dirty, a bad range is refused and marks nothing,
  resize, usage), the smaller public functions and the placement planner (`tests/small_api.rs` and unit tests). `planar-wgpu`: on a real adapter (those
  tests skip, and say so, without one): ranged writes, whole rewrites, shared buffers read by a shader, the past-the-buffer error, capacity and
  `fits`, binding; and the no-derive guard. `planar-data-bevy`: on a real adapter (they
  fail without one), the planes read back after every path of upload (`PLANAR_TEST_STRATEGY=fewest` runs them with the planes sharing a buffer).
* **Targets.** `planar-data`, `planar-wgpu` and `planar-data-bevy` build for `wasm32-unknown-unknown` (the macro crate runs on the host).

## 11. Limits and origin

* Writable planes are visible to compute only: WebGPU rejects a writable storage buffer in the vertex stage.
* There are no texture bindings: planes are storage buffers.
* `planar-data-bevy` reflects the handle that names a planar asset, and not its planes.

`planar-data` grew out of [mosure's `bevy_interleave`](https://github.com/mosure/bevy_interleave) (MIT): the traits, the derives and the Bevy glue
descend from it. `planar-wgpu` is new.
