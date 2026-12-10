# planar-data

`planar-data` is a Rust workspace about one idea: keeping a collection of structs as **planes** (one array for each field) instead of as an array of
structs, and keeping a copy of those planes somewhere else (a GPU buffer, a file) in step with them cheaply. It knows nothing about any particular
data. `planar-wgpu` depends on a GPU API (`wgpu`) and `planar-data-bevy` on an engine; the rest on neither.

## Example

```toml
[dependencies]
planar-data = "0.1"
```

```rust
use planar_data::{Packed, Planar};

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
pub struct Point { pub x: f32, pub y: f32, pub id: u32 }

fn main() {
    let points = vec![Point { x: 0.0, y: 0.0, id: 1 }, Point { x: 1.0, y: 2.0, id: 2 }];
    let mut planes = PlanarPoint::from(points);

    // write part of one plane: only that range is marked dirty
    if let Some(ids) = planes.id_mut(1..2) {
        ids[0] = 7;
    }

    // what a copy of the planes needs to be sent
    let dirty = planes.take_dirty();
    assert_eq!(dirty.ranges(2), [1..2]);
}
```

The derived struct must not be generic, and each field must be plain data with no padding (`bytemuck::NoUninit`): numbers, arrays of them, or your own
types that derive it.

For the GPU, add `planar-wgpu`; for Bevy, add [`planar-data-bevy`](crates/planar-data-bevy), whose README has its own example.

## Crates

| Crate | What it is | Depends on |
|---|---|---|
| [`planar-data`](crates/planar-data) | The data: planes, dirty ranges and pending patches, revisions, where planes sit in shared buffers, the traits and the derive | no engine, no GPU API |
| [`planar-data-macros`](crates/planar-data-macros) | The derive: `#[derive(Planar)]` and `#[derive(Packed)]` (used through `planar-data`) | `proc-macro2`, `quote`, `syn` |
| [`planar-wgpu`](crates/planar-wgpu) | The same planes on a wgpu device: storage buffers, their bind group, and writing the dirty ranges in place. No engine | `planar-data`, `wgpu` (pinned to Bevy's) |
| [`planar-data-bevy`](crates/planar-data-bevy) | A planar struct as a Bevy asset, with its planes on the GPU | `planar-data`, `planar-wgpu`, `bevy` |

`planar-data` marks what was written; `planar-wgpu` writes it to buffers. `planar-wgpu` follows wgpu's (and so Bevy's) releases and
`planar-data-bevy` follows Bevy's; `planar-data` follows neither. Minimum Rust is 1.89, and 1.97.1 for `planar-data-bevy` (which Bevy 0.20 needs).

**[docs/architecture.md](docs/architecture.md)** explains the idea (planar and packed), each crate, what the derive generates and how a copy is kept
in step.

## Terminology

The words, by example, with the `Point` above.

**The data**

* **Packed element** (`Point`): the struct you write, one element. "Packed" because an array of them (`Vec<Point>`) keeps each element's fields together in memory, so a field's values are spread through the array (array of structs). The `Packed` trait describes it (the size of each field).
* **Planar struct** (`PlanarPoint`, generated): the same elements stored as one array for each field (structure of arrays). `#[derive(Planar)]` generates it, and converting between the two forms is a transpose and nothing else. The `Planar` trait is implemented on the planar struct, not on the packed element; the two derives are named for the pattern each adds, not for the type that gets the trait ([architecture, "Names that look alike"](docs/architecture.md#names-that-look-alike)).
* **Plane** (`SharedPlane<T>`): one of those arrays: all the `x` values, say. It lives on the CPU inside the planar struct, and is cheap to clone (clones share it until one is written to).

**Keeping a copy in step**

* **Dirty ranges** (`PlanarDirty`, `plane_dirty`, `take_dirty`): which element ranges of which planes were written since they were last taken. Every write through the planar struct marks its range, so only that much has to be sent to a copy.
* **Revision**: an identifier of the contents of a copy (a GPU buffer, say). It changes whenever any byte does, and no two are ever equal by accident (`Revision::next` is the only way to make one), so work derived from a copy can tell when it is out of date.
* **Resized**: `PlanarDirty::resized()`, set when a plane changes length. Ranges cannot describe that, so whoever sends the planes sees the flag and replaces the copy whole.
* **Usage** (`PlanarUsage`): what a planar struct is for: `Editable`, `RenderOnly` (the planes are sent to the GPU and the CPU keeps none), or `Moved` (they have been sent away).

**On the GPU**

* **Placed buffers** (`PlacedBuffers`): a planar struct's planes in GPU buffers. A plane is in a buffer of its own, or shares a buffer with other planes at an offset, which a **plane layout** (`PlaneLayout`) says; a **placement policy** chooses that layout from the device's limits (how many storage bindings it has). A plane wherever it sits is a `PlaneRef`.

The derive makes one plane for each field. A renderer may want something else: fields merged into one `vec4`, a plane's width set by a quality
setting, or tables that are not planes at all (a lookup table). Either define the packed struct with the merged fields already, or build those planes
in the renderer's own crate.

## Building and testing

This repository is a virtual workspace: every crate is under `crates/`, and the root has no package. `cargo build` and `cargo test` at the root cover
`planar-data` and `planar-data-macros`; the others are built with `-p`, or everything with `--workspace`. Most tests of `planar-wgpu` and
`planar-data-bevy` need a GPU adapter.

### Coverage

Coverage uses [cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov). Set it up once:

```
rustup component add llvm-tools-preview
cargo install cargo-llvm-cov --locked
```

Then, from the root, `cargo coverage` runs the tests of the default members with instrumentation and writes an HTML report to
`target/llvm-cov/html/index.html`; `cargo coverage-all` takes every member. The aliases are in `.cargo/config.toml`, and they leave out the files
under `tests/`, `examples/`, `benches/` and `fixtures/`. `cargo llvm-cov report --summary-only` prints the table from the last run.

The derive crate, `planar-data-macros`, runs inside rustc, where a coverage tool cannot see it. Its tests use
[`runtime-macros`](https://crates.io/crates/runtime-macros) to run the same code on the source files that use the derive
(`crates/planar-data/tests/derive.rs` and the crate's `fixtures/`, which include input the derive refuses), so the report measures it. A new case for
the derive goes in `fixtures/`.

## Releasing

`cargo publish --workspace` publishes the crates in dependency order. Before a release after the first, run `cargo semver-checks`. When Bevy is
upgraded, `wgpu` moves to the version Bevy resolves (it is pinned in the root `Cargo.toml`).

## Licence and origin

MIT. `planar-data`, `planar-data-macros` and `planar-data-bevy` contain work derived from
[mosure's `bevy_interleave`](https://github.com/mosure/bevy_interleave) (MIT), and their licence files carry that notice; `planar-wgpu` does not.
See [LICENSE](LICENSE).
