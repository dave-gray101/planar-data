# Notes for agents working in this workspace

- **Bevy's math types are glam's.** `bevy::math::Vec3` and the other vector and matrix types are re-exports of `glam`, so using one does not make code Bevy code. Only types that carry the engine (`Entity`, `Handle`, `Query`, `Res`, `Transform`, `Mesh`, `Image`, components, resources) put code in the `planar-data-bevy` tier.
