//! What a planar struct is for, and where its planes are.

/// What a planar struct is for, and whether its planes have been moved elsewhere.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlanarUsage {
    /// The planes stay where they are after they are sent, and a changed struct is sent again. The default.
    #[default]
    Editable,
    /// The planes are moved to wherever they are sent (no copy of them is made, and none is kept): the struct has empty planes afterwards, so
    /// nothing can read it, and it cannot be changed. The memory of the data is the copy's alone.
    RenderOnly,
    /// A render-only struct after the planes were moved: it has none, and `len` is how many elements they have. Set when the planes move; a
    /// struct in this state cannot be written (there is nothing to write), and `render_len()` is `len`.
    Moved {
        /// How many elements the planes had when they moved.
        len: usize,
    },
}
