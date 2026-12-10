//! Written ranges kept as bytes, for a layer that sends them later than it takes them.
//!
//! [`PlanarDirty`] says which element ranges were written; the planes can change again before they are sent, and the layer that
//! sends them (a render world that runs a frame behind, say) may not have somewhere to send them yet. A [`PatchList`] takes the bytes when the ranges are
//! taken, holds them until there is, and says when holding them costs more than sending the planes whole.

use crate::dirty::PlanarDirty;
use crate::traits::Planar;

/// One written range of one plane, as bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patch {
    /// The plane's index.
    pub plane: usize,
    /// The byte offset in the plane the bytes start at (word-aligned: see [`Planar::plane_bytes`]).
    pub offset: u64,
    /// The bytes to write there.
    pub bytes: Vec<u8>,
}

/// The patches of one asset that have not been sent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchList {
    patches: Vec<Patch>,
}

impl PatchList {
    /// Adds the bytes of every range `dirty` holds, read from `planar`. Returns the ranges that are outside their plane now (it was replaced since the write,
    /// which takes a whole upload): those are left out, and their plane and range are the answer, for the caller to log.
    pub fn collect<P: Planar>(&mut self, planar: &P, dirty: &PlanarDirty) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut outside = Vec::new();
        for plane in 0..dirty.plane_count() {
            for range in dirty.ranges(plane) {
                match planar.plane_bytes(plane, range.clone()) {
                    Some((offset, bytes)) => self.patches.push(Patch { plane, offset, bytes: bytes.into_owned() }),
                    None => outside.push((plane, range.clone())),
                }
            }
        }
        outside
    }

    /// The patches, in the order they were taken.
    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// Whether no patch is held.
    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    /// The bytes held.
    pub fn bytes(&self) -> u64 {
        self.patches.iter().map(|patch| patch.bytes.len() as u64).sum()
    }

    /// Whether more bytes are held than the planes themselves have (`whole_bytes`): past that a whole upload is cheaper than the patches.
    pub fn over_budget(&self, whole_bytes: u64) -> bool {
        self.bytes() > whole_bytes
    }
}

/// What [`PatchQueue::take`] did with the writes of one asset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Taken {
    /// Nothing was written.
    Nothing,
    /// The asset is being uploaded whole, which has everything written so far: its pending writes were dropped.
    CoveredByWholeUpload,
    /// The writes are queued. `outside` are the ranges that were outside their plane when read (the plane was replaced since, which takes a whole upload):
    /// they are left out, for the caller to log.
    Queued {
        /// The plane and element range of each write left out.
        outside: Vec<(usize, std::ops::Range<usize>)>,
    },
    /// The asset must be uploaded whole, and was not going to be: a plane changed length (a set of ranges cannot say so), or more bytes are waiting than the
    /// planes have. The pending writes were dropped; the caller flags the asset modified, or uploads it itself.
    UploadWhole,
}

/// The patches of many assets, by key, that the layer that sends them has not taken yet: the bookkeeping of "send ranges, unless the asset goes whole".
#[derive(Clone, Debug)]
pub struct PatchQueue<K> {
    pending: std::collections::HashMap<K, PatchList>,
}

impl<K> Default for PatchQueue<K> {
    fn default() -> Self {
        Self { pending: std::collections::HashMap::new() }
    }
}

impl<K: std::hash::Hash + Eq + Clone> PatchQueue<K> {
    /// Forgets the keys `live` says are gone.
    pub fn retain_keys(&mut self, mut live: impl FnMut(&K) -> bool) {
        self.pending.retain(|key, _| live(key));
    }

    /// Takes what was written in `planar` (the dirty ranges, cleared in the same step, so each is sent once) and queues it under `key`, unless
    /// `whole_upload_follows`: an asset that is uploaded whole this frame has everything already.
    pub fn take<P: Planar>(&mut self, key: K, planar: &mut P, whole_upload_follows: bool) -> Taken {
        if !planar.is_dirty() {
            return Taken::Nothing;
        }
        let dirty = planar.take_dirty();
        if whole_upload_follows {
            // the whole upload has everything written so far, the writes still waiting for the planes included
            self.pending.remove(&key);
            return Taken::CoveredByWholeUpload;
        }
        if dirty.resized() {
            // the planes have another length than the copy: ranges are of no use, and what waits for the copy is out of date
            self.pending.remove(&key);
            return Taken::UploadWhole;
        }
        let list = self.pending.entry(key.clone()).or_default();
        let outside = list.collect(&*planar, &dirty);
        // writes that wait for planes that do not come (an upload that keeps failing, say) are not kept without limit: past the size of the planes
        // themselves a whole upload is cheaper
        if list.over_budget(whole_bytes(&*planar)) {
            self.pending.remove(&key);
            return Taken::UploadWhole;
        }
        Taken::Queued { outside }
    }

    /// Offers each key's patches to `send`, which returns whether they were taken (the planes they go to exist); those that were are dropped, the
    /// others wait.
    pub fn drain_with(&mut self, mut send: impl FnMut(&K, &PatchList) -> bool) {
        self.pending.retain(|key, list| !send(key, list));
    }

    /// Whether anything is waiting.
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// The bytes of all the planes of `planar` (what a whole upload sends).
pub fn whole_bytes<P: Planar>(planar: &P) -> u64 {
    (0..P::plane_count()).filter_map(|plane| planar.plane_bytes(plane, 0..planar.len())).map(|(_, bytes)| bytes.len() as u64).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(sizes: &[usize]) -> PatchList {
        PatchList { patches: sizes.iter().map(|&size| Patch { plane: 0, offset: 0, bytes: vec![0; size] }).collect() }
    }

    #[test]
    fn pending_writes_are_kept_up_to_the_size_of_the_planes() {
        assert!(!list(&[]).over_budget(100));
        assert!(!list(&[60, 40]).over_budget(100), "exactly the planes' size is kept");
        assert!(list(&[60, 41]).over_budget(100), "one byte more is a whole upload");
        assert_eq!(list(&[60, 41]).bytes(), 101);
    }
}
