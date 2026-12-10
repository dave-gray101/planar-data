//! Revisions: identifiers of the contents of a copy of some planes.

/// Identifies the contents of a copy of planes (a GPU asset's, say). It can only be made by [`Revision::next`], a process-wide counter, so no
/// two are equal unless one is a copy of the other: not for two preparations of any asset, and not for a replaced asset (a hot reload, a new
/// handle) that starts again with no previous copy. A cache of work derived from the planes is valid while the revision is the one it was made
/// for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Revision(u64);

impl Revision {
    /// A revision no other has been.
    pub fn next() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }

    /// The revision as a number, for a log line.
    pub fn get(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::Revision;

    #[test]
    fn revisions_increase_and_never_repeat() {
        let first = Revision::next();
        let second = Revision::next();
        assert!(first.get() >= 1);
        assert!(second > first);
    }

    #[test]
    fn revisions_are_unique_across_threads() {
        let threads: Vec<_> = (0..8).map(|_| std::thread::spawn(|| (0..1000).map(|_| Revision::next()).collect::<Vec<_>>())).collect();
        let mut all: Vec<Revision> = threads.into_iter().flat_map(|t| t.join().unwrap_or_default()).collect();
        let total = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), total);
        assert_eq!(total, 8000);
    }
}
