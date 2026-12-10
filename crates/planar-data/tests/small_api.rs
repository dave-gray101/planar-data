//! The small public functions, the error messages and the planner's conflict rules, each checked once.

use planar_data::layout::{Budget, Grouping, LayoutError, PassUse, PlaneLayout, Strategy, plan};
use planar_data::patch::{PatchList, PatchQueue, Taken};
use planar_data::region::Region;
use planar_data::shared::SharedPlane;
use planar_data::traits::all_plane_bytes;
use planar_data::{Packed, Planar};

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
pub struct Cell {
    pub weight: f32,
    pub tag: u8,
}

fn cells(count: usize) -> PlanarCell {
    PlanarCell::from_packed((0..count).map(|i| Cell { weight: i as f32, tag: i as u8 }).collect())
}

#[test]
fn every_layout_error_says_what_was_wrong() {
    let cases = [
        (LayoutError::BadAlignment(3), "an alignment of 3 is not a power of two"),
        (LayoutError::BadGrouping, "does not hold each plane exactly once"),
        (LayoutError::PlaneTooLarge { plane: 1, bytes: 90, limit: 64 }, "plane 1 needs 90 bytes, and a binding holds 64"),
        (LayoutError::BufferTooLarge { buffer: 2, bytes: 90, limit: 64 }, "buffer 2 needs 90 bytes"),
        (LayoutError::TooManyBuffers { needed: 5, allowed: 4 }, "the planes need 5 buffers, and 4 are allowed"),
    ];
    for (error, text) in cases {
        assert!(error.to_string().contains(text), "{error} should contain {text}");
    }
}

#[test]
fn the_layout_answers_for_its_planes() {
    let layout = PlaneLayout::words(&[4, 1], 10);
    assert_eq!(layout.alignment(), 4);
    assert_eq!(layout.element_bytes(0), Some(4));
    assert_eq!(layout.element_bytes(1), Some(1));
    assert_eq!(layout.element_bytes(2), None);
    // the same placement whatever the capacity it was made for is not the same placement when the planes sit differently
    assert!(layout.same_placement(&layout.clone()));
    assert!(!layout.same_placement(&PlaneLayout::words(&[4, 1], 11)), "a larger capacity changes the buffer sizes");
    // planes given by their bytes must be as many as the elements
    let grouping = Grouping::separate(2);
    assert_eq!(PlaneLayout::with_plane_bytes(&[4, 1], &[40], 10, &grouping, 4), Err(LayoutError::BadGrouping));
    assert!(PlaneLayout::with_plane_bytes(&[4, 1], &[40, 10], 10, &grouping, 4).is_ok());
}

#[test]
fn the_planner_refuses_what_cannot_be_placed_and_keeps_a_writer_from_a_reader() {
    let budget = Budget { max_buffers: 8, max_binding_bytes: 1 << 20 };
    assert_eq!(plan(&[4, 4], 8, &[], budget, Strategy::Auto, 0), Err(LayoutError::BadAlignment(0)));
    assert_eq!(plan(&[4, 4], 8, &[], budget, Strategy::Auto, 3), Err(LayoutError::BadAlignment(3)));
    let narrow = Budget { max_buffers: 1, max_binding_bytes: 1 << 20 };
    assert_eq!(plan(&[4, 4], 8, &[], narrow, Strategy::Separate, 4), Err(LayoutError::TooManyBuffers { needed: 2, allowed: 1 }));
    // plane 0 is written by the pass that reads plane 1, so they cannot share a buffer, and plane 2 can join either
    let passes = [PassUse { reads: vec![1], writes: vec![0] }];
    let grouping = plan(&[4, 4, 4], 8, &passes, budget, Strategy::Fewest, 4).expect("a grouping");
    let together = |a: usize, b: usize| grouping.groups().iter().any(|g| g.contains(&a) && g.contains(&b));
    assert!(!together(0, 1), "a plane a pass writes is not put with one it reads: {:?}", grouping.groups());
    assert_eq!(grouping.buffer_count(), 2);
}

#[test]
fn a_patch_list_leaves_out_ranges_that_are_outside_the_plane_now() {
    let mut big = cells(10);
    big.weight_mut(8..10).expect("inside").fill(1.0);
    let dirty = big.take_dirty();
    let small = cells(4);
    let mut list = PatchList::default();
    assert!(list.is_empty());
    let outside = list.collect(&small, &dirty);
    assert_eq!(outside, vec![(0, 8..10)], "the plane was replaced by a shorter one since the write");
    assert!(list.is_empty());
}

#[test]
fn a_patch_queue_forgets_the_keys_that_are_gone() {
    let mut queue: PatchQueue<&str> = PatchQueue::default();
    let mut a = cells(4);
    a.weight_mut(0..1).expect("inside").fill(2.0);
    assert!(matches!(queue.take("a", &mut a, false), Taken::Queued { .. }));
    let mut b = cells(4);
    b.tag_mut(1..2).expect("inside").fill(9);
    assert!(matches!(queue.take("b", &mut b, false), Taken::Queued { .. }));
    assert!(!queue.is_empty());
    queue.retain_keys(|key| *key == "a");
    let mut sent = Vec::new();
    queue.drain_with(|key, list| {
        sent.push((*key, list.patches().len()));
        true
    });
    assert_eq!(sent, vec![("a", 1)], "only the live key's patches are offered");
    assert!(queue.is_empty());
}

#[test]
fn a_region_of_a_borrowed_handle_is_the_same_region() {
    let region = Region::new(String::from("buffer"), 8, 16);
    let borrowed = region.as_ref();
    assert_eq!((borrowed.buffer.as_str(), borrowed.offset, borrowed.size), ("buffer", 8, 16));
}

#[test]
fn a_shared_plane_can_be_kept_printed_and_walked() {
    let plane: SharedPlane<u32> = vec![1, 2, 3].into();
    let kept = plane.shared();
    assert_eq!(*kept, vec![1, 2, 3]);
    assert_eq!(format!("{plane:?}"), "[1, 2, 3]");
    assert_eq!((&plane).into_iter().sum::<u32>(), 6);
    let mut total = 0;
    for value in &plane {
        total += value;
    }
    assert_eq!(total, 6);
}

#[test]
fn writing_a_large_shared_plane_copies_it_and_the_copy_is_the_writers() {
    // 1 MiB or more, held by another handle: the write copies it (and says so in the log)
    let mut a: SharedPlane<u8> = vec![0u8; 1 << 20].into();
    let b = a.clone();
    assert!(a.is_shared());
    a.write(0..4).expect("inside").fill(7);
    assert!(!a.is_shared(), "the writer has a plane of its own now");
    assert_eq!(b[0], 0, "the other handle still has the old bytes");
    assert_eq!(a[0], 7);
}

#[test]
fn every_plane_of_a_struct_is_given_as_bytes() {
    let planar = cells(5);
    let planes = all_plane_bytes(&planar, 5);
    assert_eq!(planes.len(), 2);
    assert_eq!(planes[0].len(), 5 * 4, "the f32 plane is its bytes");
    assert_eq!(planes[1].len(), 8, "the u8 plane is padded to a whole word");
    // asking for more than there is gives an empty plane, as a plane that has moved is
    assert!(all_plane_bytes(&planar, 9).iter().all(|plane| plane.is_empty()));
}
