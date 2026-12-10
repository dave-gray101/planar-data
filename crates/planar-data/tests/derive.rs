//! The pure derive: no engine, no GPU, only `planar-data`.

#![expect(clippy::single_range_in_vec_init, reason = "the tests compare the dirty ranges with arrays of ranges")]

use planar_data::usage::PlanarUsage;
use planar_data::{Packed, Planar, RenderOnly};

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
#[planar(serde)]
pub struct Sample {
    pub position: [f32; 4],
    pub id: u32,
    pub flag: u8,
}

fn sample(i: u32) -> Sample {
    Sample { position: [i as f32, 0.0, 0.0, 1.0], id: i * 2, flag: (i % 7) as u8 }
}

fn samples(count: u32) -> PlanarSample {
    PlanarSample::from_packed((0..count).map(sample).collect())
}

#[test]
fn the_packed_struct_knows_its_sizes_and_names() {
    assert_eq!(Sample::min_binding_sizes(), [16, 4, 1]);
    assert_eq!(PlanarSample::plane_names(), ["position", "id", "flag"]);
    assert_eq!(PlanarSample::plane_count(), 3);
}

#[test]
fn the_packed_elements_convert_to_and_from_the_planar_struct() {
    let packed: Vec<Sample> = (0..10).map(sample).collect();
    // From<Vec<Packed>> and FromIterator<Packed>, as the derive generates them
    let from_vec = PlanarSample::from(packed.clone());
    let collected: PlanarSample = packed.iter().cloned().collect();
    assert_eq!(from_vec, collected);
    assert_eq!(from_vec, PlanarSample::from_packed(packed.clone()));
    // iter() gathers the packed elements, by value, in order, and knows its length
    let mut iter = from_vec.iter();
    assert_eq!(iter.len(), 10);
    assert_eq!(iter.next(), Some(sample(0)));
    assert_eq!(from_vec.iter().collect::<Vec<_>>(), packed);
    assert_eq!(PlanarSample::default().iter().count(), 0);
    let empty: PlanarSample = std::iter::empty().collect();
    assert!(empty.is_empty());
}

#[cfg(feature = "rayon")]
#[test]
fn the_parallel_iterator_gives_the_same_elements_in_order() {
    use rayon::prelude::*;
    let packed: Vec<Sample> = (0..5000).map(sample).collect();
    let planar = PlanarSample::from(packed.clone());
    assert_eq!(planar.par_iter().len(), 5000, "an indexed iterator: its length is known");
    assert_eq!(planar.par_iter().collect::<Vec<_>>(), packed, "in order, as iter() is");
    let ids: u64 = planar.par_iter().map(|element| u64::from(element.id)).sum();
    assert_eq!(ids, packed.iter().map(|element| u64::from(element.id)).sum::<u64>());
    assert_eq!(PlanarSample::default().par_iter().count(), 0);
}

#[test]
fn the_conversions_round_trip() {
    let planar = samples(10);
    assert_eq!(planar.len(), 10);
    assert_eq!(planar.get(4), Some(sample(4)));
    assert_eq!(PlanarSample::from_packed(planar.to_packed()), planar);

    let subset = planar.subset(&[3, 1]).expect("inside");
    assert_eq!(subset.to_packed(), vec![sample(3), sample(1)]);
}

#[test]
fn set_writes_and_marks_dirty_and_says_when_the_index_is_past_the_end() {
    let mut planar = samples(10);
    assert!(planar.set(4, sample(99)));
    assert_eq!(planar.get(4), Some(sample(99)));
    assert_eq!(planar.plane_dirty(0).expect("a plane").ranges(), [4..5]);
    assert_eq!(planar.plane_dirty(2).expect("a plane").ranges(), [4..5]);

    assert!(!planar.set(10, sample(1)));
    assert!(!planar.set(usize::MAX, sample(1)));
    assert_eq!(planar.plane_dirty(0).expect("a plane").ranges(), [4..5], "nothing was marked dirty for a write that did not happen");
}

#[test]
fn a_plane_writer_marks_its_range_dirty_and_refuses_a_range_outside_the_plane() {
    let mut planar = samples(10);
    planar.id_mut(2..5).expect("inside").fill(0);
    assert_eq!(planar.plane_dirty(1).expect("a plane").ranges(), [2..5]);
    assert!(planar.plane_dirty(0).expect("a plane").ranges().is_empty());
    assert!(planar.id_mut(8..11).is_none());
    let (start, end) = (4, 2);
    assert!(planar.id_mut(start..end).is_none(), "a backwards range is no range");
    assert_eq!(planar.plane_dirty(1).expect("a plane").ranges(), [2..5]);
}

#[test]
fn from_planes_needs_planes_as_long_as_each_other() {
    let planar = PlanarSample::from_planes(vec![[0.0; 4]; 3], vec![1, 2, 3], vec![0, 0, 0]).expect("equal lengths");
    assert_eq!(planar.len(), 3);
    let err = PlanarSample::from_planes(vec![[0.0; 4]; 3], vec![1, 2], vec![0, 0, 0]).expect_err("`id` is short");
    assert_eq!((err.plane, err.expected, err.found), ("id", 3, 2));
    assert!(err.to_string().contains("`id` has 2 elements, the first plane has 3"));
    assert!(PlanarSample::from_planes(vec![], vec![], vec![]).expect("empty planes are equal").is_empty());
}

#[test]
fn a_builder_appends_into_the_planes_and_builds_without_a_packed_copy() {
    let mut builder = PlanarSample::builder();
    builder.reserve(5);
    builder.push(sample(1));
    builder.extend((2..4).map(sample));
    assert_eq!(builder.len(), 3);
    builder.resize(5, sample(0));
    assert_eq!(builder.len(), 5);
    let planar = builder.build();
    assert_eq!(planar.to_packed(), vec![sample(1), sample(2), sample(3), sample(0), sample(0)]);
    assert!(!planar.is_dirty(), "a built struct has nothing marked dirty");

    let cut = {
        let mut builder = PlanarSample::builder();
        builder.extend((0..4).map(sample));
        builder.resize(2, Sample::default());
        builder.build()
    };
    assert_eq!(cut.len(), 2);
}

#[test]
fn a_resizer_takes_the_promise_and_changes_the_length() {
    let mut planar = samples(4);
    {
        let mut resizer = PlanarSampleResizer::new(&mut planar).expect("planes present");
        resizer.push(sample(50));
        assert_eq!(resizer.len(), 5);
        resizer.truncate(3);
    }
    assert_eq!(planar.len(), 3);
}

#[test]
fn the_resizer_changes_every_plane_together_and_refuses_an_index_past_the_end() {
    let mut planar = samples(4);
    {
        let mut resizer = PlanarSampleResizer::new(&mut planar).expect("planes present");
        resizer.extend((10..12).map(sample));
        assert!(resizer.insert(1, sample(20)));
        assert!(!resizer.insert(99, sample(21)), "past the end: refused");
        assert_eq!(resizer.remove(0), Some(sample(0)));
        assert_eq!(resizer.swap_remove(0), Some(sample(20)));
        assert!(resizer.remove(99).is_none() && resizer.swap_remove(99).is_none());
        resizer.reserve(64);
    }
    // the planes agree in length and in content, element by element
    let back: Vec<Sample> = planar.to_packed();
    let expected: Vec<Sample> = [11, 1, 2, 3, 10].iter().map(|&i| sample(i)).collect();
    assert_eq!(back, expected);
    PlanarSampleResizer::new(&mut planar).expect("planes present").clear();
    assert_eq!(planar.len(), 0);
}

#[test]
fn the_planes_of_an_odd_sized_element_are_sent_in_whole_words() {
    let planar = samples(5);
    // `flag` is a byte an element: the bytes of elements 1..2 are widened to the word they are in, and the last range is padded like the buffer
    let (offset, bytes) = planar.plane_bytes(2, 1..2).expect("inside");
    assert_eq!((offset, bytes.len()), (0, 4));
    let (offset, bytes) = planar.plane_bytes(2, 4..5).expect("inside");
    assert_eq!((offset, bytes.len()), (4, 4), "the last, partial word is padded with zeros");
    assert!(planar.plane_bytes(2, 4..6).is_none());
    assert!(planar.plane_bytes(3, 0..1).is_none(), "there is no fourth plane");
}

#[test]
fn moving_the_planes_leaves_the_count() {
    let mut planar = samples(6).into_render_only();
    assert_eq!(planar.usage(), PlanarUsage::RenderOnly);

    let moved = planar.take_planes().expect("the first move");
    assert_eq!(moved.len(), 6);
    assert_eq!(planar.len(), 0);
    assert_eq!(planar.render_len(), 6);
    assert_eq!(planar.usage(), PlanarUsage::Moved { len: 6 });
    assert!(planar.take_planes().is_none(), "a moved struct cannot move again");
    assert!(PlanarSampleResizer::new(&mut planar).is_none());
    assert!(planar.id_mut(0..1).is_none());
}

#[test]
fn the_dirty_ranges_are_taken_once() {
    let mut planar = samples(4);
    planar.id_mut(1..3).expect("inside")[0] = 9;
    assert_eq!(planar.take_dirty().ranges(1), [1..3]);
    assert!(!planar.is_dirty());
    assert!(planar.take_dirty().is_empty());
}

#[test]
fn the_serialized_form_is_the_planes_and_nothing_else() {
    let mut planar = samples(2);
    planar.id_mut(0..1).expect("inside")[0] = 7;
    let json = serde_json::to_string(&planar).expect("serializes");
    assert_eq!(json, r#"{"position":[[0.0,0.0,0.0,1.0],[1.0,0.0,0.0,1.0]],"id":[7,2],"flag":[0,1]}"#);
    let back: PlanarSample = serde_json::from_str(&json).expect("deserializes");
    assert_eq!(back.to_packed(), planar.to_packed());
    assert!(!back.is_dirty());
}

#[test]
fn an_asset_large_enough_to_gather_on_threads_is_the_same_as_its_elements() {
    // one under, at, and well over the size from which the derive gathers each plane on a thread of its own
    for count in [(1 << 16) - 1, 1 << 16, 200_003] {
        let packed: Vec<Sample> = (0..count).map(sample).collect();
        let planar = PlanarSample::from_packed(packed.clone());
        assert_eq!(planar.to_packed(), packed, "{count} elements");
    }
}

#[test]
fn a_patch_queue_queues_ranges_unless_the_asset_goes_whole_or_they_outweigh_it() {
    use planar_data::patch::{PatchQueue, Taken};

    let mut queue = PatchQueue::<u32>::default();
    let mut planar = samples(100);
    assert_eq!(queue.take(1, &mut planar, false), Taken::Nothing, "nothing written");

    assert!(planar.set(3, sample(99)));
    assert_eq!(queue.take(1, &mut planar, true), Taken::CoveredByWholeUpload);
    assert!(queue.is_empty(), "a whole upload has everything");

    assert!(planar.set(4, sample(98)));
    assert!(matches!(queue.take(1, &mut planar, false), Taken::Queued { outside } if outside.is_empty()));
    assert!(!queue.is_empty());
    assert!(!planar.is_dirty(), "taken in the same step");
    let mut sent = 0;
    queue.drain_with(|key, list| {
        assert_eq!(*key, 1);
        sent = list.patches().len();
        true
    });
    assert!(sent > 0 && queue.is_empty());

    // writes that wait for planes that never come, past the size of the planes, go whole instead
    let mut small = samples(2);
    for round in 0..64 {
        assert!(small.set(round % 2, sample(round as u32)));
        match queue.take(2, &mut small, false) {
            Taken::Queued { .. } => {}
            Taken::UploadWhole => {
                assert!(queue.is_empty());
                return;
            }
            other => panic!("{other:?}"),
        }
    }
    panic!("the patches never outweighed two elements");
}

#[test]
fn a_change_of_length_is_recorded_in_the_dirty_set_and_not_as_ranges() {
    use planar_data::patch::{PatchQueue, Taken};

    let mut planar = samples(10);
    assert!(!planar.plane_dirty(0).expect("a plane").resized());
    {
        let mut resizer = PlanarSampleResizer::new(&mut planar).expect("planes present");
        resizer.push(sample(10));
    }
    assert!(planar.plane_dirty(0).expect("a plane").resized(), "the resizer records it");
    assert!(planar.is_dirty());
    let mut queue = PatchQueue::<u32>::default();
    assert_eq!(queue.take(1, &mut planar, false), Taken::UploadWhole, "ranges cannot say the length changed");
    assert!(queue.is_empty());
    assert!(!planar.plane_dirty(0).expect("a plane").resized(), "taken in the same step");
    assert_eq!(planar.len(), 11);

    // a whole upload that follows covers it
    {
        let mut resizer = PlanarSampleResizer::new(&mut planar).expect("planes present");
        resizer.truncate(3);
    }
    assert_eq!(queue.take(1, &mut planar, true), Taken::CoveredByWholeUpload);
}

#[test]
fn writing_a_plane_field_directly_is_marked_too() {
    let mut planar = samples(10);
    planar.id.write(2..4).expect("inside").fill(0);
    assert_eq!(planar.plane_dirty(1).expect("a plane").ranges(), [2..4], "the plane marks itself: there is no unmarked write");
    assert!(planar.is_dirty());
    let _ = planar.take_dirty();
    assert!(!planar.is_dirty());
}
