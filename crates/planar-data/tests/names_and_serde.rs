//! The derive on field names it uses for itself, indices past the end, private structs, and deserializing planes.

use planar_data::{IndexOutOfBounds, Packed, Planar};

/// Fields named as the generated code names things of its own.
#[derive(Clone, Debug, Default, PartialEq, Eq, Packed, Planar)]
#[planar(serde)]
pub struct Reserved {
    pub len: u32,
    pub usage: u32,
}

#[test]
fn fields_named_len_and_usage_make_planes_like_any_other() {
    let planes = PlanarReserved::from_planes(vec![1, 2], vec![3, 4]).expect("one length");
    assert_eq!(planes.get(1), Some(Reserved { len: 2, usage: 4 }));
    assert_eq!(Planar::len(&planes), 2);
}

#[test]
fn deserializing_refuses_planes_of_different_lengths() {
    let planes = PlanarReserved::from_planes(vec![1, 2], vec![3, 4]).expect("one length");
    let json = serde_json::to_string(&planes).expect("serializes");
    assert_eq!(json, r#"{"len":[1,2],"usage":[3,4]}"#);
    assert_eq!(serde_json::from_str::<PlanarReserved>(&json).expect("deserializes"), planes);
    let error = serde_json::from_str::<PlanarReserved>(r#"{"len":[1,2],"usage":[3]}"#).expect_err("the planes differ in length");
    assert!(error.to_string().contains("`usage` has 1 elements"), "{error}");
}

#[test]
fn an_index_past_the_end_is_an_answer_and_not_a_panic() {
    let mut planes = PlanarReserved::from_planes(vec![1, 2], vec![3, 4]).expect("one length");
    assert_eq!(planes.get(2), None);
    assert_eq!(planes.subset(&[1, 5, 7]), Err(IndexOutOfBounds::new(5, 2)));
    assert_eq!(IndexOutOfBounds::new(5, 2).to_string(), "index 5 is past the end of 2 elements");
    // a plane grown by itself: the elements are those every plane has
    planes.len.push(9);
    assert_eq!(planes.get(2), None);
    assert_eq!(planes.subset(&[2]), Err(IndexOutOfBounds::new(2, 2)));
}

/// A private struct with private fields: what is generated is private with it, and complains of nothing unused.
mod private {
    use planar_data::{Packed, Planar};

    #[derive(Clone, Debug, Default, PartialEq, Eq, Packed, Planar)]
    struct Hidden {
        a: u32,
        pub(super) b: u32,
    }

    pub(super) fn round_trip() -> usize {
        let planes: PlanarHidden = [Hidden { a: 1, b: 2 }].into_iter().collect();
        planes.to_packed().len()
    }
}

#[test]
fn a_private_struct_derives() {
    assert_eq!(private::round_trip(), 1);
}

mod shapes {
    pub mod round {
        #[derive(Clone, Debug, Default, planar_data::Packed, planar_data::Planar)]
        pub struct Dot {
            pub x: u32,
        }
    }

    // the planar struct is named the same however it is reached
    pub use round::PlanarDot as Reexported;
}

#[test]
fn the_stable_path_is_where_the_struct_is_declared_and_its_name() {
    assert_eq!(shapes::Reexported::stable_type_path(), "names_and_serde::shapes::round::PlanarDot");
}
