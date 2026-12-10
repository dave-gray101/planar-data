//! Input the derives refuse: each is expanded to a compile error, and the test only checks that expanding it does not panic. (Never compiled.)

#[derive(Planar)]
struct Generic<T> {
    a: T,
}

#[derive(Planar)]
enum NotAStruct {
    A,
}

#[derive(Planar)]
#[planar(unknown_option)]
struct BadOption {
    a: u32,
}

#[derive(Packed)]
struct Tuple(u32, u32);

#[derive(Planar, Packed)]
struct Empty {}
