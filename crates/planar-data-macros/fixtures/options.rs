//! Input with the options and field types the derives accept. (Never compiled.)

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
#[planar(serde)]
pub struct WithSerde {
    pub position: [f32; 3],
    pub id: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
pub struct Plain {
    pub flag: u8,
    pub weight: f32,
    pub pair: [u16; 2],
}

#[derive(Clone, Debug, Default, PartialEq, Packed, Planar)]
pub struct One {
    pub only: u32,
}
