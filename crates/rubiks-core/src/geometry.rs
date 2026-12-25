//! Where every sticker sits in 3D space, and how turns move it.
//!
//! Axes: +x is right, +y is up, +z is towards the viewer. Coordinates are doubled
//! so that every layer of every size has an integer coordinate: an NxN cube uses
//! `-(n-1), -(n-3), ..., n-1`.
//!
//! Stickers are numbered face by face in the order U R F D L B, and row by row
//! within a face as you would read it on the usual unfolded net.

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Face {
    U = 0,
    R = 1,
    F = 2,
    D = 3,
    L = 4,
    B = 5,
}

pub const FACES: [Face; 6] = [Face::U, Face::R, Face::F, Face::D, Face::L, Face::B];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl Face {
    pub fn axis(self) -> Axis {
        match self {
            Face::R | Face::L => Axis::X,
            Face::U | Face::D => Axis::Y,
            Face::F | Face::B => Axis::Z,
        }
    }

    /// Whether the face is on the positive side of its axis.
    pub fn is_positive(self) -> bool {
        matches!(self, Face::U | Face::R | Face::F)
    }

    pub fn opposite(self) -> Face {
        FACES[(self as usize + 3) % 6]
    }

    pub fn letter(self) -> char {
        ['U', 'R', 'F', 'D', 'L', 'B'][self as usize]
    }

    fn from_normal(v: [i32; 3]) -> Face {
        match v {
            [0, 1, 0] => Face::U,
            [1, 0, 0] => Face::R,
            [0, 0, 1] => Face::F,
            [0, -1, 0] => Face::D,
            [-1, 0, 0] => Face::L,
            _ => Face::B,
        }
    }

    fn normal(self) -> [i32; 3] {
        let mut v = [0; 3];
        v[self.axis() as usize] = if self.is_positive() { 1 } else { -1 };
        v
    }
}

/// The face a sticker is on and the (doubled) position of the cubie carrying it.
pub fn facelet_position(n: usize, index: usize) -> (Face, [i32; 3]) {
    let face = FACES[index / (n * n)];
    let m = n as i32 - 1;
    let r = 2 * ((index / n) % n) as i32;
    let c = 2 * (index % n) as i32;
    let pos = match face {
        Face::U => [c - m, m, r - m],
        Face::R => [m, m - r, m - c],
        Face::F => [c - m, m - r, m],
        Face::D => [c - m, -m, m - r],
        Face::L => [-m, m - r, c - m],
        Face::B => [m - c, m - r, -m],
    };
    (face, pos)
}

/// Inverse of [`facelet_position`].
pub(crate) fn facelet_index(n: usize, face: Face, [x, y, z]: [i32; 3]) -> usize {
    let m = n as i32 - 1;
    let (r, c) = match face {
        Face::U => (z + m, x + m),
        Face::R => (m - y, m - z),
        Face::F => (m - y, x + m),
        Face::D => (m - z, x + m),
        Face::L => (m - y, z + m),
        Face::B => (m - y, m - x),
    };
    face as usize * n * n + (r / 2) as usize * n + (c / 2) as usize
}

/// Rotate a vector a quarter turn clockwise, as seen from the positive end of
/// `axis` looking at the origin.
fn rotate_clockwise(axis: Axis, [x, y, z]: [i32; 3]) -> [i32; 3] {
    match axis {
        Axis::X => [x, z, -y],
        Axis::Y => [-z, y, x],
        Axis::Z => [y, -x, z],
    }
}

/// The sticker permutation for turning layers `lo..=hi` (counted from `face`, which
/// is layer 1) by `turns` clockwise quarter turns: `new[i] = old[perm[i]]`.
pub(crate) fn turn_permutation(n: usize, face: Face, lo: u8, hi: u8, turns: u8) -> Vec<u16> {
    let axis = face.axis();
    let m = n as i32 - 1;
    // Clockwise seen from the negative side is anticlockwise seen from the positive.
    let quarter_turns = if face.is_positive() { turns } else { 4 - turns };
    let mut perm: Vec<u16> = (0..(6 * n * n) as u16).collect();
    for i in 0..6 * n * n {
        let (f, mut pos) = facelet_position(n, i);
        let along = if face.is_positive() {
            pos[axis as usize]
        } else {
            -pos[axis as usize]
        };
        let layer = (m - along) / 2 + 1;
        if layer < lo as i32 || layer > hi as i32 {
            continue;
        }
        let mut normal = f.normal();
        for _ in 0..quarter_turns {
            pos = rotate_clockwise(axis, pos);
            normal = rotate_clockwise(axis, normal);
        }
        perm[facelet_index(n, Face::from_normal(normal), pos)] = i as u16;
    }
    perm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_and_position_are_inverse() {
        for n in 2..=7 {
            for i in 0..6 * n * n {
                let (face, pos) = facelet_position(n, i);
                assert_eq!(facelet_index(n, face, pos), i);
            }
        }
    }
}
