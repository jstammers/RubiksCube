//! The 3x3x3 (and 2x2x2) cube as corner and edge pieces with orientations.

use crate::cube::Cube;
use crate::geometry::FACES;
use crate::moves::Move;
use std::sync::OnceLock;

/// Stickers of each corner on a 3x3x3, U/D sticker first, then clockwise.
/// Corners are URF UFL ULB UBR DFR DLF DBL DRB.
pub(crate) const CORNERS: [[usize; 3]; 8] = [
    [8, 9, 20],
    [6, 18, 38],
    [0, 36, 47],
    [2, 45, 11],
    [29, 26, 15],
    [27, 44, 24],
    [33, 53, 42],
    [35, 17, 51],
];

/// Index into [`CORNERS`] of the DBL corner, which U, R and F turns never move.
pub(crate) const DBL: usize = 6;

/// Stickers of each edge on a 3x3x3.
/// Edges are UR UF UL UB DR DF DL DB FR FL BL BR.
pub(crate) const EDGES: [[usize; 2]; 12] = [
    [5, 10],
    [7, 19],
    [3, 37],
    [1, 46],
    [32, 16],
    [28, 25],
    [30, 43],
    [34, 52],
    [23, 12],
    [21, 41],
    [50, 39],
    [48, 14],
];

/// Position `i` holds corner `cp[i]` twisted by `co[i]` and edge `ep[i]` flipped by
/// `eo[i]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) struct Cubies {
    pub cp: [u8; 8],
    pub co: [u8; 8],
    pub ep: [u8; 12],
    pub eo: [u8; 12],
}

impl Cubies {
    pub const SOLVED: Cubies = Cubies {
        cp: [0, 1, 2, 3, 4, 5, 6, 7],
        co: [0; 8],
        ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        eo: [0; 12],
    };

    /// Read a 3x3x3 whose centres are in the standard orientation. Every piece must
    /// be a real one, which [`crate::validate`] checks.
    pub fn from_cube(cube: &Cube) -> Option<Cubies> {
        assert_eq!(cube.size(), 3);
        let s = cube.stickers();
        let mut cubies = Cubies::SOLVED;
        for (i, spots) in CORNERS.iter().enumerate() {
            let (piece, twist) = identify_corner(spots.map(|x| s[x]))?;
            (cubies.cp[i], cubies.co[i]) = (piece, twist);
        }
        for (i, spots) in EDGES.iter().enumerate() {
            let (piece, flip) = identify_edge(spots.map(|x| s[x]))?;
            (cubies.ep[i], cubies.eo[i]) = (piece, flip);
        }
        Some(cubies)
    }

    /// This cube after applying the turns that turn a solved cube into `then`.
    pub fn then(&self, then: &Cubies) -> Cubies {
        let mut out = Cubies::SOLVED;
        for i in 0..8 {
            let from = then.cp[i] as usize;
            out.cp[i] = self.cp[from];
            out.co[i] = (self.co[from] + then.co[i]) % 3;
        }
        for i in 0..12 {
            let from = then.ep[i] as usize;
            out.ep[i] = self.ep[from];
            out.eo[i] = self.eo[from] ^ then.eo[i];
        }
        out
    }
}

/// Which corner has these colours (U/D spot first, then clockwise), and its twist.
pub(crate) fn identify_corner(colours: [u8; 3]) -> Option<(u8, u8)> {
    for (piece, home) in CORNERS.iter().enumerate() {
        let home = home.map(|x| (x / 9) as u8);
        for twist in 0..3 {
            if (0..3).all(|k| colours[(k + twist) % 3] == home[k]) {
                return Some((piece as u8, twist as u8));
            }
        }
    }
    None
}

pub(crate) fn identify_edge(colours: [u8; 2]) -> Option<(u8, u8)> {
    for (piece, home) in EDGES.iter().enumerate() {
        let home = home.map(|x| (x / 9) as u8);
        if colours == home {
            return Some((piece as u8, 0));
        }
        if colours == [home[1], home[0]] {
            return Some((piece as u8, 1));
        }
    }
    None
}

/// Whether a permutation is odd.
pub(crate) fn is_odd(perm: &[u8]) -> bool {
    let mut odd = false;
    for i in 0..perm.len() {
        for j in 0..i {
            odd ^= perm[j] > perm[i];
        }
    }
    odd
}

/// The 18 outer turns; turn `3 * face + k` is `k + 1` clockwise quarter turns.
pub(crate) fn outer_turns() -> &'static [Cubies; 18] {
    static TURNS: OnceLock<[Cubies; 18]> = OnceLock::new();
    TURNS.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut cube = Cube::solved(3);
            cube.apply(outer_turn(i));
            Cubies::from_cube(&cube).expect("turning a solved cube keeps its pieces")
        })
    })
}

pub(crate) fn outer_turn(index: usize) -> Move {
    Move::outer(FACES[index / 3], index as u8 % 3 + 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moves::parse_moves;

    #[test]
    fn cubies_follow_the_stickers() {
        let mut cube = Cube::solved(3);
        let mut cubies = Cubies::SOLVED;
        for mv in parse_moves(3, "R U2 F' L D B2 R' U' L2 F D' B R2 U F2 L'").unwrap() {
            cube.apply(mv);
            cubies = cubies.then(&outer_turns()[mv.face as usize * 3 + mv.turns as usize - 1]);
            assert_eq!(Cubies::from_cube(&cube), Some(cubies));
        }
    }
}
