use crate::geometry::turn_permutation;
use crate::moves::{parse_moves, Move, ParseError};

/// Marks a sticker that has not been given a colour yet.
pub const BLANK: u8 = 6;

/// An NxN cube as a flat list of sticker colours.
///
/// Colours are numbered like faces (U R F D L B = 0..=5): colour `c` is the one that
/// belongs on face `c` when the cube is held in the standard orientation.
#[derive(Clone, PartialEq, Eq, Debug, Hash)]
pub struct Cube {
    n: usize,
    stickers: Vec<u8>,
}

impl Cube {
    pub fn solved(n: usize) -> Cube {
        assert!((2..=100).contains(&n), "unsupported cube size {n}");
        Cube {
            n,
            stickers: (0..6 * n * n).map(|i| (i / (n * n)) as u8).collect(),
        }
    }

    /// Build a cube from sticker colours. Returns `None` if there are not exactly
    /// `6 * n * n` stickers or a colour is out of range. The result may still be
    /// impossible to solve; see [`crate::validate`].
    pub fn from_stickers(n: usize, stickers: Vec<u8>) -> Option<Cube> {
        let ok = (2..=100).contains(&n)
            && stickers.len() == 6 * n * n
            && stickers.iter().all(|&c| c <= BLANK);
        ok.then_some(Cube { n, stickers })
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn stickers(&self) -> &[u8] {
        &self.stickers
    }

    pub fn apply(&mut self, mv: Move) {
        let perm = turn_permutation(self.n, mv.face, mv.lo, mv.hi, mv.turns);
        self.stickers = perm
            .iter()
            .map(|&from| self.stickers[from as usize])
            .collect();
    }

    pub fn apply_all(&mut self, moves: &[Move]) {
        for &mv in moves {
            self.apply(mv);
        }
    }

    pub fn apply_str(&mut self, moves: &str) -> Result<(), ParseError> {
        self.apply_all(&parse_moves(self.n, moves)?);
        Ok(())
    }

    /// Whether every face is a single colour, however the cube is being held.
    pub fn is_solved(&self) -> bool {
        self.stickers
            .chunks(self.n * self.n)
            .all(|face| face[0] != BLANK && face.iter().all(|&c| c == face[0]))
    }

    /// The same cube with colour `c` renamed to `map[c]`.
    pub(crate) fn recoloured(&self, map: &[u8; 6]) -> Cube {
        let stickers = self.stickers.iter().map(|&c| map[c as usize]).collect();
        Cube {
            n: self.n,
            stickers,
        }
    }

    /// The 3x3x3 cube made of this cube's corners, middle edges and centres. For a
    /// reduced big cube this is the 3x3x3 it behaves like.
    pub(crate) fn as_3x3(&self) -> Cube {
        let n = self.n;
        let pick = [0, n / 2, n - 1];
        let stickers = (0..54)
            .map(|i| self.stickers[(i / 9) * n * n + pick[(i / 3) % 3] * n + pick[i % 3]])
            .collect();
        Cube { n: 3, stickers }
    }
}

/// The 24 ways of holding a cube, as "colour seen on each face" arrays.
pub(crate) fn orientations() -> Vec<[u8; 6]> {
    let mut found = Vec::with_capacity(24);
    let tops = ["", "x", "x2", "x'", "z", "z'"];
    for top in tops {
        for spin in ["", "y", "y2", "y'"] {
            let mut cube = Cube::solved(2);
            cube.apply_str(top).unwrap();
            cube.apply_str(spin).unwrap();
            found.push(std::array::from_fn(|f| cube.stickers[f * 4]));
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_sequences_have_the_right_order() {
        let order = |n, moves: &str| {
            let mut cube = Cube::solved(n);
            let start = cube.clone();
            (1..)
                .find(|_| {
                    cube.apply_str(moves).unwrap();
                    cube == start
                })
                .unwrap()
        };
        for n in 2..=5 {
            assert_eq!(order(n, "R"), 4);
        }
        assert_eq!(order(3, "R U R' U'"), 6);
        assert_eq!(order(3, "R U"), 105);
        assert_eq!(order(3, "R U2 D' B D'"), 1260);
    }

    #[test]
    fn turns_go_the_right_way() {
        // R brings the front column to the top, as in Kociemba's facelet strings.
        let mut cube = Cube::solved(3);
        cube.apply_str("R").unwrap();
        let text: String = cube
            .stickers()
            .iter()
            .map(|&c| "URFDLB".as_bytes()[c as usize] as char)
            .collect();
        assert_eq!(
            text,
            "UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB"
        );
    }

    #[test]
    fn slices_and_rotations_agree() {
        for (n, a, b) in [
            (3, "Rw", "R M'"),
            (3, "x", "R M' L'"),
            (3, "y", "U E' D'"),
            (3, "z", "F S B'"),
            (4, "Rw", "R 2R"),
            (5, "3Rw", "R 2R M'"),
            (5, "3Rw 2L' L'", "x"),
        ] {
            let (mut x, mut y) = (Cube::solved(n), Cube::solved(n));
            x.apply_str(a).unwrap();
            y.apply_str(b).unwrap();
            assert_eq!(x, y, "{a} vs {b}");
        }
    }

    #[test]
    fn there_are_24_orientations() {
        let mut all = orientations();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 24);
    }
}
