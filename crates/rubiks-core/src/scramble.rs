use crate::geometry::FACES;
use crate::moves::Move;

/// SplitMix64. Good enough for scrambles, and keeps the crate free of dependencies.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % limit as u64) as usize
    }
}

/// A random-move scramble with a length that suits the cube's size. The same seed
/// always gives the same scramble.
pub fn scramble(n: usize, seed: u64) -> Vec<Move> {
    let mut rng = Rng(seed);
    let length = match n {
        2 => 11,
        3 => 25,
        _ => 20 * (n - 2),
    };
    let mut moves: Vec<Move> = Vec::with_capacity(length);
    while moves.len() < length {
        let face = FACES[rng.below(6)];
        let width = 1 + rng.below((n / 2).max(1)) as u8;
        let mv = Move::wide(face, width, 1 + rng.below(3) as u8);
        // Two turns about one axis are fine; a third would be partly wasted, and
        // so would two of the same layers.
        let same_axis = moves
            .iter()
            .rev()
            .take_while(|p| p.face.axis() == mv.face.axis());
        let repeats = same_axis
            .clone()
            .any(|p| (p.face, p.hi) == (mv.face, mv.hi));
        if same_axis.count() < 2 && !repeats {
            moves.push(mv);
        }
    }
    moves
}
