//! Solving the centres in three steps:
//!
//! 1. bring the U and D colours to the U and D faces;
//! 2. bring the F and B colours to the F and B faces, and make the wing permutation
//!    even;
//! 3. sort out each pair of opposite faces.
//!
//! Step 2 leaves out turns that would undo step 1, and likewise for step 3. Each step
//! has exact distance tables for one kind of centre piece at a time.
//!
//! A 4x4x4 has one kind of centre piece, so each step just follows its table
//! downhill. A 5x5x5 has two kinds that move together, so iterative deepening looks
//! for turns that solve both at once, using the tables as lower bounds.
//!
//! Digging deep from one position is slow, but there are many ways to finish each
//! step and some leave a much easier next one. So every step hands over a batch of
//! candidates, and the next deepens them all together.

use super::{is_quarter, is_wide, redundant, turn, TURNS};
use crate::cube::Cube;
use crate::geometry::{turn_permutation, Face};
use crate::orbits::Orbits;
use std::collections::HashSet;

/// More kinds of centre piece than this need bigger cubes than we support.
const MAX_KINDS: usize = 2;

/// How many candidates each step hands on. The last step only has to find one.
const CANDIDATES: [usize; 3] = [4, 64, 1];

/// Applies one turn to a set of positions stored as a 24-bit mask, a byte at a time.
struct MaskTurn([[u32; 256]; 3]);

impl MaskTurn {
    /// `from[p]` is where the piece that ends up at `p` came from.
    fn new(from: &[usize; 24]) -> MaskTurn {
        let mut table = [[0; 256]; 3];
        for (to, &from) in from.iter().enumerate() {
            for (byte, row) in table[from / 8].iter_mut().enumerate() {
                if byte >> (from % 8) & 1 == 1 {
                    *row |= 1 << to;
                }
            }
        }
        MaskTurn(table)
    }

    fn apply(&self, mask: u32) -> u32 {
        self.0[0][mask as usize & 255]
            | self.0[1][mask as usize >> 8 & 255]
            | self.0[2][mask as usize >> 16 & 255]
    }
}

/// Numbers the ways of choosing some bits, in increasing order of the mask.
struct Ranker {
    /// `table[byte index][bits set in lower bytes][byte]`
    table: [[[u32; 256]; 9]; 3],
}

impl Ranker {
    fn new() -> Ranker {
        let mut choose = [[0u32; 10]; 25];
        for n in 0..25 {
            choose[n][0] = 1;
            for k in 1..10 {
                choose[n][k] = if n == 0 {
                    0
                } else {
                    choose[n - 1][k - 1] + choose[n - 1][k]
                };
            }
        }
        let mut table = [[[0; 256]; 9]; 3];
        for (i, by_count) in table.iter_mut().enumerate() {
            for (before, by_byte) in by_count.iter_mut().enumerate() {
                for (byte, rank) in by_byte.iter_mut().enumerate() {
                    let mut count = before;
                    for bit in (0..8).filter(|b| byte >> b & 1 == 1) {
                        count += 1;
                        if count < 10 {
                            *rank += choose[8 * i + bit][count];
                        }
                    }
                }
            }
        }
        Ranker { table }
    }

    /// For masks with up to 8 bits set.
    fn rank(&self, mask: u32) -> usize {
        let bytes = [mask & 255, mask >> 8 & 255, mask >> 16 & 255];
        let c1 = bytes[0].count_ones() as usize;
        let c2 = c1 + bytes[1].count_ones() as usize;
        (self.table[0][0][bytes[0] as usize]
            + self.table[1][c1][bytes[1] as usize]
            + self.table[2][c2][bytes[2] as usize]) as usize
    }
}

/// Where the colours are for one kind of centre piece. Positions are in face order
/// U D F B R L, so U and D are the low byte.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
struct Colours {
    up_down: u32,
    front_back: u32,
    /// U, F or R as opposed to D, B or L.
    positive: u32,
}

/// A partly solved cube on its way through the steps.
#[derive(Clone)]
struct Candidate {
    /// Which of the cubes passed to [`Tables::solve`] this came from.
    view: usize,
    colours: [Colours; MAX_KINDS],
    odd_wings: bool,
    path: Vec<usize>,
}

/// One step's view of the puzzle: just enough state to know when it is done.
trait Step {
    type State: Copy;

    fn allows(&self, turn: usize) -> bool;
    fn state(&self, candidate: &Candidate) -> Self::State;
    fn turned(&self, state: &Self::State, turn: usize) -> Self::State;
    /// False if the step certainly needs more than `turns` turns to finish. Exact for
    /// zero turns.
    fn may_finish_in(&self, state: &Self::State, turns: u8) -> bool;
}

struct Kind {
    stickers: [usize; 24],
    turns: Vec<MaskTurn>,
}

pub(super) struct Tables {
    kinds: Vec<Kind>,
    step_1: Step1,
    step_2: Step2,
    step_3: Step3,
}

/// Distances from `start` in a graph whose edges go both ways.
fn distances(
    size: usize,
    start: usize,
    mut neighbours: impl FnMut(usize, &mut dyn FnMut(usize)),
) -> Vec<u8> {
    let mut distance = vec![u8::MAX; size];
    distance[start] = 0;
    let mut queue = Vec::with_capacity(size);
    queue.push(start as u32);
    let mut next = 0;
    while next < queue.len() {
        let from = queue[next] as usize;
        next += 1;
        let depth = distance[from] + 1;
        neighbours(from, &mut |to| {
            if distance[to] == u8::MAX {
                distance[to] = depth;
                queue.push(to as u32);
            }
        });
    }
    assert_eq!(queue.len(), size, "every arrangement can be reached");
    distance
}

/// All masks of `bits` bits with `count` set, in increasing order.
fn masks(bits: u32, count: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut mask = (1u32 << count) - 1;
    while mask < 1 << bits {
        out.push(mask);
        let low = mask & mask.wrapping_neg();
        let carried = mask + low;
        mask = (((carried ^ mask) >> 2) / low) | carried;
    }
    out
}

impl Kind {
    fn new(n: usize, stickers: [usize; 24]) -> Kind {
        let turns = (0..TURNS).map(|t| {
            let mv = turn(t);
            let perm = turn_permutation(n, mv.face, mv.lo, mv.hi, mv.turns);
            MaskTurn::new(&origins(n, &stickers, &perm))
        });
        Kind {
            stickers,
            turns: turns.collect(),
        }
    }
}

/// Where the piece that ends up at each position came from.
fn origins(n: usize, stickers: &[usize; 24], perm: &[u16]) -> [usize; 24] {
    let mut place = vec![usize::MAX; 6 * n * n];
    for (p, &sticker) in stickers.iter().enumerate() {
        place[sticker] = p;
    }
    stickers.map(|sticker| place[perm[sticker] as usize])
}

/// U and D colours onto the U and D faces, using any turn.
struct Step1 {
    ranker: Ranker,
    turns: Vec<Vec<MaskTurn>>,
    distance: Vec<Vec<u8>>,
}

impl Step1 {
    const SIZE: usize = 735_471; // 24 choose 8

    fn new(n: usize, orbits: &Orbits) -> Step1 {
        let ranker = Ranker::new();
        let turns: Vec<_> = orbits
            .centres
            .iter()
            .map(|&stickers| Kind::new(n, stickers).turns)
            .collect();
        let arrangements = masks(24, 8);
        let distance = turns.iter().map(|turns| {
            distances(Self::SIZE, ranker.rank(0xff), |from, visit| {
                for t in turns {
                    visit(ranker.rank(t.apply(arrangements[from])));
                }
            })
        });
        Step1 {
            distance: distance.collect(),
            turns,
            ranker,
        }
    }
}

impl Step for Step1 {
    type State = [u32; MAX_KINDS];

    fn allows(&self, _: usize) -> bool {
        true
    }

    fn state(&self, candidate: &Candidate) -> Self::State {
        candidate.colours.map(|c| c.up_down)
    }

    fn turned(&self, state: &Self::State, turn: usize) -> Self::State {
        let mut next = *state;
        for (mask, turns) in next.iter_mut().zip(&self.turns) {
            *mask = turns[turn].apply(*mask);
        }
        next
    }

    fn may_finish_in(&self, state: &Self::State, turns: u8) -> bool {
        self.distance
            .iter()
            .zip(state)
            .all(|(distance, &mask)| distance[self.ranker.rank(mask)] <= turns)
    }
}

/// F and B colours onto the F and B faces, and an even wing permutation, keeping U and
/// D colours on U and D. A state is an index into the distance table for each kind.
struct Step2 {
    ranker: Ranker,
    /// Next arrangement for each kind, by arrangement and turn.
    after: Vec<Vec<[u16; TURNS]>>,
    distance: Vec<Vec<u8>>,
}

impl Step2 {
    const SIZE: usize = 12_870; // 16 choose 8

    fn allowed(t: usize) -> bool {
        !is_wide(t) || !is_quarter(t) || turn(t).face as usize % 3 == Face::U as usize
    }

    fn new(kinds: &[Kind]) -> Step2 {
        let ranker = Ranker::new();
        let arrangements = masks(16, 8);
        let after: Vec<Vec<[u16; TURNS]>> = kinds
            .iter()
            .map(|kind| {
                let row = |&mask: &u32| {
                    std::array::from_fn(|t| {
                        if Self::allowed(t) {
                            ranker.rank(kind.turns[t].apply(mask << 8) >> 8) as u16
                        } else {
                            0
                        }
                    })
                };
                arrangements.iter().map(row).collect()
            })
            .collect();
        let distance = after.iter().map(|after| {
            // The low bit is the wing parity.
            distances(Self::SIZE * 2, ranker.rank(0xff) * 2, |from, visit| {
                for t in (0..TURNS).filter(|&t| Self::allowed(t)) {
                    let odd = usize::from(is_wide(t) && is_quarter(t));
                    visit(after[from / 2][t] as usize * 2 + ((from % 2) ^ odd));
                }
            })
        });
        Step2 {
            distance: distance.collect(),
            after,
            ranker,
        }
    }
}

impl Step for Step2 {
    type State = ([u16; MAX_KINDS], bool);

    fn allows(&self, turn: usize) -> bool {
        Self::allowed(turn)
    }

    fn state(&self, candidate: &Candidate) -> Self::State {
        (
            candidate
                .colours
                .map(|c| self.ranker.rank(c.front_back >> 8) as u16),
            candidate.odd_wings,
        )
    }

    fn turned(&self, state: &Self::State, turn: usize) -> Self::State {
        let mut next = *state;
        for (arrangement, after) in next.0.iter_mut().zip(&self.after) {
            *arrangement = after[*arrangement as usize][turn];
        }
        next.1 ^= is_wide(turn) && is_quarter(turn);
        next
    }

    fn may_finish_in(&self, state: &Self::State, turns: u8) -> bool {
        self.distance
            .iter()
            .zip(&state.0)
            .all(|(distance, &arrangement)| {
                distance[arrangement as usize * 2 + state.1 as usize] <= turns
            })
    }
}

/// Sort out which colour goes on which of two opposite faces, for all three axes.
///
/// By now each axis keeps to itself, so the state is one of 70 arrangements for each
/// axis and kind of piece.
struct Step3 {
    /// Next arrangement, by kind, axis, arrangement and turn.
    after: Vec<[Vec<[u8; TURNS]>; 3]>,
    /// Distance tables for three axes' worth of pieces at a time.
    distance: Vec<Vec<u8>>,
    lookups: Vec<Lookup>,
}

/// How to look a state up in one of the distance tables. The tables are the same
/// however the cube is turned, so each is consulted from several directions.
struct Lookup {
    table: usize,
    /// Kind and axis to read, and how to renumber the arrangement found there.
    coordinates: [(usize, usize, [u8; Step3::ARRANGEMENTS]); 3],
}

impl Step3 {
    const ARRANGEMENTS: usize = 70; // 8 choose 4

    /// Kind and axis of the coordinates of each table. The first covers a single kind
    /// completely; the rest tie two kinds together and are what makes 5x5x5 searches
    /// quick.
    const PATTERNS: [[(usize, usize); 3]; 6] = [
        [(0, 0), (0, 1), (0, 2)],
        [(1, 0), (1, 1), (1, 2)],
        [(0, 0), (1, 0), (0, 1)],
        [(0, 0), (1, 0), (1, 1)],
        [(0, 0), (0, 1), (1, 2)],
        [(1, 0), (1, 1), (0, 2)],
    ];

    fn allowed(t: usize) -> bool {
        !is_wide(t) || !is_quarter(t)
    }

    fn new(n: usize, kinds: &[Kind]) -> Step3 {
        let ranker = Ranker::new();
        let arrangements = masks(8, 4);
        let after: Vec<[Vec<[u8; TURNS]>; 3]> = kinds
            .iter()
            .map(|kind| {
                std::array::from_fn(|axis| {
                    let row = |&mask: &u32| {
                        std::array::from_fn(|t| {
                            let turned = kind.turns[t].apply(mask << (8 * axis)) >> (8 * axis);
                            if Self::allowed(t) {
                                ranker.rank(turned) as u8
                            } else {
                                0
                            }
                        })
                    };
                    arrangements.iter().map(row).collect()
                })
            })
            .collect();

        let patterns = if kinds.len() == 1 {
            &Self::PATTERNS[..1]
        } else {
            &Self::PATTERNS[..]
        };
        let turns: Vec<usize> = (0..TURNS).filter(|&t| Self::allowed(t)).collect();
        let solved = ranker.rank(0x0f);
        let distance = patterns.iter().map(|pattern| {
            let [a, b, c] = pattern.map(|(kind, axis)| &after[kind][axis]);
            distances(
                Self::ARRANGEMENTS.pow(3),
                Self::index([solved; 3]),
                |from, visit| {
                    let (x, y, z) = (from % 70, from / 70 % 70, from / 4900);
                    for &t in &turns {
                        visit(Self::index([a[x][t], b[y][t], c[z][t]].map(usize::from)));
                    }
                },
            )
        });
        Step3 {
            distance: distance.collect(),
            lookups: Self::lookups(n, kinds, patterns),
            after,
        }
    }

    fn index([x, y, z]: [usize; 3]) -> usize {
        x + Self::ARRANGEMENTS * (y + Self::ARRANGEMENTS * z)
    }

    fn lookups(n: usize, kinds: &[Kind], patterns: &[[(usize, usize); 3]]) -> Vec<Lookup> {
        let ranker = Ranker::new();
        let arrangements = masks(8, 4);
        let mut lookups: Vec<Lookup> = Vec::new();
        for (table, pattern) in patterns.iter().enumerate() {
            let mut used = HashSet::new();
            for rotation in rotations(n) {
                // Position `p` of the rotated cube shows what was at `origins[p]`.
                let coordinates = pattern.map(|(kind, axis)| {
                    let origins = origins(n, &kinds[kind].stickers, &rotation);
                    let here = 8 * axis;
                    let from_axis = origins[here] / 8;
                    // Upside down, the colours on the axis trade places as well.
                    let flipped = origins[here] % 8 >= 4;
                    let renumber = std::array::from_fn(|i| {
                        let mask = arrangements[i];
                        let seen = (0..8).fold(0, |seen, p| {
                            seen | (mask >> (origins[here + p] % 8) & 1) << p
                        });
                        ranker.rank(if flipped { seen ^ 0xff } else { seen }) as u8
                    });
                    (kind, from_axis, renumber)
                });
                // Rotations that read the same coordinates tell us nothing new.
                let mut reads = coordinates.map(|(kind, axis, _)| (kind, axis));
                reads.sort();
                if used.insert(reads) {
                    lookups.push(Lookup { table, coordinates });
                }
            }
        }
        lookups
    }
}

/// Sticker permutations for the 24 ways of turning the whole cube.
fn rotations(n: usize) -> Vec<Vec<u16>> {
    let quarter = [Face::R, Face::U].map(|face| turn_permutation(n, face, 1, n as u8, 1));
    let mut all: Vec<Vec<u16>> = vec![(0..(6 * n * n) as u16).collect()];
    let mut next = 0;
    while next < all.len() {
        for turn in &quarter {
            let turned: Vec<u16> = turn.iter().map(|&i| all[next][i as usize]).collect();
            if !all.contains(&turned) {
                all.push(turned);
            }
        }
        next += 1;
    }
    all
}

impl Step for Step3 {
    type State = [[u8; 3]; MAX_KINDS];

    fn allows(&self, turn: usize) -> bool {
        Self::allowed(turn)
    }

    fn state(&self, candidate: &Candidate) -> Self::State {
        let ranker = Ranker::new();
        candidate
            .colours
            .map(|c| std::array::from_fn(|axis| ranker.rank(c.positive >> (8 * axis) & 0xff) as u8))
    }

    fn turned(&self, state: &Self::State, turn: usize) -> Self::State {
        let mut next = *state;
        for (axes, after) in next.iter_mut().zip(&self.after) {
            for (arrangement, after) in axes.iter_mut().zip(after) {
                *arrangement = after[*arrangement as usize][turn];
            }
        }
        next
    }

    fn may_finish_in(&self, state: &Self::State, turns: u8) -> bool {
        self.lookups.iter().all(|lookup| {
            let index = Self::index(std::array::from_fn(|i| {
                let (kind, axis, renumber) = &lookup.coordinates[i];
                renumber[state[*kind][*axis] as usize] as usize
            }));
            self.distance[lookup.table][index] <= turns
        })
    }
}

impl Tables {
    pub fn new(n: usize, orbits: &Orbits) -> Tables {
        assert!(orbits.centres.len() <= MAX_KINDS);
        let kinds: Vec<Kind> = orbits
            .centres
            .iter()
            .map(|&stickers| Kind::new(n, stickers))
            .collect();
        Tables {
            step_1: Step1::new(n, orbits),
            step_2: Step2::new(&kinds),
            step_3: Step3::new(n, &kinds),
            kinds,
        }
    }

    fn read(&self, cube: &Cube) -> [Colours; MAX_KINDS] {
        let mut kinds = [Colours::default(); MAX_KINDS];
        for (colours, kind) in kinds.iter_mut().zip(&self.kinds) {
            for (p, &sticker) in kind.stickers.iter().enumerate() {
                let colour = cube.stickers()[sticker];
                colours.up_down |= u32::from(colour.is_multiple_of(3)) << p;
                colours.front_back |= u32::from(colour % 3 == 2) << p;
                colours.positive |= u32::from(colour < 3) << p;
            }
        }
        kinds
    }

    /// Solve whichever cube is easiest: returns its index, and turns that solve all its
    /// centres and leave its wings evenly permuted. Each cube comes with whether its
    /// wings are an odd permutation now.
    pub fn solve(&self, cubes: &[(Cube, bool)]) -> (usize, Vec<usize>) {
        let mut candidates: Vec<Candidate> = cubes
            .iter()
            .enumerate()
            .map(|(view, (cube, odd_wings))| Candidate {
                view,
                colours: self.read(cube),
                odd_wings: *odd_wings,
                path: Vec::new(),
            })
            .collect();
        candidates = self.finish(&self.step_1, &candidates, CANDIDATES[0]);
        candidates = self.finish(&self.step_2, &candidates, CANDIDATES[1]);
        candidates = self.finish(&self.step_3, &candidates, CANDIDATES[2]);
        let best = candidates.swap_remove(0);
        (best.view, best.path)
    }

    /// Finish a step from any of `starts`, in as few turns overall as possible, in up to
    /// `count` different ways.
    fn finish<S: Step>(&self, step: &S, starts: &[Candidate], count: usize) -> Vec<Candidate> {
        let turns: Vec<usize> = (0..TURNS).filter(|&t| step.allows(t)).collect();
        let states: Vec<S::State> = starts.iter().map(|start| step.state(start)).collect();
        let mut finished: Vec<Candidate> = Vec::new();
        let mut seen = HashSet::new();
        let mut total = 0;
        while finished.is_empty() {
            for (start, state) in starts.iter().zip(&states) {
                let Some(length) = usize::checked_sub(total, start.path.len()) else {
                    continue;
                };
                if finished.len() == count || !step.may_finish_in(state, length as u8) {
                    continue;
                }
                let mut path = Vec::with_capacity(length);
                search(step, *state, &turns, length as u8, &mut path, &mut |path| {
                    let candidate = self.after(start, path);
                    if seen.insert((candidate.view, candidate.colours, candidate.odd_wings)) {
                        finished.push(candidate);
                    }
                    finished.len() == count
                });
            }
            total += 1;
        }
        finished
    }

    fn after(&self, start: &Candidate, turns: &[usize]) -> Candidate {
        let mut next = start.clone();
        for &t in turns {
            for (colours, kind) in next.colours.iter_mut().zip(&self.kinds) {
                let turn = &kind.turns[t];
                colours.up_down = turn.apply(colours.up_down);
                colours.front_back = turn.apply(colours.front_back);
                colours.positive = turn.apply(colours.positive);
            }
            next.odd_wings ^= is_wide(t) && is_quarter(t);
            next.path.push(t);
        }
        next
    }
}

/// Call `found` with every way to finish a step in exactly `remaining` more turns, until
/// it returns true.
fn search<S: Step>(
    step: &S,
    state: S::State,
    turns: &[usize],
    remaining: u8,
    path: &mut Vec<usize>,
    found: &mut dyn FnMut(&[usize]) -> bool,
) -> bool {
    if remaining == 0 {
        return found(path);
    }
    for &t in turns {
        if redundant(path.last().copied(), t) {
            continue;
        }
        let next = step.turned(&state, t);
        if !step.may_finish_in(&next, remaining - 1) {
            continue;
        }
        path.push(t);
        let stop = search(step, next, turns, remaining - 1, path, found);
        path.pop();
        if stop {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_count_up() {
        let ranker = Ranker::new();
        for (bits, count, total) in [
            (24, 8, Step1::SIZE),
            (16, 8, Step2::SIZE),
            (8, 4, Step3::ARRANGEMENTS),
        ] {
            let all = masks(bits, count);
            assert_eq!(all.len(), total);
            assert!(all
                .iter()
                .enumerate()
                .all(|(i, &mask)| ranker.rank(mask) == i));
        }
    }

    #[test]
    fn step_3_bounds_are_never_too_high() {
        for n in [4, 5] {
            let tables = Tables::new(n, &Orbits::new(n));
            let turns: Vec<usize> = (0..TURNS).filter(|&t| Step3::allowed(t)).collect();
            let start = Candidate {
                view: 0,
                colours: tables.read(&Cube::solved(n)),
                odd_wings: false,
                path: Vec::new(),
            };
            let mut rng = crate::scramble::Rng(n as u64);
            for _ in 0..2000 {
                let mut state = tables.step_3.state(&start);
                for length in 0..12 {
                    assert!(tables.step_3.may_finish_in(&state, length));
                    state = tables.step_3.turned(&state, turns[rng.below(turns.len())]);
                }
            }
        }
    }
}
