//! Pairing up edges without disturbing solved centres.
//!
//! The building block is `setup, wide turn, outer turns, wide turn back`. If the
//! outer turns in the middle return every side face to where it started, the wide
//! turn back restores the centres and only edge pieces have changed company.
//!
//! What matters for pairing is how the wings move *relative* to the rest of their
//! edge, so many different sequences are interchangeable. The tables keep the
//! shortest sequence for each relative effect, and a beam search strings them
//! together.

use super::{face_of, is_quarter, is_wide, redundant, turn, TURNS};
use crate::cube::Cube;
use crate::cubie::{is_odd, Cubies};
use crate::geometry::{facelet_index, facelet_position, turn_permutation};
use crate::orbits::Orbits;
use std::collections::{HashMap, HashSet};

/// Where the piece that ends up at each of the 24 wing positions came from.
type Shuffle = [u8; 24];

const UNCHANGED: Shuffle = {
    let mut shuffle = [0; 24];
    let mut i = 0;
    while i < 24 {
        shuffle[i] = i as u8;
        i += 1;
    }
    shuffle
};

/// One shuffle after another.
fn then(first: &Shuffle, second: &Shuffle) -> Shuffle {
    second.map(|p| first[p as usize])
}

struct Sequence {
    turns: Vec<u8>,
    wings: Shuffle,
    /// How whole edges move; on a 5x5x5 this is what happens to the middle pieces.
    edges: Shuffle,
    /// `(position, origin)` of wings that change company, relative to their edge.
    changes: Vec<(u8, u8)>,
    odd_quarter_turns: bool,
    /// The setup, if any, commutes with the first wide turn.
    starts_wide: bool,
    first_wide: u8,
}

pub(super) struct Tables {
    has_middles: bool,
    stickers: [(usize, usize); 24],
    /// Stickers of the middle piece next to each wing, on the same two faces.
    middle_stickers: [(usize, usize); 24],
    /// The position across the same edge.
    partner: Shuffle,
    /// The wing whose colours are these, by primary and secondary sticker.
    wing_with_colours: [[u8; 6]; 6],
    sequences: Vec<Sequence>,
    /// Sequences that bring a wing from `origin` to `position`, relative to its edge,
    /// at `position * 24 + origin`.
    bringing: Vec<Vec<u32>>,
}

/// Tuning for the beam search, per cube size.
struct Tuning {
    width: usize,
    /// Rough number of turns it takes to deal with one more unmatched wing or pair.
    turns_per_match: u32,
}

#[derive(Clone, Copy)]
struct State {
    wings: Shuffle,
    /// On a 5x5x5, the wing that belongs at each position given the middle there.
    wanted: Shuffle,
    unmatched: u8,
    cost: u16,
    odd_corners: bool,
    last_wide: Option<u8>,
    /// Index into the search history.
    id: u32,
}

fn inverse(turn: usize) -> usize {
    turn - turn % 3 + (2 - turn % 3)
}

impl Tables {
    pub fn new(n: usize, orbits: &Orbits) -> Tables {
        let spots = &orbits.wings[0];
        let stickers = spots.map(|s| (s.primary, s.secondary));
        let face = |sticker: usize| sticker / (n * n);
        let mut position = vec![u8::MAX; 6 * n * n];
        let mut wing_with_colours = [[u8::MAX; 6]; 6];
        for (p, &(a, b)) in stickers.iter().enumerate() {
            position[a] = p as u8;
            wing_with_colours[face(a)][face(b)] = p as u8;
        }
        let partner = stickers.map(|(a, b)| wing_with_colours[face(b)][face(a)]);
        let middle_stickers = stickers.map(|(a, b)| {
            let middle = |sticker| {
                let (face, pos) = facelet_position(n, sticker);
                facelet_index(
                    n,
                    face,
                    pos.map(|x| if x.abs() == n as i32 - 1 { x } else { 0 }),
                )
            };
            if n % 2 == 1 {
                (middle(a), middle(b))
            } else {
                (a, b)
            }
        });

        let shuffles: Vec<Shuffle> = (0..TURNS)
            .map(|t| {
                let mv = turn(t);
                let perm = turn_permutation(n, mv.face, mv.lo, mv.hi, mv.turns);
                stickers.map(|(a, _)| position[perm[a] as usize])
            })
            .collect();
        let sequences = find_sequences(&shuffles);
        let mut bringing = vec![Vec::new(); 24 * 24];
        for (i, sequence) in sequences.iter().enumerate() {
            for &(to, from) in &sequence.changes {
                bringing[to as usize * 24 + from as usize].push(i as u32);
            }
        }
        Tables {
            has_middles: n % 2 == 1,
            stickers,
            middle_stickers,
            partner,
            wing_with_colours,
            sequences,
            bringing,
        }
    }

    fn read(&self, cube: &Cube, stickers: &[(usize, usize); 24]) -> Shuffle {
        let s = cube.stickers();
        stickers.map(|(a, b)| self.wing_with_colours[s[a] as usize][s[b] as usize])
    }

    /// Whether the wings are an odd permutation of where they belong.
    pub fn has_odd_wings(&self, cube: &Cube) -> bool {
        is_odd(&self.read(cube, &self.stickers))
    }

    /// The wing that would match its edge at position `p`.
    fn wanted_at(&self, state: &State, p: usize) -> u8 {
        if self.has_middles {
            state.wanted[p]
        } else {
            self.partner[state.wings[self.partner[p] as usize] as usize]
        }
    }

    /// Turns that pair up every edge. Centres must be solved, and the wings an even
    /// permutation.
    pub fn solve(&self, cube: &Cube) -> Vec<usize> {
        let corners = Cubies::from_cube(&cube.as_3x3());
        // The middle "edges" of an unreduced 4x4x4 are not real pieces, so fall back
        // to reading just the corners.
        let odd_corners = corners.map_or_else(|| odd_corners(cube), |c| is_odd(&c.cp));
        let mut start = State {
            wings: self.read(cube, &self.stickers),
            wanted: if self.has_middles {
                self.read(cube, &self.middle_stickers)
            } else {
                UNCHANGED
            },
            unmatched: 0,
            cost: 0,
            odd_corners,
            last_wide: None,
            id: 0,
        };
        start.unmatched = (0..24)
            .filter(|&p| self.wanted_at(&start, p) != start.wings[p])
            .count() as u8;
        if start.unmatched == 0 {
            return Vec::new();
        }
        let mut tuning = if self.has_middles {
            Tuning {
                width: 30,
                turns_per_match: 4,
            }
        } else {
            Tuning {
                width: 60,
                turns_per_match: 2,
            }
        };
        loop {
            if let Some(turns) = self.beam_search(&start, &tuning) {
                return turns;
            }
            tuning.width *= 4;
        }
    }

    fn beam_search(&self, start: &State, tuning: &Tuning) -> Option<Vec<usize>> {
        const MAX_SEQUENCES: usize = 40;
        /// Length of the parity fix on a 4x4x4.
        const PARITY_COST: u32 = 7;

        let mut history: Vec<(u32, u32)> = vec![(0, 0)];
        let mut beam = vec![*start];
        let mut seen = HashSet::from([(start.wings, start.wanted)]);
        let mut best: Option<(u32, u32, u32)> = None;
        for _ in 0..MAX_SEQUENCES {
            // (score, index into beam, sequence, unmatched, cost)
            let mut found: Vec<(u32, u32, u32, u8, u16)> = Vec::new();
            for (b, state) in beam.iter().enumerate() {
                let mut place = [0; 24];
                for (p, &wing) in state.wings.iter().enumerate() {
                    place[wing as usize] = p;
                }
                let wanted: Shuffle = std::array::from_fn(|p| self.wanted_at(state, p));
                for p in 0..24 {
                    if wanted[p] == state.wings[p] {
                        continue;
                    }
                    let origin = place[wanted[p] as usize];
                    for &i in &self.bringing[p * 24 + origin] {
                        let sequence = &self.sequences[i as usize];
                        let unmatched =
                            (state.unmatched as i32 - self.gain(state, &wanted, sequence)) as u8;
                        let cost = state.cost as u32 + sequence.cost_after(state.last_wide);
                        if unmatched == 0 {
                            let mut total = cost;
                            if !self.has_middles && self.leaves_swapped_edges(state, sequence) {
                                total += PARITY_COST;
                            }
                            if best.is_none_or(|(least, ..)| total < least) {
                                best = Some((total, state.id, i));
                            }
                        } else {
                            let score = cost + tuning.turns_per_match * unmatched as u32;
                            found.push((score, b as u32, i, unmatched, cost as u16));
                        }
                    }
                }
            }
            if let Some((least, ..)) = best {
                // Even one more sequence takes about this many turns.
                found.retain(|entry| entry.4 as u32 + 4 < least);
            }
            // Many entries lead to the same place, so sort more than will be kept.
            let sorted = (tuning.width * 20).min(found.len());
            if sorted < found.len() {
                found.select_nth_unstable(sorted);
                found.truncate(sorted);
            }
            found.sort_unstable();

            let mut next = Vec::with_capacity(tuning.width);
            for (_, b, i, unmatched, cost) in found {
                if next.len() == tuning.width {
                    break;
                }
                let state = &beam[b as usize];
                let sequence = &self.sequences[i as usize];
                let wings = then(&state.wings, &sequence.wings);
                let wanted = if self.has_middles {
                    then(&state.wanted, &sequence.edges)
                } else {
                    UNCHANGED
                };
                if !seen.insert((wings, wanted)) {
                    continue;
                }
                history.push((state.id, i));
                next.push(State {
                    wings,
                    wanted,
                    unmatched,
                    cost,
                    odd_corners: state.odd_corners ^ sequence.odd_quarter_turns,
                    last_wide: sequence.turns.last().copied(),
                    id: history.len() as u32 - 1,
                });
            }
            if next.is_empty() {
                break;
            }
            beam = next;
        }

        let (_, mut id, last) = best?;
        let mut order = vec![last];
        while id != 0 {
            let (before, sequence) = history[id as usize];
            order.push(sequence);
            id = before;
        }
        let turns = order
            .iter()
            .rev()
            .flat_map(|&i| &self.sequences[i as usize].turns);
        Some(turns.map(|&t| t as usize).collect())
    }

    /// How many more wings match after a sequence.
    fn gain(&self, state: &State, wanted: &Shuffle, sequence: &Sequence) -> i32 {
        let mut gain = 0;
        if self.has_middles {
            for &(to, from) in &sequence.changes {
                let (to, from) = (to as usize, from as usize);
                gain += i32::from(state.wings[from] == wanted[to]);
                gain -= i32::from(state.wings[to] == wanted[to]);
            }
        } else {
            // Both wings of an edge may have changed, so look at both origins. An edge
            // with two changed wings comes up twice; one with a single changed wing
            // comes up once and has to count double.
            for &(to, from) in &sequence.changes {
                let across = self.partner[to as usize];
                let origin = sequence.changes.iter().find(|c| c.0 == across).map(|c| c.1);
                let weight = if origin.is_some() { 1 } else { 2 };
                let other = state.wings[origin.unwrap_or(across) as usize];
                gain +=
                    weight * i32::from(self.partner[state.wings[from as usize] as usize] == other);
                gain -= weight * i32::from(state.wings[to as usize] == wanted[to as usize]);
            }
        }
        gain
    }

    /// Whether a fully paired 4x4x4 ends up with two edges swapped.
    fn leaves_swapped_edges(&self, state: &State, sequence: &Sequence) -> bool {
        let wings = then(&state.wings, &sequence.wings);
        let mut edge_of = [u8::MAX; 24];
        let mut firsts = Vec::with_capacity(12);
        for p in 0..24 {
            let across = self.partner[p] as usize;
            if p < across {
                edge_of[p] = firsts.len() as u8;
                edge_of[across] = firsts.len() as u8;
                firsts.push(p);
            }
        }
        let edges: Vec<u8> = firsts.iter().map(|&p| edge_of[wings[p] as usize]).collect();
        is_odd(&edges) != (state.odd_corners ^ sequence.odd_quarter_turns)
    }
}

fn odd_corners(cube: &Cube) -> bool {
    use crate::cubie::{identify_corner, CORNERS};
    let small = cube.as_3x3();
    let corners = CORNERS.map(|spots| {
        identify_corner(spots.map(|x| small.stickers()[x]))
            .expect("cube is valid")
            .0
    });
    is_odd(&corners)
}

impl Sequence {
    /// Turns this adds after a sequence ending in the wide turn `last`.
    fn cost_after(&self, last: Option<u8>) -> u32 {
        let length = self.turns.len() as u32;
        match last {
            Some(last)
                if self.starts_wide
                    && face_of(last as usize) == face_of(self.first_wide as usize) =>
            {
                // The two wide turns cancel or merge.
                length
                    - if inverse(last as usize) == self.first_wide as usize {
                        2
                    } else {
                        1
                    }
            }
            _ => length,
        }
    }
}

fn find_sequences(shuffles: &[Shuffle]) -> Vec<Sequence> {
    let setups = |length: usize| -> Vec<Vec<usize>> {
        let mut all = vec![vec![]];
        let mut newest = all.clone();
        for _ in 0..length {
            newest = newest
                .iter()
                .flat_map(|setup: &Vec<usize>| {
                    (0..18)
                        .filter(|&t| !redundant(setup.last().copied(), t))
                        .map(|t| [setup.as_slice(), &[t]].concat())
                })
                .collect();
            all.extend(newest.iter().cloned());
        }
        all
    };
    let short_setups = setups(1);
    let long_setups = setups(2);

    let mut best: HashMap<(Shuffle, usize), Sequence> = HashMap::new();
    for wide_face in 0..6 {
        let around = |f: usize| f % 3 == wide_face % 3;
        let sides: Vec<usize> = (0..18).filter(|&t| !around(face_of(t))).collect();
        let ends: Vec<usize> = (0..18).filter(|&t| around(face_of(t))).collect();

        // The part between the wide turns. Every side face it turns, it turns back.
        let mut middles: Vec<(Vec<usize>, &Vec<Vec<usize>>)> = Vec::new();
        for &a in &sides {
            for &end in &ends {
                middles.push((vec![a, end, inverse(a)], &long_setups));
                for &b in sides.iter().filter(|&&b| face_of(b) != face_of(a)) {
                    if is_quarter(a) && is_quarter(b) {
                        middles.push((vec![a, b, end, inverse(a), inverse(b)], &short_setups));
                    }
                }
            }
        }

        for wide in 18 + wide_face * 3..18 + wide_face * 3 + 3 {
            for (middle, setups) in &middles {
                let core: Vec<usize> = [&[wide], middle.as_slice(), &[inverse(wide)]].concat();
                for setup in setups.iter() {
                    let turns = [setup.as_slice(), &core].concat();
                    let (mut wings, mut edges) = (UNCHANGED, UNCHANGED);
                    for &t in &turns {
                        wings = then(&wings, &shuffles[t]);
                        // Only the outer layer of a wide turn moves whole edges.
                        edges = then(&edges, &shuffles[t % 18]);
                    }
                    let mut relative = UNCHANGED;
                    for p in 0..24 {
                        relative[edges[p] as usize] = wings[p];
                    }
                    if relative == UNCHANGED {
                        continue;
                    }
                    let key = (relative, wide_face);
                    if best.get(&key).is_some_and(|s| s.turns.len() <= turns.len()) {
                        continue;
                    }
                    let changes = (0..24)
                        .filter(|&p| relative[p as usize] != p)
                        .map(|p| (p, relative[p as usize]));
                    let quarter_turns = turns.iter().filter(|&&t| is_quarter(t)).count();
                    best.insert(
                        key,
                        Sequence {
                            wings,
                            edges,
                            changes: changes.collect(),
                            odd_quarter_turns: quarter_turns % 2 == 1,
                            starts_wide: setup.iter().all(|&t| around(face_of(t))),
                            first_wide: wide as u8,
                            turns: turns.iter().map(|&t| t as u8).collect(),
                        },
                    );
                }
            }
        }
    }
    let mut sequences: Vec<Sequence> = best.into_values().collect();
    // Hash maps iterate in a random order; keep solutions reproducible.
    sequences.sort_by(|a, b| (a.turns.len(), &a.turns).cmp(&(b.turns.len(), &b.turns)));
    debug_assert!(sequences.iter().all(|s| s
        .turns
        .iter()
        .filter(|&&t| is_wide(t as usize))
        .count()
        == 2));
    sequences
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequences_do_what_the_tables_say() {
        for n in [4, 5] {
            let orbits = Orbits::new(n);
            let tables = Tables::new(n, &orbits);
            for sequence in tables.sequences.iter().step_by(997) {
                let mut cube = Cube::solved(n);
                for &t in &sequence.turns {
                    cube.apply(turn(t as usize));
                }
                for orbit in &orbits.centres {
                    for &i in orbit {
                        assert_eq!(
                            cube.stickers()[i] as usize,
                            i / (n * n),
                            "centres stay solved"
                        );
                    }
                }
                assert_eq!(tables.read(&cube, &tables.stickers), sequence.wings);
                if n == 5 {
                    assert_eq!(tables.read(&cube, &tables.middle_stickers), sequence.edges);
                }
            }
        }
    }
}
