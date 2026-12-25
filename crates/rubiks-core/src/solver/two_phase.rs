//! 3x3x3: Kociemba's two-phase algorithm.
//!
//! Phase 1 brings the cube into the subgroup where every piece is oriented and the
//! four middle-layer edges are in the middle layer. Phase 2 finishes using only
//! turns that stay in that subgroup. The search keeps trying longer first phases
//! that lead to shorter totals until its node budget runs out.

use super::{Solver, Stage};
use crate::cube::Cube;
use crate::cubie::{outer_turn, outer_turns, Cubies};
use std::sync::OnceLock;

pub(super) struct TwoPhase;

/// Positions the search may visit once it has a solution in hand.
const NODE_BUDGET: u64 = 6_000_000;

const TWISTS: usize = 2187;
const FLIPS: usize = 2048;
const SLICES: usize = 495;
const SLICE_ORDERS: usize = 24;
const PERMS: usize = 40320;

/// Turns allowed in phase 2, as indices into the 18 outer turns:
/// U U2 U' R2 F2 D D2 D' L2 B2.
const PHASE_2: [usize; 10] = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

/// How a coordinate changes under each turn. Representative cubes are found by
/// exploring from solved, so only the coordinate itself has to be defined.
pub(super) fn transitions<const T: usize>(
    size: usize,
    turns: &[Cubies],
    coordinate: impl Fn(&Cubies) -> usize,
) -> Vec<[u16; T]> {
    let mut table = vec![[u16::MAX; T]; size];
    let mut seen = vec![false; size];
    let start = coordinate(&Cubies::SOLVED);
    assert_eq!(start, 0);
    seen[start] = true;
    let mut queue = vec![(start, Cubies::SOLVED)];
    let mut next = 0;
    while next < queue.len() {
        let (from, cubies) = queue[next];
        next += 1;
        for (t, turn) in turns.iter().enumerate() {
            let turned = cubies.then(turn);
            let to = coordinate(&turned);
            table[from][t] = to as u16;
            if !seen[to] {
                seen[to] = true;
                queue.push((to, turned));
            }
        }
    }
    assert_eq!(queue.len(), size);
    table
}

fn twist(c: &Cubies) -> usize {
    c.co[..7].iter().fold(0, |index, &t| index * 3 + t as usize)
}

fn flip(c: &Cubies) -> usize {
    c.eo[..11]
        .iter()
        .fold(0, |index, &f| index * 2 + f as usize)
}

/// Where the four middle-layer edges are (`/ 24`) and in what order (`% 24`).
fn slice(c: &Cubies) -> usize {
    const CHOOSE: [[usize; 5]; 12] = {
        let mut table = [[0; 5]; 12];
        let mut n = 0;
        while n < 12 {
            table[n][0] = 1;
            let mut k = 1;
            while k < 5 && n > 0 {
                table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
                k += 1;
            }
            n += 1;
        }
        table
    };
    let mut places = 0;
    let mut found = 0;
    let mut order = [0u8; 4];
    for i in (0..12).rev() {
        if c.ep[i] >= 8 {
            order[3 - found] = c.ep[i] - 8;
            found += 1;
            places += CHOOSE[11 - i][found];
        }
    }
    places * SLICE_ORDERS + rank(&order)
}

fn corners(c: &Cubies) -> usize {
    rank(&c.cp)
}

/// The order of the eight U and D edges. Only meaningful in phase 2.
fn outer_edges(c: &Cubies) -> usize {
    rank(&c.ep[..8])
}

/// Lexicographic index of a permutation.
fn rank(perm: &[u8]) -> usize {
    let n = perm.len();
    (0..n).fold(0, |index, i| {
        index * (n - i)
            + perm[i + 1..]
                .iter()
                .filter(|&&later| later < perm[i])
                .count()
    })
}

struct Tables {
    twist: Vec<[u16; 18]>,
    flip: Vec<[u16; 18]>,
    /// Places only.
    slice: Vec<[u16; 18]>,
    /// Places and order.
    slice_order: Vec<[u16; 18]>,
    corners: Vec<[u16; 18]>,
    outer_edges: Vec<[u16; 10]>,
    /// Lower bounds on turns to finish phase 1, by (twist, slice) and (flip, slice).
    twist_slice: Vec<u8>,
    flip_slice: Vec<u8>,
    /// Lower bounds on turns to finish phase 2, by (corners, slice order) and
    /// (outer edges, slice order).
    corners_slice: Vec<u8>,
    edges_slice: Vec<u8>,
}

/// Distance from (0, 0) for every pair of coordinates.
fn distances<const T: usize, const S: usize>(
    a: &[[u16; T]],
    b_size: usize,
    b: impl Fn(usize, usize) -> usize,
    a_turn: [usize; S],
) -> Vec<u8> {
    let mut distance = vec![u8::MAX; a.len() * b_size];
    distance[0] = 0;
    let mut queue: Vec<u32> = Vec::with_capacity(distance.len());
    queue.push(0);
    let mut next = 0;
    while next < queue.len() {
        let state = queue[next] as usize;
        next += 1;
        let depth = distance[state] + 1;
        let (x, y) = (state / b_size, state % b_size);
        for (t, &turn) in a_turn.iter().enumerate() {
            let to = a[x][turn] as usize * b_size + b(y, t);
            if distance[to] == u8::MAX {
                distance[to] = depth;
                queue.push(to as u32);
            }
        }
    }
    distance
}

impl Tables {
    fn get() -> &'static Tables {
        static TABLES: OnceLock<Tables> = OnceLock::new();
        TABLES.get_or_init(Tables::build)
    }

    fn build() -> Tables {
        let turns = outer_turns();
        let twist = transitions(TWISTS, turns, twist);
        let flip = transitions(FLIPS, turns, flip);
        let slice_order: Vec<[u16; 18]> = transitions(SLICES * SLICE_ORDERS, turns, slice);
        let slice: Vec<[u16; 18]> = slice_order
            .iter()
            .step_by(SLICE_ORDERS)
            .map(|row| row.map(|x| x / SLICE_ORDERS as u16))
            .collect();
        let corners = transitions(PERMS, turns, corners);
        let outer_edges = transitions(PERMS, &PHASE_2.map(|t| turns[t]), outer_edges);

        let all: [usize; 18] = std::array::from_fn(|t| t);
        let first_ten: [usize; 10] = std::array::from_fn(|t| t);
        let by_slice = |y: usize, t: usize| slice[y][t] as usize;
        let by_order = |y: usize, t: usize| slice_order[y][PHASE_2[t]] as usize;
        Tables {
            twist_slice: distances(&twist, SLICES, by_slice, all),
            flip_slice: distances(&flip, SLICES, by_slice, all),
            corners_slice: distances(&corners, SLICE_ORDERS, by_order, PHASE_2),
            edges_slice: distances(&outer_edges, SLICE_ORDERS, by_order, first_ten),
            twist,
            flip,
            slice,
            slice_order,
            corners,
            outer_edges,
        }
    }
}

#[derive(Clone, Copy)]
struct Phase1 {
    twist: usize,
    flip: usize,
    slice: usize,
}

struct Search {
    tables: &'static Tables,
    start: Cubies,
    path: Vec<usize>,
    best: Option<Vec<usize>>,
    nodes: u64,
}

/// Skip turning the same face twice in a row, and fix the order of opposite faces.
fn redundant(previous: Option<&usize>, turn: usize) -> bool {
    previous.is_some_and(|&p| p / 3 == turn / 3 || p / 3 == turn / 3 + 3)
}

impl Search {
    fn run(start: Cubies) -> Vec<usize> {
        let tables = Tables::get();
        let mut search = Search {
            tables,
            start,
            path: Vec::new(),
            best: None,
            nodes: 0,
        };
        let state = Phase1 {
            twist: twist(&start),
            flip: flip(&start),
            slice: slice(&start) / SLICE_ORDERS,
        };
        let mut depth = search.phase_1_bound(state);
        while search.best.as_ref().is_none_or(|best| depth < best.len()) && !search.out_of_time() {
            search.phase_1(state, depth);
            depth += 1;
        }
        search.best.unwrap()
    }

    fn out_of_time(&self) -> bool {
        self.best.is_some() && self.nodes > NODE_BUDGET
    }

    fn phase_1_bound(&self, s: Phase1) -> usize {
        let t = self.tables;
        t.twist_slice[s.twist * SLICES + s.slice].max(t.flip_slice[s.flip * SLICES + s.slice])
            as usize
    }

    fn phase_1(&mut self, state: Phase1, remaining: usize) {
        if remaining == 0 {
            // A first phase ending in a phase 2 turn has been seen already as a
            // shorter first phase.
            if self.path.last().is_none_or(|t| !PHASE_2.contains(t)) {
                self.start_phase_2();
            }
            return;
        }
        for turn in 0..18 {
            if redundant(self.path.last(), turn) {
                continue;
            }
            let next = Phase1 {
                twist: self.tables.twist[state.twist][turn] as usize,
                flip: self.tables.flip[state.flip][turn] as usize,
                slice: self.tables.slice[state.slice][turn] as usize,
            };
            self.nodes += 1;
            if self.phase_1_bound(next) >= remaining {
                continue;
            }
            self.path.push(turn);
            self.phase_1(next, remaining - 1);
            self.path.pop();
            if self.out_of_time() {
                return;
            }
        }
    }

    fn start_phase_2(&mut self) {
        // Without a solution yet, settle for a second phase that is quick to find.
        let longest = match &self.best {
            // `best` may have shrunk since this depth of first phase began.
            Some(best) if best.len() <= self.path.len() => return,
            Some(best) => best.len() - 1 - self.path.len(),
            None => 10,
        };
        let t = self.tables;
        let (mut c, mut s) = (corners(&self.start), slice(&self.start));
        for &turn in &self.path {
            c = t.corners[c][turn] as usize;
            s = t.slice_order[s][turn] as usize;
        }
        if t.corners_slice[c * SLICE_ORDERS + s] as usize > longest {
            return;
        }
        let cubies = self
            .path
            .iter()
            .fold(self.start, |c, &turn| c.then(&outer_turns()[turn]));
        let e = outer_edges(&cubies);
        for depth in self.phase_2_bound(c, e, s)..=longest {
            let first_phase = self.path.len();
            if self.phase_2(c, e, s, depth) {
                self.best = Some(self.path.clone());
                self.path.truncate(first_phase);
                return;
            }
        }
    }

    fn phase_2_bound(&self, corners: usize, edges: usize, order: usize) -> usize {
        let t = self.tables;
        t.corners_slice[corners * SLICE_ORDERS + order]
            .max(t.edges_slice[edges * SLICE_ORDERS + order]) as usize
    }

    /// On success the solution is left in `path`.
    fn phase_2(&mut self, corners: usize, edges: usize, order: usize, remaining: usize) -> bool {
        if remaining == 0 {
            return corners == 0 && edges == 0 && order == 0;
        }
        for (t, &turn) in PHASE_2.iter().enumerate() {
            if redundant(self.path.last(), turn) {
                continue;
            }
            let c = self.tables.corners[corners][turn] as usize;
            let e = self.tables.outer_edges[edges][t] as usize;
            let s = self.tables.slice_order[order][turn] as usize;
            self.nodes += 1;
            if self.phase_2_bound(c, e, s) >= remaining {
                continue;
            }
            self.path.push(turn);
            if self.phase_2(c, e, s, remaining - 1) {
                return true;
            }
            self.path.pop();
        }
        false
    }
}

/// Outer turns that solve a 3x3x3 in the standard orientation.
pub(super) fn solve_3x3(cube: &Cube) -> Vec<crate::moves::Move> {
    let cubies = Cubies::from_cube(cube).expect("cube is valid");
    Search::run(cubies).into_iter().map(outer_turn).collect()
}

pub(super) fn prepare() {
    Tables::get();
}

impl Solver for TwoPhase {
    fn name(&self) -> &'static str {
        "Two-phase (Kociemba)"
    }

    fn supports(&self, n: usize) -> bool {
        n == 3
    }

    fn prepare(&self, _: usize) {
        prepare();
    }

    fn solve(&self, cube: &Cube) -> Vec<Stage> {
        vec![Stage {
            name: "Solve",
            moves: solve_3x3(cube),
        }]
    }
}
