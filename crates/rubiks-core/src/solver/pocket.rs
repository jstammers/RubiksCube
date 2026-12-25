//! 2x2x2: a table of the distance to solved for all 3,674,160 positions, so every
//! solution is as short as possible (11 turns at most).

use super::{Solver, Stage};
use crate::cube::Cube;
use crate::cubie::{identify_corner, outer_turn, outer_turns, Cubies, CORNERS, DBL};
use std::sync::OnceLock;

pub(super) struct Pocket;

const PERMS: usize = 5040;
const TWISTS: usize = 729;
/// U, R and F turns. These never move the DBL corner, which is what fixes the
/// orientation of the cube.
const TURNS: usize = 9;

struct Tables {
    perm_after: Vec<[u16; TURNS]>,
    twist_after: Vec<[u16; TURNS]>,
    distance: Vec<u8>,
}

/// The corners other than DBL.
fn free_corners(all: &[u8; 8]) -> [u8; 7] {
    std::array::from_fn(|i| all[if i < DBL { i } else { 7 }])
}

fn perm_index(cubies: &Cubies) -> usize {
    let perm = free_corners(&cubies.cp);
    (0..7).fold(0, |index, i| {
        index * (7 - i)
            + perm[i + 1..]
                .iter()
                .filter(|&&later| later < perm[i])
                .count()
    })
}

fn twist_index(cubies: &Cubies) -> usize {
    free_corners(&cubies.co)[..6]
        .iter()
        .fold(0, |index, &t| index * 3 + t as usize)
}

impl Tables {
    fn get() -> &'static Tables {
        static TABLES: OnceLock<Tables> = OnceLock::new();
        TABLES.get_or_init(Tables::build)
    }

    fn build() -> Tables {
        let turns = &outer_turns()[..TURNS];
        let perm_after = super::two_phase::transitions(PERMS, turns, perm_index);
        let twist_after = super::two_phase::transitions(TWISTS, turns, twist_index);
        let mut tables = Tables {
            perm_after,
            twist_after,
            distance: vec![u8::MAX; PERMS * TWISTS],
        };

        tables.distance[0] = 0;
        let mut queue = Vec::with_capacity(PERMS * TWISTS);
        queue.push(0);
        let mut next = 0;
        while next < queue.len() {
            let state = queue[next] as usize;
            next += 1;
            let depth = tables.distance[state] + 1;
            for turn in 0..TURNS {
                let to = tables.after(state, turn);
                if tables.distance[to] == u8::MAX {
                    tables.distance[to] = depth;
                    queue.push(to as u32);
                }
            }
        }
        tables
    }

    fn after(&self, state: usize, turn: usize) -> usize {
        self.perm_after[state / TWISTS][turn] as usize * TWISTS
            + self.twist_after[state % TWISTS][turn] as usize
    }
}

impl Solver for Pocket {
    fn name(&self) -> &'static str {
        "Shortest possible (full table)"
    }

    fn supports(&self, n: usize) -> bool {
        n == 2
    }

    fn prepare(&self, _: usize) {
        Tables::get();
    }

    fn solve(&self, cube: &Cube) -> Vec<Stage> {
        let small = cube.as_3x3();
        let mut cubies = Cubies::SOLVED;
        for (i, spots) in CORNERS.iter().enumerate() {
            let colours = spots.map(|x| small.stickers()[x]);
            (cubies.cp[i], cubies.co[i]) = identify_corner(colours).expect("cube is valid");
        }
        let tables = Tables::get();
        let mut state = perm_index(&cubies) * TWISTS + twist_index(&cubies);
        let mut moves = Vec::new();
        while tables.distance[state] > 0 {
            let turn = (0..TURNS)
                .find(|&t| tables.distance[tables.after(state, t)] < tables.distance[state])
                .expect("some turn always gets closer");
            moves.push(outer_turn(turn));
            state = tables.after(state, turn);
        }
        vec![Stage {
            name: "Solve",
            moves,
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_match_the_known_distribution() {
        let mut counts = [0; 12];
        for &d in &Tables::get().distance {
            counts[d as usize] += 1;
        }
        // Published counts of 2x2x2 positions by half-turn-metric distance.
        assert_eq!(
            counts,
            [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]
        );
    }
}
