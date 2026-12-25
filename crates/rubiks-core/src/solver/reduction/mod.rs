//! 4x4x4 and 5x5x5: solve the centres, pair up the edges, then finish the result as
//! a 3x3x3.
//!
//! Both kinds of parity that trip people up are dealt with on the way. An odd
//! permutation of the wings (a lone flipped edge at the end) is ruled out while
//! solving the centres, and two swapped edges on a 4x4x4 are fixed right after
//! pairing.

mod centres;
mod edges;

use super::{two_phase, Solver, Stage};
use crate::cube::{orientations, Cube};
use crate::cubie::{is_odd, Cubies};
use crate::geometry::{Face, FACES};
use crate::moves::{parse_moves, Move};
use crate::orbits::Orbits;
use std::sync::OnceLock;

pub(super) struct Reduction;

/// Turns the reduction uses: every outer turn, then every two-layer wide turn.
const TURNS: usize = 36;

fn turn(index: usize) -> Move {
    let face = FACES[(index % 18) / 3];
    Move::wide(face, 1 + (index / 18) as u8, (index % 3) as u8 + 1)
}

fn is_wide(turn: usize) -> bool {
    turn >= 18
}

fn face_of(turn: usize) -> usize {
    (turn % 18) / 3
}

fn is_quarter(turn: usize) -> bool {
    turn % 3 != 1
}

/// Skip turning the same layers twice in a row, and fix the order of turns about
/// one axis.
fn redundant(previous: Option<usize>, turn: usize) -> bool {
    previous.is_some_and(|p| {
        let layers = |t: usize| (face_of(t) / 3, is_wide(t));
        face_of(p) % 3 == face_of(turn) % 3 && layers(p) >= layers(turn)
    })
}

/// Everything precomputed for one size.
struct Tables {
    centres: centres::Tables,
    edges: edges::Tables,
}

impl Tables {
    fn get(n: usize) -> &'static Tables {
        static TABLES: [OnceLock<Tables>; 2] = [OnceLock::new(), OnceLock::new()];
        TABLES[n - 4].get_or_init(|| {
            let orbits = Orbits::new(n);
            Tables {
                centres: centres::Tables::new(n, &orbits),
                edges: edges::Tables::new(n, &orbits),
            }
        })
    }
}

/// A way of looking at the cube: turned as a whole and with its colours renamed.
struct View {
    cube: Cube,
    /// `original_face[f]` is the real face that shows up as `f`.
    original_face: [Face; 6],
}

/// The solver treats the three axes differently, so try each of them as up/down. An
/// even cube has no fixed centres, so any orientation of the colours will do too.
fn views(cube: &Cube) -> Vec<View> {
    let n = cube.size();
    let mut views = Vec::new();
    for rotation in ["", "x", "z"] {
        let mut turned = cube.clone();
        turned.apply_str(rotation).unwrap();
        let mut faces = Cube::solved(2);
        faces.apply_str(rotation).unwrap();
        let original_face = std::array::from_fn(|f| FACES[faces.stickers()[f * 4] as usize]);
        for seen_as in orientations() {
            let middle = (n * n) / 2;
            if n % 2 == 1 && (0..6).any(|f| turned.stickers()[f * n * n + middle] != seen_as[f]) {
                continue;
            }
            let mut rename = [0; 6];
            for (face, &colour) in seen_as.iter().enumerate() {
                rename[colour as usize] = face as u8;
            }
            views.push(View {
                cube: turned.recoloured(&rename),
                original_face,
            });
        }
    }
    views
}

/// Swaps two edges of a reduced 4x4x4 (and moves other whole pieces around). An
/// exhaustive search found nothing shorter made of half turns.
fn swap_two_edges() -> Vec<Move> {
    parse_moves(4, "Rw2 U2 Uw2 Rw2 Uw2 R2 Uw2").unwrap()
}

/// Whether a reduced cube has two edges swapped, which no 3x3x3 can.
fn has_swapped_edges(cube: &Cube) -> bool {
    let cubies = Cubies::from_cube(&cube.as_3x3()).expect("reduced cube has real pieces");
    is_odd(&cubies.cp) != is_odd(&cubies.ep)
}

impl Solver for Reduction {
    fn name(&self) -> &'static str {
        "Reduction to 3\u{d7}3\u{d7}3"
    }

    fn supports(&self, n: usize) -> bool {
        n == 4 || n == 5
    }

    fn prepare(&self, n: usize) {
        Tables::get(n);
        two_phase::prepare();
    }

    fn solve(&self, cube: &Cube) -> Vec<Stage> {
        let tables = Tables::get(cube.size());
        let mut views = views(cube);
        let starts: Vec<(Cube, bool)> = views
            .iter()
            .map(|view| (view.cube.clone(), tables.edges.has_odd_wings(&view.cube)))
            .collect();
        let (easiest, centre_turns) = tables.centres.solve(&starts);
        let view = views.swap_remove(easiest);

        let mut cube = view.cube;
        let mut stages = Vec::new();
        let mut stage = |cube: &mut Cube, name, moves: Vec<Move>| {
            cube.apply_all(&moves);
            stages.push(Stage { name, moves });
        };
        stage(
            &mut cube,
            "Centres",
            centre_turns.into_iter().map(turn).collect(),
        );
        let pairing = tables.edges.solve(&cube);
        stage(
            &mut cube,
            "Pair edges",
            pairing.into_iter().map(turn).collect(),
        );
        if has_swapped_edges(&cube) {
            stage(&mut cube, "Fix parity", swap_two_edges());
        }
        let finish = two_phase::solve_3x3(&cube.as_3x3());
        stage(&mut cube, "Finish as 3\u{d7}3\u{d7}3", finish);

        for stage in &mut stages {
            for mv in &mut stage.moves {
                mv.face = view.original_face[mv.face as usize];
            }
        }
        stages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_fix_swaps_edges_and_keeps_the_reduction() {
        let mut cube = Cube::solved(4);
        cube.apply_all(&swap_two_edges());
        for face in cube.stickers().chunks(16) {
            let centre = [5, 6, 9, 10].map(|i| face[i]);
            assert_eq!(centre, [centre[0]; 4]);
            for (a, b) in [(1, 2), (4, 8), (7, 11), (13, 14)] {
                assert_eq!(face[a], face[b]);
            }
        }
        assert!(has_swapped_edges(&cube));
    }
}
