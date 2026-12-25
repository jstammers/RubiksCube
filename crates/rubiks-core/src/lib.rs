//! An NxN Rubik's cube: model, notation, validation and solvers.
//!
//! The cube model ([`Cube`]) works for any size. Every turn is derived from 3D
//! geometry, so there are no per-size move tables to maintain. Solvers implement
//! the [`Solver`] trait and are looked up by size with [`solver_for`].
//!
//! ```
//! use rubiks_core::{solve, Cube};
//!
//! let mut cube = Cube::solved(3);
//! cube.apply_str("R U R' U'").unwrap();
//! let solution = solve(&cube).unwrap();
//! cube.apply_all(&solution.moves());
//! assert!(cube.is_solved());
//! ```

mod cube;
mod cubie;
mod geometry;
mod moves;
mod orbits;
mod scramble;
pub mod solver;
mod validate;

pub use cube::{Cube, CubeTextError, BLANK};
pub use geometry::{facelet_position, Axis, Face, FACES};
pub use moves::{format_moves, parse_moves, Move, ParseError};
pub use scramble::scramble;
pub use solver::{solve, solver_for, Solution, SolveError, Solver, Stage, SUPPORTED_SIZES};
pub use validate::{validate, Invalid};
