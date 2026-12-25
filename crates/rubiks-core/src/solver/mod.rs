//! Solving. Each cube size is handled by something implementing [`Solver`].
//!
//! To support another size, implement [`Solver`] and add it to [`SOLVERS`].
//! Everything else (the cube model, validation, notation and the web app's
//! renderer) already works for any size.

mod pocket;
mod reduction;
mod two_phase;

use crate::cube::Cube;
use crate::moves::{push_simplified, Move};
use crate::validate::{standard_colours, Invalid};
use std::fmt;

/// Sizes [`solve`] can handle.
pub const SUPPORTED_SIZES: [usize; 4] = [2, 3, 4, 5];

static SOLVERS: [&dyn Solver; 3] = [&pocket::Pocket, &two_phase::TwoPhase, &reduction::Reduction];

/// A method for solving some sizes of cube.
pub trait Solver: Sync {
    fn name(&self) -> &'static str;

    fn supports(&self, n: usize) -> bool;

    /// Build any lookup tables needed for size `n` ahead of time.
    fn prepare(&self, n: usize);

    /// Solve a cube that is known to be valid, with colours renamed so that it is in
    /// the standard orientation (see [`crate::validate`]).
    fn solve(&self, cube: &Cube) -> Vec<Stage>;
}

/// A named part of a solution.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Stage {
    pub name: &'static str,
    pub moves: Vec<Move>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Solution {
    pub solver: &'static str,
    /// Never contains an empty stage.
    pub stages: Vec<Stage>,
}

impl Solution {
    pub fn moves(&self) -> Vec<Move> {
        self.stages
            .iter()
            .flat_map(|s| s.moves.iter().copied())
            .collect()
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SolveError {
    Invalid(Invalid),
    UnsupportedSize(usize),
    /// The solver returned moves that do not solve the cube. This is a bug.
    Internal,
}

impl fmt::Display for SolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveError::Invalid(invalid) => invalid.fmt(f),
            SolveError::UnsupportedSize(n) => {
                write!(f, "There is no solver for {n}x{n}x{n} cubes.")
            }
            SolveError::Internal => f.write_str("The solver made a mistake on this cube."),
        }
    }
}

impl std::error::Error for SolveError {}

pub fn solver_for(n: usize) -> Option<&'static dyn Solver> {
    SOLVERS.into_iter().find(|s| s.supports(n))
}

/// Validate and solve a cube. The solution is checked before it is returned.
pub fn solve(cube: &Cube) -> Result<Solution, SolveError> {
    let n = cube.size();
    let solver = solver_for(n).ok_or(SolveError::UnsupportedSize(n))?;
    let standard = standard_colours(cube).map_err(SolveError::Invalid)?;
    let stages = if cube.is_solved() {
        Vec::new()
    } else {
        solver.solve(&standard)
    };
    let solution = Solution {
        solver: solver.name(),
        stages: tidy(stages),
    };

    let mut check = cube.clone();
    check.apply_all(&solution.moves());
    if check.is_solved() {
        Ok(solution)
    } else {
        Err(SolveError::Internal)
    }
}

/// Cancel and merge turns, including across stages, and drop empty stages.
fn tidy(stages: Vec<Stage>) -> Vec<Stage> {
    let mut tagged = Vec::new();
    for (i, stage) in stages.iter().enumerate() {
        for &mv in &stage.moves {
            push_simplified(&mut tagged, i, mv);
        }
    }
    stages
        .iter()
        .enumerate()
        .map(|(i, stage)| Stage {
            name: stage.name,
            moves: tagged
                .iter()
                .filter(|(tag, _)| *tag == i)
                .map(|&(_, mv)| mv)
                .collect(),
        })
        .filter(|stage| !stage.moves.is_empty())
        .collect()
}
