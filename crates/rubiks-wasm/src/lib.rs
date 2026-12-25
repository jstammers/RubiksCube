//! JavaScript bindings. Cubes cross the boundary as a size and a `Uint8Array` of
//! sticker colours (0..=5 for U R F D L B, 6 for blank), so the page never has to know
//! how a turn works.

use rubiks_core::{
    facelet_position, parse_moves, Cube, CubeTextError, Move, SolveError, SUPPORTED_SIZES,
};
use serde::Serialize;
use wasm_bindgen::prelude::*;

/// A move, with everything needed to draw it.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct MoveInfo {
    notation: String,
    description: String,
    /// 0, 1 or 2 for x, y or z.
    axis: u8,
    /// Coordinates along the axis of the outermost and innermost layers that turn,
    /// lowest first.
    from: i32,
    to: i32,
    /// Quarter turns anticlockwise about the positive axis, from -2 to 2.
    quarter_turns: i32,
}

#[derive(Serialize)]
struct StageInfo {
    name: &'static str,
    moves: Vec<MoveInfo>,
}

#[derive(Serialize)]
struct SolutionInfo {
    solver: &'static str,
    stages: Vec<StageInfo>,
}

/// Something wrong with the cube or the moves, thrown as an exception.
#[derive(Serialize)]
struct Problem {
    message: String,
    /// Stickers to point at.
    stickers: Vec<usize>,
}

impl Problem {
    fn new(message: impl ToString) -> Problem {
        Problem {
            message: message.to_string(),
            stickers: Vec::new(),
        }
    }
}

impl From<Problem> for JsValue {
    fn from(problem: Problem) -> JsValue {
        to_js(&problem)
    }
}

fn to_js(value: &impl Serialize) -> JsValue {
    serde_wasm_bindgen::to_value(value).expect("plain data always converts")
}

fn describe(n: usize, mv: Move) -> MoveInfo {
    // Layer 1 is at n - 1 on a positive face, and layers are 2 apart.
    let depth = |layer: u8| n as i32 - 1 - 2 * (i32::from(layer) - 1);
    let (from, to) = if mv.face.is_positive() {
        (depth(mv.hi), depth(mv.lo))
    } else {
        (-depth(mv.lo), -depth(mv.hi))
    };
    let clockwise = if mv.turns == 3 {
        -1
    } else {
        i32::from(mv.turns)
    };
    MoveInfo {
        notation: mv.notation(n),
        description: mv.describe(n),
        axis: mv.face.axis() as u8,
        from,
        to,
        quarter_turns: if mv.face.is_positive() {
            -clockwise
        } else {
            clockwise
        },
    }
}

fn cube(n: usize, stickers: Vec<u8>) -> Result<Cube, Problem> {
    Cube::from_stickers(n, stickers).ok_or_else(|| Problem::new("That is not a cube."))
}

/// Cube sizes that can be solved.
#[wasm_bindgen(js_name = supportedSizes)]
pub fn supported_sizes() -> Vec<usize> {
    SUPPORTED_SIZES.to_vec()
}

#[wasm_bindgen]
pub fn solved(n: usize) -> Vec<u8> {
    Cube::solved(n).stickers().to_vec()
}

/// Where each sticker is, as `[face, x, y, z]` for each one in turn. Coordinates run
/// from `-(n - 1)` to `n - 1` in steps of 2, with +x right, +y up and +z towards the
/// viewer.
#[wasm_bindgen]
pub fn layout(n: usize) -> Vec<i32> {
    (0..6 * n * n)
        .flat_map(|i| {
            let (face, [x, y, z]) = facelet_position(n, i);
            [face as i32, x, y, z]
        })
        .collect()
}

/// Read moves in cube notation, as a list of `MoveInfo`.
#[wasm_bindgen(js_name = parseMoves)]
pub fn parse(n: usize, text: &str) -> Result<JsValue, JsValue> {
    let moves = parse_moves(n, text).map_err(Problem::new)?;
    Ok(to_js(
        &moves
            .into_iter()
            .map(|mv| describe(n, mv))
            .collect::<Vec<_>>(),
    ))
}

/// The cube after some moves.
#[wasm_bindgen]
pub fn apply(n: usize, stickers: Vec<u8>, moves: &str) -> Result<Vec<u8>, JsValue> {
    let mut cube = cube(n, stickers)?;
    cube.apply_str(moves).map_err(Problem::new)?;
    Ok(cube.stickers().to_vec())
}

/// A random scramble in cube notation.
#[wasm_bindgen]
pub fn scramble(n: usize, seed: u32) -> String {
    rubiks_core::format_moves(n, &rubiks_core::scramble(n, seed.into()))
}

/// A cube as text: one letter per sticker, with faces in the order U R F D L B.
#[wasm_bindgen(js_name = formatCube)]
pub fn format_cube(n: usize, stickers: Vec<u8>) -> Result<String, JsValue> {
    Ok(cube(n, stickers)?.to_string())
}

/// The stickers of a cube written as text, which may be any size that can be solved.
#[wasm_bindgen(js_name = parseCube)]
pub fn parse_cube(text: &str) -> Result<Vec<u8>, JsValue> {
    let cube: Cube = text.parse().map_err(Problem::new)?;
    let stickers = cube.stickers();
    if !SUPPORTED_SIZES.contains(&cube.size()) {
        return Err(Problem::new(CubeTextError::Length(stickers.len())).into());
    }
    Ok(stickers.to_vec())
}

/// Build the solver's tables ahead of the first solve.
#[wasm_bindgen]
pub fn prepare(n: usize) {
    if let Some(solver) = rubiks_core::solver_for(n) {
        solver.prepare(n);
    }
}

/// Solve a cube, returning a `SolutionInfo` or throwing a `Problem`.
#[wasm_bindgen]
pub fn solve(n: usize, stickers: Vec<u8>) -> Result<JsValue, JsValue> {
    let solution = rubiks_core::solve(&cube(n, stickers)?).map_err(|error| match error {
        SolveError::Invalid(invalid) => Problem {
            message: invalid.message,
            stickers: invalid.stickers,
        },
        other => Problem::new(other),
    })?;
    let stages = solution.stages.into_iter().map(|stage| StageInfo {
        name: stage.name,
        moves: stage.moves.into_iter().map(|mv| describe(n, mv)).collect(),
    });
    Ok(to_js(&SolutionInfo {
        solver: solution.solver,
        stages: stages.collect(),
    }))
}
