use rubiks_core::{scramble, solve, Cube, SolveError, BLANK, SUPPORTED_SIZES};

/// Solve scrambles held in assorted orientations and check them independently.
fn solves(n: usize, count: u64, most_turns: usize) {
    for seed in 0..count {
        let mut cube = Cube::solved(n);
        cube.apply_all(&scramble(n, seed));
        cube.apply_str(["", "x", "y", "z'", "x2 y", "z y'"][seed as usize % 6])
            .unwrap();
        let solution = solve(&cube).unwrap_or_else(|e| panic!("{n}, seed {seed}: {e}"));
        let moves = solution.moves();
        assert!(
            moves.len() <= most_turns,
            "{n}, seed {seed}: {} turns",
            moves.len()
        );
        cube.apply_all(&moves);
        assert!(cube.is_solved(), "{n}, seed {seed}");
    }
}

#[test]
fn solves_2x2x2() {
    solves(2, 500, 11);
}

#[test]
fn solves_3x3x3() {
    solves(3, 100, 23);
}

#[test]
fn solves_4x4x4() {
    solves(4, 100, 80);
}

#[test]
fn solves_5x5x5() {
    solves(5, 40, 115);
}

#[test]
fn solved_cubes_need_no_turns() {
    for n in SUPPORTED_SIZES {
        for turn in ["", "x", "y'"] {
            let mut cube = Cube::solved(n);
            cube.apply_str(turn).unwrap();
            assert!(solve(&cube).unwrap().moves().is_empty());
        }
    }
}

#[test]
fn undoes_short_scrambles_briefly() {
    for n in [2, 3] {
        let mut cube = Cube::solved(n);
        cube.apply_str("R U2 F'").unwrap();
        assert_eq!(solve(&cube).unwrap().moves().len(), 3);
    }
}

/// Positions that defeat a plain 3x3x3 finish.
#[test]
fn handles_parity() {
    for (n, moves) in [
        // One flipped edge.
        (
            4,
            "Rw U2 x Rw U2 Rw U2 Rw' U2 Lw U2 Rw' U2 Rw U2 Rw' U2 Rw'",
        ),
        // Two swapped edges.
        (4, "2R2 U2 2R2 Uw2 2R2 Uw2"),
        (
            5,
            "Rw U2 x Rw U2 Rw U2 Rw' U2 Lw U2 Rw' U2 Rw U2 Rw' U2 Rw'",
        ),
        // A single inner slice turn.
        (4, "2R"),
        (5, "2R M'"),
        (5, "M E S"),
    ] {
        let mut cube = Cube::solved(n);
        cube.apply_str(moves).unwrap();
        assert!(!cube.is_solved());
        let solution = solve(&cube).unwrap_or_else(|e| panic!("{n}, {moves}: {e}"));
        cube.apply_all(&solution.moves());
        assert!(cube.is_solved());
    }
}

#[test]
fn refuses_what_it_cannot_solve() {
    let mut stickers = Cube::solved(4).stickers().to_vec();
    stickers[0] = BLANK;
    let cube = Cube::from_stickers(4, stickers).unwrap();
    assert!(matches!(solve(&cube), Err(SolveError::Invalid(_))));
    assert_eq!(solve(&Cube::solved(6)), Err(SolveError::UnsupportedSize(6)));
}
