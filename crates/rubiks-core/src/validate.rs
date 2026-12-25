//! Working out whether a painted cube is a real one, and if not, why not.

use crate::cube::{orientations, Cube, BLANK};
use crate::cubie::{identify_corner, identify_edge, is_odd, Cubies, CORNERS, DBL, EDGES};
use crate::orbits::Orbits;
use std::fmt;

/// Why a cube cannot be solved.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Invalid {
    pub message: String,
    /// Stickers to look at, if the problem is with particular ones.
    pub stickers: Vec<usize>,
}

impl fmt::Display for Invalid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Invalid {}

fn invalid<T>(message: impl Into<String>, stickers: Vec<usize>) -> Result<T, Invalid> {
    Err(Invalid {
        message: message.into(),
        stickers,
    })
}

/// Check that a cube can be reached by turning a solved one.
///
/// The cube may be held in any orientation, but its colours must follow the standard
/// scheme (colour `c` opposite colour `c + 3`, with U R F clockwise around a corner).
pub fn validate(cube: &Cube) -> Result<(), Invalid> {
    standard_colours(cube).map(|_| ())
}

/// Validate, and rename colours so that the cube is in the standard orientation:
/// fixed centres on their own faces for odd cubes, and the DBL corner at home for
/// even ones. The same turns solve both cubes.
pub(crate) fn standard_colours(cube: &Cube) -> Result<Cube, Invalid> {
    check_counts(cube)?;
    let n = cube.size();
    let small = cube.as_3x3();
    let s = small.stickers();
    // Where the stickers of the 3x3x3 view are on the real cube.
    let real = |i: usize| {
        let pick = [0, n / 2, n - 1];
        (i / 9) * n * n + pick[(i / 3) % 3] * n + pick[i % 3]
    };

    let seen_as = if n % 2 == 1 {
        let centres: [u8; 6] = std::array::from_fn(|f| s[f * 9 + 4]);
        match orientations().into_iter().find(|o| *o == centres) {
            Some(o) => o,
            None => {
                return invalid(
                    "The centre stickers don't match a standard cube. White should be \
                     opposite yellow, red opposite orange and green opposite blue, with \
                     red to the right of green when white is on top.",
                    (0..6).map(|f| real(f * 9 + 4)).collect(),
                )
            }
        }
    } else {
        let spots = CORNERS[DBL];
        let found = orientations()
            .into_iter()
            .find(|o| spots.iter().all(|&x| s[x] == o[x / 9]));
        match found {
            Some(o) => o,
            None => return bad_corner(spots.map(real)),
        }
    };
    let mut rename = [BLANK; 6];
    for (face, &colour) in seen_as.iter().enumerate() {
        rename[colour as usize] = face as u8;
    }
    let cube = cube.recoloured(&rename);
    let small = small.recoloured(&rename);
    let s = small.stickers();

    let mut cubies = Cubies::SOLVED;
    let mut corner_at = [None; 8];
    for (i, spots) in CORNERS.iter().enumerate() {
        let Some((piece, twist)) = identify_corner(spots.map(|x| s[x])) else {
            return bad_corner(spots.map(real));
        };
        if let Some(other) = corner_at[piece as usize].replace(i) {
            let stickers = CORNERS[other]
                .iter()
                .chain(spots)
                .map(|&x| real(x))
                .collect();
            return invalid("These two corners are the same piece.", stickers);
        }
        (cubies.cp[i], cubies.co[i]) = (piece, twist);
    }

    if n >= 4 {
        check_big_cube_pieces(&cube)?;
    }

    if n % 2 == 1 {
        let mut edge_at = [None; 12];
        for (i, spots) in EDGES.iter().enumerate() {
            let Some((piece, flip)) = identify_edge(spots.map(|x| s[x])) else {
                return invalid(
                    "No edge piece has these two colours together.",
                    spots.iter().map(|&x| real(x)).collect(),
                );
            };
            if let Some(other) = edge_at[piece as usize].replace(i) {
                let stickers = EDGES[other].iter().chain(spots).map(|&x| real(x)).collect();
                return invalid("These two edges are the same piece.", stickers);
            }
            (cubies.ep[i], cubies.eo[i]) = (piece, flip);
        }
    }

    if cubies.co.iter().sum::<u8>() % 3 != 0 {
        return invalid(
            "Every piece is real, but one corner is twisted in place. Check the corners, \
             or twist one on the real cube.",
            vec![],
        );
    }
    if n % 2 == 1 {
        if cubies.eo.iter().sum::<u8>() % 2 != 0 {
            return invalid(
                "Every piece is real, but one edge is flipped in place. Check the edges, or \
                 flip one on the real cube.",
                vec![],
            );
        }
        if is_odd(&cubies.cp) != is_odd(&cubies.ep) {
            return invalid(
                "Every piece is real, but two of them are swapped. Check for a pair of \
                 corners or edges entered the wrong way round.",
                vec![],
            );
        }
    }
    Ok(cube)
}

fn bad_corner<T>(stickers: [usize; 3]) -> Result<T, Invalid> {
    invalid(
        "No corner piece has these three colours in this order.",
        stickers.to_vec(),
    )
}

fn check_counts(cube: &Cube) -> Result<(), Invalid> {
    let n = cube.size();
    let mut counts = [0; 7];
    for &c in cube.stickers() {
        counts[c as usize] += 1;
    }
    if counts[BLANK as usize] > 0 {
        let blanks = (0..6 * n * n)
            .filter(|&i| cube.stickers()[i] == BLANK)
            .collect();
        let plural = if counts[BLANK as usize] == 1 {
            "sticker has"
        } else {
            "stickers have"
        };
        return invalid(
            format!("{} {plural} no colour yet.", counts[BLANK as usize]),
            blanks,
        );
    }
    const NAMES: [&str; 6] = ["white", "red", "green", "yellow", "orange", "blue"];
    let wrong: Vec<String> = (0..6)
        .filter(|&c| counts[c] != n * n)
        .map(|c| format!("{} {}", counts[c], NAMES[c]))
        .collect();
    if !wrong.is_empty() {
        return invalid(
            format!(
                "There should be {} stickers of each colour, but there are {}.",
                n * n,
                wrong.join(", ")
            ),
            vec![],
        );
    }
    Ok(())
}

/// Check wings and centres. `cube` must already have standard colours.
fn check_big_cube_pieces(cube: &Cube) -> Result<(), Invalid> {
    let face_size = cube.size() * cube.size();
    let s = cube.stickers();
    let orbits = Orbits::new(cube.size());
    for wings in &orbits.wings {
        let mut wing_at = std::collections::HashMap::new();
        for spot in wings {
            let colours = (s[spot.primary], s[spot.secondary]);
            let here = [spot.primary, spot.secondary];
            if colours.0 % 3 == colours.1 % 3 {
                return invalid(
                    "No edge piece has these two colours together.",
                    here.to_vec(),
                );
            }
            if let Some(other) = wing_at.insert(colours, here) {
                return invalid(
                    "These two edge pieces are the same piece. Each colour pair appears once \
                     on each side of an edge.",
                    [other, here].concat(),
                );
            }
        }
    }
    for orbit in &orbits.centres {
        let mut counts = [0; 6];
        for &i in orbit {
            counts[s[i] as usize] += 1;
        }
        if counts != [4; 6] {
            // Only 5x5x5 and up can get here with the right totals per colour.
            let wrong = orbit
                .iter()
                .copied()
                .filter(|&i| counts[s[i] as usize] > 4)
                .collect();
            return invalid(
                "Too many centre pieces of one colour are in this kind of position. Each \
                 colour should have four.",
                wrong,
            );
        }
    }
    debug_assert_eq!(s.len(), 6 * face_size);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scramble;

    fn error(cube: &Cube) -> String {
        validate(cube).unwrap_err().message
    }

    fn swap(cube: &Cube, pairs: &[(usize, usize)]) -> Cube {
        let mut stickers = cube.stickers().to_vec();
        for &(a, b) in pairs {
            stickers.swap(a, b);
        }
        Cube::from_stickers(cube.size(), stickers).unwrap()
    }

    #[test]
    fn scrambled_cubes_are_valid_in_every_orientation() {
        for n in 2..=7 {
            for (seed, turn) in ["", "x", "y'", "z2", "x y"].into_iter().enumerate() {
                let mut cube = Cube::solved(n);
                cube.apply_all(&scramble(n, seed as u64));
                cube.apply_str(turn).unwrap();
                assert_eq!(validate(&cube), Ok(()), "{n} {turn}");
            }
        }
    }

    #[test]
    fn explains_impossible_cubes() {
        let cube = Cube::solved(3);
        // One corner twisted: rotate the three URF stickers.
        assert!(error(&swap(&cube, &[(8, 9), (9, 20)])).contains("twisted"));
        // One edge flipped: swap the two UF stickers.
        assert!(error(&swap(&cube, &[(7, 19)])).contains("flipped"));
        // UF and UR swapped.
        assert!(error(&swap(&cube, &[(7, 5), (19, 10)])).contains("swapped"));
        // Mirrored corner.
        assert!(error(&swap(&cube, &[(8, 9)])).contains("No corner piece"));
        // Centres swapped.
        assert!(error(&swap(&cube, &[(4, 13)])).contains("centre"));

        let mut stickers = cube.stickers().to_vec();
        stickers[3] = 1;
        assert!(
            error(&Cube::from_stickers(3, stickers.clone()).unwrap()).contains("8 white, 10 red")
        );
        stickers[3] = BLANK;
        let err = validate(&Cube::from_stickers(3, stickers).unwrap()).unwrap_err();
        assert_eq!(err.stickers, [3]);
    }

    #[test]
    fn big_cubes_have_no_parity_constraint_but_do_have_pieces() {
        // Swapping two wings of an edge is fine on a 4x4x4...
        let flipped_edge = swap(&Cube::solved(4), &[(13, 33), (14, 34)]);
        assert_eq!(validate(&flipped_edge), Ok(()));
        // ...but flipping a single wing makes a duplicate.
        assert!(error(&swap(&Cube::solved(4), &[(13, 33)])).contains("same piece"));
        // On a 5x5x5 a corner-type centre cannot trade places with an edge-type one.
        assert!(error(&swap(&Cube::solved(5), &[(6, 32)])).contains("centre pieces"));
    }
}
