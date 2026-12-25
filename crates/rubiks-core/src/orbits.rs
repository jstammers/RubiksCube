//! Groups of interchangeable pieces on big cubes.
//!
//! A piece can only ever reach positions in its own orbit, so orbits are what both
//! validation and the reduction solver work with. Positions within a centre orbit
//! are sorted by face in the order U D F B R L, four per face.

use crate::geometry::{facelet_index, facelet_position, turn_permutation, Face, FACES};

pub(crate) const CENTRE_FACE_ORDER: [Face; 6] =
    [Face::U, Face::D, Face::F, Face::B, Face::R, Face::L];

/// One of the 24 places a wing (a non-middle edge piece) can be.
///
/// A wing cannot be flipped in place, so each has one well defined "primary"
/// sticker that always lands on a primary spot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WingSpot {
    pub primary: usize,
    pub secondary: usize,
}

pub(crate) struct Orbits {
    pub centres: Vec<[usize; 24]>,
    pub wings: Vec<[WingSpot; 24]>,
}

/// The other sticker of the edge piece that sticker `index` belongs to.
fn other_sticker(n: usize, index: usize) -> Option<usize> {
    let m = n as i32 - 1;
    let (face, pos) = facelet_position(n, index);
    FACES
        .into_iter()
        .filter(|f| f.axis() != face.axis())
        .find(|f| pos[f.axis() as usize] == if f.is_positive() { m } else { -m })
        .map(|other| facelet_index(n, other, pos))
}

impl Orbits {
    pub fn new(n: usize) -> Orbits {
        let m = n as i32 - 1;
        // Single layer quarter turns, leaving out the middle layer of odd cubes so
        // that the fixed centres stay fixed.
        let turns: Vec<Vec<u16>> = FACES
            .into_iter()
            .flat_map(|f| (1..=n as u8 / 2).map(move |l| turn_permutation(n, f, l, l, 1)))
            .collect();

        let mut seen = vec![false; 6 * n * n];
        let mut orbits = Orbits {
            centres: Vec::new(),
            wings: Vec::new(),
        };
        for start in 0..6 * n * n {
            if seen[start] {
                continue;
            }
            let mut members = vec![start];
            seen[start] = true;
            let mut next = 0;
            while next < members.len() {
                for perm in &turns {
                    let to = perm[members[next]] as usize;
                    if !seen[to] {
                        seen[to] = true;
                        members.push(to);
                    }
                }
                next += 1;
            }

            let (_, pos) = facelet_position(n, start);
            let on_rim = (0..3).filter(|&a| pos[a].abs() == m).count();
            let is_middle_edge = on_rim == 2 && pos.contains(&0);
            match (on_rim, members.len()) {
                (1, 24) => {
                    members.sort_by_key(|&i| {
                        let f = FACES[i / (n * n)];
                        (CENTRE_FACE_ORDER.iter().position(|&g| g == f), i)
                    });
                    orbits.centres.push(members.try_into().unwrap());
                }
                // Each wing orbit shows up twice, once per sticker; keep the first.
                (2, 24) if !is_middle_edge => {
                    let spots: Vec<WingSpot> = members
                        .iter()
                        .map(|&i| WingSpot {
                            primary: i,
                            secondary: other_sticker(n, i).unwrap(),
                        })
                        .collect();
                    for spot in &spots {
                        seen[spot.secondary] = true;
                    }
                    orbits.wings.push(spots.try_into().unwrap());
                }
                _ => {}
            }
        }
        orbits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orbit_counts() {
        for (n, centres, wings) in [
            (2, 0, 0),
            (3, 0, 0),
            (4, 1, 1),
            (5, 2, 1),
            (6, 4, 2),
            (7, 6, 2),
        ] {
            let orbits = Orbits::new(n);
            assert_eq!(
                (orbits.centres.len(), orbits.wings.len()),
                (centres, wings),
                "n = {n}"
            );
            for orbit in &orbits.centres {
                for (i, &sticker) in orbit.iter().enumerate() {
                    assert_eq!(sticker / (n * n), CENTRE_FACE_ORDER[i / 4] as usize);
                }
            }
        }
    }
}
