//! Moves and move notation (WCA notation plus `2R` style inner slices).

use crate::geometry::{Axis, Face};
use std::fmt;

/// A turn of one or more adjacent layers.
///
/// Layers are counted inwards from `face`, which is layer 1. Turning all `n` layers
/// is a rotation of the whole cube.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Move {
    pub face: Face,
    pub lo: u8,
    pub hi: u8,
    /// Clockwise quarter turns as seen looking at `face`: 1, 2 or 3.
    pub turns: u8,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError {
    pub token: String,
    pub reason: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "\u{201c}{}\u{201d}: {}", self.token, self.reason)
    }
}

impl std::error::Error for ParseError {}

impl Move {
    /// A turn of just the outer layer.
    pub fn outer(face: Face, turns: u8) -> Move {
        Move {
            face,
            lo: 1,
            hi: 1,
            turns,
        }
    }

    /// A turn of the outer `width` layers together.
    pub fn wide(face: Face, width: u8, turns: u8) -> Move {
        Move {
            face,
            lo: 1,
            hi: width,
            turns,
        }
    }

    pub fn inverse(self) -> Move {
        Move {
            turns: 4 - self.turns,
            ..self
        }
    }

    pub fn is_rotation(self, n: usize) -> bool {
        self.lo == 1 && self.hi as usize == n
    }

    /// The middle layer of an odd cube.
    fn is_middle(self, n: usize) -> bool {
        n % 2 == 1 && self.lo == self.hi && self.lo as usize == n / 2 + 1
    }

    pub fn notation(self, n: usize) -> String {
        let Move {
            face,
            lo,
            hi,
            turns,
        } = self;
        // M, E and S follow L, D and F; x, y and z follow R, U and F.
        let (name, reference) = match (self.is_rotation(n), self.is_middle(n), face.axis()) {
            (true, _, Axis::X) => ("x".into(), Face::R),
            (true, _, Axis::Y) => ("y".into(), Face::U),
            (true, _, Axis::Z) => ("z".into(), Face::F),
            (_, true, Axis::X) => ("M".into(), Face::L),
            (_, true, Axis::Y) => ("E".into(), Face::D),
            (_, true, Axis::Z) => ("S".into(), Face::F),
            _ => {
                let letter = face.letter();
                let name = match (lo, hi) {
                    (1, 1) => format!("{letter}"),
                    (1, 2) => format!("{letter}w"),
                    (1, _) => format!("{hi}{letter}w"),
                    _ if lo == hi => format!("{lo}{letter}"),
                    _ => format!("{lo}-{hi}{letter}w"),
                };
                (name, face)
            }
        };
        let turns = if reference == face { turns } else { 4 - turns };
        name + ["", "2", "'"][turns as usize - 1]
    }

    /// The move in words, for people who do not read cube notation. Clockwise is as seen
    /// when looking at the side that is named.
    pub fn describe(self, n: usize) -> String {
        let side = match self.face {
            Face::U => "top",
            Face::R => "right",
            Face::F => "front",
            Face::D => "bottom",
            Face::L => "left",
            Face::B => "back",
        };
        let what = if self.is_rotation(n) {
            format!("whole cube, from the {side}")
        } else if self.is_middle(n) {
            format!("middle layer, from the {side}")
        } else {
            match (self.lo, self.hi) {
                (1, 1) => format!("{side} layer"),
                (1, hi) => format!("{side} {hi} layers"),
                (lo, hi) if lo == hi => format!("layer {lo} from the {side}"),
                (lo, hi) => format!("layers {lo} to {hi} from the {side}"),
            }
        };
        let how = ["clockwise", "half turn", "anticlockwise"][self.turns as usize - 1];
        format!("{}{}, {how}", what[..1].to_uppercase(), &what[1..])
    }
}

pub fn format_moves(n: usize, moves: &[Move]) -> String {
    moves
        .iter()
        .map(|m| m.notation(n))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Parse a whitespace separated sequence of moves for an NxN cube.
///
/// Accepts outer turns (`R`, `U2`, `F'`), wide turns (`Rw`, `3Rw`, or lower case
/// `r`), single inner slices (`2R`), `M`/`E`/`S` on odd cubes and the rotations
/// `x`/`y`/`z`.
pub fn parse_moves(n: usize, text: &str) -> Result<Vec<Move>, ParseError> {
    text.split(|c: char| c.is_whitespace() || "(),".contains(c))
        .filter(|token| !token.is_empty())
        .map(|token| {
            parse_move(n, token).map_err(|reason| ParseError {
                token: token.to_string(),
                reason,
            })
        })
        .collect()
}

fn parse_move(n: usize, token: &str) -> Result<Move, String> {
    let mut rest = token;
    let first = take_number(&mut rest)?;
    let range_end = match rest.strip_prefix('-') {
        Some(tail) if first.is_some() => {
            rest = tail;
            Some(take_number(&mut rest)?.ok_or("expected a layer number after \u{201c}-\u{201d}")?)
        }
        _ => None,
    };

    let mut chars = rest.chars();
    let letter = chars.next().ok_or("expected a move letter")?;
    rest = chars.as_str();
    let size = n as u8;
    let (face, lo, hi) = match letter {
        'x' | 'y' | 'z' | 'M' | 'E' | 'S' => {
            if first.is_some() {
                return Err(format!("{letter} does not take a layer number"));
            }
            let face = match letter {
                'x' => Face::R,
                'y' => Face::U,
                'M' => Face::L,
                'E' => Face::D,
                _ => Face::F,
            };
            if letter.is_ascii_lowercase() {
                (face, 1, size)
            } else if n % 2 == 1 {
                (face, size / 2 + 1, size / 2 + 1)
            } else {
                return Err(format!("a {n}x{n}x{n} cube has no middle layer"));
            }
        }
        _ => {
            let face = match letter.to_ascii_uppercase() {
                'U' => Face::U,
                'R' => Face::R,
                'F' => Face::F,
                'D' => Face::D,
                'L' => Face::L,
                'B' => Face::B,
                _ => return Err("not a move I recognise".into()),
            };
            let mut wide = letter.is_ascii_lowercase();
            if let Some(tail) = rest.strip_prefix('w') {
                wide = true;
                rest = tail;
            }
            match (first, range_end, wide) {
                (Some(lo), Some(hi), _) => (face, lo, hi),
                (Some(width), None, true) => (face, 1, width),
                (Some(layer), None, false) => (face, layer, layer),
                (None, _, true) => (face, 1, 2),
                (None, _, false) => (face, 1, 1),
            }
        }
    };
    if lo < 1 || lo > hi || hi > size {
        return Err(format!("a {n}x{n}x{n} cube has no such layer"));
    }

    let turns = match rest {
        "" => 1,
        "2" | "2'" | "2\u{2019}" | "2\u{2032}" => 2,
        "'" | "\u{2019}" | "\u{2032}" | "3" => 3,
        _ => return Err(format!("unexpected \u{201c}{rest}\u{201d}")),
    };
    Ok(Move {
        face,
        lo,
        hi,
        turns,
    })
}

fn take_number(rest: &mut &str) -> Result<Option<u8>, String> {
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    let (digits, tail) = rest.split_at(end);
    if digits.is_empty() {
        return Ok(None);
    }
    *rest = tail;
    digits
        .parse()
        .map(Some)
        .map_err(|_| "layer number is too big".into())
}

/// Append a move, merging it with an earlier turn of the same layers when only turns
/// about the same axis (which commute) lie in between. `tag` is carried along
/// untouched; a merged move keeps the tag of the earlier one.
pub(crate) fn push_simplified<T>(out: &mut Vec<(T, Move)>, tag: T, mv: Move) {
    for i in (0..out.len()).rev() {
        let earlier = out[i].1;
        if earlier.face.axis() != mv.face.axis() {
            break;
        }
        if (earlier.face, earlier.lo, earlier.hi) == (mv.face, mv.lo, mv.hi) {
            match (earlier.turns + mv.turns) % 4 {
                0 => {
                    out.remove(i);
                }
                turns => out[i].1.turns = turns,
            }
            return;
        }
    }
    out.push((tag, mv));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notation_round_trips_for_every_move() {
        for n in 2..=7usize {
            for face in crate::geometry::FACES {
                for lo in 1..=n as u8 {
                    for hi in lo..=n as u8 {
                        for turns in 1..=3 {
                            let mv = Move {
                                face,
                                lo,
                                hi,
                                turns,
                            };
                            let text = mv.notation(n);
                            let parsed = parse_moves(n, &text).unwrap();
                            // `M` and friends may be spelled from the opposite face,
                            // so compare what the moves do.
                            let perm = |m: Move| {
                                crate::geometry::turn_permutation(n, m.face, m.lo, m.hi, m.turns)
                            };
                            assert_eq!(perm(parsed[0]), perm(mv), "{n}: {text}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn accepts_common_spellings() {
        let parse = |s| parse_moves(5, s).unwrap();
        assert_eq!(parse("r"), parse("Rw"));
        assert_eq!(parse("R2'"), parse("R2"));
        assert_eq!(parse("U\u{2019} (R)"), parse("U' R"));
    }

    #[test]
    fn rejects_nonsense() {
        for (n, text) in [
            (3, "Q"),
            (3, "R4"),
            (4, "M"),
            (3, "4R"),
            (3, "0R"),
            (3, "2x"),
            (3, "999R"),
            (3, "3"),
        ] {
            assert!(parse_moves(n, text).is_err(), "{text} on {n}");
        }
    }

    #[test]
    fn describes_moves() {
        let words = |n, s| parse_moves(n, s).unwrap()[0].describe(n);
        assert_eq!(words(3, "R'"), "Right layer, anticlockwise");
        assert_eq!(words(5, "Uw2"), "Top 2 layers, half turn");
        assert_eq!(words(4, "2B"), "Layer 2 from the back, clockwise");
        assert_eq!(words(3, "y"), "Whole cube, from the top, clockwise");
    }

    #[test]
    fn merges_commuting_turns() {
        let mut out = Vec::new();
        for mv in parse_moves(4, "R L R' U U Uw' D U2 F").unwrap() {
            push_simplified(&mut out, (), mv);
        }
        let moves: Vec<Move> = out.into_iter().map(|(_, m)| m).collect();
        assert_eq!(format_moves(4, &moves), "L Uw' D F");
    }
}
