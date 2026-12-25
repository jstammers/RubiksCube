//! Solve random cubes and report solution lengths and times.
//!
//! cargo run --release --example stats -- <size> [count]

use rubiks_core::{scramble, solve, solver_for, Cube};
use std::time::Instant;

fn main() {
    let mut args = std::env::args()
        .skip(1)
        .map(|a| a.parse::<usize>().expect("numbers only"));
    let n = args.next().unwrap_or(3);
    let count = args.next().unwrap_or(20);

    let start = Instant::now();
    solver_for(n).expect("unsupported size").prepare(n);
    println!("{n}x{n}x{n}: tables built in {:.0?}", start.elapsed());

    let mut lengths = Vec::new();
    let mut times = Vec::new();
    let mut stages: Vec<(&str, usize)> = Vec::new();
    for seed in 0..count as u64 {
        let mut cube = Cube::solved(n);
        cube.apply_all(&scramble(n, seed));
        let start = Instant::now();
        let solution = solve(&cube).expect("scrambles are solvable");
        times.push(start.elapsed());
        lengths.push(solution.moves().len());
        for stage in solution.stages {
            match stages.iter_mut().find(|(name, _)| *name == stage.name) {
                Some((_, total)) => *total += stage.moves.len(),
                None => stages.push((stage.name, stage.moves.len())),
            }
        }
    }
    lengths.sort();
    times.sort();
    let mean = lengths.iter().sum::<usize>() as f64 / count as f64;
    println!(
        "turns: mean {mean:.1}, min {}, max {}",
        lengths[0],
        lengths[count - 1]
    );
    println!(
        "time:  median {:.0?}, max {:.0?}",
        times[count / 2],
        times[count - 1]
    );
    for (name, total) in stages {
        println!("  {name}: {:.1}", total as f64 / count as f64);
    }
}
