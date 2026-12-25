# Cube solver

Paint a scrambled 2×2×2, 3×3×3, 4×4×4 or 5×5×5 Rubik's cube in the browser and step
through the turns that solve it. The solver is written in Rust and runs in the page as
WebAssembly, so the app is a folder of static files with no server behind it.

There are four ways to set up a cube:

- **Paint** stickers on the 3D cube or the flat net.
- **Turn** any layer, or the whole cube, with the buttons or by typing moves such as
  `R U2 Fw' x`.
- **Randomise** it. The result can always be solved.
- **Load** it from text, such as `UUFUUFUUFRRRRRRRRRFFDFFDFFDDDBDDBDDBLLLLLLLLLUBBUBBUBB`
  for a 3×3×3 with the right side turned once. That is one letter per sticker for the top,
  right, front, bottom, left and back faces, each read row by row as in the net. Use face
  letters (`U R F D L B`) or colours (`W R G Y O B`), and a dot for a blank sticker. Spaces
  and line breaks are ignored, and the length says which size it is. The box always shows
  the current cube, so it can be copied too.

| Size | Method | Average turns | Typical time in the browser |
| --- | --- | --- | --- |
| 2×2×2 | Full distance table, always optimal | 7 (never over 11) | instant |
| 3×3×3 | Kociemba's two-phase algorithm | 20 | 25 ms |
| 4×4×4 | Reduction to 3×3×3 | 61 | 70 ms |
| 5×5×5 | Reduction to 3×3×3 | 95 | 0.2 s, occasionally over 1 s |

Averages are over random scrambles. The first solve of each size also builds lookup
tables, which takes up to a second and happens in the background.

## Build and run

You need [rustup](https://rustup.rs) and `wasm-pack` (`cargo install wasm-pack`).

```sh
./scripts/build-web.sh
python3 -m http.server --directory dist
```

Then open <http://localhost:8000>. To run the tests, and to measure the solver:

```sh
cargo test
cargo run --release --example stats -- 5 20   # size, number of cubes
```

## Deploy

Every push to `master` runs the tests, builds the app and publishes it to GitHub Pages
(`.github/workflows/deploy.yml`). This needs Settings → Pages → Source set to "GitHub
Actions" once. The workflow can also be run by hand from the Actions tab.

`dist/` works on any other static host too, at the root of a domain or in a subfolder.

## Layout

- `crates/rubiks-core`: the cube model, notation, validation and solvers. No dependencies.
- `crates/rubiks-wasm`: a thin JavaScript binding.
- `web`: the page. `cube-view.js` draws the cube, `solver-worker.js` runs the solver off
  the main thread, and `main.js` is everything else. There is no bundler.
- `legacy`: the original Python and C++ experiments, kept for reference and not used.

### Supporting another size

Turns are worked out from 3D geometry, so the cube model, notation, validation and page
already handle any size. A new size needs something that implements the `Solver` trait,
added to `SOLVERS` and `SUPPORTED_SIZES` in
[`solver/mod.rs`](crates/rubiks-core/src/solver/mod.rs); the page picks it up from there.
Extending the reduction solver to 6×6×6 means handling two sets of wings and four kinds of
centre piece, where it now assumes one and at most two.
