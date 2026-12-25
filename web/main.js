import init, * as cubes from "./pkg/rubiks_wasm.js";
import { BLANK, COLOURS, CubeView } from "./cube-view.js";

const COLOUR_NAMES = ["White", "Red", "Green", "Yellow", "Orange", "Blue", "Blank"];
const FACE_NAMES = ["Top", "Right", "Front", "Bottom", "Left", "Back"];
/** Row and column of each face in the unfolded net. */
const NET = [[0, 1], [1, 2], [1, 1], [2, 1], [1, 0], [1, 3]];
const TURN_MS = 420;
const SAVE_KEY = "cube-solver";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Make an element with properties, attributes (as `attrs`) and children. */
function make(tag, { attrs = {}, ...properties } = {}, ...children) {
  const element = Object.assign(document.createElement(tag), properties);
  for (const [name, value] of Object.entries(attrs)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

/** A row of choices where one is always picked, for `options` of [value, label]. */
function segments(name, options, chosen, onPick) {
  return options.map(([value, label]) => {
    const input = make("input", { type: "radio", name, value, checked: value === chosen });
    input.onchange = () => onPick(value, input);
    return make("label", {}, input, make("span", { textContent: label }));
  });
}

let size = 3;
let stickers; // what has been set up
let brush = 0;
let layer = 1; // what the turn buttons turn: a layer counted from the outside, or 0 for all
let netButtons = []; // by sticker
let solution = null; // { moves, states, chips, position }
let view = null;

// ---------------------------------------------------------------------------
// Showing the cube. Anything that changes what is shown bumps `showing`, which
// stops whatever animation was running.

let showing = 0;

function show(state, marked = []) {
  showing++;
  view?.setStickers(state, marked);
}

/** Animate moves through the given states. Resolves to false if interrupted. */
async function animate(moves, states, milliseconds) {
  const mine = ++showing;
  for (const [i, move] of moves.entries()) {
    if (view && !calm.matches) await view.turn(move, milliseconds);
    if (mine !== showing) return false;
    view?.setStickers(states[i]);
  }
  return true;
}

/** The cube after each of some moves. */
function statesAfter(start, moves) {
  let state = start;
  return moves.map((move) => (state = cubes.apply(size, state, move.notation)));
}

// ---------------------------------------------------------------------------
// Setting up

/** Show a message, either under the Solve button or under the turn buttons. */
function say(message, { alarm = false, at = "status" } = {}) {
  for (const id of ["status", "turn-status"]) {
    $(id).textContent = id === at ? message : "";
    $(id).classList.toggle("alarm", alarm);
  }
}

function setStickers(next, { marked = [], animated = false } = {}) {
  stickers = next;
  if (!animated) show(stickers, marked);
  refreshNet(marked);
  refreshPalette();
  $("cube-text").value = cubes.formatCube(size, stickers);
  try {
    localStorage.setItem(SAVE_KEY, JSON.stringify({ size, stickers: [...stickers] }));
  } catch {
    // Private browsing; the cube just won't be remembered.
  }
}

function paint(sticker) {
  if (solution || stickers[sticker] === brush) return;
  const next = stickers.slice();
  next[sticker] = brush;
  setStickers(next);
  say("");
}

function chooseBrush(colour, focus = false) {
  brush = colour;
  refreshPalette();
  if (focus) $("palette").children[colour].focus();
}

function buildPalette() {
  $("palette").replaceChildren(
    ...COLOUR_NAMES.map((name, colour) => {
      const swatch = make(
        "button",
        {
          type: "button",
          className: colour === BLANK ? "swatch blank" : "swatch",
          title: colour === BLANK ? "Blank (0)" : `${name} (${colour + 1})`,
          onclick: () => chooseBrush(colour),
          attrs: { role: "radio" },
        },
        make("i"),
        make("span"),
      );
      swatch.style.setProperty("--paint", COLOURS[colour]);
      return swatch;
    }),
  );
}

function refreshPalette() {
  const counts = new Array(7).fill(0);
  for (const colour of stickers) counts[colour]++;
  [...$("palette").children].forEach((swatch, colour) => {
    const left = size * size - counts[colour];
    const text = colour === BLANK ? "erase" : left > 0 ? `${left} left` : left < 0 ? `${-left} over` : "✓";
    swatch.lastChild.textContent = text;
    swatch.classList.toggle("over", colour !== BLANK && left < 0);
    swatch.setAttribute("aria-label", `${COLOUR_NAMES[colour]}, ${text === "✓" ? "all placed" : text}`);
    swatch.setAttribute("aria-checked", colour === brush);
    swatch.tabIndex = colour === brush ? 0 : -1;
  });
}

function buildNet() {
  netButtons = [];
  const faces = NET.map(([row, column], face) => {
    const buttons = Array.from({ length: size * size }, (_, i) => {
      const button = make("button", { type: "button", tabIndex: -1 });
      button.dataset.sticker = face * size * size + i;
      netButtons.push(button);
      return button;
    });
    const element = make("div", { className: "face", attrs: { role: "group", "aria-label": FACE_NAMES[face] } }, ...buttons);
    element.style.setProperty("--size", size);
    element.style.gridArea = `${row + 1} / ${column + 1}`;
    return element;
  });
  // The corners of the net are free, so use two of them to say which face is which.
  const labels = [["1 / 1", "Top →"], ["3 / 1", "Bottom →"]].map(([area, text]) => {
    const label = make("span", { className: "face-name", textContent: text, attrs: { "aria-hidden": true } });
    label.style.gridArea = area;
    return label;
  });
  $("net").replaceChildren(...faces, ...labels);
  netButtons[2 * size * size].tabIndex = 0;
}

function refreshNet(marked) {
  const problem = new Set(marked);
  netButtons.forEach((button, i) => {
    const colour = stickers[i];
    const where = i % (size * size);
    button.className = `sticker${colour === BLANK ? " blank" : ""}${problem.has(i) ? " marked" : ""}`;
    button.style.setProperty("--paint", COLOURS[colour]);
    button.setAttribute(
      "aria-label",
      `${FACE_NAMES[Math.floor(i / size / size)]} row ${Math.floor(where / size) + 1} column ${(where % size) + 1}: ` +
        COLOUR_NAMES[colour] + (problem.has(i) ? ", check this one" : ""),
    );
  });
}

/** Move the keyboard focus around the net as if it were one big grid. */
function moveInNet(from, [down, right]) {
  const n = size;
  const face = Math.floor(from / (n * n));
  let row = NET[face][0] * n + (Math.floor(from / n) % n);
  let column = NET[face][1] * n + (from % n);
  while (true) {
    row += down;
    column += right;
    if (row < 0 || column < 0 || row >= 3 * n || column >= 4 * n) return;
    const to = NET.findIndex(([r, c]) => r === Math.floor(row / n) && c === Math.floor(column / n));
    if (to < 0) continue;
    netButtons[from].tabIndex = -1;
    const target = netButtons[to * n * n + (row % n) * n + (column % n)];
    target.tabIndex = 0;
    target.focus();
    return;
  }
}

function clearCube() {
  // Fixed centres say which way up the cube is held, so leave those.
  const middle = size % 2 ? (size * size - 1) / 2 : -1;
  setStickers(cubes.solved(size).map((colour, i) => (i % (size * size) === middle ? colour : BLANK)));
  say(size % 2 ? "Hold your cube to match the centres, then fill in the rest." : "Hold your cube any way you like and fill it in.");
}

/** Turn the cube, or some other cube that then takes its place. */
function turnBy(text, start = stickers) {
  const moves = cubes.parseMoves(size, text);
  say("");
  if (!moves.length) return;
  const states = statesAfter(start, moves);
  show(start); // in case the last turn is still going
  setStickers(states.at(-1), { animated: true });
  animate(moves, states, Math.max(35, Math.min(200, 1500 / moves.length)));
}

function randomise() {
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  // Start from a solved cube, so the result can be solved whatever was there before.
  turnBy(cubes.scramble(size, seed), cubes.solved(size));
}

function loadText(text) {
  const next = cubes.parseCube(text);
  const n = Math.sqrt(next.length / 6);
  if (n === size) {
    setStickers(next);
  } else {
    document.querySelector(`#sizes [value="${n}"]`).checked = true;
    chooseSize(n, next);
  }
  say(`Loaded a ${n}×${n} cube.`);
}

function buildLayers() {
  const middle = (size + 1) / 2;
  const names = ["", "Outer", "2nd", "3rd"];
  const options = [];
  for (let i = 1; i <= middle; i++) options.push([i, i > 1 && i === middle ? "Middle" : (names[i] ?? `${i}th`)]);
  layer = 1;
  $("layers").replaceChildren(
    $("layers").querySelector("legend"),
    ...segments("layer", [...options, [0, "Whole cube"]], layer, (next) => {
      layer = next;
      buildPad();
    }),
  );
  buildPad();
}

/** A column for each face, with a button for each way to turn it. */
function buildPad() {
  $("pad").replaceChildren(
    ...FACE_NAMES.flatMap((name, face) => {
      const letter = "URFDLB"[face];
      const text = layer ? `${layer}${letter}` : `${size}${letter}w`;
      const buttons = [["", "↻"], ["'", "↺"]].map(([way, arrow]) => {
        const [move] = cubes.parseMoves(size, text + way);
        const button = make(
          "button",
          { type: "button", title: move.description, attrs: { "aria-label": move.description } },
          pretty(move),
          make("span", { textContent: arrow }),
        );
        button.onclick = () => turnBy(move.notation);
        return button;
      });
      return [make("span", { className: "pad-name", textContent: name, attrs: { "aria-hidden": true } }), ...buttons];
    }),
  );
}

function chooseSize(next, saved) {
  size = next;
  view?.setLayout(size, cubes.layout(size));
  buildNet();
  buildLayers();
  $("cube-text").rows = Math.ceil((6 * size * size) / 32);
  setStickers(saved ?? cubes.solved(size));
  say("");
  worker.postMessage({ size });
}

// ---------------------------------------------------------------------------
// Solving

const worker = new Worker(new URL("./solver-worker.js", import.meta.url), { type: "module" });
let request = 0;

function solve() {
  const id = ++request;
  $("solve").disabled = true;
  $("solve").textContent = "Solving…";
  say("");
  worker.postMessage({ id, size, stickers });
  const [asked, askedSize] = [stickers, size];
  worker.onmessage = ({ data }) => {
    if (data.id !== request) return;
    readyToSolve();
    // Ignore the answer if the cube was changed in the meantime.
    if (stickers !== asked || size !== askedSize) return;
    if (data.problem) {
      setStickers(stickers, { marked: data.problem.stickers });
      say(data.problem.message, { alarm: true });
    } else if (!data.solution.stages.length) {
      say("This cube is already solved.");
    } else {
      openSolution(data.solution);
    }
  };
  worker.onerror = () => {
    readyToSolve();
    say("The solver could not start. Try reloading the page.", { alarm: true });
  };
}

function readyToSolve() {
  $("solve").disabled = false;
  $("solve").textContent = "Solve";
}

function openSolution({ stages }) {
  const moves = stages.flatMap((stage) => stage.moves);
  solution = { moves, states: [stickers, ...statesAfter(stickers, moves)], chips: [], position: 0 };

  $("stages").replaceChildren(
    ...stages.map((stage) => {
      const list = make("ol");
      for (const move of stage.moves) {
        const at = solution.chips.length;
        const chip = make("button", { type: "button", textContent: pretty(move), title: move.description });
        chip.onclick = () => goTo(at);
        solution.chips.push(chip);
        list.append(make("li", {}, chip));
      }
      const count = make("span", { textContent: stage.moves.length });
      return make("section", {}, make("h3", {}, stages.length > 1 ? stage.name : "All turns", count), list);
    }),
  );
  $("solution-title").textContent = `${moves.length} ${moves.length === 1 ? "turn" : "turns"} to solve`;
  const middle = (face) => COLOUR_NAMES[stickers[face * size * size + (size * size - 1) / 2]].toLowerCase();
  $("hold").textContent =
    (size % 2
      ? `Hold the cube with the ${middle(0)} centre on top and the ${middle(2)} centre facing you.`
      : "Hold the cube the way you set it up, with the same side on top and facing you.") +
    " Keep it that way up. Clockwise is as seen when looking at the side you turn.";
  $("scrub").max = moves.length;
  $("setup").hidden = $("turns").hidden = true;
  $("solution").hidden = false;
  $("hint").textContent = "Drag to look around.";
  $("solution-title").focus();
  $("stages").scrollTop = 0;
  goTo(0);
}

function closeSolution() {
  solution = null;
  $("setup").hidden = $("turns").hidden = false;
  $("solution").hidden = true;
  $("hint").textContent = "Drag to look around, tap to paint.";
  $("play").textContent = "Play";
  show(stickers);
  $("solve").focus();
}

const pretty = (move) => move.notation.replace("'", "′");

function refreshStep() {
  const { moves, chips, position } = solution;
  const move = moves[position];
  $("step-move").textContent = move ? pretty(move) : "✓";
  $("step-words").textContent = move ? move.description : "Solved!";
  $("scrub").value = position;
  $("scrub").setAttribute("aria-valuetext", `${position} of ${moves.length} turns done`);
  chips.forEach((chip, i) => {
    chip.classList.toggle("done", i < position);
    chip.toggleAttribute("aria-current", i === position);
  });
  const list = $("stages");
  const chip = chips[position];
  // Keep the current turn in sight without scrolling the page itself.
  if (chip && list.scrollHeight > list.clientHeight) {
    const [inner, outer] = [chip.getBoundingClientRect(), list.getBoundingClientRect()];
    if (inner.bottom > outer.bottom || inner.top < outer.top) list.scrollTop += inner.top - outer.top - 40;
  }
  $("first").disabled = $("back").disabled = position === 0;
  $("next").disabled = $("last").disabled = position === moves.length;
}

function goTo(position) {
  $("play").textContent = "Play";
  solution.position = position;
  show(solution.states[position]);
  refreshStep();
}

/** Make one turn, forwards or backwards. Resolves to false if interrupted. */
async function step(direction, duration) {
  const { moves, states, position } = solution;
  const target = position + direction;
  if (target < 0 || target > moves.length) return false;
  const move = moves[Math.min(position, target)];
  const turn = direction > 0 ? move : { ...move, quarterTurns: -move.quarterTurns };
  show(states[position]); // in case the last turn is still going
  solution.position = target;
  refreshStep();
  return animate([turn], [states[target]], duration);
}

const stepTime = () => TURN_MS / Number($("speed").value);

function stepBy(direction) {
  $("play").textContent = "Play";
  step(direction, Math.min(stepTime(), TURN_MS));
}

async function play() {
  if ($("play").textContent === "Pause") {
    $("play").textContent = "Play";
    // Let the current turn finish; the loop below then stops.
    return;
  }
  if (solution.position === solution.moves.length) goTo(0);
  $("play").textContent = "Pause";
  const mine = solution;
  const playing = () => solution === mine && $("play").textContent === "Pause";
  while (playing() && mine.position < mine.moves.length) {
    // A half turn takes a little longer, and there is a beat between turns.
    const slow = Math.abs(mine.moves[mine.position].quarterTurns) === 2 ? 1.4 : 1;
    if (!(await step(1, stepTime() * slow))) return;
    await new Promise((resolve) => setTimeout(resolve, stepTime() * (calm.matches ? 1.5 : 0.4)));
  }
  if (playing()) $("play").textContent = "Play";
}

// ---------------------------------------------------------------------------
// Wiring

const ARROWS = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };

function listen() {
  $("clear").onclick = clearCube;
  $("reset").onclick = () => {
    setStickers(cubes.solved(size));
    say("");
  };
  $("randomise").onclick = randomise;
  $("moves-form").onsubmit = (event) => {
    event.preventDefault();
    try {
      turnBy($("moves").value);
      $("moves").select();
    } catch (problem) {
      say(problem.message, { alarm: true, at: "turn-status" });
    }
  };
  $("text-form").onsubmit = (event) => {
    event.preventDefault();
    try {
      loadText($("cube-text").value);
    } catch (problem) {
      say(problem.message, { alarm: true });
    }
  };
  $("cube-text").onkeydown = (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    $("text-form").requestSubmit();
  };
  // Pasting over the whole text, or copying it, is the usual thing to do.
  $("cube-text").onfocus = () => setTimeout(() => $("cube-text").select());
  $("solve").onclick = solve;
  $("edit").onclick = closeSolution;
  $("recentre").onclick = () => view?.resetAngle();
  $("first").onclick = () => goTo(0);
  $("last").onclick = () => goTo(solution.moves.length);
  $("back").onclick = () => stepBy(-1);
  $("next").onclick = () => stepBy(1);
  $("play").onclick = play;
  $("scrub").oninput = () => goTo(Number($("scrub").value));

  // Painting in the net: press and drag across as many stickers as you like.
  const net = $("net");
  let painting = false;
  const paintAt = ({ clientX, clientY }) => {
    const target = document.elementFromPoint(clientX, clientY)?.closest("#net [data-sticker]");
    if (target) paint(Number(target.dataset.sticker));
  };
  net.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    painting = true;
    paintAt(event);
  });
  addEventListener("pointermove", (event) => painting && paintAt(event));
  addEventListener("pointerup", () => (painting = false));
  addEventListener("pointercancel", () => (painting = false));
  // Clicks from the keyboard or a screen reader have no pointer events.
  net.addEventListener("click", (event) => {
    const target = event.target.closest("[data-sticker]");
    if (target) paint(Number(target.dataset.sticker));
  });
  net.addEventListener("keydown", (event) => {
    const target = event.target.closest("[data-sticker]");
    if (!target || !ARROWS[event.key]) return;
    event.preventDefault();
    moveInNet(Number(target.dataset.sticker), ARROWS[event.key]);
  });
  $("palette").addEventListener("keydown", (event) => {
    if (!ARROWS[event.key]) return;
    event.preventDefault();
    const [down, right] = ARROWS[event.key];
    chooseBrush((brush + down + right + 7) % 7, true);
  });

  addEventListener("keydown", (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.target.matches("input, select, textarea")) return;
    if (!solution && /^[0-6]$/.test(event.key)) {
      chooseBrush(event.key === "0" ? BLANK : Number(event.key) - 1);
    } else if (solution && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      event.preventDefault();
      stepBy(event.key === "ArrowRight" ? 1 : -1);
    } else if (solution && event.key === " " && !event.target.matches("button")) {
      event.preventDefault();
      play();
    }
  });
}

/** The cube from last time, if there is one and it still makes sense. */
function recall(sizes) {
  try {
    const saved = JSON.parse(localStorage.getItem(SAVE_KEY));
    const ok =
      sizes.includes(saved.size) &&
      saved.stickers.length === 6 * saved.size ** 2 &&
      saved.stickers.every((colour) => Number.isInteger(colour) && colour >= 0 && colour <= BLANK);
    if (ok) return { size: saved.size, stickers: Uint8Array.from(saved.stickers) };
  } catch {
    // Nothing saved, or not something we wrote.
  }
  return { size: 3 };
}

async function start() {
  await init();
  const sizes = [...cubes.supportedSizes()];
  try {
    view = new CubeView($("view"), paint);
  } catch (error) {
    // The net still works without the 3D view.
    $("hint").textContent = error.message;
  }
  const saved = recall(sizes);
  const options = sizes.map((n) => [n, `${n}×${n}`]);
  $("sizes").append(
    ...segments("size", options, saved.size, (n, input) => {
      if (solution) closeSolution();
      input.focus();
      chooseSize(n);
    }),
  );
  buildPalette();
  listen();
  chooseSize(saved.size, saved.stickers);
  readyToSolve();
}

start().catch((error) => {
  console.error(error);
  say("Something went wrong while loading. Try reloading the page.", { alarm: true });
});
