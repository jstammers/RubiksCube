// Solving can take a second or so, so it happens off the main thread.
import init, { prepare, solve } from "./pkg/rubiks_wasm.js";

const ready = init();

onmessage = async ({ data: { id, size, stickers } }) => {
  try {
    await ready;
    if (!stickers) {
      prepare(size);
      return;
    }
    postMessage({ id, solution: solve(size, stickers) });
  } catch (error) {
    // The bindings throw plain objects for problems with the cube.
    const problem = error instanceof Error ? { message: String(error), stickers: [] } : error;
    if (id !== undefined) postMessage({ id, problem });
  }
};
