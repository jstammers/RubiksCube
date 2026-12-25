// Draws the cube with WebGL and works out which sticker is under the pointer.
//
// Positions come from the solver's `layout`: cubies sit at coordinates from -(n - 1)
// to n - 1 in steps of 2, +x right, +y up, +z towards the viewer.

export const BLANK = 6;

/** Sticker colours by index: U R F D L B, then blank. */
export const COLOURS = ["#f6f6f3", "#d0202e", "#179a51", "#ffd21f", "#ff7a1a", "#1f5fd6", "#8d94a1"];

const NORMALS = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const HOME = { yaw: -0.6, pitch: 0.5 };
const CAMERA_DISTANCE = 9;

const VERTEX = `#version 300 es
#define DISTANCE ${CAMERA_DISTANCE.toFixed(1)}
in vec3 centre;
in vec3 normal;
in vec2 corner;
in vec4 paint;    // colour, and 0 none / 1 sticker / 2 blank
in float marked;
uniform mat3 view;
uniform vec2 scale;
uniform float size;
uniform int axis;
uniform vec3 turning;  // lowest layer, highest layer, angle
out vec2 uv;
out vec3 facing;
flat out vec4 fill;
flat out float mark;

vec3 turn(vec3 p) {
  float c = cos(turning.z), s = sin(turning.z);
  if (axis == 0) return vec3(p.x, c * p.y - s * p.z, s * p.y + c * p.z);
  if (axis == 1) return vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x);
  return vec3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

void main() {
  vec3 across = abs(normal.y) > 0.5 ? vec3(1, 0, 0) : vec3(0, 1, 0);
  vec3 p = centre + normal + corner.x * across + corner.y * cross(normal, across);
  vec3 n = normal;
  float layer = centre[axis];
  if (layer > turning.x - 0.5 && layer < turning.y + 0.5) {
    p = turn(p);
    n = turn(n);
  }
  p = view * (p / size);
  float depth = DISTANCE - p.z;
  // The cube never reaches further than sqrt(3) from its centre, so put the near and
  // far planes 2 either side.
  gl_Position = vec4(p.xy * scale, (DISTANCE * depth - DISTANCE * DISTANCE + 4.0) / 2.0, depth);
  uv = corner;
  facing = view * n;
  fill = paint;
  mark = marked;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 uv;
in vec3 facing;
flat in vec4 fill;
flat in float mark;
out vec4 colour;

float roundedSquare(vec2 p, float half_width, float radius) {
  vec2 q = abs(p) - half_width + radius;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
}

void main() {
  vec3 body = vec3(0.075, 0.08, 0.095);
  float edge = roundedSquare(uv, 0.87, 0.24);
  float blur = fwidth(edge);
  float inside = 1.0 - smoothstep(-blur, blur, edge);
  vec3 c = body;
  if (fill.a > 0.5) {
    // Blank stickers are drawn hollow so that they never look like a colour.
    float hollow = fill.a > 1.5 ? smoothstep(-0.16 - blur, -0.16 + blur, edge) : 1.0;
    c = mix(body, fill.rgb, inside * hollow);
    // Stickers with a problem get a two-tone ring that shows on any colour.
    if (mark > 0.5) {
      c = mix(c, vec3(0.0), inside * smoothstep(-0.42 - blur, -0.42 + blur, edge));
      c = mix(c, vec3(1.0), inside * smoothstep(-0.26 - blur, -0.26 + blur, edge));
    }
  }
  float light = 0.8 + 0.2 * max(dot(normalize(facing), normalize(vec3(0.25, 0.75, 0.9))), 0.0);
  colour = vec4(c * light, 1.0);
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

const parsed = COLOURS.map((hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255));
const key = (face, x, y, z) => `${face},${x},${y},${z}`;
const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t));

export class CubeView {
  /** `onPick(sticker)` is called when a sticker is clicked. */
  constructor(canvas, onPick) {
    this.canvas = canvas;
    this.onPick = onPick;
    this.angle = { ...HOME };
    this.turning = null;
    this.frame = 0;

    const gl = canvas.getContext("webgl2", { antialias: true, alpha: true });
    if (!gl) throw new Error("This browser cannot show the 3D view.");
    this.gl = gl;
    this.setUpProgram();
    canvas.addEventListener("webglcontextlost", (event) => event.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => {
      this.setUpProgram();
      if (this.layout) {
        this.setLayout(this.size, this.layout);
        this.setStickers(this.stickers, this.marked);
      }
    });
    new ResizeObserver(() => this.redraw()).observe(canvas);
    this.listen();
  }

  setUpProgram() {
    const { gl } = this;
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.uniform = Object.fromEntries(
      ["view", "scale", "size", "axis", "turning"].map((name) => [name, gl.getUniformLocation(program, name)]),
    );
    const attributes = (stride, list) => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      for (const [name, size, offset] of list) {
        const at = gl.getAttribLocation(program, name);
        gl.enableVertexAttribArray(at);
        gl.vertexAttribPointer(at, size, gl.FLOAT, false, stride * 4, offset * 4);
      }
      return buffer;
    };
    this.shapeBuffer = attributes(8, [["centre", 3, 0], ["normal", 3, 3], ["corner", 2, 6]]);
    this.paintBuffer = attributes(5, [["paint", 4, 0], ["marked", 1, 4]]);
    gl.enable(gl.DEPTH_TEST);
  }

  setLayout(size, layout) {
    this.finishTurn();
    this.size = size;
    this.layout = layout;
    this.stickerAt = new Map();
    for (let i = 0; i < layout.length; i += 4) this.stickerAt.set(key(...layout.slice(i, i + 4)), i / 4);

    // Every face of every visible cubie; the inner ones show while a layer turns.
    const shape = [];
    this.stickerOfQuad = [];
    const m = size - 1;
    for (let x = -m; x <= m; x += 2)
      for (let y = -m; y <= m; y += 2)
        for (let z = -m; z <= m; z += 2) {
          if (Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) < m) continue;
          NORMALS.forEach((normal, face) => {
            for (const corner of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]])
              shape.push(x, y, z, ...normal, ...corner);
            this.stickerOfQuad.push(this.stickerAt.get(key(face, x, y, z)) ?? -1);
          });
        }
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.shapeBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(shape), gl.STATIC_DRAW);
  }

  /** Show these colours, ending any turn in progress. `marked` stickers stand out. */
  setStickers(stickers, marked = []) {
    this.finishTurn();
    this.stickers = stickers;
    this.marked = marked;
    const problem = new Set(marked);
    const paint = new Float32Array(this.stickerOfQuad.length * 6 * 5);
    this.stickerOfQuad.forEach((sticker, quad) => {
      if (sticker < 0) return;
      const colour = stickers[sticker];
      const values = [...parsed[colour], colour === BLANK ? 2 : 1, problem.has(sticker) ? 1 : 0];
      for (let vertex = 0; vertex < 6; vertex++) paint.set(values, (quad * 6 + vertex) * 5);
    });
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.paintBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, paint, gl.DYNAMIC_DRAW);
    this.redraw();
  }

  /**
   * Animate a move. Resolves to true when it has finished, or to false if something else
   * was shown first. Call `setStickers` with the result afterwards.
   */
  turn(move, milliseconds) {
    this.finishTurn();
    return new Promise((resolve) => {
      this.turning = { move, milliseconds, start: performance.now(), resolve };
      this.redraw();
    });
  }

  finishTurn() {
    const turning = this.turning;
    this.turning = null;
    turning?.resolve(false);
  }

  resetAngle() {
    this.angle = { ...HOME };
    this.redraw();
  }

  redraw() {
    this.frame ||= requestAnimationFrame((now) => {
      this.frame = 0;
      this.draw(now);
    });
  }

  /** Column-major rotation from cube space to camera space. */
  viewMatrix() {
    const { yaw, pitch } = this.angle;
    const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    return [cy, sp * sy, -cp * sy, 0, cp, sp, sy, -sp * cy, cp * cy];
  }

  /** Scale from camera space to clip space, chosen so the cube fits at any angle. */
  scale() {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const zoom = CAMERA_DISTANCE / 1.8;
    return w > h ? [(zoom * h) / w, zoom] : [zoom, (zoom * w) / h];
  }

  draw(now) {
    const { gl, canvas, uniform } = this;
    if (!this.stickers || !canvas.clientWidth) return;
    const ratio = Math.min(devicePixelRatio || 1, 2);
    const [width, height] = [Math.round(canvas.clientWidth * ratio), Math.round(canvas.clientHeight * ratio)];
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    let layers = [1, -1, 0]; // no layer is both above 1 and below -1
    let axis = 0;
    let done = false;
    if (this.turning) {
      const { move, milliseconds, start } = this.turning;
      const progress = Math.min(Math.max((now - start) / milliseconds, 0), 1);
      layers = [move.from, move.to, (ease(progress) * move.quarterTurns * Math.PI) / 2];
      axis = move.axis;
      done = progress === 1;
    }
    gl.uniformMatrix3fv(uniform.view, false, this.viewMatrix());
    gl.uniform2fv(uniform.scale, this.scale());
    gl.uniform1f(uniform.size, this.size);
    gl.uniform1i(uniform.axis, axis);
    gl.uniform3fv(uniform.turning, layers);
    gl.drawArrays(gl.TRIANGLES, 0, this.stickerOfQuad.length * 6);

    if (done) {
      const { resolve } = this.turning;
      this.turning = null;
      resolve(true);
    } else if (this.turning) {
      this.redraw();
    }
  }

  /** The sticker at a point in the canvas, if any. */
  stickerUnder(offsetX, offsetY) {
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const scale = this.scale();
    const ray = [((2 * offsetX) / w - 1) / scale[0], (1 - (2 * offsetY) / h) / scale[1], -1];
    // Into cube space, where the cube is the box from -1 to 1.
    const m = this.viewMatrix();
    const intoCube = (v) => [0, 1, 2].map((i) => m[i * 3] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2]);
    const from = intoCube([0, 0, CAMERA_DISTANCE]);
    const along = intoCube(ray);
    let [enter, leave, side] = [-Infinity, Infinity, 0];
    for (let i = 0; i < 3; i++) {
      const [near, far] = [(-1 - from[i]) / along[i], (1 - from[i]) / along[i]].sort((a, b) => a - b);
      if (near > enter) [enter, side] = [near, i];
      leave = Math.min(leave, far);
    }
    if (enter > leave) return undefined;
    const n = this.size;
    const hit = from.map((v, i) => v + enter * along[i]);
    const face = NORMALS.findIndex((normal) => normal[side] === Math.sign(hit[side]));
    const cubie = hit.map((v) => 2 * Math.min(Math.max(Math.floor(((v + 1) / 2) * n), 0), n - 1) - (n - 1));
    return this.stickerAt.get(key(face, ...cubie));
  }

  listen() {
    const { canvas } = this;
    let drag = null;
    canvas.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || drag) return;
      canvas.setPointerCapture(event.pointerId);
      drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moved: false };
    });
    canvas.addEventListener("pointermove", (event) => {
      if (drag?.id !== event.pointerId) return;
      const [dx, dy] = [event.clientX - drag.x, event.clientY - drag.y];
      if (!drag.moved && Math.hypot(dx, dy) < 6) return;
      Object.assign(drag, { x: event.clientX, y: event.clientY, moved: true });
      this.angle.yaw += dx * 0.01;
      this.angle.pitch = Math.min(Math.max(this.angle.pitch + dy * 0.01, -1.5), 1.5);
      this.redraw();
    });
    canvas.addEventListener("pointerup", (event) => {
      if (drag?.id !== event.pointerId) return;
      const click = !drag.moved;
      drag = null;
      if (!click || this.turning) return;
      const box = canvas.getBoundingClientRect();
      const sticker = this.stickerUnder(event.clientX - box.left, event.clientY - box.top);
      if (sticker !== undefined) this.onPick(sticker);
    });
    canvas.addEventListener("pointercancel", () => (drag = null));
  }
}
