// Scalp visualisations: rotating 3D montage, interpolated topomaps, clickable 2D sensor map.
"use strict";
const EL = D.electrodes;

// Diverging scientific colormap for a dark background (steel blue - slate - coral amber).
const CMAP = (() => {
  const stops = [[0, [130, 195, 255]], [0.25, [52, 110, 210]], [0.5, [18, 23, 34]], [0.75, [218, 92, 74]], [1, [248, 196, 128]]];
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0; while (k < stops.length - 2 && stops[k + 1][0] < t) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1], f = (t - t0) / (t1 - t0);
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = c0[j] + (c1[j] - c0[j]) * f;
  }
  return lut;
})();

/**
 * Topomap painter using MNE's default interpolation (plot_topomap: cubic Clough-Tocher, extrapolated to the head
 * with border="mean", 64 x 64 grid clipped to a circle). It is linear in the channel values, so the build step exports
 * it as one weight matrix and painting is a matrix product. Coordinates are in head radii.
 */
class Topo {
  constructor() {
    const M = EL.topomap, n = this.n = M.res;
    this.R = M.clip; this.xy = M.pos; this.pixels = M.pixels; this.W = unpack(M.w).data;
    // Grid pixels just outside MNE's clip circle copy their nearest inside pixel, so the smooth circular clip
    // applied when drawing never blends in transparent (dark) neighbours.
    const inside = new Set(this.pixels), at = (k) => [(k % n) / (n - 1) * 2 - 1, 1 - Math.floor(k / n) / (n - 1) * 2];
    this.pad = [];
    for (let k = 0; k < n * n; k++) {
      if (inside.has(k)) continue;
      const [x, y] = at(k);
      if (Math.hypot(x, y) > 1 + 3 / n) continue;
      let best = -1, bd = 1e9;
      for (const j of this.pixels) { const [u, v] = at(j), d = (u - x) ** 2 + (v - y) ** 2; if (d < bd) { bd = d; best = j; } }
      this.pad.push([k, best]);
    }
    this.img = new ImageData(n, n);
    this.off = document.createElement("canvas"); this.off.width = this.off.height = n;
  }
  /** Paint values (length C) scaled by `lim` into ctx at (x, y, size). */
  paint(ctx, vals, lim, x, y, size, opts = {}) {
    const { pixels, W } = this, px = this.img.data, C = vals.length;
    px.fill(0);
    for (let r = 0, o = 0; r < pixels.length; r++) {
      const k = pixels[r];
      let v = 0; for (let c = 0; c < C; c++) v += W[o++] * vals[c];
      const i = clamp(Math.round((v / lim * 0.5 + 0.5) * 255), 0, 255) * 3;
      px[k * 4] = CMAP[i]; px[k * 4 + 1] = CMAP[i + 1]; px[k * 4 + 2] = CMAP[i + 2]; px[k * 4 + 3] = 255;
    }
    for (const [k, j] of this.pad) for (let c = 0; c < 4; c++) px[k * 4 + c] = px[j * 4 + c];
    this.off.getContext("2d").putImageData(this.img, 0, 0);
    ctx.save(); ctx.beginPath(); ctx.arc(x + size / 2, y + size / 2, size / 2, 0, 2 * Math.PI); ctx.clip();
    ctx.imageSmoothingEnabled = true; ctx.drawImage(this.off, x, y, size, size); ctx.restore();
    this.outline(ctx, x, y, size, opts);
  }
  /** Head outline, nose, ears and sensor dots. */
  outline(ctx, x, y, size, { dots = true, hi = -1, dotColor = "rgba(255,255,255,.55)" } = {}) {
    const cx = x + size / 2, cy = y + size / 2, s = size / 2 / this.R, r = s;
    ctx.save(); ctx.strokeStyle = "rgba(255,255,255,.55)"; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(cx - r * 0.12, cy - r * 0.99); ctx.lineTo(cx, cy - r * 1.1); ctx.lineTo(cx + r * 0.12, cy - r * 0.99); ctx.stroke();
    for (const sgn of [-1, 1]) { ctx.beginPath(); ctx.ellipse(cx + sgn * r * 1.03, cy, r * 0.05, r * 0.16, 0, 0, 2 * Math.PI); ctx.stroke(); }
    if (dots) this.xy.forEach(([ex, ey], c) => {
      ctx.fillStyle = c === hi ? "#fff" : dotColor;
      ctx.beginPath(); ctx.arc(cx + ex * s, cy - ey * s, c === hi ? 4.5 : Math.max(1.2, size / 160), 0, 2 * Math.PI); ctx.fill();
      if (c === hi) { ctx.strokeStyle = "#5a9cf8"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(cx + ex * s, cy - ey * s, 8, 0, 2 * Math.PI); ctx.stroke(); }
    });
    ctx.restore();
  }
  /** Nearest sensor to a click at (px, py) inside the map box. */
  pick(px, py, x, y, size) {
    const s = size / 2 / this.R, cx = x + size / 2, cy = y + size / 2;
    let best = -1, bd = 1e9;
    this.xy.forEach(([ex, ey], c) => { const d = (cx + ex * s - px) ** 2 + (cy - ey * s - py) ** 2; if (d < bd) { bd = d; best = c; } });
    return bd < (size / 10) ** 2 ? best : -1;
  }
}

/** Decode a base64 string into a Uint8Array. */
function b64u8(s) {
  const bin = atob(s), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Outward vertex normals of a triangle mesh (area-weighted). */
function normalsOf(v, f) {
  const n = new Float32Array(v.length);
  for (let t = 0; t < f.length; t += 3) {
    const a = f[t] * 3, b = f[t + 1] * 3, c = f[t + 2] * 3;
    const ux = v[b] - v[a], uy = v[b + 1] - v[a + 1], uz = v[b + 2] - v[a + 2];
    const wx = v[c] - v[a], wy = v[c + 1] - v[a + 1], wz = v[c + 2] - v[a + 2];
    const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
    for (const k of [a, b, c]) { n[k] += nx; n[k + 1] += ny; n[k + 2] += nz; }
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
  return n;
}

/** Field-map colours: the site's diverging hues; alpha grows with |potential|, so the glass stays clear around zero. */
const FIELD = (() => {
  const stops = [[0, [130, 226, 255]], [0.22, [36, 122, 255]], [0.5, [92, 84, 190]], [0.78, [255, 70, 72]], [1, [255, 212, 96]]];
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0; while (k < stops.length - 2 && stops[k + 1][0] < t) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1], f = (t - t0) / (t1 - t0);
    for (let j = 0; j < 3; j++) lut[i * 4 + j] = lerp(c0[j], c1[j], f);
    lut[i * 4 + 3] = 255 * Math.pow(Math.abs(t * 2 - 1), 0.75);
  }
  return lut;
})();
const CONTOURS = 10; // iso-potential lines per polarity, as in MNE's plot_field (21 levels including zero)

const SH = (gl, type, src) => {
  const o = gl.createShader(type); gl.shaderSource(o, src); gl.compileShader(o);
  if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o));
  return o;
};
const LINK = (gl, vs, fs) => {
  const prog = gl.createProgram();
  gl.attachShader(prog, SH(gl, gl.VERTEX_SHADER, vs)); gl.attachShader(prog, SH(gl, gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  return prog;
};
/**
 * WebGL renderer of an MNE-style field map: a glass head whose scalp is coloured by the potential,
 * with iso-potential lines. `D.head.map` is the matrix MNE computes for its 3D field maps (vertices x electrodes,
 * as two low-rank factors), so a frame is one matrix product; colours and contours are then resolved per pixel.
 */
function headGL(canvas, v, f, n) {
  const gl = canvas.getContext("webgl", { antialias: true, alpha: true });
  if (!gl) return null;
  const deriv = gl.getExtension("OES_standard_derivatives"); // needed for constant-width contour lines
  const H = D.head, [A, B] = H.map.map(unpack), [rows, K] = A.shape, coef = new Float32Array(K);
  const pot = new Float32Array(v.length / 3), cover = Float32Array.from(b64u8(H.cover), (x) => x / 255);
  let gpu = null;

  function init() {
    const buf = (data, target = gl.ARRAY_BUFFER, usage = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, usage); return b; };
    const prog = LINK(gl,
      `attribute vec3 p; attribute vec3 n; attribute float s; attribute float m;
       uniform mat3 R; uniform vec3 k; uniform float yoff;
       varying vec3 vn; varying vec3 vq; varying float vs; varying float vm;
       void main() {
         vec3 q = R * p; float w = k.z - q.z;
         vn = R * n; vq = q; vs = s; vm = m;
         gl_Position = vec4(q.x * k.x, q.y * k.y + yoff * w, (w - k.z) * 0.45 * w, w);
       }`,
      `${deriv ? "#extension GL_OES_standard_derivatives : enable" : ""}
       precision highp float;
       uniform vec3 k; uniform sampler2D lut; uniform float back;
       varying vec3 vn; varying vec3 vq; varying float vs; varying float vm;
       void main() {
         vec3 n = normalize(vn), eye = normalize(vec3(0.0, 0.0, k.z) - vq), light = normalize(vec3(-0.45, 0.70, 0.75));
         if (back > 0.5) n = -n;
         float facing = max(dot(n, eye), 0.0);
         vec4 field = texture2D(lut, vec2(clamp(vs, -1.0, 1.0) * 0.498 + 0.5, 0.5));
         float fa = field.a * vm * 0.80, line = 0.0;
         ${deriv ? `
         float u = vs * ${CONTOURS}.0, fw = max(fwidth(u), 1e-5);
         float iso = abs(fract(u - 0.5) - 0.5) / fw;                    // pixels to the nearest level
         float wide = abs(u) < 0.5 ? 1.4 : 0.8;                          // the zero line is heavier
         line = (1.0 - smoothstep(wide - 0.5, wide + 0.7, iso)) * (1.0 - smoothstep(0.25, 0.6, fw)) * vm * step(abs(vs), 1.02);` : ""}
         // Premultiplied layers: tinted glass, the field on it, then light that only adds.
         float rim = pow(1.0 - facing, 2.6);
         float diff = 0.55 + 0.45 * max(dot(n, light), 0.0);
         vec4 c = vec4(vec3(0.30, 0.32, 0.35) * diff, 1.0) * (0.14 + 0.34 * rim);
         c = vec4(field.rgb * (0.62 + 0.45 * diff), 1.0) * fa + c * (1.0 - fa);
         c = vec4(mix(vec3(0.78, 0.90, 1.0), vec3(1.0), fa), 1.0) * line * 0.62 + c * (1.0 - line * 0.62);
         float spec = pow(max(dot(n, normalize(light + eye)), 0.0), 48.0) * 0.34;
         c.rgb += vec3(0.80, 0.82, 0.86) * rim * 0.70 + spec;
         c.a = clamp(max(c.a, max(c.r, max(c.g, c.b))), 0.0, 1.0);
         gl_FragColor = min(c, 1.0) * (back > 0.5 ? 0.18 : 1.0);
       }`);
    const at = Object.fromEntries(["p", "n", "s", "m"].map((x) => [x, gl.getAttribLocation(prog, x)]));
    const un = Object.fromEntries(["R", "k", "yoff", "lut", "back"].map((x) => [x, gl.getUniformLocation(prog, x)]));
    const potBuf = buf(pot, gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    for (const [a, b, size] of [[at.p, buf(v), 3], [at.n, buf(n), 3], [at.m, buf(cover), 1], [at.s, potBuf, 1]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, gl.FLOAT, false, 0, 0);
    }
    buf(f, gl.ELEMENT_ARRAY_BUFFER);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(FIELD.buffer));
    for (const [key, val] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, key, val);
    gl.useProgram(prog); gl.uniform1i(un.lut, 0);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.CULL_FACE); gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthFunc(gl.LEQUAL); gl.clearColor(0, 0, 0, 0);
    gpu = { un, potBuf };
  }
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); gpu = null; });
  canvas.addEventListener("webglcontextrestored", init);
  try { init(); } catch (err) { console.warn("headGL fallback:", err); return null; }

  return {
    /** Map electrode potentials onto the scalp, in units of `lim`. */
    paint(vals, lim) {
      for (let j = 0, o = 0; j < K; j++) { coef[j] = 0; for (let c = 0; c < vals.length; c++) coef[j] += B.data[o++] * vals[c]; }
      for (let i = 0, o = 0; i < rows; i++) {
        let x = 0; for (let j = 0; j < K; j++) x += A.data[o++] * coef[j];
        pot[i] = x / lim;
      }
      if (gpu) { gl.bindBuffer(gl.ARRAY_BUFFER, gpu.potBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, pot); }
    },
    draw(R, kx, ky, dist, yoff) {
      if (!gpu) return;
      const dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(canvas.clientWidth * dpr), Hh = Math.round(canvas.clientHeight * dpr);
      if (canvas.width !== W || canvas.height !== Hh) { canvas.width = W; canvas.height = Hh; }
      gl.viewport(0, 0, W, Hh); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix3fv(gpu.un.R, false, R); gl.uniform3f(gpu.un.k, kx, ky, dist); gl.uniform1f(gpu.un.yoff, yoff);
      // The far wall first, dimmed, then the near wall over it. Each gets a depth-only pass, so that folds such as
      // the ears blend once instead of stacking up.
      for (const back of [1, 0]) {
        gl.cullFace(back ? gl.FRONT : gl.BACK); gl.uniform1f(gpu.un.back, back);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        for (const on of [false, true]) { gl.colorMask(on, on, on, on); gl.drawElements(gl.TRIANGLES, f.length, gl.UNSIGNED_SHORT, 0); }
      }
    },
  };
}

/** Rotating scanned head with the real grand-average ERP as an MNE field map on its scalp. */
function head3d() {
  const canvas = $("#head3d"), tip = $("#head-tip"), box = canvas.parentElement, playBtn = $("#head-play");
  let yaw = -1.0, pitch = 0.3, drag = null, hover = -1, auto = !REDUCED_MOTION;
  // Playback clock in seconds of EEG, advanced at the selected fraction of real time.
  // Starts at the visual peak (~100 ms after onset), which is what reduced motion keeps on screen.
  let erpPlaying = !REDUCED_MOTION, erpT = 0.3;
  const speedSel = $("#head-speed");
  const xyz = D.head.electrodes, verts = unpack(D.head.v).data, faces = new Uint16Array(b64u8(D.head.f).buffer), norms = normalsOf(verts, faces);
  const render = headGL($("#head-gl"), verts, faces, norms);
  // Outward direction per electrode, deciding which pins face the viewer. Radial rather than the local surface
  // normal, because T7/T8 sit at the root of the ear, where normals point anywhere.
  const facing = xyz.map((p) => { const l = Math.hypot(...p); return p.map((x) => x / l); });
  const grand = D.evoked ? unpack(D.evoked.grand.Real) : null;
  let lim = 1;
  if (grand) { lim = 0; for (const v of grand.data) lim = Math.max(lim, Math.abs(v)); lim *= 0.45; }
  const T = 200, FS = 200, DIST = 3.8, C = xyz.length;
  const vals = new Float32Array(C);
  let proj = [], lastX = -1, lastNow = performance.now();
  // Linear interpolation between samples, so slow playback stays smooth instead of stepping every 5 ms of EEG.
  const sampleAt = (x) => {
    const i = Math.floor(x), j = Math.min(i + 1, T - 1), f = x - i;
    for (let c = 0; c < C; c++) vals[c] = grand.data[c * T + i] * (1 - f) + grand.data[c * T + j] * f;
  };

  // Pre-render the compact diverging colorbar strip.
  const cb = document.createElement("canvas");
  cb.width = 64; cb.height = 5;
  const cbCtx = cb.getContext("2d"), cbImg = cbCtx.createImageData(64, 5);
  for (let x = 0; x < 64; x++) {
    const ci = Math.round((x / 63) * 255) * 4;
    for (let y = 0; y < 5; y++) {
      const o = (y * 64 + x) * 4;
      cbImg.data[o] = FIELD[ci]; cbImg.data[o + 1] = FIELD[ci + 1]; cbImg.data[o + 2] = FIELD[ci + 2]; cbImg.data[o + 3] = FIELD[ci + 3];
    }
  }
  cbCtx.putImageData(cbImg, 0, 0);

  if (playBtn) {
    const syncBtn = () => {
      playBtn.innerHTML = erpPlaying ? "&#10074;&#10074;" : "&#9654;";
      playBtn.setAttribute("aria-label", erpPlaying ? "Pause ERP playback" : "Play ERP playback");
    };
    syncBtn();
    playBtn.onclick = () => { erpPlaying = !erpPlaying; lastNow = performance.now(); syncBtn(); };
  }

  canvas.addEventListener("pointerdown", (e) => { e.preventDefault(); drag = { x: e.clientX, y: e.clientY, yaw, pitch }; auto = false; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    if (drag) { yaw = drag.yaw + (e.clientX - drag.x) * 0.01; pitch = clamp(drag.pitch + (e.clientY - drag.y) * 0.01, -0.5, 1.4); hideTip(tip); return; }
    hover = -1; let bd = 225;
    proj.forEach((p, c) => { if (p.front) { const d = (p.x - mx) ** 2 + (p.y - my) ** 2; if (d < bd) { bd = d; hover = c; } } });
    if (hover >= 0) {
      const val = grand ? vals[hover] : 0;
      showTip(tip, `<b>${EL.names[hover]}</b> <span class="muted">&middot; ${val >= 0 ? "+" : ""}${val.toFixed(2)}</span>`, mx, my, box);
    } else hideTip(tip);
  });
  canvas.addEventListener("pointerleave", () => { hover = -1; hideTip(tip); });

  // Data frame: x right, y anterior, z up. View frame: x right, y up, z towards the viewer.
  function rotation() {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const rot = ([x, y, z]) => { const X = x * cy - y * sy, Y = x * sy + y * cy; return [X, Y * sp + z * cp, -(Y * cp - z * sp)]; };
    const cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(rot);
    return { rot, R: new Float32Array(cols.flat()) };
  }

  function frame(now) {
    const dt = Math.min(60, Math.max(0, now - lastNow));
    lastNow = now;
    if (isVisible(canvas)) {
      const { ctx, w, h } = fit(canvas);
      if (auto) yaw += 0.0018;
      if (erpPlaying) erpT = (erpT + (dt / 1000) * +speedSel.value) % (T / FS);
      const cy = h * 0.5, yoff = 0.0;
      const { rot, R } = rotation(), S = Math.min(w, h) * 0.45 * DIST;
      const x = erpT * FS;
      if (grand && x !== lastX) { sampleAt(x); if (render) render.paint(vals, lim); lastX = x; }
      if (render && grand) {
        render.draw(R, S / (w / 2), S / (h / 2), DIST, yoff);
      }
      const P = (p) => { const [X, Y, Z] = rot(p), f = S / (DIST - Z); return { x: w / 2 + X * f, y: cy - Y * f, z: Z }; };
      proj = xyz.map((p, c) => {
        const q = P(p);
        const [nx, ny, nz] = rot(facing[c]), [X, Y, Z] = rot(p);
        q.front = (DIST - Z) * nz - X * nx - Y * ny > 0.2 * DIST;
        return q;
      });

      // Electrodes are small pins: the field map carries the values, the pins only say where they were measured.
      proj.forEach((p, c) => {
        if (!p.front) return;
        const hi = c === hover;
        ctx.fillStyle = hi ? "#fff" : "rgba(235, 244, 255, 0.92)";
        ctx.beginPath(); ctx.arc(p.x, p.y, hi ? 4 : 1.9, 0, 2 * Math.PI); ctx.fill();
        if (hi) { ctx.strokeStyle = "#7db4f8"; ctx.lineWidth = 2; ctx.stroke(); }
      });

      if (grand) {
        ctx.fillStyle = "#8a95a8";
        ctx.font = "12px JetBrains Mono, monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`real ERP · ${Math.round(-200 + erpT * 1000)} ms`, 12, h - 12);

        const cbx = w - 92, cby = h - 18;
        ctx.fillStyle = "#8a95a8";
        ctx.font = "11px JetBrains Mono, monospace";
        ctx.textAlign = "right";
        ctx.fillText("-", cbx - 4, cby + 5);
        ctx.drawImage(cb, cbx, cby);
        ctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
        ctx.lineWidth = 1;
        ctx.strokeRect(cbx + 0.5, cby + 0.5, 63, 4);
        ctx.textAlign = "left";
        ctx.fillText("+", cbx + 68, cby + 5);
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
