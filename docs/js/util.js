// Shared helpers: data decoding, colours, a tiny canvas plotting layer, UI widgets.
"use strict";
const D = window.DATA || {};

const ARMS = ["Real", "BERG", "BERG+N", "C2B", "C2B+N", "JET", "DeCaF"];
// Paper hues, brightened for a dark background.
const COLOR = {
  Real: "#e6e8ec", BERG: "#c77dea", "BERG+N": "#9d62c4", C2B: "#ee86ad", "C2B+N": "#b86d8c",
  JET: "#ff6b4f", DeCaF: "#4d9bff",
};
const LABEL = { "BERG+N": "BERG+𝒩", "C2B+N": "C2B+𝒩" };
const label = (a) => LABEL[a] || a;

/** Decode a packed int8/int16 array into {data: Float32Array, shape}. */
function unpack(p) {
  const bin = atob(p.b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const q = p.bits === 8 ? new Int8Array(bytes.buffer) : new Int16Array(bytes.buffer);
  const data = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) data[i] = q[i] * p.scale;
  return { data, shape: p.shape };
}
/** Row view of an unpacked array: the contiguous slice at leading indices `idx`. */
function row(a, ...idx) {
  let off = 0, size = a.data.length;
  for (let d = 0; d < idx.length; d++) { size /= a.shape[d]; off += idx[d] * size; }
  return a.data.subarray(off, off + size);
}

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = (t) => 1 - Math.pow(1 - t, 3);
const easeInOut = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const REDUCED_MOTION = matchMedia("(prefers-reduced-motion: reduce)").matches;
const stimURL = (s) => `assets/stimuli/${s}.webp`;
const hexA = (hex, a) => {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
};

/** Load a data script once (works from file://). */
const _loading = {};
function loadScript(src) {
  if (!_loading[src]) {
    _loading[src] = new Promise((res, rej) => {
      const s = document.createElement("script");
      s.src = src; s.onload = res; s.onerror = rej;
      document.head.appendChild(s);
    });
  }
  return _loading[src];
}

/** Size a canvas to its CSS box at device pixel ratio; returns a context in CSS pixels. */
function fit(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr; canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/** Run `fn` once whenever `el` scrolls into view (and on resize while visible). */
const _visible = new Map();
const _io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const rec = _visible.get(e.target);
    if (!rec) continue;
    rec.on = e.isIntersecting;
    if (e.isIntersecting && !rec.done) { rec.done = true; rec.fn(); }
  }
}, { rootMargin: "200px" });
function whenVisible(el, fn) { _visible.set(el, { fn, on: false, done: false }); _io.observe(el); }
function isVisible(el) { const r = _visible.get(el); return r ? r.on : true; }
const _resizers = [];
function onResize(fn) { _resizers.push(fn); }
let _rt;
window.addEventListener("resize", () => { clearTimeout(_rt); _rt = setTimeout(() => _resizers.forEach((f) => f()), 120); });
/** Re-run every registered resize/redraw callback, e.g. after a hidden canvas becomes visible. */
function fireResize() { _resizers.forEach((f) => f()); }

/** Segmented control: calls onChange(value); returns a getter. */
function seg(el, onChange) {
  let v = $("button.on", el)?.dataset.v;
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || !el.contains(b)) return;
    $$("button", el).forEach((x) => x.classList.toggle("on", x === b));
    v = b.dataset.v; onChange(v);
  });
  return () => v;
}

/** Toggleable legend of arms; returns a Set of active arms. */
function legend(el, arms, active, onChange) {
  el.innerHTML = "";
  for (const a of arms) {
    const b = document.createElement("button");
    b.style.setProperty("--c", COLOR[a]);
    b.innerHTML = `<i></i>${label(a)}`;
    b.classList.toggle("off", !active.has(a));
    b.onclick = () => {
      active.has(a) ? active.delete(a) : active.add(a);
      b.classList.toggle("off", !active.has(a)); onChange();
    };
    el.appendChild(b);
  }
  return active;
}

/** Animated tween of a value object; returns a stop function. */
function tween(from, to, ms, onStep) {
  const t0 = performance.now(), keys = Object.keys(to);
  let raf;
  const step = (now) => {
    const t = ease(clamp((now - t0) / ms, 0, 1));
    const cur = {};
    for (const k of keys) cur[k] = lerp(from[k], to[k], t);
    onStep(cur, t);
    if (t < 1) raf = requestAnimationFrame(step);
  };
  raf = requestAnimationFrame(step);
  return () => cancelAnimationFrame(raf);
}

/** Drive a 0..1 progress over `ms` with ease-in-out, calling onStep(t) every frame. Returns a stop function. */
function rafTween(ms, onStep) {
  const t0 = performance.now();
  let raf;
  const step = (now) => {
    const t = clamp((now - t0) / ms, 0, 1);
    onStep(easeInOut(t));
    if (t < 1) raf = requestAnimationFrame(step);
  };
  raf = requestAnimationFrame(step);
  return () => cancelAnimationFrame(raf);
}

/** Minimal 2D axes. scale: {x:[a,b], y:[a,b], logX}. */
class Axes {
  constructor(ctx, w, h, opt) {
    Object.assign(this, { ctx, w, h, m: { l: 56, r: 18, t: 14, b: 42, ...(opt.margin || {}) } });
    this.x0 = opt.x; this.y0 = opt.y; this.logX = !!opt.logX;
    this.pw = w - this.m.l - this.m.r; this.ph = h - this.m.t - this.m.b;
  }
  X(v) {
    const [a, b] = this.x0;
    const f = this.logX ? (Math.log(v) - Math.log(a)) / (Math.log(b) - Math.log(a)) : (v - a) / (b - a);
    return this.m.l + f * this.pw;
  }
  Y(v) { const [a, b] = this.y0; return this.m.t + (1 - (v - a) / (b - a)) * this.ph; }
  invX(px) {
    const f = (px - this.m.l) / this.pw, [a, b] = this.x0;
    return this.logX ? Math.exp(Math.log(a) + f * (Math.log(b) - Math.log(a))) : a + f * (b - a);
  }
  draw({ xt, yt, xl, yl, xf = (v) => v, yf = (v) => v, grid = true }) {
    const c = this.ctx;
    c.save();
    c.font = "12px Inter, sans-serif"; c.fillStyle = "#8b95a7"; c.strokeStyle = "rgba(255,255,255,.07)"; c.lineWidth = 1;
    c.textAlign = "right"; c.textBaseline = "middle";
    for (const v of yt || []) {
      const y = Math.round(this.Y(v)) + 0.5;
      if (grid) { c.beginPath(); c.moveTo(this.m.l, y); c.lineTo(this.w - this.m.r, y); c.stroke(); }
      c.fillText(yf(v), this.m.l - 8, y);
    }
    c.textAlign = "center"; c.textBaseline = "top";
    for (const v of xt || []) {
      const x = Math.round(this.X(v)) + 0.5;
      if (grid) { c.beginPath(); c.moveTo(x, this.m.t); c.lineTo(x, this.h - this.m.b); c.stroke(); }
      c.fillText(xf(v), x, this.h - this.m.b + 7);
    }
    c.fillStyle = "#aab3c2"; c.font = "500 12.5px Inter, sans-serif";
    if (xl) c.fillText(xl, this.m.l + this.pw / 2, this.h - 17);
    if (yl) { c.translate(14, this.m.t + this.ph / 2); c.rotate(-Math.PI / 2); c.textBaseline = "middle"; c.fillText(yl, 0, 0); }
    c.restore();
  }
  line(xs, ys, color, width = 2, alpha = 1, dash) {
    const c = this.ctx;
    c.save(); c.globalAlpha = alpha; c.strokeStyle = color; c.lineWidth = width; c.lineJoin = "round";
    if (dash) c.setLineDash(dash);
    c.beginPath();
    for (let i = 0; i < ys.length; i++) {
      const x = this.X(xs[i]), y = this.Y(ys[i]);
      i ? c.lineTo(x, y) : c.moveTo(x, y);
    }
    c.stroke(); c.restore();
  }
  band(xs, lo, hi, color, alpha = 0.15) {
    const c = this.ctx;
    c.save(); c.fillStyle = hexA(color, alpha); c.beginPath();
    xs.forEach((x, i) => (i ? c.lineTo(this.X(x), this.Y(hi[i])) : c.moveTo(this.X(x), this.Y(hi[i]))));
    for (let i = xs.length - 1; i >= 0; i--) c.lineTo(this.X(xs[i]), this.Y(lo[i]));
    c.closePath(); c.fill(); c.restore();
  }
  clip() { const c = this.ctx; c.save(); c.beginPath(); c.rect(this.m.l, this.m.t, this.pw, this.ph); c.clip(); }
}

/** Draw a set of stacked traces (channels x time) into a box. */
function drawTraces(ctx, x, y, w, h, rows, { color = "#4d9bff", gain = 1, alpha = 0.9, width = 1, glow = 0 }) {
  const n = rows.length, dy = h / n;
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.globalAlpha = alpha;
  if (glow) { ctx.shadowColor = color; ctx.shadowBlur = glow; }
  for (let r = 0; r < n; r++) {
    const v = rows[r], cy = y + dy * (r + 0.5), T = v.length;
    ctx.beginPath();
    for (let t = 0; t < T; t++) {
      const px = x + (t / (T - 1)) * w, py = cy - v[t] * gain * dy;
      t ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    }
    ctx.stroke();
  }
  ctx.restore();
}

function showTip(tip, html, x, y, box) {
  tip.innerHTML = html; tip.classList.add("on");
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = `${clamp(x + 14, 0, box.clientWidth - tw)}px`;
  tip.style.top = `${clamp(y - th - 10, 0, box.clientHeight - th)}px`;
}
const hideTip = (tip) => tip.classList.remove("on");
const fmt = (v, d = 1) => (v == null ? "-" : v.toFixed(d));
const stars = (s) => (s === 2 ? "**" : s === 1 ? "*" : "");

const MATH = { delimiters: [{ left: "$", right: "$", display: false }] };
function typeset(el) { if (window.renderMathInElement) renderMathInElement(el, MATH); }
document.addEventListener("DOMContentLoaded", () => typeset(document.body));
