// Data charts: fidelity/information scatter, RSVP, spectra, retrieval curves, tables, augmentation.
"use strict";

/* ---------------------------------------------------------------- scatter (ch. 1) */
function scatterChart() {
  const canvas = $("#scatter"), tip = $("#scatter-tip"), box = canvas.parentElement;
  const rows = D.paper.table1;
  let mode = "trts1", cur = Object.fromEntries(rows.map((r) => [r.arm, r[mode][0]])), stop, pts = [];
  const names = { trts1: "TRTS top-5, k=1", trts80: "TRTS top-5, k=80", tstr1: "TSTR top-5, k=1", tstr80: "TSTR top-5, k=80" };
  function draw() {
    const { ctx, w, h } = fit(canvas);
    const ax = new Axes(ctx, w, h, { x: [0.3, 160], y: [0, 90], logX: true, margin: { l: 58, b: 46 } });
    ax.draw({ xt: [0.5, 1, 2, 5, 10, 20, 50, 100], yt: [0, 20, 40, 60, 80], xl: "TS-FID to recorded single trials  (← higher distributional fidelity)", yl: `${names[mode]} (%)  (↑ higher decodability)`, yf: (v) => v });
    const c = ctx;
    // Chance and the "good" corner.
    const g = c.createRadialGradient(ax.X(0.5), ax.Y(80), 0, ax.X(0.5), ax.Y(80), w * 0.4);
    g.addColorStop(0, "rgba(90,156,248,.08)"); g.addColorStop(1, "rgba(90,156,248,0)");
    c.fillStyle = g; c.fillRect(ax.m.l, ax.m.t, ax.pw, ax.ph);
    ax.line([0.3, 160], [5, 5], "#8a95a8", 1, 0.8, [3, 4]);
    c.textAlign = "right";
    c.fillStyle = "#8a95a8"; c.font = "12px Inter"; c.fillText("chance (5%)", w - ax.m.r - 6, ax.Y(5) - 7);
    const real = cur.Real;
    ax.line([0.3, 160], [real, real], COLOR.Real, 1, 0.5, [6, 5]);
    c.fillStyle = "#e6e8ec"; c.fillText("recorded EEG", w - ax.m.r - 6, ax.Y(real) - 7);
    c.textAlign = "left";
    c.fillStyle = "rgba(142,188,250,.85)"; c.font = "600 12px Inter"; c.fillText("high fidelity & high decodability", ax.m.l + 10, ax.m.t + 16);
    pts = [];
    for (const r of rows) {
      const x = ax.X(r.fid[0]), y = ax.Y(cur[r.arm]), col = COLOR[r.arm], sd = r[mode][1];
      c.strokeStyle = hexA(col, 0.5); c.lineWidth = 1.5;
      c.beginPath(); c.moveTo(x, ax.Y(cur[r.arm] - sd)); c.lineTo(x, ax.Y(cur[r.arm] + sd));
      c.moveTo(ax.X(Math.max(0.31, r.fid[0] - r.fid[1])), y); c.lineTo(ax.X(r.fid[0] + r.fid[1]), y); c.stroke();
      const big = r.arm === "DeCaF";
      c.save(); c.shadowColor = col; c.shadowBlur = big ? 26 : 12; c.fillStyle = col;
      c.beginPath(); c.arc(x, y, big ? 11 : 7.5, 0, 2 * Math.PI); c.fill(); c.restore();
      if (r.arm.endsWith("+N")) { c.fillStyle = "#05070b"; c.beginPath(); c.arc(x, y, 3, 0, 2 * Math.PI); c.fill(); }
      c.fillStyle = "#fff"; c.font = `${big ? 700 : 500} ${big ? 15 : 13}px Inter`;
      const right = r.arm !== "BERG" && r.arm !== "C2B";
      c.textAlign = right ? "left" : "right";
      c.fillText(label(r.arm), x + (right ? 14 : -14), y + 4);
      c.textAlign = "left";
      pts.push({ x, y, r });
    }
  }
  canvas.addEventListener("mousemove", (e) => {
    const b = canvas.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    const p = pts.find((p) => (p.x - mx) ** 2 + (p.y - my) ** 2 < 300);
    if (!p) return hideTip(tip);
    const r = p.r;
    showTip(tip, `<b style="color:${COLOR[r.arm]}">${label(r.arm)}</b><br>TS-FID ${fmt(r.fid[0], 2)} ± ${fmt(r.fid[1], 2)}<br>${names[mode]}: ${fmt(r[mode][0])} ± ${fmt(r[mode][1])}%<br>ERP r: ${r.r ? fmt(r.r[0], 3) : "-"}`, mx, my, box);
  });
  canvas.addEventListener("mouseleave", () => hideTip(tip));
  seg($("#scatter-mode"), (v) => {
    mode = v;
    const from = { ...cur }, to = Object.fromEntries(rows.map((r) => [r.arm, r[v][0]]));
    stop?.(); stop = tween(from, to, 900, (c) => { cur = c; draw(); });
  });
  whenVisible(canvas, () => {
    const to = { ...cur }; cur = Object.fromEntries(rows.map((r) => [r.arm, 0]));
    tween({ ...cur }, to, 1400, (c) => { cur = c; draw(); });
  });
  onResize(draw);
}

/* ---------------------------------------------------------------- key result (ch. 1): where the true image lands */
/**
 * One dot per test image, stacked at the rank (of 100) that the real-EEG decoder gives the true
 * image from a single trial. Scroll moves the same dots from recorded EEG to BERG to DeCaF, then
 * shrinks them into one small panel per generator.
 */
function keyChart() {
  const canvas = $("#keyplot"), box = canvas.parentElement, tip = $("#key-tip"), tabs = $("#key-tabs");
  const R = D.retrieval, N = R.gallery.length, BIN = 5, NB = N / BIN, TRACK = R.gallery.indexOf("freezer_04s");
  const FID = Object.fromEntries(D.paper.table1.map((r) => [r.arm, r.fid[0]]));
  const STEPS = [["Real", "Recorded EEG"], ["BERG", "BERG"], ["DeCaF", "DeCaF"], [null, "All generators"]];
  const focus = (k) => STEPS[k][0] || "DeCaF";
  // Rank of the true image per arm; ties count against it.
  const A = Object.fromEntries(ARMS.map((a) => {
    const s = unpack(R.sims[a]), rank = [];
    for (let q = 0; q < N; q++) {
      const v = row(s, q, 0);
      rank.push(1 + v.reduce((n, x, g) => n + (g !== q && x >= v[q]), 0));
    }
    const slot = new Array(N), fill = new Array(NB).fill(0);
    [...rank.keys()].sort((i, j) => rank[i] - rank[j]).forEach((i) => { const b = Math.floor((rank[i] - 1) / BIN); slot[i] = [b, fill[b]++]; });
    return [a, { rank, slot, top: rank.filter((r) => r <= BIN).length, max: Math.max(...fill) }];
  }));
  const maxStack = Math.max(...ARMS.map((a) => A[a].max));
  const delay = R.gallery.map((_, i) => ((i * 37) % N) / N * 0.35);
  const thumb = new Image(); thumb.src = stimURL(R.gallery[TRACK]);
  const mix = (a, b, t) => { const p = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16)); const x = p(a), y = p(b); return `rgb(${x.map((v, k) => Math.round(lerp(v, y[k], t))).join(",")})`; };
  // Dot grid inside a plot rect; picks the columns-per-bin that gives the largest dots.
  function plot(x, y, w, h) {
    const bw = w / NB;
    let best = null;
    for (let cols = 1; cols <= 4; cols++) {
      const pitch = Math.min(bw / cols, h / Math.ceil(maxStack / cols));
      if (!best || pitch > best.pitch) best = { cols, pitch };
    }
    const { cols, pitch } = best, base = y + h;
    return { x, y, w, h, bw, base, cols, pitch, rad: pitch * 0.36,
      at: ([b, k]) => [x + b * bw + (bw - cols * pitch) / 2 + (k % cols + 0.5) * pitch, base - (Math.floor(k / cols) + 0.5) * pitch] };
  }
  function geometry(w, h) {
    const narrow = w < 640;
    const m = { l: narrow ? 12 : 24, r: narrow ? 12 : 24, t: 92, b: 48 }, big = plot(m.l, m.t, w - m.l - m.r, h - m.t - m.b);
    const nc = narrow ? 2 : 4, nr = Math.ceil(ARMS.length / nc), gx = narrow ? 16 : 24, gy = narrow ? 10 : 18, top = 8, bottom = 26;
    const cw = (w - m.l - m.r - gx * (nc - 1)) / nc, ch = (h - top - bottom - gy * (nr - 1)) / nr;
    const mini = {};
    ARMS.forEach((a, k) => {
      const r = Math.floor(k / nc), inRow = Math.min(nc, ARMS.length - r * nc), c = k % nc;
      const x = m.l + (w - m.l - m.r - inRow * cw - (inRow - 1) * gx) / 2 + c * (cw + gx), y = top + r * (ch + gy);
      mini[a] = plot(x, y + 36, cw, ch - 36);
    });
    return { m, big, mini };
  }
  // `from` is a snapshot of what is on screen when a transition starts (null: dots drop in).
  let from = null, to = 0, prog = 0, raf, pts = [], main = [], top = 0, col = COLOR.Real, gridAmt = 0, rad = 0;

  function draw() {
    const { ctx: c, w, h } = fit(canvas), { m, big, mini } = geometry(w, h);
    const F = from, e = easeInOut(prog), toGrid = STEPS[to][0] == null, fromGrid = F ? F.grid : toGrid;
    const local = (i) => easeInOut(clamp((prog - delay[i]) / 0.65, 0, 1));
    const arm = focus(to), L = toGrid ? mini.DeCaF : big;
    gridAmt = lerp(+fromGrid, +toGrid, e);
    // Labels fade out before the other layout's labels fade in, so text never overlaps.
    const bigA = clamp(1 - 2 * gridAmt, 0, 1), gridA = clamp(2 * gridAmt - 1, 0, 1);

    if (bigA > 0) {
      c.globalAlpha = bigA;
      c.fillStyle = "rgba(90,156,248,.08)"; c.fillRect(big.x, big.y - 24, big.bw, big.h + 24);
      c.fillStyle = "rgba(142,188,250,.9)"; c.font = "600 12px Inter"; c.textAlign = "left"; c.fillText("top-5", big.x + 6, big.y - 8);
      chance(c, big, "chance");
      c.fillStyle = "#8a95a8"; c.font = "12px Inter"; c.textAlign = "center";
      for (const r of [1, 25, 50, 75, 100]) c.fillText(r, big.x + ((r === 1 ? 0.5 : r / BIN - 0.5) * big.bw), big.base + 18);
      c.fillText("rank of the true image among 100", big.x + big.w / 2, big.base + 38);
    }
    if (gridA > 0) {
      c.globalAlpha = gridA;
      for (const a of ARMS) {
        const P = mini[a];
        c.fillStyle = "rgba(90,156,248,.08)"; c.fillRect(P.x, P.y, P.bw, P.h);
        chance(c, P, "");
        c.textAlign = "left"; c.fillStyle = COLOR[a]; c.font = `${a === "DeCaF" ? 700 : 600} 14px Inter`; c.fillText(label(a), P.x, P.y - 20);
        const lw = c.measureText(label(a)).width;
        c.fillStyle = "#fff"; c.font = "700 14px Inter"; c.fillText(`${A[a].top}%`, P.x + lw + 8, P.y - 20);
        c.fillStyle = "#8a95a8"; c.font = "11px Inter"; c.fillText(a === "Real" ? "recorded" : `TS-FID ${fmt(FID[a], 1)}`, P.x, P.y - 5);
      }
      c.fillStyle = "#8a95a8"; c.font = "12px Inter"; c.textAlign = "center";
      c.fillText("rank of the true image among 100  ·  shaded: top-5", w / 2, h - 6);
    }
    c.globalAlpha = 1;

    // The 100 focus dots travel between layouts; the other generators' dots fade in with the grid.
    pts = []; main = [];
    for (let i = 0; i < N; i++) {
      const t = local(i), [x1, y1] = L.at(A[arm].slot[i]);
      const [x0, y0] = F ? F.pts[i] : [x1, L.y - 40 - Math.floor(A[arm].slot[i][1] / L.cols) * L.pitch];
      const x = lerp(x0, x1, t), y = lerp(y0, y1, t);
      c.globalAlpha = F ? 1 : t;
      c.fillStyle = F ? mix(F.col, COLOR[arm], t) : COLOR[arm];
      rad = lerp(F ? F.rad : L.rad, L.rad, t);
      c.beginPath(); c.arc(x, y, rad, 0, 2 * Math.PI); c.fill();
      main.push([x, y]); pts.push([x, y, i, arm]);
    }
    if (toGrid || fromGrid) {
      for (const a of ARMS) {
        if (a === "DeCaF") continue;
        const P = mini[a];
        for (let i = 0; i < N; i++) {
          const t = local(i), al = toGrid && fromGrid ? 1 : toGrid ? t : 1 - t;
          if (al <= 0) continue;
          const [x, y] = P.at(A[a].slot[i]);
          c.globalAlpha = al; c.fillStyle = COLOR[a];
          c.beginPath(); c.arc(x, y - (1 - al) * 16, P.rad, 0, 2 * Math.PI); c.fill();
          pts.push([x, y, i, a]);
        }
      }
    }
    c.globalAlpha = 1;

    if (bigA > 0) {
      c.globalAlpha = bigA;
      // The label sits in the empty upper plot area so it never covers the stacks.
      const [tx, ty] = main[TRACK], left = tx > w * 0.7, sz = 40, iy = big.y + 8;
      const ix = clamp(left ? tx - 80 - sz : tx + 80, m.l, w - m.r - sz), lx = left ? ix + sz : ix;
      c.strokeStyle = "rgba(255,255,255,.5)"; c.lineWidth = 1; c.beginPath(); c.moveTo(lx, iy + sz / 2); c.lineTo(tx, ty); c.stroke();
      c.strokeStyle = "#fff"; c.lineWidth = 2; c.beginPath(); c.arc(tx, ty, big.rad + 3, 0, 2 * Math.PI); c.stroke();
      if (thumb.complete) { c.save(); c.beginPath(); c.roundRect(ix, iy, sz, sz, 6); c.clip(); c.drawImage(thumb, ix, iy, sz, sz); c.restore(); }
      const rk = F && local(TRACK) < 0.5 ? F.rank : A[arm].rank[TRACK];
      c.fillStyle = "#fff"; c.font = "600 12px Inter"; c.textAlign = left ? "right" : "left";
      c.fillText(`rank ${rk}`, left ? ix + sz : ix, iy + sz + 16);
      // Headline: share of images in the top 5.
      top = lerp(F ? F.top : 0, A[arm].top, e); col = F ? mix(F.col, COLOR[arm], e) : COLOR[arm];
      c.textAlign = "left"; c.fillStyle = col; c.font = "700 44px Inter"; c.fillText(`${Math.round(top)}%`, m.l, 48);
      const nw = c.measureText(`${Math.round(top)}%`).width;
      c.fillStyle = "#8a95a8"; c.font = "13px Inter"; c.fillText("of images ranked top-5", m.l + nw + 12, 46);
      c.globalAlpha = 1;
    }
  }
  function chance(c, P, text) {
    const y = P.base - (BIN / P.cols) * P.pitch;
    c.strokeStyle = "rgba(138,149,168,.7)"; c.lineWidth = 1; c.setLineDash([3, 4]); c.beginPath(); c.moveTo(P.x, y); c.lineTo(P.x + P.w, y); c.stroke(); c.setLineDash([]);
    c.strokeStyle = "rgba(255,255,255,.25)"; c.beginPath(); c.moveTo(P.x, P.base + 0.5); c.lineTo(P.x + P.w, P.base + 0.5); c.stroke();
    if (text) { c.fillStyle = "#8a95a8"; c.font = "12px Inter"; c.textAlign = "right"; c.fillText(text, P.x + P.w, y - 6); }
  }
  function animate(next, drop) {
    from = drop ? null : { pts: main.map(([x, y]) => [x, y]), col: COLOR[focus(to)], top, rank: A[focus(to)].rank[TRACK], grid: gridAmt > 0.5, rad };
    to = next; prog = 0;
    cancelAnimationFrame(raf);
    const t0 = performance.now(), ms = REDUCED_MOTION ? 1 : 1500;
    const step = (now) => { prog = clamp((now - t0) / ms, 0, 1); draw(); if (prog < 1) raf = requestAnimationFrame(step); };
    raf = requestAnimationFrame(step);
  }
  canvas.addEventListener("mousemove", (e) => {
    const b = canvas.getBoundingClientRect(), mx = e.clientX - b.left, my = e.clientY - b.top;
    const p = pts.find(([x, y]) => (x - mx) ** 2 + (y - my) ** 2 < 36);
    if (!p) return hideTip(tip);
    const [, , i, a] = p;
    showTip(tip, `<img src="${stimURL(R.gallery[i])}" width="72" height="72" style="display:block;border-radius:6px;margin-bottom:4px">${pretty(R.gallery[i])} &middot; <span style="color:${COLOR[a]}">${label(a)}</span> rank ${A[a].rank[i]}`, mx, my, box);
  });
  canvas.addEventListener("mouseleave", () => hideTip(tip));
  tabs.innerHTML = STEPS.map(([, l], i) => `<button data-i="${i}">${l}</button>`).join("");
  let shown = false, want = 0;
  function select(i) {
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === i));
    want = i;
    if (shown && i !== to) animate(i);
  }
  const go = scrollSteps($("#key-pin"), $("#key-card"), STEPS.length, select, 0.5);
  tabs.onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) go(+b.dataset.i); };
  // Phones get no scroll pin, so open on the overview instead of the first stage.
  select(innerWidth > 640 ? 0 : STEPS.length - 1);
  whenVisible(canvas, () => { shown = true; to = want; animate(want, true); });
  thumb.onload = () => { if (shown) draw(); };
  onResize(() => shown && draw());
}

/* ---------------------------------------------------------------- RSVP (ch. 2) */
function rsvpChart() {
  const R = D.rsvp, canvas = $("#rsvp-canvas"), img = $("#rsvp-img");
  const eeg = unpack(R.eeg), [C, N] = eeg.shape, fs = R.sfreq;
  const dur = N / fs, t0 = R.t0; // strip time 0 = 200 ms before the first onset
  const thumbs = R.stems.map((s) => { const i = new Image(); i.src = stimURL(s); return i; });
  let sd = 0; for (const v of eeg.data) sd += v * v; sd = Math.sqrt(sd / eeg.data.length);
  let playing = false, tNow = 0.9, last = 0, speed = 0.5;
  const WIN = 2.0;
  function draw() {
    const { ctx, w, h } = fit(canvas);
    const top = 34, ph = h - top - 22;
    const ta = clamp(tNow - WIN * 0.65, 0, dur - WIN), tb = ta + WIN;
    const X = (t) => ((t - ta) / WIN) * w;
    // Onsets with thumbnails.
    R.onsets.forEach((o, i) => {
      const t = o - t0;
      if (t < ta - 0.2 || t > tb) return;
      const x = X(t), on = tNow >= t && tNow < t + 0.2;
      ctx.fillStyle = on ? "rgba(90,156,248,.12)" : "rgba(255,255,255,.025)";
      ctx.fillRect(x, top, X(t + 0.1) - x, ph);
      ctx.strokeStyle = on ? "rgba(125,180,248,.65)" : "rgba(255,255,255,.12)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, top - 4); ctx.lineTo(x, top + ph); ctx.stroke();
      if (thumbs[i].complete) { ctx.globalAlpha = on ? 1 : 0.55; ctx.drawImage(thumbs[i], x, 2, 28, 28); ctx.globalAlpha = 1; }
    });
    // Traces (past bright, future dim).
    const dy = ph / C, gain = dy * 0.45 / sd;
    for (let c = 0; c < C; c++) {
      const cy = top + dy * (c + 0.5), r = row(eeg, c);
      for (const past of [true, false]) {
        ctx.strokeStyle = past ? `hsl(${215 - c * 4}, 68%, 68%)` : "rgba(255,255,255,.18)";
        ctx.lineWidth = past ? 1.4 : 1;
        ctx.beginPath(); let started = false;
        const i0 = Math.floor(ta * fs), i1 = Math.min(N - 1, Math.ceil(tb * fs));
        for (let i = i0; i <= i1; i++) {
          const t = i / fs; if (past ? t > tNow : t < tNow) continue;
          const x = X(t), y = cy - r[i] * gain;
          started ? ctx.lineTo(x, y) : (ctx.moveTo(x, y), (started = true));
        }
        ctx.stroke();
      }
      ctx.fillStyle = "#8b95a7"; ctx.font = "11px JetBrains Mono"; ctx.fillText(R.channels[c], 4, cy - 3);
    }
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(tNow), top - 4); ctx.lineTo(X(tNow), top + ph); ctx.stroke();
    ctx.fillStyle = "#8b95a7"; ctx.font = "11px JetBrains Mono"; ctx.fillText(`${(tNow + t0).toFixed(2)} s`, X(tNow) + 5, h - 6);
    // Stimulus screen: each image is on for 100 ms of its 200 ms slot.
    const k = R.onsets.findIndex((o) => tNow >= o - t0 && tNow < o - t0 + 0.1);
    if (k >= 0) { if (img.dataset.k !== String(k)) { img.src = thumbs[k].src; img.dataset.k = k; } img.classList.add("on"); } else img.classList.remove("on");
  }
  function loop(now) {
    if (!playing) return;
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    tNow += dt * speed; if (tNow > dur - 0.05) tNow = 0.05;
    draw(); requestAnimationFrame(loop);
  }
  const btn = $("#rsvp-play");
  btn.onclick = () => { playing = !playing; btn.innerHTML = playing ? "❚❚ Pause" : "▶ Play"; if (playing) { last = performance.now(); requestAnimationFrame(loop); } };
  $("#rsvp-speed").onchange = (e) => (speed = +e.target.value);
  canvas.addEventListener("pointerdown", (e) => {
    const b = canvas.getBoundingClientRect(), ta = clamp(tNow - WIN * 0.65, 0, dur - WIN);
    tNow = clamp(ta + ((e.clientX - b.left) / b.width) * WIN, 0, dur); draw();
  });
  whenVisible(canvas, () => { draw(); thumbs.forEach((t) => (t.onload = draw)); });
  onResize(draw);
}

/* ---------------------------------------------------------------- spectra (ch. 6) */
// Both ch. 6 charts share one legend.
const specActive = new Set(ARMS), specRedraw = [];

function spectralErrorChart() {
  const E = D.evoked, canvas = $("#lsd");
  let k = "k1", cur = {}, stop = null;
  const lo = 0.2, hi = 40, ticks = [0.5, 1, 2, 5, 10, 20];
  // Log-spectral distance: RMS over frequency of the dB gap to recorded EEG.
  const lsd = (a) => Math.sqrt(E.psd[a][k].reduce((s, v, i) => s + (10 * (v - E.psd.Real[k][i])) ** 2, 0) / E.freqs.length);
  const target = () => {
    const arms = ARMS.filter((a) => a !== "Real" && specActive.has(a)).map((a) => [a, lsd(a)]).sort((p, q) => p[1] - q[1]);
    return Object.fromEntries(arms.map(([a, v], i) => [a, { v, y: i, o: 1 }]));
  };
  function draw() {
    const { ctx, w, h } = fit(canvas);
    const l = 96, r = w - 78, top = 10, bottom = h - 34, rowH = (bottom - top) / 6, bw = Math.min(14, rowH * 0.24);
    const X = (v) => l + (Math.log(v / lo) / Math.log(hi / lo)) * (r - l);
    ctx.font = "11px JetBrains Mono"; ctx.textAlign = "center"; ctx.fillStyle = "#8b95a7";
    for (const v of ticks) {
      ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,.07)"; ctx.beginPath(); ctx.moveTo(X(v), top); ctx.lineTo(X(v), bottom); ctx.stroke();
      ctx.fillText(v, X(v), bottom + 16);
    }
    ctx.font = "12px Inter"; ctx.fillText("dB", (l + r) / 2, bottom + 31);
    for (const [a, s] of Object.entries(cur)) {
      const y = top + (s.y + 0.5) * rowH, x = X(s.v), col = COLOR[a], hero = a === "DeCaF";
      ctx.globalAlpha = s.o;
      ctx.textAlign = "left"; ctx.font = (hero ? "700" : "500") + " 14px Inter"; ctx.fillStyle = col; ctx.fillText(label(a), 8, y + 5);
      ctx.strokeStyle = "rgba(255,255,255,.06)"; ctx.lineWidth = bw; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(r, y); ctx.stroke();
      const g = ctx.createLinearGradient(l, 0, x, 0); g.addColorStop(0, hexA(col, 0)); g.addColorStop(1, hexA(col, hero ? 0.75 : 0.5));
      ctx.strokeStyle = g; ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(x, y); ctx.stroke();
      ctx.shadowColor = col; ctx.shadowBlur = hero ? 22 : 12; ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(x, y, hero ? 8 : 6, 0, 2 * Math.PI); ctx.fill(); ctx.shadowBlur = 0;
      ctx.fillStyle = hero ? "#fff" : "#cfd6e2"; ctx.font = (hero ? "700" : "500") + " 13px JetBrains Mono";
      ctx.fillText(s.v.toFixed(1), x + (hero ? 16 : 13), y + 5);
      ctx.globalAlpha = 1;
    }
    ctx.lineCap = "butt"; ctx.textAlign = "left";
  }
  function animate(fromZero) {
    const to = target(), from = {};
    for (const a of new Set([...Object.keys(cur), ...Object.keys(to)])) {
      const start = fromZero || !cur[a] ? { v: lo, y: to[a]?.y ?? 0, o: fromZero ? 1 : 0 } : cur[a];
      from[a] = [start, to[a] || { ...start, o: 0 }];
    }
    stop?.();
    stop = tween({ p: 0 }, { p: 1 }, 900, ({ p }) => {
      cur = {};
      for (const [a, [f, t]] of Object.entries(from)) cur[a] = { v: Math.exp(lerp(Math.log(f.v), Math.log(t.v), p)), y: lerp(f.y, t.y, p), o: lerp(f.o, t.o, p) };
      if (p === 1) for (const a of Object.keys(cur)) if (!to[a]) delete cur[a];
      draw();
    });
  }
  seg($("#lsd-k"), (v) => { k = v; animate(false); });
  specRedraw.push(() => animate(false));
  whenVisible(canvas, () => animate(true)); onResize(draw);
}

function bandChart() {
  const B = D.bandpower, canvas = $("#bandpower");
  let k = "k1", prog = 0;
  const active = specActive;
  function draw() {
    const { ctx, w, h } = fit(canvas);
    const P = B[k], nb = P.bands.length, rowH = (h - 10) / nb, l = 96, r = w - 14;
    P.bands.forEach((band, bi) => {
      const H = P.hist[band], e = H.edges, y0 = 6 + bi * rowH, base = y0 + rowH - 18;
      const X = (v) => l + ((v - e[0]) / (e[e.length - 1] - e[0])) * (r - l);
      ctx.fillStyle = "#cfd6e2"; ctx.font = "600 13px Inter"; ctx.fillText(band.split(" ")[0], 8, y0 + rowH / 2 - 4);
      ctx.fillStyle = "#8b95a7"; ctx.font = "11px Inter"; ctx.fillText(band.match(/\((.*)\)/)?.[1] || "", 8, y0 + rowH / 2 + 12);
      ctx.strokeStyle = "rgba(255,255,255,.1)"; ctx.beginPath(); ctx.moveTo(l, base); ctx.lineTo(r, base); ctx.stroke();
      ctx.fillStyle = "#8b95a7"; ctx.font = "10.5px JetBrains Mono";
      for (const v of [Math.ceil(e[0]), Math.floor(e[e.length - 1])]) { const x = X(v); ctx.fillText(v.toFixed(0), x - 6, base + 13); }
      let mx = 0; for (const a of active) mx = Math.max(mx, ...H[a]);
      for (const a of ARMS) {
        if (!active.has(a)) continue;
        const cnt = H[a], col = COLOR[a];
        ctx.beginPath(); ctx.moveTo(X(e[0]), base);
        for (let i = 0; i < cnt.length; i++) ctx.lineTo(X((e[i] + e[i + 1]) / 2), base - (cnt[i] / mx) * (rowH - 26) * prog);
        ctx.lineTo(X(e[e.length - 1]), base);
        ctx.fillStyle = hexA(col, a === "DeCaF" || a === "Real" ? 0.22 : 0.06); ctx.fill();
        ctx.strokeStyle = col; ctx.lineWidth = a === "DeCaF" || a === "Real" ? 2 : 1; ctx.globalAlpha = a === "DeCaF" || a === "Real" ? 1 : 0.65; ctx.stroke(); ctx.globalAlpha = 1;
        const xm = X(H.mean[a]);
        ctx.fillStyle = col; ctx.fillRect(xm - 1, base + 1, 2.5, 6);
      }
    });
  }
  const anim = () => tween({ p: 0 }, { p: 1 }, 1100, (c) => { prog = c.p; draw(); });
  seg($("#bp-k"), (v) => { k = v; anim(); });
  specRedraw.push(draw);
  legend($("#spec-legend"), ARMS, specActive, () => specRedraw.forEach((d) => d()));
  whenVisible(canvas, anim); onResize(draw);
}

/* ---------------------------------------------------------------- augmentation (ch. 8) */
function augChart() {
  const canvas = $("#augplot"), tip = $("#aug-tip"), box = canvas.parentElement;
  const A = D.paper.augment;
  let set = "THINGS", k = "k80", cur = null, bars = [];
  const target = () => Object.fromEntries(A[set].map((r) => [r.arm, r[k][0] - A.real[k][0]]));
  function draw() {
    const { ctx, w, h } = fit(canvas);
    const narrow = w < 520;
    const rows = A[set], n = rows.length, l = narrow ? 74 : 112, r = w - (narrow ? 48 : 72), top = 38, bh = (h - top - 30) / n;
    const minV = narrow ? -10 : -12, maxV = narrow ? 12 : 13;
    const X = (v) => l + ((v - minV) / (maxV - minV)) * (r - l);
    const ticks = (r - l) >= 480 ? [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12] : [-8, -4, 0, 4, 8, 12];
    ctx.font = `${narrow ? 11 : 12}px Inter`; ctx.fillStyle = "#8b95a7"; ctx.textAlign = "center";
    for (const v of ticks) {
      const x = X(v); ctx.strokeStyle = v === 0 ? "rgba(255,255,255,.5)" : "rgba(255,255,255,.07)";
      ctx.beginPath(); ctx.moveTo(x, top - 6); ctx.lineTo(x, h - 26); ctx.stroke(); ctx.fillText((v > 0 ? "+" : "") + v, x, h - 10);
    }
    ctx.fillStyle = "#cfd6e2"; ctx.fillText(`real-only: ${A.real[k][0]}%`, clamp(X(0), l + 46, r - 46), top - 16);
    ctx.textAlign = "left";
    bars = [];
    rows.forEach((row, i) => {
      const d = cur[row.arm], y = top + i * bh + bh * 0.18, hh = bh * 0.64, col = COLOR[row.arm];
      const x0 = X(0), x1 = X(d);
      const g = ctx.createLinearGradient(x0, 0, x1, 0); g.addColorStop(0, hexA(col, 0.25)); g.addColorStop(1, col);
      ctx.fillStyle = g; ctx.beginPath(); ctx.roundRect(Math.min(x0, x1), y, Math.abs(x1 - x0), hh, 5); ctx.fill();
      if (row.arm === "DeCaF") { ctx.save(); ctx.shadowColor = col; ctx.shadowBlur = 22; ctx.fill(); ctx.restore(); }
      ctx.fillStyle = "#fff"; ctx.font = `${row.arm === "DeCaF" ? 700 : 500} ${narrow ? 12.5 : 14}px Inter`; ctx.textAlign = "right";
      ctx.fillText(label(row.arm), l - (narrow ? 10 : 14), y + hh / 2 + 4);
      ctx.font = `600 ${narrow ? 12 : 13}px Inter`; ctx.fillStyle = row.arm === "DeCaF" ? "#8bc0ff" : "#e9edf3";
      const txt = `${d >= 0 ? "+" : ""}${d.toFixed(1)}`;
      if (narrow) {
        ctx.textAlign = "right";
        ctx.fillText(txt, w - 4, y + hh / 2 + 4);
      } else {
        ctx.textAlign = "left";
        ctx.fillText(txt, d >= 0 ? x1 + 8 : x1 - 8 - ctx.measureText(txt).width, y + hh / 2 + 5);
      }
      ctx.textAlign = "left";
      bars.push({ y, hh, row });
    });
  }
  canvas.addEventListener("mousemove", (e) => {
    const b = canvas.getBoundingClientRect(), my = e.clientY - b.top, bar = bars.find((x) => my >= x.y && my <= x.y + x.hh);
    if (!bar) return hideTip(tip);
    const r = bar.row;
    showTip(tip, `<b style="color:${COLOR[r.arm]}">real + ${label(r.arm)} (${set})</b><br>top-5 ${r[k][0]} ± ${r[k][1]}%<br>mean rank ${r[k === "k1" ? "rank1" : "rank80"]} <span class="muted">(real-only ${A.real[k === "k1" ? "rank1" : "rank80"]})</span>`, e.clientX - b.left, my, box);
  });
  canvas.addEventListener("mouseleave", () => hideTip(tip));
  const go = () => { const from = cur || Object.fromEntries(A[set].map((r) => [r.arm, 0])); tween(from, target(), 900, (c) => { cur = c; draw(); }); };
  whenVisible(canvas, go); onResize(() => cur && draw());
  return { setStep(newSet, newK) { set = newSet; k = newK; go(); } };
}
