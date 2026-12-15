// Page wiring: navigation, reveals, method, explorer, topomaps, retrieval demo, ablations, reconstructions.
"use strict";
const SHOWCASE = ["beaver_04s", "flamingo_05s", "eagle_06s", "cheetah_05s", "hamburger_01s", "jelly_bean_06s",
  "orange_07s", "strawberry_09n", "pug_09s", "panther_01b", "gondola_11s", "jukebox_01n"];
const pretty = (s) => s.replace(/_\d+\w$/, "").replace(/_/g, " ");
const chIndex = (n) => EL.names.indexOf(n);
const MS = (i) => -200 + i * 5;

/* ---------------------------------------------------------------- chrome */
function chrome() {
  const toc = $("#toc"), secs = $$("section[data-title]");
  toc.innerHTML = secs.map((s) => `<a href="#${s.id}">${s.dataset.title}</a>`).join("");
  const links = $$("a", toc), bar = $("#progress"), top = $("#topbar");
  const onScroll = () => {
    const y = scrollY, H = document.documentElement.scrollHeight - innerHeight;
    bar.style.width = `${(100 * y) / H}%`;
    top.classList.toggle("scrolled", y > 20);
    let cur = -1; secs.forEach((s, i) => { if (s.getBoundingClientRect().top < innerHeight * 0.4) cur = i; });
    links.forEach((a, i) => a.classList.toggle("on", i === cur));
  };
  addEventListener("scroll", onScroll, { passive: true }); onScroll();
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 });
  $$(".reveal").forEach((el) => io.observe(el));
  // Hero counters.
  $$("[data-count]").forEach((el, i) => {
    const v = +el.dataset.count, d = +el.dataset.dec;
    setTimeout(() => tween({ v: 0 }, { v }, 1800, (c) => (el.textContent = c.v.toFixed(d))), 400 + i * 200);
  });
  $("#copy-bib").onclick = async (e) => {
    const btn = e.currentTarget, txt = $("#bib").textContent;
    let ok = false;
    try {
      if (navigator.clipboard?.writeText) { await navigator.clipboard.writeText(txt); ok = true; }
    } catch {}
    if (!ok) {
      try {
        const ta = document.createElement("textarea");
        ta.value = txt; ta.setAttribute("readonly", "");
        ta.style.cssText = "position:fixed;opacity:0;pointer-events:none";
        document.body.appendChild(ta); ta.select();
        ok = document.execCommand("copy");
        ta.remove();
      } catch {}
    }
    btn.textContent = ok ? "Copied ✓" : "Copy failed";
    setTimeout(() => (btn.textContent = "Copy"), 1500);
  };
}

/* ---------------------------------------------------------------- method: flow slider */
function flowSlider() {
  const card = $("#flow-card");
  if (!D.flow) { card.style.display = "none"; return; }
  const F = D.flow, ts = F.t, trajs = F.traj.map(unpack), x1s = F.x0hat.map(unpack);
  let which = 0, t = 0, playing = false, draws = null;
  const pick = $("#flow-stims");
  pick.innerHTML = F.stems.map((s, i) => `<img src="${stimURL(s)}" title="${pretty(s)}" data-i="${i}" class="${i ? "" : "on"}">`).join("");
  pick.onclick = (e) => { const i = e.target.dataset.i; if (i == null) return; which = +i; $$("img", pick).forEach((m) => m.classList.toggle("on", m === e.target)); draw(); };
  const C = 63;
  const scaleOf = (a) => { const r = row(a, a.shape[0] - 1); let s = 0; for (const v of r) s += v * v; return 1 / Math.sqrt(s / r.length); };
  const interp = (a, tt) => {
    const n = a.shape[0]; let k = 0; while (k < n - 2 && ts[k + 1] < tt) k++;
    const f = clamp((tt - ts[k]) / (ts[k + 1] - ts[k] || 1), 0, 1), r0 = row(a, k), r1 = row(a, k + 1), out = new Float32Array(r0.length);
    for (let i = 0; i < out.length; i++) out[i] = r0[i] + (r1[i] - r0[i]) * f;
    return out;
  };
  function panel(canvas, flat, sc, hue) {
    const { ctx, w, h } = fit(canvas), T = flat.length / C, rows = [];
    for (let c = 0; c < C; c++) rows.push(flat.subarray(c * T, (c + 1) * T));
    ctx.globalCompositeOperation = "lighter";
    const dy = (h - 20) / C;
    for (let c = 0; c < C; c++) drawTraces(ctx, 8, 10 + c * dy, w - 16, dy, [rows[c]], { color: `hsl(${hue + c * 0.35},74%,${60 + (c % 2) * 5}%)`, gain: sc * 0.9, alpha: 0.72, width: 1 });
    ctx.globalCompositeOperation = "source-over";
  }
  function draw() {
    const sc = scaleOf(trajs[which]);
    panel($("#flow-xt"), interp(trajs[which], t), sc, 212);
    panel($("#flow-x1"), interp(x1s[which], t), sc, 196);
    $("#flow-tval").textContent = t.toFixed(2);
    $("#flow-t").value = Math.round(t * 1000);
  }
  $("#flow-t").oninput = (e) => { t = e.target.value / 1000; playing = false; draw(); };
  const btn = $("#flow-play");
  btn.onclick = () => {
    playing = !playing; btn.innerHTML = playing ? "❚❚" : "▶";
    if (t >= 0.999) t = 0;
    let last = performance.now();
    const loop = (now) => { if (!playing || t >= 1) return; t = Math.min(1, t + (now - last) / 3500); last = now; draw(); if (t >= 1) { setTimeout(() => { if (!playing) return; t = 0; last = performance.now(); requestAnimationFrame(loop); }, 800); } else requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  };
  whenVisible(card, () => { draw(); btn.click(); });
  onResize(draw);
  onResize(drawDraws);
  pick.addEventListener("click", drawDraws);
  drawDraws();

  function drawDraws() {
    const box = $("#draws-box"), j = F.draws.stems.indexOf(F.stems[which]);
    box.style.display = j < 0 ? "none" : "";
    if (j < 0) return;
    const A = draws ||= unpack(F.draws.eeg), oz = EL.names.indexOf("Oz");
    const { ctx, w, h } = fit($("#flow-draws")), n = A.shape[1], T = A.shape[3], mean = new Float32Array(T);
    const rows = [];
    for (let k = 0; k < n; k++) { const r = row(A, j, k, oz); rows.push(r); for (let t = 0; t < T; t++) mean[t] += r[t] / n; }
    rows.forEach((r, k) => drawTraces(ctx, 8, 0, w - 16, h, [r], { color: `hsl(${210 + k * 4},60%,66%)`, gain: 0.22, alpha: 0.45, width: 1 }));
    drawTraces(ctx, 8, 0, w - 16, h, [mean], { color: "#5a9cf8", gain: 0.22, alpha: 1, width: 2.4, glow: 4 });
  }
}

/* ---------------------------------------------------------------- explorer */
function explorer() {
  const tiles = $("#tiles"), plot = $("#ex-plot"), map = $("#ex-map");
  tiles.innerHTML = SHOWCASE.map((s, i) => `<div class="tile ${i ? "" : "on"}" data-s="${s}" title="${pretty(s)}"><img src="${stimURL(s)}" alt="${pretty(s)}" width="96" height="96" loading="lazy"></div>`).join("");
  let stem = SHOWCASE[0], ch = chIndex("Oz"), mode = "erp", data = null, shown = null, stopAnim = null;
  const active = new Set(["Real", "BERG+N", "JET", "DeCaF"]);
  const topo = new Topo();
  const cache = {};
  async function load(s) {
    if (!cache[s]) {
      if (!D[`img:${s}`]) await loadScript(`data/images/${s}.js`);
      const raw = D[`img:${s}`];
      cache[s] = { erp: Object.fromEntries(ARMS.map((a) => [a, unpack(raw.erp[a])])), single: Object.fromEntries(ARMS.map((a) => [a, unpack(raw.single[a])])) };
    }
    return cache[s];
  }
  // Real ERP topography in the 100-200 ms window, independent of the selected channel.
  function topoVals(d) {
    const r = d.erp.Real, T = 200, vals = new Float32Array(63);
    for (let c = 0; c < 63; c++) { let s = 0; for (let t = 60; t < 80; t++) s += r.data[c * T + t]; vals[c] = s / 20; }
    return vals;
  }
  // Everything the chart needs, sliced at the current channel; the thing we tween between.
  function snapshot() {
    return {
      erp: Object.fromEntries(ARMS.map((a) => [a, row(data.erp[a], ch)])),
      single: Object.fromEntries(ARMS.map((a) => [a, [0, 1, 2].map((k) => row(data.single[a], k, ch))])),
      topo: topoVals(data),
    };
  }
  function lerpRow(a, b, t) { const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = lerp(a[i], b[i], t); return o; }
  function blend(a, b, t) {
    return {
      erp: Object.fromEntries(ARMS.map((arm) => [arm, lerpRow(a.erp[arm], b.erp[arm], t)])),
      single: Object.fromEntries(ARMS.map((arm) => [arm, a.single[arm].map((r, k) => lerpRow(r, b.single[arm][k], t))])),
      topo: lerpRow(a.topo, b.topo, t),
    };
  }
  // Animate from whatever is currently displayed (even mid-tween) to a new target; first call jumps.
  function show(target) {
    stopAnim?.();
    if (!shown || REDUCED_MOTION) { shown = target; draw(); return; }
    const from = shown;
    stopAnim = rafTween(450, (t) => { shown = t < 1 ? blend(from, target, t) : target; draw(); });
  }
  async function select(s) {
    stem = s; $$(".tile", tiles).forEach((t) => t.classList.toggle("on", t.dataset.s === s));
    data = await load(s); show(snapshot());
  }
  function mapRect(w, h) {
    const size = Math.min(w - 8, h - 28);
    return [(w - size) / 2, 4, size];
  }
  function drawMap() {
    const { ctx, w, h } = fit(map);
    let lim = 0; for (const v of shown.topo) lim = Math.max(lim, Math.abs(v));
    const [mx, my, ms] = mapRect(w, h);
    topo.paint(ctx, shown.topo, lim || 1, mx, my, ms, { hi: ch });
    ctx.fillStyle = "#fff"; ctx.font = "600 13px Inter"; ctx.textAlign = "left"; ctx.fillText(EL.names[ch], 8, 18);
    ctx.fillStyle = "#8b95a7"; ctx.font = "11px Inter"; ctx.textAlign = "center"; ctx.fillText("Real ERP, 100-200 ms", w / 2, h - 6);
    ctx.textAlign = "left";
  }
  function draw() {
    if (!shown) return;
    drawMap();
    $("#ex-title").textContent = `${pretty(stem)} · channel ${EL.names[ch]} · subject 1`;
    const { ctx, w, h } = fit(plot), T = 200, xs = Array.from({ length: T }, (_, i) => MS(i));
    if (mode === "erp") {
      let lim = 0;
      for (const a of ARMS) if (active.has(a)) for (const x of shown.erp[a]) lim = Math.max(lim, Math.abs(x));
      lim = lim * 1.1 || 1;
      const ax = new Axes(ctx, w, h, { x: [-200, 795], y: [-lim, lim] });
      ax.draw({ xt: [-200, 0, 200, 400, 600, 800], yt: [-lim * 0.8, 0, lim * 0.8], xl: "time from stimulus onset (ms)", yl: "amplitude (a.u.)", yf: (v) => v.toFixed(2) });
      ctx.fillStyle = "rgba(90,156,248,.07)"; ctx.fillRect(ax.X(0), ax.m.t, ax.X(100) - ax.X(0), ax.ph);
      for (const a of ARMS) if (active.has(a)) ax.line(xs, shown.erp[a], COLOR[a], a === "DeCaF" || a === "Real" ? 2.6 : 1.5, a === "Real" || a === "DeCaF" ? 1 : 0.85, a.endsWith("+N") ? [4, 3] : null);
    } else {
      const arms = ARMS.filter((a) => active.has(a)), rh = (h - 30) / Math.max(1, arms.length);
      let lim = 0; for (const a of arms) for (let k = 0; k < 3; k++) for (const x of shown.single[a][k]) lim = Math.max(lim, Math.abs(x));
      arms.forEach((a, i) => {
        const y = 4 + i * rh;
        ctx.fillStyle = COLOR[a]; ctx.font = "600 12.5px Inter"; ctx.fillText(label(a), 6, y + rh / 2 + 4);
        ctx.strokeStyle = "rgba(255,255,255,.06)"; ctx.beginPath(); ctx.moveTo(80, y + rh / 2); ctx.lineTo(w - 6, y + rh / 2); ctx.stroke();
        for (let k = 0; k < 3; k++) drawTraces(ctx, 80, y, w - 86, rh, [shown.single[a][k]], { color: COLOR[a], gain: 0.5 / lim, alpha: 0.85 - k * 0.2, width: 1.2 });
      });
      const x0 = 80 + ((0 + 200) / 1000) * (w - 86);
      ctx.strokeStyle = "rgba(125,180,248,.5)"; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, h - 24); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#8b95a7"; ctx.font = "11.5px Inter"; ctx.fillText("onset", x0 + 4, h - 10); ctx.fillText("3 single trials per generator · shared scale (-200 to 800 ms)", w - 330, h - 10);
    }
  }
  tiles.onclick = (e) => { const t = e.target.closest(".tile"); if (t) select(t.dataset.s); };
  map.addEventListener("click", (e) => {
    const b = map.getBoundingClientRect(), [mx, my, ms] = mapRect(b.width, b.height);
    const c = topo.pick(e.clientX - b.left, e.clientY - b.top, mx, my, ms);
    if (c >= 0) { ch = c; show(snapshot()); }
  });
  seg($("#ex-mode"), (v) => { mode = v; draw(); });
  legend($("#ex-legend"), ARMS, active, draw);
  whenVisible(plot, () => select(stem));
  onResize(draw);
}

/* ---------------------------------------------------------------- topomaps */
function topomaps() {
  const E = D.evoked, grid = $("#topo-grid"), T = 200;
  const g = Object.fromEntries(ARMS.map((a) => [a, unpack(E.grand[a])]));
  grid.innerHTML = ARMS.map((a) => `<div class="topo"><canvas data-a="${a}"></canvas><div style="color:${COLOR[a]}">${label(a)}</div></div>`).join("");
  const topo = new Topo();
  const lims = Object.fromEntries(ARMS.map((a) => [a, Math.max(...g[a].data.map(Math.abs))]));
  const shared = Math.max(...Object.values(lims));
  let ti = 64, ch = chIndex("Oz"), playing = false;
  const vals = new Float32Array(63);
  function draw() {
    for (const cv of $$("canvas", grid)) {
      const a = cv.dataset.a, { ctx, w } = fit(cv);
      for (let c = 0; c < 63; c++) vals[c] = g[a].data[c * T + ti];
      topo.paint(ctx, vals, ($("#topo-shared").checked ? shared : lims[a]) * 0.85, 2, 2, w - 4, { hi: ch, dotColor: "rgba(255,255,255,.3)" });
    }
    $("#topo-tval").textContent = `${MS(ti)} ms`; $("#topo-t").value = ti;
    const { ctx, w, h } = fit($("#topo-erp")), xs = Array.from({ length: T }, (_, i) => MS(i));
    let lim = 0; for (const a of ARMS) for (const v of row(g[a], ch)) lim = Math.max(lim, Math.abs(v));
    const ax = new Axes(ctx, w, h, { x: [-200, 795], y: [-lim * 1.1, lim * 1.1], margin: { b: 46 } });
    ax.draw({ xt: [-200, 0, 200, 400, 600, 800], yt: [0], xl: `time (ms) · grand average at ${EL.names[ch]}`, yf: () => "0" });
    for (const a of ARMS) ax.line(xs, row(g[a], ch), COLOR[a], a === "DeCaF" || a === "Real" ? 2.4 : 1.3, a === "DeCaF" || a === "Real" ? 1 : 0.7);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(ax.X(MS(ti)), ax.m.t); ctx.lineTo(ax.X(MS(ti)), h - ax.m.b); ctx.stroke();
    return ax;
  }
  $("#topo-t").oninput = (e) => { ti = +e.target.value; draw(); };
  $("#topo-shared").onchange = draw;
  $("#topo-erp").addEventListener("pointermove", (e) => {
    if (!e.buttons) return; const b = e.currentTarget.getBoundingClientRect(), ax = draw();
    ti = clamp(Math.round((ax.invX(e.clientX - b.left) + 200) / 5), 0, T - 1); draw();
  });
  grid.addEventListener("click", (e) => {
    const cv = e.target.closest("canvas"); if (!cv) return;
    const b = cv.getBoundingClientRect(), c = topo.pick(e.clientX - b.left, e.clientY - b.top, 2, 2, b.width - 4);
    if (c >= 0) { ch = c; draw(); }
  });
  const btn = $("#topo-play");
  btn.onclick = () => {
    playing = !playing; btn.innerHTML = playing ? "❚❚" : "▶";
    let last = 0;
    const loop = (now) => { if (!playing) return; if (now - last > 45) { ti = (ti + 1) % T; draw(); last = now; } requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  };
  whenVisible(grid, () => { draw(); btn.click(); });
  onResize(draw);
}

/* ---------------------------------------------------------------- retrieval demo */
function retrievalDemo() {
  const card = $("#ret-card");
  if (!D.retrieval) { card.style.display = "none"; return; }
  const R = D.retrieval, gal = $("#ret-gallery"), N = R.gallery.length;
  const sims = Object.fromEntries(ARMS.map((a) => [a, unpack(R.sims[a])]));
  let q = R.gallery.indexOf("flamingo_05s"); if (q < 0) q = 0;
  let arm = "DeCaF", ki = 0;
  $("#ret-arm").innerHTML = ARMS.map((a) => `<button data-v="${a}" style="--c:${COLOR[a]}" class="${a === arm ? "on" : ""}">${label(a)}</button>`).join("");
  seg($("#ret-arm"), (v) => { arm = v; update(); });
  gal.innerHTML = R.gallery.map((s, i) => `<div class="gal" data-i="${i}" title="${pretty(s)}"><img src="${stimURL(s)}" width="64" height="64" loading="lazy" alt=""><b></b></div>`).join("");
  const cells = $$(".gal", gal);
  function layout(order) {
    const cols = innerWidth < 960 ? 10 : 20, gap = 5, w = gal.clientWidth, s = (w - gap * (cols - 1)) / cols;
    gal.style.height = `${Math.ceil(N / cols) * (s + gap)}px`;
    order.forEach((idx, pos) => {
      const c = cells[idx]; c.style.width = c.style.height = `${s}px`;
      c.style.transform = `translate(${(pos % cols) * (s + gap)}px, ${Math.floor(pos / cols) * (s + gap)}px)`;
      c.classList.toggle("top5", pos < 5); c.classList.toggle("target", idx === q);
      c.style.opacity = pos < 20 || idx === q ? 1 : 0.45;
      c.querySelector("b").textContent = pos < 5 ? pos + 1 : "";
    });
  }
  function update() {
    const v = row(sims[arm], q, ki), order = [...Array(N).keys()].sort((a, b) => v[b] - v[a]);
    const rank = order.indexOf(q) + 1;
    layout(order);
    $("#ret-img").src = stimURL(R.gallery[q]); $("#ret-stem").textContent = pretty(R.gallery[q]);
    $("#ret-rank").innerHTML = `rank <span style="color:${rank <= 5 ? "#7db4f8" : "#fff"}">${rank}</span><span class="muted small"> / ${N}</span>`;
    $("#ret-kval").textContent = R.ks[ki];
    $("#ret-caption").innerHTML = `Subject ${R.subject}, <b style="color:${COLOR[arm]}">${label(arm)}</b>: <b>${R.top5[arm][ki]}%</b> top-5 over all ${R.ks[ki]}-trial averages.`;
  }
  $("#ret-k").oninput = (e) => { ki = +e.target.value; update(); };
  $("#ret-rand").onclick = () => { q = Math.floor(Math.random() * N); update(); };
  gal.onclick = (e) => { const c = e.target.closest(".gal"); if (c) { q = +c.dataset.i; update(); } };
  whenVisible(card, update);
  onResize(update);
}

/* ---------------------------------------------------------------- ablations */
/**
 * One pinned card, scroll-stepped through three sections: decoder loss (1 step, with its
 * own toggles), guidance (one step per w, a single tweened line plot), model scale (one
 * step per size S..XXL). `ref` is the paper's default run (XL, w=3.5), used for the deltas
 * shown in the metric tiles.
 */
function ablations() {
  const P = D.paper, ctrl = $("#abl-ctrl"), met = $("#abl-metrics"), extra = $("#abl-extra"), cap = $("#abl-caption"), tabs = $("#abl-tabs");
  const ref = P.scale[3]; // XL, L1 + decoder, w=3.5: the paper's default
  const M = [["k1", "TRTS top-5, k=1", 100, 1, "%"], ["k80", "TRTS top-5, k=80", 100, 1, "%"], ["r", "ERP correlation r", 1, 1, ""], ["fid", "TS-FID", 8, -1, ""]];
  let shown = { k1: 0, k80: 0, r: 0, fid: 0 }, stop;
  function metricTiles() {
    met.innerHTML = M.map(([k, n]) => `<div class="metric" data-k="${k}"><div class="name">${n}</div><div><span class="val">-</span><span class="delta"></span></div><div class="track"><div class="fill"></div></div></div>`).join("");
  }
  function show(v) {
    stop?.(); stop = tween(shown, { k1: v.k1, k80: v.k80, r: v.r, fid: v.fid }, 600, (c) => {
      shown = c;
      for (const [k, , max, sgn, unit] of M) {
        const el = $(`.metric[data-k="${k}"]`, met); if (!el) continue;
        const d = v[k] - ref[k], good = d * sgn > 0;
        $(".val", el).textContent = c[k].toFixed(k === "r" ? 3 : k === "fid" ? 2 : 1) + unit;
        const dd = Math.abs(d) < 1e-9 ? "" : `${d > 0 ? "+" : ""}${d.toFixed(k === "r" ? 3 : k === "fid" ? 2 : 1)}`;
        $(".delta", el).textContent = dd; $(".delta", el).className = `delta ${dd ? (good ? "up" : "down") : ""}`;
        $(".fill", el).style.width = `${clamp(c[k] / max, 0, 1) * 100}%`;
      }
    });
  }
  const SECTIONS = ["Training objective", "Guidance weight", "Model scale"];
  tabs.innerHTML = SECTIONS.map((l, i) => `<button data-si="${i}">${l}</button>`).join("");

  function renderObjective() {
    metricTiles(); extra.innerHTML = "";
    let dec = true, mse = false;
    ctrl.innerHTML = `<h4>Training objective</h4><div class="big" id="ab-big"></div>
      <div style="display:grid;gap:14px"><div class="toggle on" id="tg-dec"><span class="sw"></span><span>Decoder calibration loss $\\mathcal{L}_\\text{dec}$</span></div>
      <div class="toggle" id="tg-mse"><span class="sw"></span><span>MSE reconstruction loss (instead of L1)</span></div></div>`;
    const upd = () => {
      if (!dec) mse = false;
      $("#tg-dec").classList.toggle("on", dec); $("#tg-mse").classList.toggle("on", mse); $("#tg-mse").style.opacity = dec ? 1 : 0.4;
      const r = P.objective.find((o) => o.dec === dec && o.recon === (mse ? "MSE" : "L1"));
      $("#ab-big").textContent = r.name; show(r);
    };
    $("#tg-dec").onclick = () => { dec = !dec; upd(); };
    $("#tg-mse").onclick = () => { if (dec) { mse = !mse; upd(); } };
    upd();
    cap.innerHTML = "Without decoder calibration, single-trial top-5 drops from 62.7% to 34.4%.";
    typeset(ctrl);
  }
  function renderGuidance() {
    metricTiles(); extra.innerHTML = "";
    const def = P.guidance.findIndex((r) => r.w === 3.5);
    ctrl.innerHTML = `<h4>Classifier-free guidance weight</h4><div class="big">$w_g=$ <span id="ab-big"></span></div>
      <div class="slider-row"><input type="range" id="ab-g-slider" min="0" max="${P.guidance.length - 1}" value="${def}"></div>`;
    const slider = $("#ab-g-slider");
    const upd = () => { const r = P.guidance[+slider.value]; $("#ab-big").textContent = r.w; show(r); };
    slider.oninput = upd;
    upd();
    cap.innerHTML = "Higher guidance improves retrieval but hurts fidelity. DeCaF uses $w_g=3.5$.";
    typeset(ctrl); typeset(cap);
  }
  function renderScale() {
    metricTiles(); extra.innerHTML = "";
    const def = P.scale.indexOf(ref);
    ctrl.innerHTML = `<h4>Model size</h4><div class="big" id="ab-big"></div><div class="small muted" id="ab-sub"></div><div class="scale-bars" id="ab-bars">${P.scale.map((s, j) => `<div data-i="${j}" style="height:${(15 + 85 * Math.sqrt(s.params / 222)).toFixed(0)}%"><span>${s.size}</span></div>`).join("")}</div>`;
    const select = (i) => {
      const r = P.scale[i];
      $$("#ab-bars div").forEach((d, j) => d.classList.toggle("on", j === i));
      $("#ab-big").textContent = `${r.size} · ${r.params}M`; $("#ab-sub").textContent = `width ${r.dim}, ${r.layers} transformer blocks`; show(r);
    };
    $("#ab-bars").onclick = (e) => { const d = e.target.closest("[data-i]"); if (d) select(+d.dataset.i); };
    select(def);
    cap.innerHTML = "Retrieval keeps improving with model size, while ERP r and TS-FID plateau around M.";
  }
  let swapId = 0, first = true;
  const RENDER = [renderObjective, renderGuidance, renderScale];
  function onStep(si) {
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === si));
    const parts = [ctrl, met, extra, cap], token = ++swapId;
    parts.forEach((e) => { e.style.opacity = 0; });
    setTimeout(() => {
      if (token !== swapId) return;
      RENDER[si]();
      parts.forEach((e) => { e.style.opacity = 1; });
    }, first || REDUCED_MOTION ? 0 : 250);
    first = false;
  }
  const go = scrollSteps($("#abl-pin"), $("#abl-card"), SECTIONS.length, onStep);
  tabs.onclick = (e) => { const b = e.target.closest("[data-si]"); if (b) go(+b.dataset.si); };
  whenVisible($("#abl-card"), () => onStep(0));
}

/* ---------------------------------------------------------------- reconstructions */
/**
 * Meta-style scroll steps: `panel` sticks in the vertical centre of the viewport while the page scrolls
 * through `n` steps; clicking a step scrolls to it. Falls back to a plain block on small screens.
 */
function scrollSteps(wrap, panel, n, onStep, perStep = 0.3) {
  const room = wrap.appendChild(document.createElement("div"));
  let on = false, top = 0, side = -1;
  const progress = () => (top - wrap.getBoundingClientRect().top) / room.offsetHeight;
  const update = () => {
    if (!on) return;
    const s = clamp(Math.floor(progress() * n), 0, n - 1);
    if (s !== side) { side = s; onStep(s); }
  };
  const layout = () => {
    const barH = $("#topbar").offsetHeight;
    on = innerWidth > 640 && panel.offsetHeight <= innerHeight - barH - 24;
    top = barH + Math.max(12, (innerHeight - barH - panel.offsetHeight) / 2);
    panel.style.position = on ? "sticky" : "";
    panel.style.top = on ? `${top}px` : "";
    room.style.height = on ? `${Math.round(innerHeight * perStep * n)}px` : "0";
    update();
  };
  addEventListener("scroll", () => requestAnimationFrame(update), { passive: true });
  addEventListener("resize", layout);
  layout();
  return (k) => {
    onStep(k);
    if (on) scrollTo({ top: wrap.getBoundingClientRect().top + scrollY - top + (k + 0.5) / n * room.offsetHeight, behavior: "smooth" });
  };
}

/* ---------------------------------------------------------------- method overview (ch. 3): pinned panel viewer */
function overviewSteps() {
  const STEPS = [
    { label: "Training", left: false,
      title: "Training: flow matching with decoder calibration",
      body: [
        "<b>A.</b> The velocity network $v_\\theta$ predicts $\\hat u_t$ to transport the noisy state $x_t$ toward the clean recording, while $\\mathcal{L}_\\text{recon}$ regresses $\\hat u_t$ against the target velocity $x-\\varepsilon$.",
        "From the same velocity prediction, the one-step clean estimate $\\hat x_{1|t}=x_t+(1-t)\\,\\hat u_t$ is passed through a frozen EEG decoder $f$, and $\\mathcal{L}_\\text{dec}$ aligns its representation with that of the real recording.",
        "<b>B.</b> The calibrator $f$ is a REVE encoder pretrained on real EEG and aligned to frozen DINOv2 image embeddings via InfoNCE.",
      ] },
    { label: "Architecture", left: true,
      title: "Architecture",
      body: [
        "<b>C.</b> Noisy EEG is patchified with 3D spatial electrode encodings and temporal positional encodings, then processed by a Diffusion Transformer. adaLN-Zero conditions every block on the DINOv2 image embedding, flow time $t$, and subject identity.",
        "<b>D.</b> At inference, DeCaF integrates $v_\\theta$ from Gaussian noise over 25 Euler steps conditioned on the target image and subject. Each noise seed yields a distinct, realistic single trial.",
      ] },
  ];
  const figbox = $("#ov-figbox"), tabs = $("#ov-tabs"), text = $("#ov-text"), inner = document.createElement("div");
  inner.className = "fade";
  text.appendChild(inner);
  tabs.innerHTML = STEPS.map((s, i) => `<button data-i="${i}">${s.label}</button>`).join("");
  let current = -1;
  function select(i) {
    if (i === current) return;
    current = i;
    const s = STEPS[i];
    text.classList.toggle("left", s.left);
    figbox.classList.toggle("right", s.left);
    inner.style.opacity = 0;
    setTimeout(() => {
      inner.innerHTML = `<h4>${s.title}</h4>` + s.body.map((p) => `<p>${p}</p>`).join("");
      inner.style.opacity = 1; typeset(inner);
    }, REDUCED_MOTION ? 0 : 350);
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === i));
  }
  const go = scrollSteps($("#ov-pin"), $("#ov-card"), STEPS.length, select);
  tabs.onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) go(+b.dataset.i); };
  select(0);
}

function recon() {
  const items = D.recon.items, src = (it, kind) => `assets/recon/${it.id}_${kind}.webp`;
  const tabs = $("#rc-tabs"), caption = $("#rc-caption");
  tabs.innerHTML = items.map((it, i) => `<button data-i="${i}"><img src="${src(it, "stimulus")}" alt=""><span>${pretty(it.stem)}</span></button>`).join("");
  // Four items: preload every image up front so switching tabs never waits on the network mid-crossfade.
  items.forEach((it) => ["stimulus", "real", "decaf_things", "gt"].forEach((k) => { new Image().src = src(it, k); }));
  const slots = [["#rc-stim", "stimulus"], ["#rc-a", "real"], ["#rc-b", "decaf_things"], ["#rc-gt", "gt"]].map(([sel, kind]) => [$(sel), kind]);
  let shown = -1;
  function select(i) {
    if (i === shown) return;
    const it = items[i], instant = shown < 0;
    shown = i;
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === i));
    const swap = () => {
      slots.forEach(([img, kind]) => { img.src = src(it, kind); img.style.opacity = 1; });
      caption.innerHTML = `<b>${pretty(it.stem)}</b>, subject ${it.subject}. CLIP identification: real-only ${it.clip.real.toFixed(1)}%, + DeCaF ${it.clip.decaf_things.toFixed(1)}%.`;
      caption.style.opacity = 1;
    };
    if (instant) { swap(); return; }
    slots.forEach(([img]) => (img.style.opacity = 0));
    caption.style.opacity = 0;
    setTimeout(swap, 200);
  }
  tabs.onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) select(+b.dataset.i); };
  select(0);
  const cmp = $("#rc-cmp"), topEl = $("#rc-top"), handle = $("#rc-handle");
  const setPos = (f) => { topEl.style.clipPath = `inset(0 0 0 ${f * 100}%)`; handle.style.left = `${f * 100}%`; };
  let drag = false;
  cmp.addEventListener("pointerdown", (e) => { drag = true; cmp.setPointerCapture(e.pointerId); move(e); });
  cmp.addEventListener("pointerup", () => (drag = false));
  const move = (e) => { if (!drag) return; const b = cmp.getBoundingClientRect(); setPos(clamp((e.clientX - b.left) / b.width, 0, 1)); };
  cmp.addEventListener("pointermove", move);
  whenVisible(cmp, () => tween({ f: 0.9 }, { f: 0.5 }, 1400, (c) => setPos(c.f)));

  const T7 = D.paper.recon;
  $("#table7").innerHTML = `<thead><tr><th>Decoder training data</th>${T7.cols.map((c, j) => `<th>${c} ${T7.better[j] > 0 ? "↑" : "↓"}</th>`).join("")}</tr></thead><tbody>` +
    T7.rows.map((r) => `<tr class="${r.ceiling ? "ceiling" : r.name.includes("THINGS") ? "ours" : ""}"><td>${r.name}</td>${r.v.map((v, j) => {
      const base = T7.rows[0].v[j], better = !r.ceiling && r !== T7.rows[0] && (v - base) * T7.better[j] > 0;
      return `<td class="${better ? "best" : ""}">${v < 1.5 ? v.toFixed(3).replace(/^0/, "") : v.toFixed(1)}${r.star ? stars(r.star[j]) : ""}</td>`;
    }).join("")}</tr>`).join("") + "</tbody>";
}

/* ---------------------------------------------------------------- retrieval (ch. 7): one pinned card, four crossfaded views */
function retrievalSteps() {
  const labels = ["Interactive retrieval", "Fidelity vs. decodability"];
  const views = $$(".rv-view", $("#rv-views")), tabs = $("#rv-tabs");
  tabs.innerHTML = labels.map((l, i) => `<button data-i="${i}">${l}</button>`).join("");
  function select(i) {
    views.forEach((v, j) => v.classList.toggle("on", j === i));
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === i));
    // Charts inside the other views keep their real layout size (visibility, not display),
    // but redraw once more after the crossfade so freshly-active canvases are current.
    requestAnimationFrame(fireResize);
  }
  const go = scrollSteps($("#rv-pin"), $("#rv-card"), labels.length, select);
  tabs.onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) go(+b.dataset.i); };
  select(0);
}

/* ---------------------------------------------------------------- augmentation (ch. 9): one pinned card, 4 bar-chart states */
function augmentSteps() {
  const STEPS = [
    { set: "ImageNet", k: "k80", label: "ImageNet · 80-trial avg" },
    { set: "ImageNet", k: "k1", label: "ImageNet · single trial" },
    { set: "THINGS", k: "k1", label: "THINGS · single trial" },
    { set: "THINGS", k: "k80", label: "THINGS · 80-trial avg" },
  ];
  const ctl = augChart(), tabs = $("#aug-tabs");
  tabs.innerHTML = STEPS.map((s, i) => `<button data-i="${i}">${s.label}</button>`).join("");
  function select(i) {
    const s = STEPS[i];
    ctl.setStep(s.set, s.k);
    $$("button", tabs).forEach((b, j) => b.classList.toggle("on", j === i));
  }
  const go = scrollSteps($("#aug-pin"), $("#aug-card"), STEPS.length, select);
  tabs.onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) go(+b.dataset.i); };
  select(0);
}

/* ---------------------------------------------------------------- boot */
chrome();
keyChart();
scatterChart();
rsvpChart();
whenVisible($("#head3d"), head3d);
flowSlider();
overviewSteps();
explorer();
topomaps();
spectralErrorChart();
bandChart();
retrievalDemo();
retrievalSteps();
ablations();
augmentSteps();
recon();
