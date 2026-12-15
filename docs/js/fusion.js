// Shared opening: a recorded trial sweeps in while the sampler turns noise into EEG.
// A ends with image retrieval; D compares the recorded and generated ERPs.
"use strict";
(function fusion() {
  const canvas = $("#fusion-canvas"), story = $("#story"), bar = $("#sequence-progress");
  const studio = $(".studio"), homepage = !studio;
  const erpDescription = canvas.getAttribute("aria-label");
  const { gallery, sims, ks } = D.retrieval, scores = unpack(sims.DeCaF), single = ks.indexOf(1);
  if (single < 0) throw new Error("Missing single-trial retrieval scores");
  const CHS = ["P7", "PO7", "O1", "Oz", "O2", "PO8"];
  const chIdx = CHS.map((name) => {
    const i = D.electrodes.names.indexOf(name);
    if (i < 0) throw new Error(`Missing EEG channel: ${name}`);
    return i;
  });
  const T = 200, ONSET = 40, N_STEPS = D.flow.t.length - 1; // epochs run -200..800 ms at 200 Hz
  const GREEN = "#88d9c2", BLUE = "#7db4f8", MUTED = "#8a95a8";
  const FONT = "Inter, system-ui, sans-serif", MONO = "'JetBrains Mono', ui-monospace, monospace";

  const pick = (a, ...lead) => chIdx.map((c) => row(a, ...lead, c));
  const flat = (rows) => { const out = new Float32Array(rows.length * T); rows.forEach((r, i) => out.set(r, i * T)); return out; };
  const rms = (rows) => { const v = flat(rows); return Math.sqrt(v.reduce((s, x) => s + x * x, 0) / v.length); };
  function pearson(a, b) {
    const n = a.length, ma = a.reduce((s, x) => s + x, 0) / n, mb = b.reduce((s, x) => s + x, 0) / n;
    let ab = 0, aa = 0, bb = 0;
    for (let i = 0; i < n; i++) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) ** 2; bb += (b[i] - mb) ** 2; }
    return ab / Math.sqrt(aa * bb);
  }

  const items = D.flow.stems.map((stem, i) => {
    const d = D[`img:${stem}`], traj = unpack(D.flow.traj[i]);
    const recorded = pick(unpack(d.single.Real), 0);
    const states = D.flow.t.map((_, k) => pick(traj, k));
    const erpReal = pick(unpack(d.erp.Real)), erpGen = pick(unpack(d.erp.DeCaF));
    const img = loadImage(stem);
    const q = gallery.indexOf(stem);
    if (q < 0) throw new Error(`Missing retrieval query: ${stem}`);
    const sc = row(scores, q, single), ranked = [...sc.keys()].sort((a, b) => sc[b] - sc[a]);
    // One gain per arm pair, so recorded and generated are always drawn on the same amplitude scale.
    const scale = 2.4 * Math.max(rms(recorded), rms(states[N_STEPS]));
    const erpScale = 2.4 * Math.max(rms(erpReal), rms(erpGen));
    return {
      stem, img, recorded, states, erpReal, erpGen, scale, erpScale, rank: ranked.indexOf(q) + 1,
      top: ranked.slice(0, 5).map((g) => ({ hit: g === q, img: loadImage(gallery[g]) })),
      r: pearson(flat(erpReal), flat(erpGen)), rCh: erpReal.map((r, c) => pearson(r, erpGen[c])),
    };
  });
  const retrievalItems = [...items].sort((a, b) => a.rank - b.rank);
  function loadImage(stem) {
    const img = new Image();
    img.onload = () => { if (active && !playing) draw(); };
    img.src = stimURL(stem);
    return img;
  }

  // The comparison page also references these symbols from its SVG lanes.
  canvas.insertAdjacentHTML("beforebegin", `<svg width="0" height="0" style="position:absolute" aria-hidden="true">
    <symbol id="person" viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round">
      <path d="M17 56v-9c0-6-7-10-7-22a20 20 0 0 1 40 0l6 10-7 2v7a4 4 0 0 1-4 4h-8v8M10 26c11-8 26-10 40-3M20 9c7 1 14 6 18 12"/>
      <circle cx="16" cy="22" r="3"/><circle cx="29" cy="18" r="3"/><circle cx="41" cy="20" r="3"/><path d="M14 25c-8 6-5 16-11 20"/>
    </symbol>
    <symbol id="chip" viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round">
      <rect x="14" y="14" width="36" height="36" rx="8"/><path d="M23 7v7m9-7v7m9-7v7m-18 36v7m9-7v7m9-7v7M7 23h7m-7 9h7m-7 9h7m36-18h7m-7 9h7m-7 9h7M19 33h6l4-9 5 17 4-10h7"/>
    </symbol>
  </svg>`);
  function icon(id) {
    const p = new Path2D();
    for (const el of $(`#${id}`).children) {
      const a = (k) => Number(el.getAttribute(k));
      if (el.tagName === "path") p.addPath(new Path2D(el.getAttribute("d")));
      else if (el.tagName === "circle") { p.moveTo(a("cx") + a("r"), a("cy")); p.arc(a("cx"), a("cy"), a("r"), 0, 2 * Math.PI); }
      else if (el.tagName === "rect") p.roundRect(a("x"), a("y"), a("width"), a("height"), a("rx"));
    }
    return p;
  }
  const PERSON = icon("person"), CHIP = icon("chip");

  // Timeline per image (ms).
  const INTRO = 700, FLOW = 4400, HOLD = 900, MERGE = 1200, ERP = 1700, REST = 2800, FADE = 500;
  const F0 = INTRO, F1 = F0 + FLOW, M0 = F1 + HOLD, M1 = M0 + MERGE, E1 = M1 + ERP, CYCLE = E1 + REST + FADE;
  const span = (a, b) => clamp((clock - a) / (b - a), 0, 1);
  const smooth = (x) => x * x * (3 - 2 * x);
  let which = 0, clock = 0, last = 0, raf = 0, active = false, retrieval = false, playing = false;

  function text(ctx, s, x, y, color = MUTED, align = "left", size = 13, font = FONT) {
    ctx.font = `500 ${size}px ${font}`;
    ctx.fillStyle = color; ctx.textAlign = align; ctx.textBaseline = "middle";
    ctx.fillText(s, x, y);
  }
  function stateAt(states, tf) {
    const x = tf * N_STEPS, k = Math.min(N_STEPS - 1, Math.floor(x)), f = x - k;
    return states[k].map((r0, c) => r0.map((v, t) => v + (states[k + 1][c][t] - v) * f));
  }
  // Draws `rows` up to a fractional sample `upto` and returns the head position of each row.
  function traces(ctx, rows, lane, X, scale, upto, color, width) {
    const head = clamp(upto, 0, 1) * (T - 1), whole = Math.floor(head), rowH = lane.h / rows.length, heads = [];
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round";
    rows.forEach((r, c) => {
      const cy = lane.y + rowH * (c + 0.5), Y = (v) => cy - Math.tanh(v / scale) * rowH * 0.62;
      ctx.beginPath();
      for (let t = 0; t <= whole; t++) t ? ctx.lineTo(X(t), Y(r[t])) : ctx.moveTo(X(t), Y(r[t]));
      let hy = Y(r[whole]);
      if (head > whole) { hy = Y(lerp(r[whole], r[whole + 1], head - whole)); ctx.lineTo(X(head), hy); }
      ctx.stroke();
      heads.push([X(head), hy]);
    });
    return heads;
  }
  function glowDots(ctx, heads, color) {
    ctx.save();
    ctx.fillStyle = "#fff"; ctx.shadowColor = color; ctx.shadowBlur = 14;
    for (const [x, y] of heads) { ctx.beginPath(); ctx.arc(x, y, 2.4, 0, 2 * Math.PI); ctx.fill(); }
    ctx.restore();
  }
  function stream(ctx, x0, y0, x1, y1, color, alpha) {
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash([3, 5]); ctx.lineDashOffset = -performance.now() / 60;
    const mx = (x0 + x1) / 2;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.bezierCurveTo(mx, y0, mx, y1, x1, y1); ctx.stroke();
    ctx.restore();
  }
  function laneLabel(ctx, path, x, y, color, title, sub) {
    ctx.save();
    ctx.translate(x, y - 10); ctx.scale(20 / 64, 20 / 64);
    ctx.strokeStyle = color; ctx.lineWidth = 2.4 * 64 / 20 * 0.55; ctx.lineCap = ctx.lineJoin = "round";
    ctx.stroke(path);
    ctx.restore();
    text(ctx, title, x + 28, y, "#d8e2f2", "left", 13);
    ctx.font = `500 13px ${FONT}`;
    text(ctx, sub, x + 36 + ctx.measureText(title).width, y, MUTED, "left", 12);
  }

  function drawRanking(ctx, w, h, it, alpha) {
    const cx = w / 2, size = Math.min(98, (w - 40) / 5), stride = size + 8;
    const cardsY = h * 0.66, nodeY = h * 0.43;
    ctx.globalAlpha = alpha;
    stream(ctx, cx, 30 + h * 0.22, cx, nodeY - 20, BLUE, 0.8);
    ctx.fillStyle = "#182b44"; ctx.strokeStyle = BLUE;
    ctx.beginPath(); ctx.roundRect(cx - 74, nodeY - 20, 148, 40, 12); ctx.fill(); ctx.stroke();
    text(ctx, "Frozen decoder", cx, nodeY, "#e2edff", "center", 16);
    it.top.forEach(({ hit, img }, i) => {
      const x = cx + (i - 2) * stride, y = cardsY, color = hit ? GREEN : MUTED;
      const start = M1 + 800 + i * 150;
      const reveal = smooth(span(start, start + 300));
      if (!reveal) return;
      ctx.globalAlpha = alpha * reveal;
      stream(ctx, cx, nodeY + 21, x, y - 4, color, hit ? 1 : 0.45);
      ctx.save();
      ctx.beginPath(); ctx.roundRect(x - size / 2, y, size, size, 8); ctx.clip();
      if (img.complete && img.naturalWidth) ctx.drawImage(img, x - size / 2, y, size, size);
      ctx.restore();
      ctx.strokeStyle = color; ctx.lineWidth = hit ? 3 : 1; ctx.stroke();
      text(ctx, `#${i + 1}${hit ? " ✓" : ""}`, x, y + size + 14, color, "center", 13, MONO);
    });
    ctx.globalAlpha = 1;
  }

  function draw() {
    const { ctx, w, h } = fit(canvas), it = (retrieval ? retrievalItems : items)[which], narrow = w < 560;
    const opacity = retrieval && !playing ? 1 : Math.min(smooth(span(0, 400)), 1 - smooth(span(CYCLE - FADE, CYCLE)));
    const move = retrieval ? smooth(span(M0, M1)) : 0;
    const base = opacity * (retrieval ? 1 - smooth(span(F1, M0)) : 1);
    const sweep = span(F0, F1);
    const tf = clamp((sweep - 0.08) / 0.92, 0, 1) ** 1.5; // hold the starting noise briefly so it stays readable
    const merge = retrieval ? 0 : smooth(span(M0, M1)), erp = retrieval ? 0 : span(M1, E1);

    const s = narrow ? 56 : Math.min(150, w * 0.18);
    const x0 = s + (narrow ? 44 : 104), x1 = w - 8, X = (t) => x0 + (t / (T - 1)) * (x1 - x0);
    const top = 34, bottom = h - 26, gap = 44, laneH = (bottom - top - gap) / 2;
    const recLane = { y: top, h: lerp(laneH, bottom - top, merge) };
    const genLane = { y: lerp(top + laneH + gap, top, merge), h: recLane.h };
    // Keep the sampled trace and its label together as the reference fades and the trial changes position.
    const signalW = Math.min(260, w * 0.72);
    const signalX = (t) => lerp(X(t), w / 2 + (t / (T - 1) - 0.5) * signalW, move);
    const signalLane = { y: lerp(genLane.y, 30, move), h: lerp(genLane.h, h * 0.22, move) };
    const imgY = (top + bottom) / 2 - s / 2;
    const onsetFrac = ONSET / (T - 1);
    const flash = sweep >= onsetFrac && sweep < 1 ? 1 - clamp((sweep - onsetFrac) / 0.1, 0, 1) : 0;

    ctx.globalAlpha = base;
    // Photograph, flashing as the sweep crosses stimulus onset.
    ctx.save();
    ctx.beginPath(); ctx.roundRect(0, imgY, s, s, 12); ctx.clip();
    ctx.fillStyle = "rgba(255,255,255,.04)"; ctx.fillRect(0, imgY, s, s);
    if (it.img.complete && it.img.naturalWidth) ctx.drawImage(it.img, 0, imgY, s, s);
    ctx.restore();
    ctx.save();
    ctx.strokeStyle = `rgba(255,255,255,${0.14 + 0.8 * flash})`; ctx.lineWidth = 1 + 2 * flash;
    ctx.shadowColor = "#fff"; ctx.shadowBlur = 24 * flash;
    ctx.beginPath(); ctx.roundRect(0, imgY, s, s, 12); ctx.stroke();
    ctx.restore();
    if (!narrow) text(ctx, "Photograph", 0, imgY - 16);

    // The same photograph streams to both sources.
    const streamEnd = x0 - (narrow ? 10 : 40), ends = [recLane.y + recLane.h / 2, genLane.y + genLane.h / 2];
    stream(ctx, s + 8, imgY + s / 2, streamEnd, ends[0], GREEN, 1 - merge);
    stream(ctx, s + 8, imgY + s / 2, streamEnd, ends[1], BLUE, 1 - merge);

    // Stimulus onset and the time axis.
    ctx.strokeStyle = `rgba(255,255,255,${0.16 + 0.6 * flash})`; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(X(ONSET), top - 6); ctx.lineTo(X(ONSET), bottom); ctx.stroke();
    for (const ms of [-200, 0, 200, 400, 600, 800]) {
      const t = (ms + 200) / 5;
      text(ctx, ms ? `${ms}` : "0 ms", clamp(X(t), x0 + 12, x1 - 12), bottom + 14, ms ? "#5d6879" : MUTED, "center", 11, MONO);
    }
    if (!narrow) {
      // Channel names; once the ERPs are drawn, each row also shows its own recorded-vs-DeCaF correlation.
      const rowH = recLane.h / CHS.length, shown = smooth(erp);
      CHS.forEach((n, c) => {
        const cy = recLane.y + rowH * (c + 0.5);
        ctx.globalAlpha = base;
        text(ctx, n, x0 - 8, cy - 7 * shown, "#5d6879", "right", 10, MONO);
        ctx.globalAlpha = base * (1 - merge);
        text(ctx, n, x0 - 8, genLane.y + rowH * (c + 0.5), "#5d6879", "right", 10, MONO);
        ctx.globalAlpha = base * shown;
        text(ctx, `r ${it.rCh[c].toFixed(2)}`, x0 - 8, cy + 8, BLUE, "right", 10, MONO);
      });
    }

    // Lane headers give way to the ERP legend as the lanes merge.
    ctx.globalAlpha = base * (1 - merge);
    laneLabel(ctx, PERSON, x0, top - 18, GREEN, "Person", narrow ? "" : "one recorded trial");
    if (retrieval) {
      ctx.globalAlpha = opacity;
      laneLabel(ctx, CHIP, signalX(0), signalLane.y - 18, BLUE, "DeCaF EEG", narrow ? "" : "one generated trial");
      ctx.globalAlpha = base;
    } else {
      laneLabel(ctx, CHIP, x0, top + laneH + gap - 18, BLUE, "DeCaF", narrow ? "" : "one generated trial");
    }
    if (!retrieval) {
      const step = Math.round(tf * N_STEPS);
      text(ctx, `t = ${tf.toFixed(2)}  ·  step ${step}/${N_STEPS}`, x1, top + laneH + gap - 18, tf === 1 ? BLUE : MUTED, "right", 11, MONO);
      if (!narrow) {
        ctx.font = `500 11px ${MONO}`;
        const tx = x1 - ctx.measureText(`t = 0.00  ·  step ${N_STEPS}/${N_STEPS}`).width - 16;
        for (let k = 0; k < N_STEPS; k++) {
          ctx.fillStyle = k < step ? BLUE : "rgba(255,255,255,.12)";
          ctx.fillRect(tx - (N_STEPS - k) * 5, top + laneH + gap - 22, 3, 8);
        }
      }
    }

    // Single trials: recorded sweeps in; generated integrates from noise, trailing its earlier sampler states.
    const dim = 1 - 0.9 * merge;
    ctx.globalAlpha = base * dim;
    const recHeads = traces(ctx, it.recorded, recLane, X, it.scale, sweep, GREEN, 1.4);
    for (let k = 4; k >= 1; k--) {
      const tk = tf - k * 0.05;
      if (tk < 0) continue;
      ctx.globalAlpha = base * dim * 0.07 * (5 - k);
      traces(ctx, stateAt(it.states, tk), genLane, X, it.scale, 1, "#9aa6ba", 1);
    }
    ctx.globalAlpha = opacity * dim;
    const c = (a, b) => Math.round(lerp(a, b, tf));
    traces(ctx, tf === 1 ? it.states[N_STEPS] : stateAt(it.states, tf), signalLane, signalX, it.scale, 1, `rgb(${c(150, 125)},${c(158, 180)},${c(176, 248)})`, 1.4);
    if (sweep > 0 && sweep < 1) glowDots(ctx, recHeads, GREEN);

    // Averages: both 80-trial ERPs sweep in on one shared scale.
    if (erp > 0) {
      const lane = { y: top, h: bottom - top };
      ctx.save();
      ctx.globalAlpha = base; ctx.shadowBlur = 8;
      ctx.shadowColor = GREEN; traces(ctx, it.erpReal, lane, X, it.erpScale, erp, GREEN, 2);
      ctx.shadowColor = BLUE; const heads = traces(ctx, it.erpGen, lane, X, it.erpScale, erp, BLUE, 2);
      ctx.restore();
      if (erp < 1) glowDots(ctx, heads, BLUE);
    }
    if (merge > 0) {
      ctx.globalAlpha = base * merge;
      const ly = top - 18;
      ctx.fillStyle = GREEN; ctx.fillRect(x0, ly - 1, 16, 2.5);
      text(ctx, "Recorded", x0 + 22, ly, "#d8e2f2");
      ctx.font = `500 13px ${FONT}`;
      const bx = x0 + 40 + ctx.measureText("Recorded").width;
      ctx.fillStyle = BLUE; ctx.fillRect(bx, ly - 1, 16, 2.5);
      text(ctx, "DeCaF", bx + 22, ly, "#d8e2f2");
      if (!narrow) text(ctx, `80-trial averages, drawn ×${(it.scale / it.erpScale).toFixed(1)}`, bx + 80, ly, MUTED, "left", 12);
      text(ctx, `r${narrow ? " " : " = "}${(it.r * smooth(erp)).toFixed(2)}`, x1, ly, erp === 1 ? BLUE : "#d8e2f2", "right", narrow ? 12 : 15, MONO);
    }
    ctx.globalAlpha = 1;

    if (retrieval && clock > M1) drawRanking(ctx, w, h, it, opacity * smooth(span(M1, M1 + 500)));
    const caption = retrieval
      ? clock < F1
        ? `One ${it.stem.split("_")[0]} photo, two responses. A person sees it (green); DeCaF shapes noise into a possible EEG response (blue).`
        : clock < M1 + 800
        ? "Follow the blue signal. The decoder gets only synthetic EEG: no photograph and no recorded response."
        : `Trained only on real EEG, the decoder ranks ${gallery.length} photos from one synthetic trial for this image. ${clock < E1 ? "Its top five appear in order." : `The ${it.stem.split("_")[0]} ranks #${it.rank} of ${gallery.length}${it.rank > 5 ? ", outside the top five shown" : " (outlined above)"}.`}`
      : clock < M0
      ? "The same photograph is shown to a person and given to DeCaF. Top: one recorded trial. Bottom: DeCaF turns Gaussian noise into one EEG trial, step by step."
      : `Single trials differ, just as repeated recordings do. Averaged over 80 trials each, recorded and generated responses align: r = ${it.r.toFixed(2)} on these six visual channels.`;
    if (story.textContent !== caption) story.textContent = caption;
    const progress = (which + clock / CYCLE) / items.length;
    if (bar) bar.value = progress;
    if (!homepage && retrieval) {
      $("#time").value = Math.round(progress * 1000);
      $("#play").textContent = playing ? "Pause" : "Play";
    }
  }

  function tick(now) {
    raf = 0;
    if (!active || !playing || document.hidden) return;
    clock += Math.min(60, Math.max(0, now - last));
    last = now;
    if (clock >= CYCLE) { clock = 0; which = (which + 1) % items.length; }
    draw();
    if (!document.hidden) raf = requestAnimationFrame(tick);
  }
  function start() {
    retrieval = homepage || studio.classList.contains("retrieval");
    active = homepage || studio.classList.contains("fusion");
    cancelAnimationFrame(raf); raf = 0;
    if (!active) return;
    canvas.setAttribute("aria-label", retrieval ? "A photo produces recorded and synthetic EEG. A frozen decoder ranks candidate photos from synthetic EEG; the caption gives the target rank." : erpDescription);
    which = 0; clock = REDUCED_MOTION ? E1 : 0; playing = !REDUCED_MOTION;
    draw();
    schedule();
  }
  let inView = !homepage;
  function schedule() {
    cancelAnimationFrame(raf); raf = 0;
    if (active && playing && inView && !document.hidden) { last = performance.now(); raf = requestAnimationFrame(tick); }
  }
  function setPlayback(run) {
    playing = run; draw(); schedule();
  }
  document.addEventListener("visibilitychange", schedule);
  if (homepage) {
    new IntersectionObserver(([entry]) => { inView = entry.isIntersecting; schedule(); }).observe(canvas);
  } else {
    $("#play").addEventListener("click", () => { if (retrieval) setPlayback(!playing); });
    $("#restart").addEventListener("click", () => { if (retrieval) { which = 0; clock = 0; setPlayback(true); } });
    $("#time").addEventListener("input", (e) => {
      if (!retrieval) return;
      const pos = Number(e.target.value) / 1000 * items.length;
      which = Math.min(Math.floor(pos), items.length - 1);
      clock = (pos - which) * CYCLE;
      setPlayback(false);
    });
    addEventListener("hashchange", start);
  }
  addEventListener("resize", () => active && draw());
  start();
})();
