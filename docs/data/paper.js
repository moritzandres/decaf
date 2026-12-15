// Numbers transcribed from paper/DeCaF_Overleaf.pdf (Tables 1-8, Figs. 2, 6). Test split unless noted.
window.DATA = window.DATA || {};
window.DATA.paper = {
  // Table 1: mean ± sd across 10 subjects. top-5 of 100-way retrieval, chance 5 %.
  table1: [
    { arm: "Real", r: null, fid: [0.501, 0.13], trts1: [36.9, 6.1], trts80: [71.8, 8.0], tstr1: [30.1, 6.0], tstr80: [58.3, 11] },
    { arm: "BERG", r: [0.585, 0.091], fid: [64.8, 13], trts1: [47.0, 14], trts80: [47.0, 14], tstr1: [6.29, 0.38], tstr80: [7.60, 1.6] },
    { arm: "BERG+N", r: [0.442, 0.099], fid: [4.46, 1.9], trts1: [28.5, 4.3], trts80: [73.8, 9.9], tstr1: [23.7, 4.5], tstr80: [44.7, 10] },
    { arm: "C2B", r: [0.522, 0.089], fid: [87.1, 16], trts1: [12.1, 4.1], trts80: [12.1, 4.1], tstr1: [5.64, 0.25], tstr80: [6.90, 1.8] },
    { arm: "C2B+N", r: [0.362, 0.098], fid: [4.54, 1.9], trts1: [6.08, 0.34], trts80: [6.70, 1.8], tstr1: [6.65, 0.77], tstr80: [6.40, 1.8] },
    { arm: "JET", r: [0.388, 0.075], fid: [9.80, 4.6], trts1: [10.5, 0.75], trts80: [13.8, 0.63], tstr1: [6.11, 0.60], tstr80: [6.60, 1.3] },
    { arm: "DeCaF", r: [0.430, 0.086], fid: [2.44, 1.3], trts1: [59.7, 7.5], trts80: [75.2, 6.3], tstr1: [25.3, 3.3], tstr80: [49.3, 5.1] },
  ],
  // Table 2 (val): objective ablation.
  objective: [
    { name: "L1 + decoder", recon: "L1", dec: true, r: 0.429, fid: 2.50, k1: 62.7, k80: 80.2 },
    { name: "MSE + decoder", recon: "MSE", dec: true, r: 0.444, fid: 1.96, k1: 60.2, k80: 77.5 },
    { name: "L1 only", recon: "L1", dec: false, r: 0.464, fid: 2.36, k1: 34.4, k80: 49.5 },
  ],
  // Table 4 (val): classifier-free guidance weight.
  guidance: [
    { w: 1, r: 0.462, fid: 2.48, k1: 26.9, k80: 62.5 },
    { w: 3.5, r: 0.429, fid: 2.50, k1: 62.7, k80: 80.2 },
    { w: 5, r: 0.392, fid: 2.68, k1: 68.0, k80: 80.0 },
    { w: 10, r: 0.301, fid: 4.21, k1: 71.7, k80: 80.4 },
    { w: 15, r: 0.250, fid: 6.99, k1: 71.1, k80: 80.2 },
  ],
  // Table 5 (val): earliest flow time at which the decoder loss is applied.
  tmin: [
    { t: 0.0, r: 0.427, fid: 2.37, k1: 62.7, k80: 81.3 },
    { t: 0.2, r: 0.420, fid: 2.21, k1: 62.6, k80: 79.8 },
    { t: 0.4, r: 0.439, fid: 2.45, k1: 61.8, k80: 80.6 },
    { t: 0.6, r: 0.446, fid: 2.60, k1: 59.3, k80: 77.9 },
    { t: 0.8, r: 0.464, fid: 2.52, k1: 47.7, k80: 64.6 },
  ],
  // Table 6 (val): model scale.
  scale: [
    { size: "S", dim: 256, layers: 2, params: 2.50, r: 0.423, fid: 3.93, k1: 49.4, k80: 66.7 },
    { size: "M", dim: 512, layers: 4, params: 15.8, r: 0.455, fid: 2.43, k1: 56.0, k80: 73.6 },
    { size: "L", dim: 768, layers: 6, params: 50.0, r: 0.452, fid: 2.40, k1: 60.3, k80: 76.0 },
    { size: "XL", dim: 1024, layers: 8, params: 115, r: 0.429, fid: 2.50, k1: 62.7, k80: 80.2 },
    { size: "XXL", dim: 1280, layers: 10, params: 222, r: 0.411, fid: 2.27, k1: 64.1, k80: 81.3 },
  ],
  // Table 3: CLIP-target LaBraM decoders trained on real + synthetic trials, tested on real EEG.
  // [top5, sd, star] per k; star: 0 none, 1 p<.05, 2 p<.01 (Wilcoxon vs real only).
  augment: {
    real: { k1: [36.9, 6.1], k80: [71.8, 8.0], rank1: 15.9, rank80: 4.61 },
    THINGS: [
      { arm: "BERG", k1: [37.7, 6.4, 2], k80: [74.4, 9.2, 0], rank1: 15.7, rank80: 4.33 },
      { arm: "BERG+N", k1: [40.4, 6.5, 2], k80: [75.8, 8.0, 1], rank1: 14.2, rank80: 3.84 },
      { arm: "C2B", k1: [37.4, 6.2, 0], k80: [73.9, 8.6, 0], rank1: 15.6, rank80: 4.39 },
      { arm: "C2B+N", k1: [36.7, 6.2, 0], k80: [71.5, 11, 0], rank1: 16.0, rank80: 4.71 },
      { arm: "JET", k1: [35.1, 6.2, 2], k80: [68.8, 10, 0], rank1: 16.7, rank80: 5.35 },
      { arm: "DeCaF", k1: [43.3, 6.4, 2], k80: [82.6, 5.9, 2], rank1: 13.3, rank80: 2.89 },
    ],
    ImageNet: [
      { arm: "BERG", k1: [36.7, 5.9, 0], k80: [67.0, 7.9, 0], rank1: 16.4, rank80: 6.31 },
      { arm: "BERG+N", k1: [38.1, 5.7, 2], k80: [71.0, 10, 0], rank1: 15.9, rank80: 5.17 },
      { arm: "C2B", k1: [36.1, 6.1, 0], k80: [65.0, 7.7, 2], rank1: 16.8, rank80: 6.89 },
      { arm: "C2B+N", k1: [36.3, 6.7, 0], k80: [68.0, 10, 0], rank1: 16.6, rank80: 6.37 },
      { arm: "JET", k1: [35.0, 6.2, 2], k80: [63.2, 9.1, 2], rank1: 17.4, rank80: 7.35 },
      { arm: "DeCaF", k1: [40.8, 5.6, 2], k80: [72.6, 7.4, 0], rank1: 14.7, rank80: 4.77 },
    ],
  },
  // Table 7: image reconstruction from real test EEG (k=80) with a decoder trained on real (+ synthetic) trials.
  recon: {
    cols: ["PixCorr", "SSIM", "Alex(2)", "Alex(5)", "Incep", "CLIP", "EffNet", "SwAV"],
    better: [1, 1, 1, 1, 1, 1, -1, -1],
    rows: [
      { name: "Real only", v: [0.070, 0.313, 67.4, 78.0, 67.3, 70.7, 0.910, 0.582] },
      { name: "+ DeCaF (THINGS)", v: [0.081, 0.318, 70.0, 79.6, 68.4, 73.6, 0.897, 0.567], star: [1, 0, 1, 0, 0, 2, 2, 2] },
      { name: "+ DeCaF (ImageNet)", v: [0.072, 0.314, 69.3, 79.2, 66.6, 72.0, 0.904, 0.574], star: [0, 0, 1, 1, 0, 0, 1, 1] },
      { name: "True embedding", v: [0.239, 0.344, 92.8, 99.4, 99.7, 100, 0.417, 0.277], ceiling: true },
    ],
  },
  // Table 8: mean log10 band power per Hz.
  bands: ["δ", "θ", "α", "β", "γ", "total"],
};
