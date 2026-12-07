// All numbers strictly match verified outputs from outputs/eval_{gemma4_v5,gemma4_v5_auroc,llava15_v5}

const MAIN_RESULTS = {
  gemma4: [
    { ds: "POPE", cfg: "Full Baseline (L34)", acc: 80.70, dacc: null, avgl: 34.00, flops: 0.00, dram: 0.00, ms: 136.07, spd: "1.00× / 1.00×", lmp: 2.00, kind: "baseline" },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 83.60, dacc: +2.9, avgl: 18.41, flops: 54.51, dram: 44.24, ms: 106.48, spd: "1.28× / 1.60×", lmp: 2.00 },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 84.60, dacc: +3.9, avgl: 18.08, flops: 55.64, dram: 45.18, ms: 106.96, spd: "1.27× / 1.58×", lmp: 2.00 },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 85.30, dacc: +4.6, avgl: 17.29, flops: 58.40, dram: 47.49, ms: 102.89, spd: "1.32× / 1.72×", lmp: 2.01, kind: "highlight" },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 85.20, dacc: +4.5, avgl: 16.61, flops: 60.76, dram: 49.45, ms: 101.43, spd: "1.34× / 1.78×", lmp: 2.01 },
    { ds: "POPE", cfg: "LazyVLM-Token (ε = 0.02)", acc: 85.30, dacc: +4.6, avgl: 15.67, flops: 63.99, dram: 52.07, ms: 100.25, spd: "1.36× / 1.82×", lmp: 2.01, kind: "highlight" },

    { ds: "MMBench*", cfg: "Full Baseline (L34)", acc: 62.80, dacc: null, avgl: 34.00, flops: 0.00, dram: 0.00, ms: 176.81, spd: "1.00× / 1.00×", lmp: 2.45, kind: "baseline", divider: true },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 63.40, dacc: +0.6, avgl: 23.90, flops: 35.22, dram: 28.56, ms: 152.04, spd: "1.16× / 1.26×", lmp: 2.44 },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 63.10, dacc: +0.3, avgl: 23.41, flops: 36.92, dram: 29.96, ms: 155.11, spd: "1.14× / 1.22×", lmp: 2.43 },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 62.80, dacc: 0.0, avgl: 22.73, flops: 39.31, dram: 31.94, ms: 151.83, spd: "1.16× / 1.27×", lmp: 2.43, kind: "highlight" },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 62.40, dacc: -0.4, avgl: 22.12, flops: 41.42, dram: 33.69, ms: 146.41, spd: "1.21× / 1.35×", lmp: 2.43 },
    { ds: "MMBench*", cfg: "LazyVLM-Token (ε = 0.02)", acc: 62.80, dacc: 0.0, avgl: 21.81, flops: 42.50, dram: 34.50, ms: 149.00, spd: "1.19× / 1.31×", lmp: 2.43, kind: "highlight" },

    { ds: "GQA", cfg: "Full Baseline (L34)", acc: 44.10, dacc: null, avgl: 34.00, flops: 0.00, dram: 0.00, ms: 149.47, spd: "1.00× / 1.00×", lmp: 2.33, kind: "baseline", divider: true },
    { ds: "GQA", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 42.90, dacc: -1.2, avgl: 27.00, flops: 24.43, dram: 19.37, ms: 135.31, spd: "1.10× / 1.18×", lmp: 2.33 },
    { ds: "GQA", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 43.40, dacc: -0.7, avgl: 25.74, flops: 28.83, dram: 23.01, ms: 137.65, spd: "1.09× / 1.15×", lmp: 2.33 },
    { ds: "GQA", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 43.50, dacc: -0.6, avgl: 24.05, flops: 34.74, dram: 27.87, ms: 128.32, spd: "1.16× / 1.29×", lmp: 2.32, kind: "highlight" },
    { ds: "GQA", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 43.30, dacc: -0.8, avgl: 21.81, flops: 42.54, dram: 34.34, ms: 123.57, spd: "1.21× / 1.39×", lmp: 2.31 },
    { ds: "GQA", cfg: "LazyVLM-Token (ε = 0.02)", acc: 43.40, dacc: -0.7, avgl: 19.78, flops: 49.61, dram: 39.93, ms: 120.27, spd: "1.24× / 1.46×", lmp: 2.28, kind: "highlight" }
  ],
  llava15: [
    { ds: "POPE", cfg: "Full Baseline (L31)", acc: 87.50, dacc: null, avgl: 31.00, flops: 0.00, dram: 0.00, ms: 183.54, spd: "1.00× / 1.00×", lmp: 2.00, kind: "baseline" },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 88.70, dacc: +1.2, avgl: 13.87, flops: 53.52, dram: 52.08, ms: 97.93, spd: "1.87× / 2.09×", lmp: 2.00 },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 89.00, dacc: +1.5, avgl: 13.29, flops: 55.35, dram: 53.89, ms: 94.11, spd: "1.95× / 2.18×", lmp: 2.00 },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 89.70, dacc: +2.2, avgl: 12.82, flops: 56.81, dram: 55.33, ms: 91.28, spd: "2.01× / 2.27×", lmp: 2.00, kind: "highlight" },
    { ds: "POPE", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 89.80, dacc: +2.3, avgl: 12.48, flops: 57.86, dram: 56.37, ms: 90.54, spd: "2.03× / 2.29×", lmp: 2.00, kind: "highlight" },

    { ds: "MMBench*", cfg: "Full Baseline (L31)", acc: 72.90, dacc: null, avgl: 31.00, flops: 0.00, dram: 0.00, ms: 208.62, spd: "1.00× / 1.00×", lmp: 2.00, kind: "baseline", divider: true },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 72.90, dacc: 0.0, avgl: 18.67, flops: 38.53, dram: 37.41, ms: 150.67, spd: "1.38× / 1.44×", lmp: 3.03 },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 72.80, dacc: -0.1, avgl: 18.53, flops: 38.97, dram: 37.85, ms: 151.06, spd: "1.38× / 1.43×", lmp: 3.05 },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 73.00, dacc: +0.1, avgl: 18.25, flops: 39.83, dram: 38.71, ms: 150.46, spd: "1.39× / 1.44×", lmp: 3.07, kind: "highlight" },
    { ds: "MMBench*", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 71.60, dacc: -1.3, avgl: 16.84, flops: 44.27, dram: 43.09, ms: 143.05, spd: "1.46× / 1.52×", lmp: 3.21 },

    { ds: "GQA*", cfg: "Full Baseline (L31)", acc: 62.40, dacc: null, avgl: 31.00, flops: 0.00, dram: 0.00, ms: 199.28, spd: "1.00× / 1.00×", lmp: 2.42, kind: "baseline", divider: true },
    { ds: "GQA*", cfg: "LazyVLM-Seq (ε = 0.005)", acc: 60.60, dacc: -1.8, avgl: 23.64, flops: 23.00, dram: 21.96, ms: 160.17, spd: "1.24× / 1.27×", lmp: 2.46 },
    { ds: "GQA*", cfg: "LazyVLM-Seq (ε = 0.01)", acc: 61.10, dacc: -1.3, avgl: 22.25, flops: 27.36, dram: 26.24, ms: 152.51, spd: "1.31× / 1.35×", lmp: 2.47 },
    { ds: "GQA*", cfg: "LazyVLM-Seq (ε = 0.02)", acc: 61.10, dacc: -1.3, avgl: 19.89, flops: 34.73, dram: 33.38, ms: 140.29, spd: "1.42× / 1.48×", lmp: 2.52 },
    { ds: "GQA*", cfg: "LazyVLM-Jump (ε = 0.02)", acc: 62.00, dacc: -0.4, avgl: 20.21, flops: 33.71, dram: 32.57, ms: 141.00, spd: "1.41× / 1.47×", lmp: 2.48, kind: "highlight" },
    { ds: "GQA*", cfg: "LazyVLM-Seq (ε = 0.05)", acc: 58.40, dacc: -4.0, avgl: 18.00, flops: 40.62, dram: 39.19, ms: 129.27, spd: "1.54× / 1.63×", lmp: 2.52 }
  ]
};

const ABLATIONS = [
  { model: "Gemma-4", ds: "POPE", var: "Ours: Lazy Gate-Dual (Seq)", acc: 85.30, dacc: +4.6, flops: 58.40, dram: 47.49, lmp: 2.01, gate: 2.02, hi: true },
  { model: "Gemma-4", ds: "POPE", var: "w/o Visual Align (gate_only)", acc: 83.90, dacc: +3.2, flops: 57.79, dram: 46.97, lmp: 2.01, gate: 2.10 },
  { model: "Gemma-4", ds: "POPE", var: "w/o Lazy Gate (eager_dual)", acc: 85.60, dacc: +4.9, flops: 59.99, dram: 42.05, lmp: 2.78, gate: 0.00 },

  { model: "Gemma-4", ds: "MMBench*", var: "Ours: Lazy Gate-Dual (Seq, AUROC≥0.65)", acc: 62.80, dacc: 0.0, flops: 39.31, dram: 31.94, lmp: 2.43, gate: 1.74, hi: true, divider: true },
  { model: "Gemma-4", ds: "MMBench", var: "w/o AUROC Gate (min_auroc=0.0)", acc: 60.50, dacc: -2.5, flops: 42.28, dram: 34.08, lmp: 2.42, gate: 3.40 },
  { model: "Gemma-4", ds: "MMBench*", var: "w/o Visual Align (gate_only)", acc: 61.70, dacc: -1.1, flops: 37.73, dram: 30.62, lmp: 2.43, gate: 1.84 },
  { model: "Gemma-4", ds: "MMBench", var: "w/o Lazy Gate (eager_dual)", acc: 62.50, dacc: -0.5, flops: 36.76, dram: 10.29, lmp: 4.91, gate: 0.00 },

  { model: "Gemma-4", ds: "GQA", var: "Ours: Lazy Gate-Dual (Seq)", acc: 43.50, dacc: -0.6, flops: 34.74, dram: 27.87, lmp: 2.32, gate: 3.69, hi: true, divider: true },
  { model: "Gemma-4", ds: "GQA", var: "w/o Lazy Gate (eager_dual)", acc: 43.60, dacc: -0.5, flops: 38.92, dram: 18.18, lmp: 4.02, gate: 0.00 },

  { model: "LLaVA-1.5", ds: "MMBench*", var: "Ours: Lazy Gate-Dual (Seq)", acc: 73.00, dacc: +0.1, flops: 39.83, dram: 38.71, lmp: 3.07, gate: 1.47, hi: true, divider: true },
  { model: "LLaVA-1.5", ds: "MMBench*", var: "w/o Lazy Gate (eager_dual)", acc: 70.80, dacc: -2.1, flops: 44.27, dram: 42.01, lmp: 4.27, gate: 0.00 },

  { model: "LLaVA-1.5", ds: "GQA*", var: "Ours: Lazy Gate-Dual (Jump / Seq)", acc: 62.00, dacc: -0.4, flops: 33.71, dram: 32.57, lmp: 2.48, gate: 2.48, hi: true, divider: true },
  { model: "LLaVA-1.5", ds: "GQA*", var: "w/o Visual Align (gate_only)", acc: 60.80, dacc: -1.6, flops: 26.95, dram: 25.69, lmp: 2.53, gate: 4.57 },
  { model: "LLaVA-1.5", ds: "GQA*", var: "w/o Lazy Gate (eager_dual)", acc: 60.20, dacc: -2.2, flops: 36.67, dram: 34.39, lmp: 3.82, gate: 0.00 }
];

const EXIT_DIST = {
  gemma4: {
    layers: ["L14", "L17", "L19", "L24", "L29", "L34"],
    pope: [18.6, 67.0, 8.0, 4.0, 0.0, 2.4],
    mmbench: [0.0, 0.0, 31.0, 63.8, 4.9, 0.3],
    gqa: [10.1, 19.1, 8.7, 15.4, 36.8, 9.9]
  },
  llava15: {
    layers: ["L8", "L12", "L16", "L20", "L24", "L28", "L31"],
    pope: [0.0, 82.5, 16.7, 0.0, 0.0, 0.0, 0.8],
    mmbench: [0.0, 0.0, 68.8, 15.5, 10.3, 0.0, 5.4],
    gqa: [4.2, 9.8, 21.4, 39.4, 3.1, 17.5, 4.6]
  }
};

function fmtDelta(d) {
  if (d === null || d === undefined) return "--";
  if (Math.abs(d) < 0.005) return '<span class="delta-zero">&plusmn;0.0%</span>';
  if (d > 0) return `<span class="delta-pos">+${d.toFixed(1)}%</span>`;
  return `<span class="delta-neg">${d.toFixed(1)}%</span>`;
}

function renderMainTable(modelKey) {
  const rows = MAIN_RESULTS[modelKey];
  const table = document.getElementById("mainResultsTable");
  const head = `
    <thead>
      <tr>
        <th>Dataset</th>
        <th>Method / Config</th>
        <th>Acc (%)</th>
        <th>&Delta;Acc</th>
        <th>Avg. Layer</th>
        <th>FLOPs Saved</th>
        <th>DRAM Saved</th>
        <th>Latency (ms)</th>
        <th>Speedup (E2E / LLM)</th>
        <th>LM Probes</th>
      </tr>
    </thead>`;
  const bodyRows = rows.map(r => {
    const cls = [
      r.kind === "highlight" ? "row-highlight" : (r.kind === "baseline" ? "row-baseline" : ""),
      r.divider ? "group-divider" : ""
    ].filter(Boolean).join(" ");
    return `
      <tr class="${cls}">
        <td>${r.ds}</td>
        <td>${r.cfg}</td>
        <td>${r.acc.toFixed(2)}</td>
        <td>${fmtDelta(r.dacc)}</td>
        <td>${r.avgl.toFixed(2)}</td>
        <td>${r.flops.toFixed(2)}%</td>
        <td>${r.dram.toFixed(2)}%</td>
        <td>${r.ms.toFixed(2)}</td>
        <td>${r.spd}</td>
        <td>${r.lmp.toFixed(2)}</td>
      </tr>`;
  }).join("");
  table.innerHTML = `${head}<tbody>${bodyRows}</tbody>`;
}

function renderAblationTable() {
  const table = document.getElementById("ablationTable");
  const head = `
    <thead>
      <tr>
        <th>Model &amp; Dataset</th>
        <th>Variant (&epsilon; = 0.02)</th>
        <th>Acc (%)</th>
        <th>&Delta;Acc</th>
        <th>FLOPs Saved</th>
        <th>DRAM Saved</th>
        <th>LM Probes</th>
        <th>Gate Checks</th>
      </tr>
    </thead>`;
  const bodyRows = ABLATIONS.map(r => {
    const cls = [r.hi ? "row-highlight" : "", r.divider ? "group-divider" : ""].filter(Boolean).join(" ");
    return `
      <tr class="${cls}">
        <td><strong>${r.model}</strong> · ${r.ds}</td>
        <td>${r.var}</td>
        <td>${r.acc.toFixed(2)}</td>
        <td>${fmtDelta(r.dacc)}</td>
        <td>${r.flops.toFixed(2)}%</td>
        <td>${r.dram.toFixed(2)}%</td>
        <td>${r.lmp.toFixed(2)}</td>
        <td>${r.gate.toFixed(2)}</td>
      </tr>`;
  }).join("");
  table.innerHTML = `${head}<tbody>${bodyRows}</tbody>`;
}

function getChartTheme() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return isLight
    ? {
        grid: "#e2e8f0",
        zero: "#94a3b8",
        axisTick: "#64748b",
        axisLabel: "#334155",
        dotStroke: "#ffffff",
        baseDot: "#0f172a",
        legendBg: "rgba(255,255,255,0.92)",
        legendBorder: "#e2e8f0",
        eagerBar: "#7c3aed",
        eagerTxt: "#6d28d9",
        lazyBar: "#1d4ed8",
        lazyTxt: "#1e40af",
        s1: "#0284c7",
        s2: "#d97706",
        s3: "#dc2626",
        s4: "#0f766e",
        s5: "#7c3aed",
        s6: "#475569"
      }
    : {
        grid: "#1e293b",
        zero: "#475569",
        axisTick: "#94a3b8",
        axisLabel: "#cbd5e1",
        dotStroke: "#0f172a",
        baseDot: "#f8fafc",
        legendBg: "rgba(15,23,42,0.92)",
        legendBorder: "#334155",
        eagerBar: "#8b5cf6",
        eagerTxt: "#c4b5fd",
        lazyBar: "#3b82f6",
        lazyTxt: "#93c5fd",
        s1: "#38bdf8",
        s2: "#fbbf24",
        s3: "#f87171",
        s4: "#2dd4bf",
        s5: "#a78bfa",
        s6: "#cbd5e1"
      };
}

function renderParetoChart() {
  const svg = document.getElementById("paretoSvg");
  const th = getChartTheme();
  const W = 480, H = 320;
  const pad = { l: 48, r: 18, t: 22, b: 44 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  // Plot Relative Accuracy (Acc - FullAcc) vs Decoder FLOPs Saved (%) across epsilons
  const series = [
    { name: "Gemma-4 POPE", color: th.s1, pts: [[0, 0], [54.51, 2.9], [55.64, 3.9], [58.40, 4.6], [60.76, 4.5], [63.99, 4.6]] },
    { name: "Gemma-4 MMBench*", color: th.s2, pts: [[0, 0], [35.22, 0.6], [36.92, 0.3], [39.31, 0.0], [41.42, -0.4], [42.50, 0.0]] },
    { name: "Gemma-4 GQA", color: th.s3, pts: [[0, 0], [24.43, -1.2], [28.83, -0.7], [34.74, -0.6], [42.54, -0.8], [49.61, -0.7]] },
    { name: "LLaVA-1.5 POPE", color: th.s4, dash: "5,3", pts: [[0, 0], [53.52, 1.2], [55.35, 1.5], [56.81, 2.2], [57.86, 2.3]] },
    { name: "LLaVA-1.5 MMBench*", color: th.s5, dash: "5,3", pts: [[0, 0], [38.53, 0.0], [38.97, -0.1], [39.83, 0.1], [44.27, -1.3]] },
    { name: "LLaVA-1.5 GQA*", color: th.s6, dash: "5,3", pts: [[0, 0], [23.00, -1.8], [27.36, -1.3], [33.71, -0.4], [34.73, -1.3], [40.62, -4.0]] }
  ];

  const xMap = x => pad.l + (x / 70) * pw;
  const yMap = y => pad.t + ((6 - y) / 11) * ph; // y in [-5, +6]

  let out = "";
  for (let gx = 0; gx <= 60; gx += 15) {
    const x = xMap(gx);
    out += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H - pad.b}" stroke="${th.grid}" stroke-width="1"/>`;
    out += `<text x="${x}" y="${H - pad.b + 16}" text-anchor="middle" font-size="10" fill="${th.axisTick}">${gx}%</text>`;
  }
  for (let gy = -4; gy <= 6; gy += 2) {
    const y = yMap(gy);
    const isZero = gy === 0;
    out += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${isZero ? th.zero : th.grid}" stroke-width="${isZero ? "1.4" : "1"}" ${isZero ? 'stroke-dasharray="4,3"' : ""}/>`;
    out += `<text x="${pad.l - 8}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="${th.axisTick}">${gy > 0 ? "+" + gy : gy}%</text>`;
  }

  out += `<text x="${pad.l + pw / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${th.axisLabel}">Decoder FLOPs Saved (%)</text>`;
  out += `<text x="14" y="${pad.t + ph / 2}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${th.axisLabel}" transform="rotate(-90 14 ${pad.t + ph / 2})">&Delta;Accuracy vs. Full Model</text>`;

  for (const s of series) {
    const d = s.pts.map((p, i) => `${i === 0 ? "M" : "L"}${xMap(p[0]).toFixed(1)},${yMap(p[1]).toFixed(1)}`).join(" ");
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
    for (let i = 1; i < s.pts.length; i++) {
      const [px, py] = s.pts[i];
      out += `<circle cx="${xMap(px).toFixed(1)}" cy="${yMap(py).toFixed(1)}" r="3.4" fill="${s.color}" stroke="${th.dotStroke}" stroke-width="1"/>`;
    }
  }

  out += `<circle cx="${xMap(0)}" cy="${yMap(0)}" r="4.5" fill="${th.baseDot}"/>`;
  out += `<text x="${xMap(0) + 6}" y="${yMap(0) - 6}" font-size="9" font-weight="700" fill="${th.baseDot}">Full Baseline</text>`;

  const lx = pad.l + 10, ly = H - pad.b - 68;
  out += `<rect x="${lx - 4}" y="${ly - 10}" width="198" height="62" rx="6" fill="${th.legendBg}" stroke="${th.legendBorder}"/>`;
  series.forEach((s, idx) => {
    const col = idx % 2;
    const row = Math.floor(idx / 2);
    const sx = lx + col * 98;
    const sy = ly + row * 17;
    out += `<line x1="${sx}" y1="${sy}" x2="${sx + 14}" y2="${sy}" stroke="${s.color}" stroke-width="2" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
    out += `<text x="${sx + 18}" y="${sy + 3.5}" font-size="8.6" fill="${th.axisLabel}">${s.name}</text>`;
  });

  svg.innerHTML = out;
}

function renderDistChart(modelKey) {
  const svg = document.getElementById("distSvg");
  const th = getChartTheme();
  const data = EXIT_DIST[modelKey];
  const W = 480, H = 265;
  const pad = { l: 42, r: 16, t: 18, b: 36 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const n = data.layers.length;
  const groupW = pw / n;
  const barW = Math.min(14, (groupW - 10) / 3);
  const yMap = v => pad.t + (1 - v / 90) * ph;

  let out = "";
  for (let yv = 0; yv <= 80; yv += 20) {
    const y = yMap(yv);
    out += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${th.grid}" stroke-width="1"/>`;
    out += `<text x="${pad.l - 6}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="${th.axisTick}">${yv}%</text>`;
  }

  const colors = [th.s1, th.s2, th.s3];
  const keys = ["pope", "mmbench", "gqa"];

  data.layers.forEach((lbl, gi) => {
    const cx = pad.l + (gi + 0.5) * groupW;
    out += `<text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${th.axisLabel}">${lbl}</text>`;
    keys.forEach((k, bi) => {
      const val = data[k][gi];
      const bx = cx - 1.5 * barW + bi * barW + (bi - 1) * 1.5;
      const by = yMap(val);
      const bh = (H - pad.b) - by;
      if (bh > 0.5) {
        out += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="2" fill="${colors[bi]}"/>`;
      }
      if (val >= 15) {
        out += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="8" font-weight="700" fill="${colors[bi]}">${val.toFixed(0)}%</text>`;
      }
    });
  });

  svg.innerHTML = out;
}

function renderDramChart() {
  const svg = document.getElementById("dramSvg");
  const th = getChartTheme();
  const W = 480, H = 265;
  const pad = { l: 42, r: 16, t: 24, b: 42 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const items = [
    { lbl: "Gemma-4\nPOPE", eager: 42.05, elmp: 2.78, lazy: 47.49, llmp: 2.01 },
    { lbl: "Gemma-4\nMMB", eager: 10.29, elmp: 4.91, lazy: 31.94, llmp: 2.43 },
    { lbl: "Gemma-4\nGQA", eager: 18.18, elmp: 4.02, lazy: 27.87, llmp: 2.32 },
    { lbl: "LLaVA\nPOPE", eager: 55.87, elmp: 2.14, lazy: 55.33, llmp: 2.00 },
    { lbl: "LLaVA\nMMB", eager: 42.01, elmp: 4.27, lazy: 38.71, llmp: 3.07 },
    { lbl: "LLaVA\nGQA", eager: 34.39, elmp: 3.82, lazy: 33.38, llmp: 2.52 }
  ];

  const groupW = pw / items.length;
  const barW = 20;
  const yMap = v => pad.t + (1 - v / 68) * ph;

  let out = "";
  for (let yv = 0; yv <= 60; yv += 20) {
    const y = yMap(yv);
    out += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="${th.grid}" stroke-width="1"/>`;
    out += `<text x="${pad.l - 6}" y="${y + 3.5}" text-anchor="end" font-size="9.5" fill="${th.axisTick}">${yv}%</text>`;
  }

  items.forEach((it, i) => {
    const cx = pad.l + (i + 0.5) * groupW;
    const [l1, l2] = it.lbl.split("\n");
    out += `<text x="${cx}" y="${H - 22}" text-anchor="middle" font-size="9" font-weight="700" fill="${th.axisLabel}">${l1}</text>`;
    out += `<text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="9" fill="${th.axisTick}">${l2}</text>`;

    const ex = cx - barW - 2;
    const ey = yMap(it.eager);
    out += `<rect x="${ex}" y="${ey}" width="${barW}" height="${(H - pad.b) - ey}" rx="2" fill="${th.eagerBar}"/>`;
    out += `<text x="${ex + barW / 2}" y="${ey - 4}" text-anchor="middle" font-size="7.5" fill="${th.eagerTxt}">${it.elmp.toFixed(1)}×LM</text>`;

    const lx = cx + 2;
    const ly = yMap(it.lazy);
    out += `<rect x="${lx}" y="${ly}" width="${barW}" height="${(H - pad.b) - ly}" rx="2" fill="${th.lazyBar}"/>`;
    out += `<text x="${lx + barW / 2}" y="${ly - 4}" text-anchor="middle" font-size="7.5" font-weight="700" fill="${th.lazyTxt}">${it.llmp.toFixed(1)}×LM</text>`;
  });

  svg.innerHTML = out;
}

function syncThemeToggle(theme) {
  const btn = document.getElementById("themeToggle");
  if (!btn) return;
  btn.setAttribute("aria-checked", theme === "light" ? "true" : "false");
}

document.addEventListener("DOMContentLoaded", () => {
  const curTheme = document.documentElement.getAttribute("data-theme") || "dark";
  syncThemeToggle(curTheme);

  renderMainTable("gemma4");
  renderAblationTable();
  renderParetoChart();
  renderDistChart("gemma4");
  renderDramChart();

  const toggleBtn = document.getElementById("themeToggle");
  const distSel = document.getElementById("distModelSelect");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const prev = document.documentElement.getAttribute("data-theme") || "dark";
      const next = prev === "dark" ? "light" : "dark";
      toggleBtn.classList.add("is-sliding");
      document.documentElement.setAttribute("data-theme", next);
      syncThemeToggle(next);
      try { localStorage.setItem("lazyvlm-theme", next); } catch (_) {}
      renderParetoChart();
      renderDistChart(distSel ? distSel.value : "gemma4");
      renderDramChart();
      setTimeout(() => toggleBtn.classList.remove("is-sliding"), 360);
    });
  }

  document.querySelectorAll("[data-model-tab]").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-model-tab]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderMainTable(btn.dataset.modelTab);
    });
  });

  distSel.addEventListener("change", () => renderDistChart(distSel.value));

  document.querySelectorAll("[data-copy]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const pre = document.getElementById(btn.dataset.copy);
      try {
        await navigator.clipboard.writeText(pre.textContent);
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = orig; }, 1400);
      } catch (_) {}
    });
  });
});
