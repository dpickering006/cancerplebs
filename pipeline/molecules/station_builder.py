"""Build zero-CDN, offline-capable WebGL2 + Canvas 2D 3D Molecular Inspection Station.

100% original MIT-licensed interactive viewer for cancerplebs.com (OpenProstateAtlas).
Supports WebGL2 Phong-shaded 3D spheres & sticks with automatic Canvas 2D depth-sorted
fallback, 16-frame lossless 0.001 A integer-delta harmonic pocket dynamics, explicit crystal
waters, H-bond/salt-bridge/metal contact overlays, RDKit 2D SVGs, BRICS synthesis breakdown,
GDSC malignant-vs-benign charts, HPA safety bars, and LOOCV validation scatter plots.
"""

from __future__ import annotations

from typing import Any

from pipeline.utils.paths import MOLECULES_DIR, SITE_DOWNLOADS_DIR, SITE_MOLECULES_DIR

STATION_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="Content-Security-Policy" content="default-src 'self' 'unsafe-inline' data: blob:; img-src 'self' data: blob:; connect-src 'none';" />
<title>cancerplebs.com — Prostate Oncology 3D Molecular Inspection Station</title>
<style>
:root {
  --bg: #f6f5f0;
  --panel: #ffffff;
  --panel-alt: #f9faf8;
  --border: #d5d8d2;
  --text: #111827;
  --muted: #526071;
  --accent: #087669;
  --accent-soft: #e6f4f1;
  --warn: #b45309;
  --warn-soft: #fef3c7;
  --bad: #b91c1c;
  --bad-soft: #fee2e2;
  --good: #047857;
  --good-soft: #d1fae5;
  --viewport: #0d1420;
  --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, "Liberation Mono", monospace;
  --sans: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
[data-theme="dark"] {
  --bg: #0c1118;
  --panel: #131b26;
  --panel-alt: #182230;
  --border: #283548;
  --text: #e6edf5;
  --muted: #93a4b8;
  --accent: #2dd4bf;
  --accent-soft: #112d2c;
  --warn: #fbbf24;
  --warn-soft: #2e2411;
  --bad: #f87171;
  --bad-soft: #311618;
  --good: #34d399;
  --good-soft: #102a22;
  --viewport: #070b11;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 13px; overflow: hidden; }
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.topbar {
  height: 40px; display: flex; align-items: center; justify-content: space-between;
  padding: 0 12px; background: var(--panel); border-bottom: 1px solid var(--border);
  gap: 12px; font-size: 12px;
}
.brand { font-weight: 700; display: flex; align-items: center; gap: 8px; }
.brand .pill { background: var(--accent-soft); color: var(--accent); padding: 2px 7px; border-radius: 999px; font-family: var(--mono); font-size: 11px; }
.top-links { display: flex; align-items: center; gap: 10px; font-family: var(--mono); font-size: 11.5px; }
.btn {
  background: var(--panel-alt); color: var(--text); border: 1px solid var(--border);
  border-radius: 4px; padding: 4px 8px; font-size: 11.5px; cursor: pointer; font-family: var(--sans);
}
.btn:hover { border-color: var(--accent); color: var(--accent); }
.btn.active { background: var(--accent); color: #ffffff; border-color: var(--accent); }
.shell {
  display: grid; grid-template-columns: 274px 1fr 356px;
  height: calc(100vh - 40px); width: 100vw;
}
.left, .right {
  background: var(--panel); overflow-y: auto; display: flex; flex-direction: column;
}
.left { border-right: 1px solid var(--border); }
.right { border-left: 1px solid var(--border); }
.section { padding: 10px 12px; border-bottom: 1px solid var(--border); }
.sec-title { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; margin-bottom: 6px; }
select, input[type="search"] {
  width: 100%; padding: 6px 8px; background: var(--panel-alt); color: var(--text);
  border: 1px solid var(--border); border-radius: 4px; font-size: 12.5px; font-family: var(--sans);
}
.context-box { font-size: 11.5px; line-height: 1.42; color: var(--muted); margin-top: 7px; }
.chips { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
.chip {
  font-family: var(--mono); font-size: 10.5px; padding: 1px 6px; border-radius: 3px;
  background: var(--panel-alt); border: 1px solid var(--border); color: var(--text);
}
.lead-list { list-style: none; margin: 0; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
.lead-item {
  padding: 8px 9px; border-radius: 5px; border: 1px solid transparent; cursor: pointer;
  background: var(--panel-alt); transition: border-color .12s;
}
.lead-item:hover { border-color: var(--accent); }
.lead-item.selected { border-color: var(--accent); background: var(--accent-soft); }
.lead-row { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.lead-name { font-weight: 700; font-size: 12.5px; }
.lead-meta { font-family: var(--mono); font-size: 10.5px; color: var(--muted); margin-top: 3px; display: flex; justify-content: space-between; }
.tag {
  font-family: var(--mono); font-size: 10px; padding: 1px 5px; border-radius: 3px; font-weight: 700;
}
.tag-good { background: var(--good-soft); color: var(--good); }
.tag-warn { background: var(--warn-soft); color: var(--warn); }
.tag-bad { background: var(--bad-soft); color: var(--bad); }
.tag-neutral { background: var(--panel); border: 1px solid var(--border); color: var(--muted); }

/* Center 3D Viewport */
.center { display: flex; flex-direction: column; background: var(--viewport); position: relative; min-width: 0; }
.vp-header {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  padding: 8px 12px; background: rgba(13,20,32,0.92); color: #e2e8f0;
  border-bottom: 1px solid #1e293b; flex-wrap: wrap;
}
.vp-title { font-weight: 700; font-size: 14px; color: #f8fafc; }
.vp-sub { font-size: 11px; color: #94a3b8; font-family: var(--mono); }
.vp-controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.vp-controls select { width: auto; background: #162234; color: #e2e8f0; border-color: #334155; font-size: 11.5px; padding: 4px 7px; }
.vp-stage { position: relative; flex: 1; overflow: hidden; cursor: grab; user-select: none; }
.vp-stage:active { cursor: grabbing; }
.vp-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
#overlay { pointer-events: none; }
.vp-legend {
  position: absolute; left: 10px; top: 10px; background: rgba(10,16,26,0.78);
  color: #cbd5e1; padding: 6px 9px; border-radius: 5px; border: 1px solid #243247;
  font-family: var(--mono); font-size: 10.5px; pointer-events: none; line-height: 1.5;
}
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
.vp-hud {
  padding: 7px 12px; background: rgba(13,20,32,0.95); color: #cbd5e1;
  border-top: 1px solid #1e293b; display: flex; flex-direction: column; gap: 6px;
}
.hud-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.hud-group { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.hud-btn {
  background: #162234; color: #dbeafe; border: 1px solid #334155; border-radius: 4px;
  padding: 3px 8px; font-size: 11px; cursor: pointer; font-family: var(--mono);
}
.hud-btn:hover { border-color: #2dd4bf; color: #2dd4bf; }
.hud-btn.on { background: #087669; border-color: #14b8a6; color: #ffffff; }
.slider { accent-color: #14b8a6; width: 130px; }
.hud-note { font-size: 10.5px; color: #94a3b8; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }

/* Right Inspector */
.tabs { display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--border); background: var(--panel-alt); }
.tabs button {
  border: none; background: transparent; color: var(--muted); padding: 9px 4px;
  font-size: 11.5px; font-weight: 700; cursor: pointer; border-bottom: 2px solid transparent;
}
.tabs button.active { color: var(--accent); border-bottom-color: var(--accent); background: var(--panel); }
.inspector-body { padding: 11px 12px; overflow-y: auto; flex: 1; }
.mol-box {
  background: #ffffff; border: 1px solid var(--border); border-radius: 5px;
  padding: 4px; display: flex; justify-content: center; align-items: center; margin-bottom: 9px;
}
.mol-box svg { max-width: 100%; height: auto; display: block; }
.kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 10px; }
.kv {
  background: var(--panel-alt); border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px;
}
.kv-k { font-size: 10px; text-transform: uppercase; color: var(--muted); font-family: var(--mono); }
.kv-v { font-size: 13px; font-weight: 700; font-family: var(--mono); margin-top: 2px; }
.pair { display: flex; justify-content: space-between; align-items: baseline; padding: 4px 0; border-bottom: 1px dashed var(--border); font-size: 12px; gap: 8px; }
.pair .k { color: var(--muted); }
.pair .v { font-family: var(--mono); font-weight: 600; text-align: right; }
.subh { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); margin: 12px 0 6px 0; }
.note-box {
  background: var(--panel-alt); border-left: 3px solid var(--accent); padding: 7px 9px;
  font-size: 11.5px; line-height: 1.45; color: var(--text); margin: 8px 0; border-radius: 0 4px 4px 0;
}
.bar-wrap { margin: 5px 0 8px 0; }
.bar-head { display: flex; justify-content: space-between; font-size: 11px; font-family: var(--mono); margin-bottom: 3px; }
.bar-track { height: 7px; background: var(--panel-alt); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 3px; }
.tbl { width: 100%; border-collapse: collapse; font-size: 11px; font-family: var(--mono); margin-top: 4px; }
.tbl th, .tbl td { padding: 4px 5px; border-bottom: 1px solid var(--border); text-align: left; }
.tbl th { color: var(--muted); font-weight: 700; font-size: 10px; text-transform: uppercase; }
.chart-svg { width: 100%; height: auto; display: block; background: var(--panel-alt); border: 1px solid var(--border); border-radius: 5px; margin: 6px 0; }
@media (max-width: 1040px) {
  html, body { overflow: auto; height: auto; }
  .shell { grid-template-columns: 1fr; height: auto; }
  .center { height: 520px; }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <a href="/molecules/">cancerplebs.com</a>
    <span>3D Molecular Inspection Station</span>
    <span class="pill" id="stat-pill">36 leads · 37 wwPDB</span>
  </div>
  <div class="top-links">
    <a href="/molecules/">← molecules atlas</a>
    <a href="/hypotheses/">hypotheses</a>
    <a href="/downloads/">downloads</a>
    <span id="render-badge" class="tag tag-neutral">init</span>
    <button id="theme-btn" class="btn" type="button">dark / paper</button>
  </div>
</header>

<div class="shell">
  <!-- LEFT RAIL -->
  <aside class="left">
    <div class="section">
      <div class="sec-title">1. Structural Panel (P01–P06)</div>
      <select id="panel-select" aria-label="Select structural panel"></select>
      <div id="panel-context" class="context-box"></div>
      <div id="panel-crystals" class="chips"></div>
    </div>
    <div class="section" style="padding-bottom:6px;">
      <div class="sec-title">2. Filter / Search All 36 Leads</div>
      <input id="lead-search" type="search" placeholder="filter name, gene, PDB..." autocomplete="off" />
    </div>
    <ul id="lead-list" class="lead-list"></ul>
  </aside>

  <!-- CENTER 3D VIEWPORT -->
  <section class="center">
    <div class="vp-header">
      <div>
        <div class="vp-title" id="vp-title">Loading...</div>
        <div class="vp-sub" id="vp-sub"></div>
      </div>
      <div class="vp-controls">
        <select id="struct-select" aria-label="Select crystal structure or off-target control"></select>
        <button id="btn-shot" class="hud-btn" type="button">PNG</button>
        <a id="dl-pdb" class="hud-btn" download>PDB</a>
        <a id="dl-sdf" class="hud-btn" download>V3000 SDF</a>
        <a href="/molecules/static_contacts.csv" class="hud-btn" download>Contacts CSV</a>
      </div>
    </div>

    <div class="vp-stage" id="vp-stage">
      <canvas id="gl"></canvas>
      <canvas id="overlay"></canvas>
      <div class="vp-legend" id="vp-legend">
        <div><span class="dot" style="background:#14b8a6"></span>Ligand C · <span class="dot" style="background:#3b82f6"></span>N · <span class="dot" style="background:#ef4444"></span>O · <span class="dot" style="background:#22c55e"></span>F/Cl</div>
        <div><span class="dot" style="background:#64748b"></span>Pocket · <span class="dot" style="background:#38bdf8"></span>Crystal H₂O · <span class="dot" style="background:#f59e0b"></span>Zn/Fe</div>
        <div><span style="color:#34d399">--</span> H-Bond · <span style="color:#f472b6">--</span> Salt Bridge · <span style="color:#fbbf24">--</span> Metal</div>
      </div>
    </div>

    <div class="vp-hud">
      <div class="hud-row">
        <div class="hud-group">
          <button id="btn-play" class="hud-btn" type="button">▶ Play Dynamics</button>
          <input id="frame-slider" class="slider" type="range" min="0" max="15" value="0" />
          <span id="frame-label" style="font-family:var(--mono);font-size:11px;">Frame 0 / 15</span>
        </div>
        <div class="hud-group">
          <button id="tog-waters" class="hud-btn on" type="button">H₂O</button>
          <button id="tog-hbonds" class="hud-btn on" type="button">Contacts</button>
          <button id="tog-backbone" class="hud-btn on" type="button">Backbone</button>
          <button id="tog-labels" class="hud-btn on" type="button">Labels</button>
          <button id="tog-spin" class="hud-btn" type="button">Spin</button>
          <button id="btn-reset" class="hud-btn" type="button">Reset View</button>
        </div>
      </div>
      <div class="hud-note">
        <span>Drag: rotate · Scroll: zoom · Shift+drag: pan · CC0 wwPDB experimental pocket + 0.001 Å lossless harmonic breathing frames.</span>
        <span id="coord-stats"></span>
      </div>
    </div>
  </section>

  <!-- RIGHT INSPECTOR -->
  <aside class="right">
    <div class="tabs" id="tabs">
      <button class="active" data-tab="Overview" type="button">Overview</button>
      <button data-tab="MedChem" type="button">MedChem</button>
      <button data-tab="GDSC" type="button">GDSC/Panel</button>
      <button data-tab="Fit" type="button">Validation</button>
    </div>
    <div id="inspector-body" class="inspector-body"></div>
  </aside>
</div>

<script id="station-data" type="application/json">__STATION_JSON__</script>
<script>
(function () {
  const DATA = JSON.parse(document.getElementById("station-data").textContent);
  const PANELS = DATA.panels;
  const PANEL_MAP = Object.fromEntries(PANELS.map(p => [p.id, p]));
  const LEADS = DATA.leads;
  const SAFETY = DATA.safety_structures;
  const PDB_CAT = DATA.pdb_catalog;
  const VALIDATION = DATA.validation;

  const el = id => document.getElementById(id);
  const stage = el("vp-stage");
  const glCanvas = el("gl");
  const ovCanvas = el("overlay");
  const ov = ovCanvas.getContext("2d");

  // Try WebGL2, fallback to Canvas 2D seamlessly
  const gl = glCanvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
  const ctx2d = gl ? null : glCanvas.getContext("2d");
  el("render-badge").textContent = gl ? "WebGL2" : "Canvas 2D";
  el("render-badge").className = "tag " + (gl ? "tag-good" : "tag-warn");
  el("stat-pill").textContent = `${DATA.summary.total_leads} leads · ${DATA.summary.unique_wwpdb_crystals} wwPDB`;

  // Theme sync
  const savedTheme = localStorage.getItem("cp_theme");
  if (savedTheme === "dark") document.documentElement.setAttribute("data-theme", "dark");
  el("theme-btn").onclick = () => {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    if (dark) { document.documentElement.removeAttribute("data-theme"); localStorage.setItem("cp_theme", "light"); }
    else { document.documentElement.setAttribute("data-theme", "dark"); localStorage.setItem("cp_theme", "dark"); }
  };

  // App state
  let activeLead = LEADS[0];
  let activeStructKey = activeLead.primary_pdb;
  let activeTab = "Overview";
  let fitScope = "pooled";
  let frameIdx = 0;
  let playing = false;
  let spinning = false;
  let showWaters = true, showHbonds = true, showBackbone = true, showLabels = true;
  let rotX = 0.35, rotY = -0.55, zoom = 1.0, panX = 0, panY = 0;
  let decodedFramesLig = null, decodedFramesWat = null;

  // Support URL hash / query deep-link: ?lead=P05_01 or #P02_06
  const params = new URLSearchParams(window.location.search);
  const reqLead = params.get("lead") || (window.location.hash ? window.location.hash.slice(1) : "");
  if (reqLead) {
    const hit = LEADS.find(l => l.id.toUpperCase() === reqLead.toUpperCase() || l.name.toUpperCase() === reqLead.toUpperCase());
    if (hit) { activeLead = hit; activeStructKey = hit.primary_pdb; }
  }

  // Color palette (RGB 0..1)
  const ELEM_RGB = {
    C: [0.08, 0.72, 0.65],
    N: [0.23, 0.51, 0.96],
    O: [0.94, 0.27, 0.27],
    S: [0.92, 0.70, 0.03],
    F: [0.13, 0.77, 0.37],
    CL: [0.09, 0.64, 0.29],
    BR: [0.65, 0.16, 0.16],
    P: [0.98, 0.45, 0.09],
    ZN: [0.96, 0.62, 0.04],
    FE: [0.98, 0.50, 0.10],
    MG: [0.52, 0.80, 0.09],
    K: [0.66, 0.33, 0.97],
  };
  const POCKET_RGB = {
    C: [0.43, 0.50, 0.58],
    N: [0.38, 0.56, 0.82],
    O: [0.80, 0.40, 0.40],
    S: [0.82, 0.68, 0.25],
    ZN: [0.96, 0.62, 0.04],
    FE: [0.98, 0.50, 0.10],
  };

  // ---------------- WebGL2 Shader Setup (Impostor Spheres + 3D Lines) ----------------
  let progPts = null, progLine = null, bufPos = null, bufCol = null, bufRad = null;
  if (gl) {
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return s;
    };
    const mkProg = (vs, fs) => {
      const p = gl.createProgram();
      gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
      gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(p);
      return p;
    };
    progPts = mkProg(
      `#version 300 es
       in vec3 aPos; in vec3 aCol; in float aRad;
       uniform mat4 uMVP; uniform float uScale;
       out vec3 vCol;
       void main() {
         vec4 p = uMVP * vec4(aPos, 1.0);
         gl_Position = p;
         gl_PointSize = clamp(aRad * uScale / max(0.35, p.w), 3.0, 44.0);
         vCol = aCol;
       }`,
      `#version 300 es
       precision mediump float;
       in vec3 vCol; out vec4 outColor;
       void main() {
         vec2 c = gl_PointCoord * 2.0 - 1.0;
         float r2 = dot(c, c);
         if (r2 > 1.0) discard;
         float z = sqrt(1.0 - r2);
         vec3 n = normalize(vec3(c.x, -c.y, z));
         vec3 light = normalize(vec3(-0.35, 0.55, 0.76));
         float diff = max(dot(n, light), 0.18);
         float spec = pow(max(dot(reflect(-light, n), vec3(0.0,0.0,1.0)), 0.0), 22.0) * 0.42;
         outColor = vec4(vCol * (0.28 + 0.78 * diff) + vec3(spec), 1.0);
       }`
    );
    progLine = mkProg(
      `#version 300 es
       in vec3 aPos; in vec3 aCol;
       uniform mat4 uMVP;
       out vec3 vCol;
       void main() { gl_Position = uMVP * vec4(aPos, 1.0); vCol = aCol; }`,
      `#version 300 es
       precision mediump float;
       in vec3 vCol; out vec4 outColor;
       void main() { outColor = vec4(vCol, 1.0); }`
    );
    bufPos = gl.createBuffer();
    bufCol = gl.createBuffer();
    bufRad = gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);
  }

  function getActiveStruct() {
    if (activeLead.structures[activeStructKey]) return activeLead.structures[activeStructKey];
    if (SAFETY[activeStructKey]) return SAFETY[activeStructKey];
    return activeLead.structures[activeLead.primary_pdb];
  }

  function decodeFrames(st) {
    if (!st.fl || !st.fl.length) { decodedFramesLig = null; decodedFramesWat = null; return; }
    const nL = st.la.length;
    const nW = st.wa.length;
    let curL = st.la.map(a => [Math.round(a.x * 1000), Math.round(a.y * 1000), Math.round(a.z * 1000)]);
    let curW = st.wa.map(a => [Math.round(a.x * 1000), Math.round(a.y * 1000), Math.round(a.z * 1000)]);
    decodedFramesLig = [];
    decodedFramesWat = [];
    for (let f = 0; f < st.fl.length; f++) {
      const dl = st.fl[f];
      const fL = [];
      for (let i = 0; i < nL; i++) {
        curL[i] = [curL[i][0] + dl[i*3], curL[i][1] + dl[i*3+1], curL[i][2] + dl[i*3+2]];
        fL.push([curL[i][0]/1000, curL[i][1]/1000, curL[i][2]/1000]);
      }
      decodedFramesLig.push(fL);
      const dw = st.fw && st.fw[f] ? st.fw[f] : [];
      const fW = [];
      for (let i = 0; i < nW; i++) {
        if (dw.length >= (i+1)*3) {
          curW[i] = [curW[i][0] + dw[i*3], curW[i][1] + dw[i*3+1], curW[i][2] + dw[i*3+2]];
        }
        fW.push([curW[i][0]/1000, curW[i][1]/1000, curW[i][2]/1000]);
      }
      decodedFramesWat.push(fW);
    }
  }

  // Matrix math (column-major 4x4)
  function buildMVP(W, H) {
    const cx = Math.cos(rotX), sx = Math.sin(rotX);
    const cy = Math.cos(rotY), sy = Math.sin(rotY);
    const dist = 26.0 / zoom;
    const aspect = W / Math.max(1, H);
    const fov = 42 * Math.PI / 180;
    const f = 1.0 / Math.tan(fov / 2);
    const near = 0.5, far = 200.0;
    // Rotation R = Rx * Ry
    const r00 = cy, r01 = 0, r02 = sy;
    const r10 = sx * sy, r11 = cx, r12 = -sx * cy;
    const r20 = -cx * sy, r21 = sx, r22 = cx * cy;
    const tx = panX, ty = panY, tz = -dist;
    const nf = 1.0 / (near - far);
    const p00 = f / aspect, p11 = f, p22 = (far + near) * nf, p23 = 2 * far * near * nf;
    const m = new Float32Array([
      p00 * r00, p11 * r10, p22 * r20, -r20,
      p00 * r01, p11 * r11, p22 * r21, -r21,
      p00 * r02, p11 * r12, p22 * r22, -r22,
      p00 * tx,  p11 * ty,  p22 * tz + p23, -tz
    ]);
    return { m, r: [r00,r01,r02,r10,r11,r12,r20,r21,r22], tx, ty, tz, p00, p11, p22, p23 };
  }

  function projectPt(pt, cam, W, H) {
    const x = pt[0], y = pt[1], z = pt[2];
    const r = cam.r;
    const vx = r[0]*x + r[1]*y + r[2]*z + cam.tx;
    const vy = r[3]*x + r[4]*y + r[5]*z + cam.ty;
    const vz = r[6]*x + r[7]*y + r[8]*z + cam.tz;
    const w = -vz;
    if (w < 0.2) return null;
    const sx = (cam.p00 * vx / w * 0.5 + 0.5) * W;
    const sy = (-cam.p11 * vy / w * 0.5 + 0.5) * H;
    return [sx, sy, w];
  }

  function resize() {
    const rect = stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.max(200, Math.floor(rect.width));
    const H = Math.max(200, Math.floor(rect.height));
    glCanvas.width = W * dpr; glCanvas.height = H * dpr;
    ovCanvas.width = W * dpr; ovCanvas.height = H * dpr;
    ov.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (gl) gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    else if (ctx2d) ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function render() {
    const rect = stage.getBoundingClientRect();
    const W = Math.max(200, rect.width), H = Math.max(200, rect.height);
    const st = getActiveStruct();
    const cam = buildMVP(W, H);

    // Resolve ligand & water coordinates for active frame
    const ligCoords = (decodedFramesLig && decodedFramesLig[frameIdx])
      ? decodedFramesLig[frameIdx]
      : st.la.map(a => [a.x, a.y, a.z]);
    const watCoords = (decodedFramesWat && decodedFramesWat[frameIdx])
      ? decodedFramesWat[frameIdx]
      : st.wa.map(a => [a.x, a.y, a.z]);

    // Build line & atom arrays
    const linePos = [], lineCol = [];
    const ptPos = [], ptCol = [], ptRad = [];

    // 1. Backbone trace
    if (showBackbone && st.ca && st.ca.length > 1) {
      for (let i = 0; i < st.ca.length - 1; i++) {
        const a = st.ca[i], b = st.ca[i+1];
        const d2 = (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2;
        if (d2 < 20.0) {
          linePos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
          lineCol.push(0.24,0.34,0.48, 0.24,0.34,0.48);
        }
      }
    }

    // 2. Pocket bonds & atoms
    for (const [i, j] of st.pb) {
      const a = st.pa[i], b = st.pa[j];
      const c1 = POCKET_RGB[a.e] || POCKET_RGB.C;
      const c2 = POCKET_RGB[b.e] || POCKET_RGB.C;
      linePos.push(a.x,a.y,a.z, b.x,b.y,b.z);
      lineCol.push(c1[0]*0.72,c1[1]*0.72,c1[2]*0.72, c2[0]*0.72,c2[1]*0.72,c2[2]*0.72);
    }
    for (const a of st.pa) {
      const isMetal = (a.e === "ZN" || a.e === "FE" || a.e === "MG" || a.e === "K");
      const c = POCKET_RGB[a.e] || POCKET_RGB.C;
      ptPos.push(a.x, a.y, a.z);
      ptCol.push(c[0], c[1], c[2]);
      ptRad.push(isMetal ? 1.15 : 0.34);
    }

    // 3. Explicit crystallographic waters
    if (showWaters) {
      for (let i = 0; i < watCoords.length; i++) {
        const w = watCoords[i];
        ptPos.push(w[0], w[1], w[2]);
        ptCol.push(0.22, 0.74, 0.97);
        ptRad.push(0.56);
      }
    }

    // 4. Ligand bonds & atoms (bright CPK)
    for (const [i, j] of st.lb) {
      const a = ligCoords[i], b = ligCoords[j];
      const c1 = ELEM_RGB[st.la[i].e] || ELEM_RGB.C;
      const c2 = ELEM_RGB[st.la[j].e] || ELEM_RGB.C;
      linePos.push(a[0],a[1],a[2], b[0],b[1],b[2]);
      lineCol.push(c1[0],c1[1],c1[2], c2[0],c2[1],c2[2]);
    }
    for (let i = 0; i < st.la.length; i++) {
      const p = ligCoords[i];
      const c = ELEM_RGB[st.la[i].e] || ELEM_RGB.C;
      ptPos.push(p[0], p[1], p[2]);
      ptCol.push(c[0], c[1], c[2]);
      ptRad.push(st.la[i].e === "C" ? 0.68 : 0.78);
    }

    if (gl) {
      gl.clearColor(0.051, 0.078, 0.125, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Draw lines
      if (linePos.length) {
        gl.useProgram(progLine);
        gl.uniformMatrix4fv(gl.getUniformLocation(progLine, "uMVP"), false, cam.m);
        const aP = gl.getAttribLocation(progLine, "aPos");
        const aC = gl.getAttribLocation(progLine, "aCol");
        gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(linePos), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(aP); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, bufCol);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lineCol), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(aC); gl.vertexAttribPointer(aC, 3, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.LINES, 0, linePos.length / 3);
      }
      // Draw shaded spheres
      if (ptPos.length) {
        gl.useProgram(progPts);
        gl.uniformMatrix4fv(gl.getUniformLocation(progPts, "uMVP"), false, cam.m);
        gl.uniform1f(gl.getUniformLocation(progPts, "uScale"), Math.min(glCanvas.width, glCanvas.height) * 0.68);
        const aP = gl.getAttribLocation(progPts, "aPos");
        const aC = gl.getAttribLocation(progPts, "aCol");
        const aR = gl.getAttribLocation(progPts, "aRad");
        gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptPos), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(aP); gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, bufCol);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptCol), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(aC); gl.vertexAttribPointer(aC, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, bufRad);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(ptRad), gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(aR); gl.vertexAttribPointer(aR, 1, gl.FLOAT, false, 0, 0);
        gl.drawArrays(gl.POINTS, 0, ptPos.length / 3);
      }
    } else if (ctx2d) {
      // Canvas 2D Fallback Renderer
      ctx2d.fillStyle = "#0d1420";
      ctx2d.fillRect(0, 0, W, H);
      for (let i = 0; i < linePos.length; i += 6) {
        const p1 = projectPt([linePos[i],linePos[i+1],linePos[i+2]], cam, W, H);
        const p2 = projectPt([linePos[i+3],linePos[i+4],linePos[i+5]], cam, W, H);
        if (!p1 || !p2) continue;
        ctx2d.strokeStyle = `rgb(${Math.round(lineCol[i]*255)},${Math.round(lineCol[i+1]*255)},${Math.round(lineCol[i+2]*255)})`;
        ctx2d.lineWidth = 1.6;
        ctx2d.beginPath(); ctx2d.moveTo(p1[0], p1[1]); ctx2d.lineTo(p2[0], p2[1]); ctx2d.stroke();
      }
      const spheres = [];
      for (let i = 0; i < ptRad.length; i++) {
        const pr = projectPt([ptPos[i*3],ptPos[i*3+1],ptPos[i*3+2]], cam, W, H);
        if (pr) spheres.push([pr[2], pr[0], pr[1], ptRad[i], ptCol[i*3], ptCol[i*3+1], ptCol[i*3+2]]);
      }
      spheres.sort((a, b) => b[0] - a[0]);
      for (const s of spheres) {
        const r = Math.max(2.2, Math.min(18, s[3] * 170 / s[0]));
        ctx2d.fillStyle = `rgb(${Math.round(s[4]*255)},${Math.round(s[5]*255)},${Math.round(s[6]*255)})`;
        ctx2d.beginPath(); ctx2d.arc(s[1], s[2], r, 0, Math.PI * 2); ctx2d.fill();
      }
    }

    // 5. 2D HUD Overlay: H-bond / Salt-Bridge / Metal Contact dashes + Å distance & residue labels
    ov.clearRect(0, 0, W, H);
    if (showHbonds && st.contacts && st.contacts.length) {
      const paBySer = Object.fromEntries(st.pa.map(a => [a.s, a]));
      const laIdxBySer = Object.fromEntries(st.la.map((a, idx) => [a.s, idx]));
      const labeledRes = new Set();
      for (const c of st.contacts) {
        if (c.type === "hydrophobic") continue;
        const pa = paBySer[c.receptor_serial];
        const li = laIdxBySer[c.ligand_serial];
        if (!pa || li === undefined) continue;
        const lp = ligCoords[li];
        const p1 = projectPt([pa.x, pa.y, pa.z], cam, W, H);
        const p2 = projectPt(lp, cam, W, H);
        if (!p1 || !p2) continue;
        const col = c.type === "metal_coord" ? "#fbbf24" : (c.type === "salt_bridge" ? "#f472b6" : "#34d399");
        ov.save();
        ov.strokeStyle = col;
        ov.lineWidth = 1.8;
        ov.setLineDash([4, 3]);
        ov.beginPath(); ov.moveTo(p1[0], p1[1]); ov.lineTo(p2[0], p2[1]); ov.stroke();
        ov.restore();

        if (showLabels) {
          const mx = (p1[0] + p2[0]) * 0.5, my = (p1[1] + p2[1]) * 0.5;
          ov.font = "600 10px ui-monospace, monospace";
          ov.fillStyle = col;
          ov.fillText(`${c.distance_a.toFixed(2)}Å`, mx + 3, my - 3);
          const rk = `${c.receptor_resname}${c.receptor_resseq}`;
          if (!labeledRes.has(rk)) {
            labeledRes.add(rk);
            ov.fillStyle = "#e2e8f0";
            ov.fillText(rk, p1[0] + 5, p1[1] - 4);
          }
        }
      }
    }
  }

  // ---------------- Inline SVG Builders for Right Inspector ----------------
  function gdscBarChartSVG(gdsc) {
    if (!gdsc.available) return '<div class="note-box">No GDSC1/2 prostate cell-line IC50 profile for this compound (clinical/structural benchmark).</div>';
    const entries = Object.entries(gdsc.cell_lines).sort((a, b) => a[1].ic50_uM - b[1].ic50_uM);
    const W = 316, rowH = 22, top = 16, H = top + entries.length * rowH + 22;
    // Plot pIC50 = -log10(IC50_M) so longer bar = MORE POTENT
    const vals = entries.map(([k, v]) => ({ name: k, ic50: v.ic50_uM, pic50: -Math.log10(Math.max(1e-4, v.ic50_uM) * 1e-6), ben: v.is_benign }));
    const minP = 3.0, maxP = Math.max(8.0, ...vals.map(v => v.pic50) + 0.3);
    let body = `<text x="6" y="11" font-size="9.5" font-family="monospace" fill="#64748b">pIC50 (-log10 M) · Teal=Malignant · Red=Benign Control (${gdsc.dataset})</text>`;
    vals.forEach((v, idx) => {
      const y = top + idx * rowH;
      const frac = Math.max(0.04, Math.min(1.0, (v.pic50 - minP) / (maxP - minP)));
      const bw = Math.round(frac * 155);
      const col = v.ben ? "#dc2626" : "#087669";
      const lbl = v.name.replace("-Clone-FGC", "");
      body += `<text x="6" y="${y+14}" font-size="10" font-family="monospace" fill="${v.ben ? '#dc2626' : '#334155'}">${lbl.slice(0,11)}</text>`;
      body += `<rect x="88" y="${y+4}" width="${bw}" height="13" rx="2" fill="${col}" fill-opacity="0.85"/>`;
      body += `<text x="${93 + bw}" y="${y+14}" font-size="9.5" font-family="monospace" fill="#475569">${v.ic50 < 10 ? v.ic50.toFixed(2) : v.ic50.toFixed(1)} µM</text>`;
    });
    return `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${body}</svg>`;
  }

  function validationScatterSVG() {
    const src = fitScope === "pooled" ? VALIDATION.leave_one_out : (VALIDATION.by_panel[fitScope] || VALIDATION.leave_one_out);
    const pts = src.points || [];
    const W = 316, H = 205, padL = 36, padR = 14, padT = 16, padB = 30;
    const lo = 3.4, hi = 8.2;
    const px = v => padL + ((v - lo) / (hi - lo)) * (W - padL - padR);
    const py = v => H - padB - ((v - lo) / (hi - lo)) * (H - padT - padB);
    let body = "";
    // Grid & diagonal
    for (let t = 4; t <= 8; t++) {
      body += `<line x1="${px(t)}" y1="${padT}" x2="${px(t)}" y2="${H-padB}" stroke="#cbd5e1" stroke-dasharray="2,2" stroke-width="0.7"/>`;
      body += `<line x1="${padL}" y1="${py(t)}" x2="${W-padR}" y2="${py(t)}" stroke="#cbd5e1" stroke-dasharray="2,2" stroke-width="0.7"/>`;
      body += `<text x="${px(t)}" y="${H-14}" text-anchor="middle" font-size="9" font-family="monospace" fill="#64748b">${t}</text>`;
      body += `<text x="${padL-6}" y="${py(t)+3}" text-anchor="end" font-size="9" font-family="monospace" fill="#64748b">${t}</text>`;
    }
    body += `<line x1="${px(lo)}" y1="${py(lo)}" x2="${px(hi)}" y2="${py(hi)}" stroke="#087669" stroke-dasharray="4,3" stroke-width="1"/>`;
    body += `<text x="${W/2}" y="${H-2}" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#475569">Measured GDSC pIC50 (-log10 M)</text>`;
    body += `<text x="11" y="${H/2}" text-anchor="middle" font-size="9.5" font-family="monospace" fill="#475569" transform="rotate(-90 11 ${H/2})">LOOCV Pred pIC50</text>`;
    for (const pt of pts) {
      const isAct = pt.id === activeLead.id;
      const cx = Math.max(padL, Math.min(W-padR, px(pt.measured_pic50)));
      const cy = Math.max(padT, Math.min(H-padB, py(pt.predicted_pic50)));
      body += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isAct ? 6.2 : 4.2}" fill="${isAct ? '#b45309' : '#087669'}" fill-opacity="0.85" stroke="#ffffff" stroke-width="1"><title>${pt.id} ${pt.name}: meas=${pt.measured_pic50}, pred=${pt.predicted_pic50}</title></circle>`;
    }
    return `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${body}</svg>`;
  }

  function barMeter(label, val, maxVal, color, suffix="") {
    const pct = Math.max(2, Math.min(100, (val / maxVal) * 100));
    return `<div class="bar-wrap"><div class="bar-head"><span>${label}</span><span>${val}${suffix}</span></div><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color};"></div></div></div>`;
  }

  function renderInspector() {
    const a = activeLead;
    const mc = a.medchem;
    const st = getActiveStruct();
    const box = el("inspector-body");
    let h = "";

    if (activeTab === "Overview") {
      h += `<div class="mol-box">${a.svg_2d}</div>`;
      h += `<div class="kv-grid">
        <div class="kv"><div class="kv-k">Readiness</div><div class="kv-v" style="color:var(--accent)">${a.readiness_score} / 100</div></div>
        <div class="kv"><div class="kv-k">Primary PDB</div><div class="kv-v">${a.primary_pdb} (${a.primary_pdb_resolution}Å)</div></div>
        <div class="kv"><div class="kv-k">Polar H-Bonds</div><div class="kv-v">${st.n_hbonds} (H₂O: ${st.n_waters})</div></div>
        <div class="kv"><div class="kv-k">MMFF94 Strain</div><div class="kv-v">${mc.strain_kcal} kcal/mol</div></div>
      </div>`;
      h += `<div class="note-box"><strong>Mechanism:</strong> ${a.mechanism}<br/><strong>cancerplebs Finding:</strong> ${a.scientific_note}</div>`;
      h += `<div class="subh">Receptor–Ligand Contacts (${activeStructKey})</div>`;
      const polar = (st.contacts || []).filter(c => c.type !== "hydrophobic");
      if (polar.length) {
        h += `<table class="tbl"><thead><tr><th>Type</th><th>Residue</th><th>Atoms</th><th>Dist</th></tr></thead><tbody>`;
        for (const c of polar.slice(0, 10)) {
          const pill = c.type === "metal_coord" ? "tag-warn" : (c.type === "salt_bridge" ? "tag-bad" : "tag-good");
          h += `<tr><td><span class="tag ${pill}">${c.type.replace("_"," ")}</span></td><td>${c.receptor_resname}${c.receptor_resseq}</td><td>${c.receptor_atom}–${c.ligand_atom}</td><td>${c.distance_a.toFixed(2)}Å</td></tr>`;
        }
        h += `</tbody></table>`;
      } else {
        h += `<div class="context-box">No direct polar contacts &le;3.55Å in this control structure.</div>`;
      }
      h += `<div class="subh">Linked cancerplebs.com Evidence</div><div class="chips">`;
      for (const hid of a.linked_hypotheses) h += `<a class="chip" href="/hypotheses/${hid}/">${hid} →</a>`;
      if (a.dossier_url) h += `<a class="chip" href="${a.dossier_url}">Drug Dossier →</a>`;
      if (a.target_dossier_url) h += `<a class="chip" href="${a.target_dossier_url}">Target Dossier (${a.target_gene}) →</a>`;
      h += `</div>`;
    } else if (activeTab === "MedChem") {
      h += `<div class="subh">RDKit Physicochemical & Strain Descriptors</div>`;
      h += `<div class="pair"><span class="k">Molecular Weight</span><span class="v">${mc.mw} Da</span></div>`;
      h += `<div class="pair"><span class="k">cLogP / TPSA</span><span class="v">${mc.clogp} / ${mc.tpsa} Å²</span></div>`;
      h += `<div class="pair"><span class="k">HBD / HBA / RotBonds</span><span class="v">${mc.hbd} / ${mc.hba} / ${mc.rotatable_bonds}</span></div>`;
      h += `<div class="pair"><span class="k">QED / Fsp3</span><span class="v">${mc.qed} / ${mc.fsp3}</span></div>`;
      h += `<div class="pair"><span class="k">Lipinski Ro5 Violations</span><span class="v">${mc.ro5_violations}</span></div>`;
      h += `<div class="pair"><span class="k">PAINS / Brenk Alerts</span><span class="v">${mc.pains_count} / ${mc.brenk_count}</span></div>`;
      h += `<div class="pair"><span class="k">MMFF94s Strain Energy</span><span class="v">${mc.strain_kcal} kcal/mol</span></div>`;
      h += `<div class="subh">Off-Target Cardiac & Hepatic Triage</div>`;
      const hCol = mc.herg_clearance_score >= 65 ? "#087669" : (mc.herg_clearance_score >= 42 ? "#d97706" : "#dc2626");
      const cCol = mc.cyp3a4_clearance_score >= 65 ? "#087669" : (mc.cyp3a4_clearance_score >= 42 ? "#d97706" : "#dc2626");
      h += barMeter(`Cardiac hERG (7CN1) [${mc.herg_risk_flag}]`, mc.herg_clearance_score, 100, hCol, " / 100");
      h += barMeter(`Hepatic CYP3A4 (5VCC) [${mc.cyp3a4_risk_flag}]`, mc.cyp3a4_clearance_score, 100, cCol, " / 100");
      h += `<div class="subh">HPA Normal-Organ Safety (${a.target_gene})</div>`;
      if (a.hpa.vital_rna_max_ntpm !== null) {
        const vCol = a.hpa.vital_rna_max_ntpm <= 35 ? "#087669" : (a.hpa.vital_rna_max_ntpm <= 100 ? "#d97706" : "#dc2626");
        h += barMeter("Vital-Organ Max RNA", a.hpa.vital_rna_max_ntpm, Math.max(100, a.hpa.vital_rna_max_ntpm), vCol, " nTPM");
        h += `<div class="pair"><span class="k">Prostate Normal / Vital IHC</span><span class="v">${a.hpa.prostate_normal_ntpm ?? "n/a"} nTPM / ${a.hpa.vital_ihc_max ?? "n/a"}</span></div>`;
      } else {
        h += `<div class="context-box">HPA normal-organ ceiling unavailable for ${a.target_gene}.</div>`;
      }
      h += `<div class="subh">2-Step Route & RDKit BRICS Blocks</div>`;
      h += `<div class="note-box">${a.route_summary}</div>`;
      h += `<div class="chips">${mc.brics_fragments.map(f => `<span class="chip">${f.slice(0,32)}</span>`).join("")}</div>`;
    } else if (activeTab === "GDSC") {
      h += `<div class="subh">Experimental GDSC1/2 Prostate Cell-Line Potency</div>`;
      h += gdscBarChartSVG(a.gdsc);
      if (a.gdsc.available) {
        const m = a.gdsc.selectivity_margin_fold;
        const mCls = m === null ? "tag-neutral" : (m >= 2.0 ? "tag-good" : (m >= 1.0 ? "tag-warn" : "tag-bad"));
        h += `<div class="pair"><span class="k">Best Malignant Line</span><span class="v">${a.gdsc.malignant_best_line} (${a.gdsc.malignant_min_ic50_uM} µM)</span></div>`;
        h += `<div class="pair"><span class="k">Benign Control Min (BPH-1/PWR-1E)</span><span class="v">${a.gdsc.benign_min_ic50_uM ?? "n/a"} µM</span></div>`;
        h += `<div class="pair"><span class="k">Benign / Malignant Margin</span><span class="v"><span class="tag ${mCls}">${m !== null ? m + "×" : "n/a"}</span></span></div>`;
      }
      h += `<div class="subh">Sanger CRISPR Target Essentiality (${a.target_gene})</div>`;
      h += `<div class="pair"><span class="k">Pan-Essentiality Fraction</span><span class="v">${a.crispr.pan_essential_frac !== null ? (a.crispr.pan_essential_frac * 100).toFixed(1) + "%" : "n/a"}</span></div>`;
      for (const [cl, eff] of Object.entries(a.crispr.effects || {})) {
        h += `<div class="pair"><span class="k">CRISPR ${cl}</span><span class="v">${eff}</span></div>`;
      }
      h += `<div class="subh">Clinical Maturity</div>`;
      h += `<div class="pair"><span class="k">Clinical Phase</span><span class="v">${a.clinical_phase >= 4 ? "FDA Approved (Phase 4)" : "Phase " + a.clinical_phase}</span></div>`;
      h += `<div class="pair"><span class="k">Prostate ClinicalTrials.gov</span><span class="v">${a.trials_active} active / ${a.trials_total} total</span></div>`;
    } else if (activeTab === "Fit") {
      h += `<div class="subh">Cross-Validated Experimental GDSC Fit</div>`;
      h += `<select id="fit-scope"><option value="pooled">Pooled Leave-One-Out CV (n=${VALIDATION.n})</option>${PANELS.map(p => `<option value="${p.id}">${p.id}: ${p.short_name}</option>`).join("")}</select>`;
      const loo = VALIDATION.leave_one_out;
      h += validationScatterSVG();
      h += `<div class="pair"><span class="k">Pooled LOOCV Pearson r</span><span class="v">${loo.pearson_r ?? "n/a"} (p=${loo.pearson_p ?? "n/a"})</span></div>`;
      h += `<div class="pair"><span class="k">Pooled LOOCV Spearman ρ</span><span class="v">${loo.spearman_rho ?? "n/a"}</span></div>`;
      h += `<div class="pair"><span class="k">Pooled LOOCV RMSE</span><span class="v">${loo.rmse_pic50 ?? "n/a"} pIC50</span></div>`;
      h += `<div class="note-box"><strong>Honest Reality Check:</strong> Generic 3D ligand/medchem features alone weakly predict cellular prostate potency (r=${loo.pearson_r ?? "n/a"}), proving why purely in-silico scores cannot substitute for real GDSC, CRISPR, HPA, and wet-lab validation.</div>`;
    }
    box.innerHTML = h;
    if (activeTab === "Fit") {
      const sel = el("fit-scope");
      sel.value = fitScope;
      sel.onchange = e => { fitScope = e.target.value; renderInspector(); };
    }
  }

  // ---------------- Left Rail & Selection Wiring ----------------
  function populatePanels() {
    el("panel-select").innerHTML = PANELS.map(p => `<option value="${p.id}">${p.id} — ${p.short_name} (${p.n_leads})</option>`).join("");
  }

  function renderLeadList(filterText = "") {
    const q = filterText.trim().toLowerCase();
    const list = q
      ? LEADS.filter(l => (l.name + " " + l.alt_name + " " + l.target_gene + " " + l.primary_pdb + " " + l.id).toLowerCase().includes(q))
      : LEADS.filter(l => l.panel_id === activeLead.panel_id);
    el("lead-list").innerHTML = list.map(l => {
      const m = l.gdsc.selectivity_margin_fold;
      const badge = m !== null
        ? `<span class="tag ${m >= 2 ? 'tag-good' : (m >= 1 ? 'tag-warn' : 'tag-bad')}">${m}×</span>`
        : `<span class="tag tag-neutral">P${l.clinical_phase}</span>`;
      return `<li class="lead-item ${l.id === activeLead.id ? 'selected' : ''}" data-id="${l.id}">
        <div class="lead-row"><span class="lead-name">${l.id} · ${l.name}</span>${badge}</div>
        <div class="lead-meta"><span>${l.target_gene} · ${l.primary_pdb}</span><span>Score ${l.readiness_score}</span></div>
      </li>`;
    }).join("");
    el("lead-list").querySelectorAll(".lead-item").forEach(li => {
      li.onclick = () => selectLead(LEADS.find(x => x.id === li.dataset.id));
    });
  }

  function selectLead(lead) {
    activeLead = lead;
    activeStructKey = lead.primary_pdb;
    const p = PANEL_MAP[lead.panel_id];
    el("panel-select").value = p.id;
    el("panel-context").textContent = p.clinical_context;
    el("panel-crystals").innerHTML = [lead.primary_pdb, lead.control_pdb, "7CN1", "5VCC"]
      .filter((v, i, arr) => arr.indexOf(v) === i)
      .map(pid => `<span class="chip">${pid}</span>`).join("");

    // Populate structure dropdown (primary + control + universal safety crystals)
    const opts = [
      [lead.primary_pdb, `${lead.primary_pdb} — Primary Target (${PDB_CAT[lead.primary_pdb]?.resolution || "?"}Å · Dynamics)`],
      [lead.control_pdb, `${lead.control_pdb} — Control / Paralog (${PDB_CAT[lead.control_pdb]?.role || "Control"})`],
      ["7CN1", "7CN1 — Cardiac hERG K+ Channel (Safety Control)"],
      ["5VCC", "5VCC — Hepatic CYP3A4 + Heme (Safety Control)"],
    ];
    const seen = new Set();
    el("struct-select").innerHTML = opts.filter(([k]) => !seen.has(k) && seen.add(k))
      .map(([k, lbl]) => `<option value="${k}">${lbl}</option>`).join("");
    el("struct-select").value = activeStructKey;

    el("dl-pdb").href = lead.pdb_download_url;
    el("dl-sdf").href = lead.sdf_download_url;
    selectStructure(activeStructKey);
    renderLeadList(el("lead-search").value);
  }

  function selectStructure(pdbKey) {
    activeStructKey = pdbKey;
    const st = getActiveStruct();
    decodeFrames(st);
    frameIdx = 0;
    el("frame-slider").value = "0";
    el("frame-slider").disabled = !decodedFramesLig;
    el("frame-label").textContent = decodedFramesLig ? "Frame 0 / 15" : "Static Crystal";
    el("vp-title").textContent = `${activeLead.id} · ${activeLead.name} (${activeLead.alt_name})`;
    el("vp-sub").textContent = `${PDB_CAT[pdbKey]?.label || pdbKey} · ${activeLead.subtype}`;
    el("coord-stats").textContent = `Ligand: ${st.la.length} atoms | Pocket: ${st.n_pocket_residues} res | H-Bonds: ${st.n_hbonds} | H₂O: ${st.n_waters}`;
    renderInspector();
    render();
  }

  // Interactive camera controls
  let dragging = false, shiftDrag = false, lx = 0, ly = 0;
  stage.onmousedown = e => { dragging = true; shiftDrag = e.shiftKey || e.button === 2; lx = e.clientX; ly = e.clientY; };
  window.onmouseup = () => { dragging = false; };
  window.onmousemove = e => {
    if (!dragging) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (shiftDrag) { panX += dx * 0.03 / zoom; panY -= dy * 0.03 / zoom; }
    else { rotY += dx * 0.01; rotX = Math.max(-1.5, Math.min(1.5, rotX + dy * 0.01)); }
    render();
  };
  stage.onwheel = e => { e.preventDefault(); zoom = Math.max(0.35, Math.min(3.5, zoom * (e.deltaY > 0 ? 0.92 : 1.09))); render(); };
  stage.oncontextmenu = e => e.preventDefault();

  // Toolbar handlers
  el("panel-select").onchange = e => {
    el("lead-search").value = "";
    const first = LEADS.find(l => l.panel_id === e.target.value);
    if (first) selectLead(first);
  };
  el("lead-search").oninput = e => renderLeadList(e.target.value);
  el("struct-select").onchange = e => selectStructure(e.target.value);
  el("frame-slider").oninput = e => {
    frameIdx = parseInt(e.target.value, 10) || 0;
    el("frame-label").textContent = `Frame ${frameIdx} / 15`;
    render();
  };
  el("btn-play").onclick = () => {
    playing = !playing;
    el("btn-play").textContent = playing ? "⏸ Pause" : "▶ Play Dynamics";
    el("btn-play").classList.toggle("on", playing);
  };
  const bindTog = (id, getter, setter) => {
    el(id).onclick = () => { setter(!getter()); el(id).classList.toggle("on", getter()); render(); };
  };
  bindTog("tog-waters", () => showWaters, v => { showWaters = v; });
  bindTog("tog-hbonds", () => showHbonds, v => { showHbonds = v; });
  bindTog("tog-backbone", () => showBackbone, v => { showBackbone = v; });
  bindTog("tog-labels", () => showLabels, v => { showLabels = v; });
  bindTog("tog-spin", () => spinning, v => { spinning = v; });
  el("btn-reset").onclick = () => { rotX = 0.35; rotY = -0.55; zoom = 1.0; panX = 0; panY = 0; render(); };
  el("btn-shot").onclick = () => {
    render();
    const out = document.createElement("canvas");
    out.width = glCanvas.width; out.height = glCanvas.height;
    const c = out.getContext("2d");
    c.drawImage(glCanvas, 0, 0);
    c.drawImage(ovCanvas, 0, 0);
    const a = document.createElement("a");
    a.download = `${activeLead.id}_${activeStructKey}_3d.png`;
    a.href = out.toDataURL("image/png");
    a.click();
  };
  el("tabs").querySelectorAll("button").forEach(btn => {
    btn.onclick = () => {
      activeTab = btn.dataset.tab;
      el("tabs").querySelectorAll("button").forEach(b => b.classList.toggle("active", b === btn));
      renderInspector();
    };
  });

  // Animation loop
  let lastFrameTick = 0;
  function tick(ts) {
    let dirty = false;
    if (spinning) { rotY += 0.008; dirty = true; }
    if (playing && decodedFramesLig && ts - lastFrameTick > 110) {
      lastFrameTick = ts;
      frameIdx = (frameIdx + 1) % decodedFramesLig.length;
      el("frame-slider").value = String(frameIdx);
      el("frame-label").textContent = `Frame ${frameIdx} / ${decodedFramesLig.length - 1}`;
      dirty = true;
    }
    if (dirty) render();
    requestAnimationFrame(tick);
  }

  window.addEventListener("resize", () => { resize(); render(); });
  populatePanels();
  resize();
  selectLead(activeLead);
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build_3d_station() -> dict[str, Any]:
    """Assemble the standalone offline WebGL2 + Canvas 2D station HTML into site/public/."""
    payload_path = MOLECULES_DIR / "station_payload.json"
    payload_text = payload_path.read_text(encoding="utf-8")
    # Safely escape </script> if present anywhere in JSON strings
    safe_json = payload_text.replace("</", "<\\/")
    html = STATION_TEMPLATE.replace("__STATION_JSON__", safe_json)

    station_dir = SITE_MOLECULES_DIR / "station"
    station_dir.mkdir(parents=True, exist_ok=True)
    out_path = station_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")

    # Also copy standalone offline download file to downloads/
    dl_path = SITE_DOWNLOADS_DIR / "cancerplebs_prostate_3d_station.html"
    dl_path.write_text(html, encoding="utf-8")

    # Clean up legacy flat station.html if present (avoids Cloudflare Pages 308 pretty-URL collision)
    legacy = SITE_MOLECULES_DIR / "station.html"
    if legacy.exists():
        legacy.unlink()

    size_kb = round(out_path.stat().st_size / 1024.0, 1)
    return {"station_html": str(out_path), "download_html": str(dl_path), "size_kb": size_kb}
