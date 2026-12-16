#!/usr/bin/env python3
"""
Web AR face filters with real 3D models (glasses, crowns, hats, masks...).

Run:
    python face_ar_3d.py

Your browser opens at http://localhost:8000 and asks for camera access.

Use your own 3D models (e.g. downloaded from Sketchfab):
  * Download the model in **glTF Binary (.glb)** format.
  * Drop the .glb file onto the browser window, OR
  * Put it in the "models" folder next to this script (it shows up in the
    "Your models" list). Unzipped glTF folders (scene.gltf + textures) also
    work from the models folder.
  * Pick an anchor (eyes / head top / nose / whole face) and fine-tune with
    the sliders. Settings are remembered per model.

Tech: Python only serves the page; tracking runs in the browser with
MediaPipe Face Landmarker (3D head pose) and rendering with Three.js.
Needs an internet connection the first time (libraries load from a CDN).

Options:
    --port 8000          port to use (next free port is picked if busy)
    --host 127.0.0.1     use 0.0.0.0 to open it from a phone on your Wi-Fi
    --cert c.pem --key k.pem   serve over HTTPS (phones only allow the camera
                         on https:// or localhost)
    --no-browser         don't open the browser automatically
    --export site        write a static website into the folder "site" (for hosting)

Hosting for a client (their phone needs an https:// link for the camera):
  1. Run locally, load your model, fit it, click "Save fit for everyone".
  2. python face_ar_3d.py --export site
  3. Upload the "site" folder to any static HTTPS host, e.g. drag it onto
     https://app.netlify.com/drop
  4. Send the link. Extras: ?model=glasses.glb opens a model straight away,
     ?effects=crown,ears (or none) picks the built-in effects.
"""

import argparse
import json
import shutil
import socket
import ssl
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_EXTS = {".glb", ".gltf"}
FITS_FILE = MODELS_DIR / "fits.json"


def load_fits() -> dict:
    try:
        return json.loads(FITS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def models_index(editable: bool) -> dict:
    models = sorted(
        p.relative_to(MODELS_DIR).as_posix()
        for p in MODELS_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in MODEL_EXTS
    )
    return {"models": models, "fits": load_fits(), "editable": editable}


def export_site(out_dir: Path):
    """Write a static website (index.html + models/) ready for any HTTPS host."""
    out_dir = out_dir.resolve()
    if out_dir == MODELS_DIR or MODELS_DIR in out_dir.parents:
        raise SystemExit("Choose an export folder outside the models folder.")
    models_out = out_dir / "models"
    models_out.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(HTML, encoding="utf-8")
    if MODELS_DIR.exists():
        for p in MODELS_DIR.rglob("*"):
            if p.is_file() and p.name not in ("README.txt", "index.json"):
                dest = models_out / p.relative_to(MODELS_DIR)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
    (models_out / "index.json").write_text(json.dumps(models_index(editable=False), indent=2), encoding="utf-8")
    print(f"Static site written to: {out_dir}")
    print("Upload that folder to any HTTPS host (Netlify Drop, GitHub Pages, Cloudflare Pages, Vercel...).")

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Face AR 3D</title>
<style>
  :root { --bg:#0b0b12; --panel:#15151f; --line:#2a2a3a; --text:#ececf4; --muted:#9a9ab0; --accent:#8b5cf6; --accent2:#22d3ee; }
  * { box-sizing: border-box; }
  html, body { margin:0; height:100%; background:var(--bg); color:var(--text);
    font: 14px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  body { display:flex; overflow:hidden; }
  #main { flex:1; position:relative; display:flex; align-items:center; justify-content:center; min-width:0; }
  #stage { position:relative; overflow:hidden; border-radius:14px; background:#000; box-shadow:0 10px 40px #0008; }
  #stage video, #stage canvas { position:absolute; inset:0; width:100%; height:100%; transform:scaleX(-1); }
  #stage video { object-fit:cover; }
  #status { position:absolute; left:50%; top:50%; transform:translate(-50%,-50%); padding:12px 18px;
    background:#000a; border:1px solid var(--line); border-radius:10px; text-align:center; max-width:80%; pointer-events:none; }
  #status:empty { display:none; }
  #fps { position:absolute; left:10px; top:10px; font:12px ui-monospace, monospace; color:#fff9; background:#0006; padding:2px 6px; border-radius:6px; }
  #drop { position:absolute; inset:0; display:none; align-items:center; justify-content:center; font-size:20px;
    background:#8b5cf633; border:3px dashed var(--accent); border-radius:14px; }
  body.dragging #drop { display:flex; }
  #panel { width:300px; flex:none; background:var(--panel); border-left:1px solid var(--line); overflow-y:auto; padding:16px; }
  h1 { font-size:18px; margin:0 0 2px; } h1 span { color:var(--accent); }
  .sub { color:var(--muted); font-size:12px; margin-bottom:14px; }
  h2 { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin:18px 0 8px; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { border:1px solid var(--line); background:#1d1d2a; color:var(--text); padding:7px 11px; border-radius:999px; cursor:pointer; font:inherit; }
  .chip.on { background:var(--accent); border-color:var(--accent); }
  select, button.btn { width:100%; padding:8px 10px; border-radius:8px; border:1px solid var(--line); background:#1d1d2a; color:var(--text); font:inherit; }
  button.btn { cursor:pointer; margin-top:8px; }
  button.primary { background:linear-gradient(90deg,var(--accent),var(--accent2)); border:none; font-weight:600; }
  .row { display:grid; grid-template-columns:62px 1fr 46px; align-items:center; gap:6px; margin:6px 0; font-size:12px; color:var(--muted); }
  .row input { width:100%; accent-color:var(--accent); }
  .row output { text-align:right; font-variant-numeric:tabular-nums; }
  .hint { color:var(--muted); font-size:12px; margin-top:6px; }
  .hint code { color:var(--text); }
  #customBox[hidden] { display:none; }
  label.check { display:flex; gap:8px; align-items:center; margin-top:8px; color:var(--muted); font-size:13px; cursor:pointer; }
  @media (max-width: 760px) {
    body { flex-direction:column; }
    #panel { width:auto; height:42vh; border-left:none; border-top:1px solid var(--line); }
  }
</style>
<script type="importmap">
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
} }
</script>
</head>
<body>
<div id="main">
  <div id="stage">
    <video id="video" playsinline muted></video>
    <canvas id="gl"></canvas>
    <div id="fps"></div>
    <div id="status">Loading…</div>
    <div id="drop">Drop a .glb model to try it on</div>
  </div>
</div>

<aside id="panel">
  <h1>Face AR <span>3D</span></h1>
  <div class="sub">3D models tracked to your face in real time.</div>

  <h2>Built-in 3D effects</h2>
  <div class="chips" id="builtins"></div>

  <h2>Your 3D models</h2>
  <select id="modelList"><option value="">— none —</option></select>
  <button class="btn" id="pickFile">Open .glb file…</button>
  <input type="file" id="fileInput" accept=".glb,model/gltf-binary" hidden>
  <div class="hint">Download Sketchfab models as <code>glTF Binary (.glb)</code>, then drop the file here or put it in the <code>models</code> folder.</div>

  <div id="customBox" hidden>
    <h2>Fit: <span id="customName"></span></h2>
    <select id="anchor"></select>
    <div id="sliders"></div>
    <button class="btn" id="saveShared" hidden>💾 Save fit for everyone</button>
    <button class="btn" id="resetFit">Reset fit</button>
    <button class="btn" id="removeCustom">Remove model</button>
  </div>

  <h2>Camera filter</h2>
  <select id="filter">
    <option value="none">Normal</option>
    <option value="saturate(1.6) contrast(1.1)">Vivid</option>
    <option value="hue-rotate(160deg) saturate(1.4)">Alien</option>
    <option value="grayscale(1) contrast(1.15)">Black &amp; white</option>
    <option value="sepia(.75) contrast(1.05)">Vintage</option>
    <option value="brightness(.85) contrast(1.25) saturate(.6)">Moody</option>
  </select>

  <h2>Extras</h2>
  <label class="check"><input type="checkbox" id="occlude" checked> Hide model parts behind head</label>
  <label class="check"><input type="checkbox" id="guide"> Show head guide (for fitting)</label>
  <div class="hint">Open your mouth to make the alien lenses glow.</div>

  <button class="btn primary" id="snap">📸 Take photo</button>
</aside>

<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const MP_VERSION = '0.10.14';
const MP_URL = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const FACE_MODEL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const MAX_FACES = 2;

const $ = (s) => document.querySelector(s);
const video = $('#video'), glCanvas = $('#gl'), stage = $('#stage'), statusEl = $('#status');
const setStatus = (t) => { statusEl.textContent = t; };
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};

/* ---------------- Three.js scene ----------------
   MediaPipe gives a 4x4 matrix per face that maps its "canonical face"
   (units = centimetres, origin inside the head, +y up, +z out of the face)
   into camera space. We render with a camera that matches MediaPipe's
   virtual camera (63° vertical FOV) so the 3D models line up with the video. */
const renderer = new THREE.WebGLRenderer({ canvas: glCanvas, alpha: true, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.add(new THREE.HemisphereLight(0xffffff, 0x404060, 1.0));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.6);
keyLight.position.set(20, 60, 100);
scene.add(keyLight);
const camera = new THREE.PerspectiveCamera(63, 4 / 3, 1, 10000);

/* ---------- materials & helpers ---------- */
const M = {
  chrome: () => new THREE.MeshStandardMaterial({ color: 0xe6e6f0, metalness: 1, roughness: 0.12 }),
  gold: () => new THREE.MeshStandardMaterial({ color: 0xffc23d, metalness: 1, roughness: 0.22 }),
  gloss: (c, e = 0x000000) => new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.1, emissive: e }),
};
function bar(a, b, r, mat) {
  const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b);
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(r, r, A.distanceTo(B), 12), mat);
  mesh.position.copy(A).add(B).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
  return mesh;
}
const sphere = (r, mat, p) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 24, 16), mat); m.position.set(...p); return m; };

/* ---------- built-in 3D models (coordinates in canonical-face cm) ---------- */
function buildAlienGlasses() {
  const g = new THREE.Group();
  const chrome = M.chrome();
  const lensMat = new THREE.MeshPhysicalMaterial({
    color: 0x0c0c18, metalness: 0.6, roughness: 0.05, clearcoat: 1,
    iridescence: 1, iridescenceIOR: 2.0, iridescenceThicknessRange: [200, 900],
    emissive: new THREE.Color(0x6a2cff), emissiveIntensity: 0.15, transparent: true, opacity: 0.93,
  });
  // Almond-shaped lens, outer corner lifted (drawn for the right-hand lens, +x = outward).
  const s = new THREE.Shape();
  s.moveTo(-1.7, 0.1);
  s.bezierCurveTo(-1.5, 1.35, 1.0, 1.75, 2.1, 1.0);
  s.bezierCurveTo(2.5, -0.3, 0.6, -1.45, -0.5, -1.2);
  s.bezierCurveTo(-1.3, -1.0, -1.75, -0.55, -1.7, 0.1);
  const lensGeo = new THREE.ExtrudeGeometry(s, { depth: 0.12, bevelEnabled: true, bevelThickness: 0.1, bevelSize: 0.1, bevelSegments: 4, curveSegments: 32 });
  const rimGeo = new THREE.ExtrudeGeometry(s, { depth: 0.2, bevelEnabled: true, bevelThickness: 0.08, bevelSize: 0.32, bevelSegments: 3, curveSegments: 32 });
  const petal = M.gloss(0xff4fd8, 0x330022), centre = M.gloss(0xffe14d, 0x332200);
  const tipGlow = new THREE.MeshStandardMaterial({ color: 0x7dff9a, emissive: 0x3dff6a, emissiveIntensity: 1.2 });

  for (const side of [-1, 1]) {
    const lens = new THREE.Group();
    const rim = new THREE.Mesh(rimGeo, chrome); rim.position.z = -0.14;
    lens.add(rim, new THREE.Mesh(lensGeo, lensMat));
    lens.scale.x = side;                       // mirror for the left lens
    lens.position.set(side * 3.25, 2.75, 5.7);
    lens.rotation.set(0, side * 0.22, side * -0.05); // wrap around the face
    g.add(lens);
    // hinge + temple arm going back over the ear
    g.add(bar([side * 5.4, 3.3, 5.0], [side * 7.55, 3.2, -3.5], 0.15, chrome));
    g.add(bar([side * 7.55, 3.2, -3.5], [side * 7.35, 1.4, -6.0], 0.15, chrome));
    // little flower at the outer corner
    const f = new THREE.Group();
    for (let i = 0; i < 5; i++) {
      const a = (i / 5) * Math.PI * 2;
      f.add(sphere(0.34, petal, [Math.cos(a) * 0.48, Math.sin(a) * 0.48, 0]));
    }
    f.add(sphere(0.3, centre, [0, 0, 0.12]));
    f.position.set(side * 5.15, 4.15, 5.45);
    g.add(f);
    // antenna with a glowing tip
    g.add(bar([side * 0.45, 4.0, 5.8], [side * 1.4, 6.6, 6.1], 0.07, chrome));
    g.add(sphere(0.32, tipGlow, [side * 1.4, 6.6, 6.1]));
  }
  const bridge = new THREE.Mesh(new THREE.TorusGeometry(1.45, 0.13, 12, 32, Math.PI), chrome);
  bridge.position.set(0, 2.9, 5.75);
  g.add(bridge);
  g.userData.lensMat = lensMat;
  return g;
}

function buildCrown() {
  const g = new THREE.Group();
  const gold = M.gold(); gold.side = THREE.DoubleSide;
  g.add(new THREE.Mesh(new THREE.CylinderGeometry(5.6, 5.3, 2.2, 48, 1, true), gold));
  const gems = [0xe0115f, 0x1f6fff, 0x10c070].map((c) => new THREE.MeshPhysicalMaterial({ color: c, roughness: 0.05, clearcoat: 1, emissive: c, emissiveIntensity: 0.15 }));
  const pearl = M.gloss(0xfff8ee);
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2, x = Math.sin(a), z = Math.cos(a);
    const spike = new THREE.Mesh(new THREE.ConeGeometry(0.75, 2.6, 12), gold);
    spike.position.set(x * 5.5, 2.4, z * 5.5);
    g.add(spike, sphere(0.36, pearl, [x * 5.5, 3.8, z * 5.5]), sphere(0.5, gems[i % 3], [x * 5.68, 0, z * 5.68]));
  }
  g.position.set(0, 10.2, -0.8);
  g.rotation.x = -0.18;
  return g;
}



function buildCatEars() {
  const g = new THREE.Group();
  const fur = M.gloss(0xf2efe9), pink = M.gloss(0xff8fb8);
  for (const side of [-1, 1]) {
    const e = new THREE.Group();
    const outer = new THREE.Mesh(new THREE.ConeGeometry(2.0, 3.6, 4), fur);
    const inner = new THREE.Mesh(new THREE.ConeGeometry(1.3, 2.5, 4), pink);
    outer.rotation.y = inner.rotation.y = Math.PI / 4;
    outer.scale.z = 0.35; inner.scale.z = 0.2; inner.position.set(0, -0.3, 0.45);
    e.add(outer, inner);
    e.position.set(side * 4.7, 9.4, 1.0);
    e.rotation.z = -side * 0.32;
    g.add(e);
  }
  return g;
}

function buildClownNose() {
  const g = new THREE.Group();
  g.add(sphere(1.35, M.gloss(0xff1830, 0x200000), [0, -0.9, 8.2]));
  return g;
}

const BUILTINS = {
  glasses: { label: '👽 Alien glasses', build: buildAlienGlasses },
  crown:   { label: '👑 Crown', build: buildCrown },

  ears:    { label: '🐱 Cat ears', build: buildCatEars },
  nose:    { label: '🔴 Clown nose', build: buildClownNose },
};
const active = new Set(store.get('ar.active', ['glasses']));

/* ---------- head occluder: invisible head shape that hides model parts behind your head ---------- */
const occHidden = new THREE.MeshBasicMaterial({ colorWrite: false });
const occGuide = new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: 0.35 });
function makeOccluder() {
  const m = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 28), occHidden);
  m.scale.set(7.3, 10, 8.8);
  m.position.set(0, 0.5, -3.6);
  m.renderOrder = -1;
  return m;
}

/* ---------- one "rig" per tracked face ---------- */
const rigs = [];
for (let i = 0; i < MAX_FACES; i++) {
  const group = new THREE.Group();
  group.matrixAutoUpdate = false;
  group.visible = false;
  const occ = makeOccluder();
  group.add(occ);
  const items = {};
  for (const [k, def] of Object.entries(BUILTINS)) {
    items[k] = def.build();
    items[k].visible = active.has(k);
    group.add(items[k]);
  }
  scene.add(group);
  rigs.push({ group, occ, items, custom: null, has: false, lost: 99,
    pos: new THREE.Vector3(), quat: new THREE.Quaternion(), scl: new THREE.Vector3(1, 1, 1) });
}

/* ---------- custom models (.glb / .gltf) ---------- */
const ANCHORS = {
  eyes: { label: 'Eyes (glasses, goggles)', p: [0, 2.8, 5.6], w: 15.5 },
  head: { label: 'Head top (hats, crowns)', p: [0, 10.5, -0.5], w: 14 },
  face: { label: 'Whole face (masks, helmets)', p: [0, 0.5, 3.0], w: 18 },
  nose: { label: 'Nose', p: [0, -1.0, 8.0], w: 3.5 },
  mouth: { label: 'Mouth (moustache, pipe)', p: [0, -3.4, 6.6], w: 7 },
};
const SLIDERS = [
  ['scale', 'Size', 0.2, 3, 0.01, 1],
  ['x', 'Left/right', -10, 10, 0.1, 0], ['y', 'Up/down', -10, 10, 0.1, 0], ['z', 'Fwd/back', -10, 10, 0.1, 0],
  ['rx', 'Tilt', -180, 180, 1, 0], ['ry', 'Turn', -180, 180, 1, 0], ['rz', 'Roll', -180, 180, 1, 0],
];
let custom = null; // { name, scene, fit:{bbox center/size}, s:{anchor,...} }
const loader = new GLTFLoader();

function guessAnchor(name) {
  const n = name.toLowerCase();
  if (/glass|goggle|visor|spectacle|shade/.test(n)) return 'eyes';
 
  if (/mask|helmet|head/.test(n)) return 'face';
  if (/mustach|moustach|beard|pipe|lip/.test(n)) return 'mouth';
  if (/nose/.test(n)) return 'nose';
  return 'eyes';
}
const defaultFit = (name) => Object.fromEntries([['anchor', guessAnchor(name)], ...SLIDERS.map((s) => [s[0], s[5]])]);

function setCustom(name, root) {
  removeCustom(false);
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z) || 1;
  root.traverse((o) => { if (o.isMesh) { o.frustumCulled = false; } });
  custom = { name, root, center, maxDim, s: store.get('ar.fit.' + name, null) || (shared.fits[name] && { ...shared.fits[name] }) || defaultFit(name) };
  for (const r of rigs) {
    const wrap = new THREE.Group(), inner = new THREE.Group();
    inner.position.copy(center).multiplyScalar(-1);
    inner.add(r === rigs[0] ? root : root.clone(true));
    wrap.add(inner);
    r.group.add(wrap);
    r.custom = wrap;
  }
  $('#customName').textContent = name;
  $('#customBox').hidden = false;
  syncFitUI();
  applyFit();
}
function removeCustom(clearList = true) {
  for (const r of rigs) { if (r.custom) { r.group.remove(r.custom); r.custom = null; } }
  custom = null;
  $('#customBox').hidden = true;
  if (clearList) $('#modelList').value = '';
}
function applyFit() {
  if (!custom) return;
  const s = custom.s, a = ANCHORS[s.anchor] || ANCHORS.eyes;
  const k = (a.w / custom.maxDim) * s.scale, d = THREE.MathUtils.degToRad;
  for (const r of rigs) {
    r.custom.position.set(a.p[0] + s.x, a.p[1] + s.y, a.p[2] + s.z);
    r.custom.rotation.set(d(s.rx), d(s.ry), d(s.rz));
    r.custom.scale.setScalar(k);
  }
  store.set('ar.fit.' + custom.name, s);
}
function loadFromUrl(url, name) {
  setStatus('Loading ' + name + '…');
  loader.load(url, (gltf) => { setCustom(name, gltf.scene); setStatus(''); },
    undefined, (e) => { console.error(e); setStatus('Could not load ' + name); setTimeout(() => setStatus(''), 3000); });
}
async function loadFromFile(file) {
  if (!/\.glb$/i.test(file.name)) { setStatus('Please use a .glb file (glTF Binary).'); setTimeout(() => setStatus(''), 3000); return; }
  setStatus('Loading ' + file.name + '…');
  const buf = await file.arrayBuffer();
  loader.parse(buf, '', (gltf) => { setCustom(file.name, gltf.scene); setStatus(''); },
    (e) => { console.error(e); setStatus('Could not read ' + file.name); });
}

/* ---------------- UI ---------------- */
const chipsEl = $('#builtins');
for (const [k, def] of Object.entries(BUILTINS)) {
  const b = document.createElement('button');
  b.className = 'chip' + (active.has(k) ? ' on' : '');
  b.textContent = def.label;
  b.onclick = () => {
    active.has(k) ? active.delete(k) : active.add(k);
    b.classList.toggle('on', active.has(k));
    for (const r of rigs) r.items[k].visible = active.has(k);
    store.set('ar.active', [...active]);
  };
  chipsEl.appendChild(b);
}
const anchorSel = $('#anchor');
for (const [k, a] of Object.entries(ANCHORS)) anchorSel.add(new Option(a.label, k));
anchorSel.onchange = () => { custom.s.anchor = anchorSel.value; applyFit(); };
const slidersEl = $('#sliders');
for (const [key, label, min, max, step] of SLIDERS) {
  const row = document.createElement('div');
  row.className = 'row';
  row.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}" data-k="${key}"><output></output>`;
  const inp = row.querySelector('input'), out = row.querySelector('output');
  inp.oninput = () => { custom.s[key] = parseFloat(inp.value); out.textContent = inp.value; applyFit(); };
  slidersEl.appendChild(row);
}
function syncFitUI() {
  anchorSel.value = custom.s.anchor;
  slidersEl.querySelectorAll('input').forEach((inp) => { inp.value = custom.s[inp.dataset.k]; inp.nextElementSibling.textContent = inp.value; });
}
$('#resetFit').onclick = () => {
  custom.s = (shared.fits[custom.name] && { ...shared.fits[custom.name] }) || defaultFit(custom.name);
  syncFitUI(); applyFit();
};
$('#saveShared').onclick = async () => {
  try {
    const r = await fetch('models/fits', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: custom.name, fit: custom.s }) });
    if (!r.ok) throw new Error(r.status);
    shared.fits[custom.name] = { ...custom.s };
    setStatus('Saved ✓ Everyone opening this model gets this fit.');
  } catch (e) { setStatus('Could not save: ' + e.message); }
  setTimeout(() => setStatus(''), 2500);
};
$('#removeCustom').onclick = () => removeCustom();
$('#pickFile').onclick = () => $('#fileInput').click();
$('#fileInput').onchange = (e) => { const f = e.target.files[0]; if (f) loadFromFile(f); e.target.value = ''; };
$('#modelList').onchange = (e) => {
  const p = e.target.value; if (!p) { removeCustom(); return; }
  loadFromUrl('models/' + p.split('/').map(encodeURIComponent).join('/'), p);
};
// Shared settings: models/index.json lists the models in the models folder and
// their saved fits (written live by the Python server, or as a file by --export).
const shared = { models: [], fits: {}, editable: false };
const params = new URLSearchParams(location.search);
if (params.has('effects')) {               // e.g. ?effects=glasses,crown  (or ?effects=none)
  const want = params.get('effects').split(',');
  document.querySelectorAll('#builtins .chip').forEach((b, i) => {
    const k = Object.keys(BUILTINS)[i];
    if (want.includes(k) !== active.has(k)) b.click();
  });
}
fetch('models/index.json', { cache: 'no-store' }).then((r) => r.json()).then((data) => {
  Object.assign(shared, data);
  for (const p of shared.models) $('#modelList').add(new Option(p, p));
  $('#saveShared').hidden = !shared.editable;
  const start = params.get('model');      // e.g. ?model=alien_glasses.glb opens that model at once
  if (start && shared.models.includes(start)) { $('#modelList').value = start; $('#modelList').onchange({ target: $('#modelList') }); }
}).catch(() => {});

let dragDepth = 0;
addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; document.body.classList.add('dragging'); });
addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove('dragging'); } });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {
  e.preventDefault(); dragDepth = 0; document.body.classList.remove('dragging');
  const f = e.dataTransfer.files[0]; if (f) loadFromFile(f);
});

const filterSel = $('#filter');
filterSel.value = store.get('ar.filter', 'none');
const applyFilter = () => { video.style.filter = filterSel.value; store.set('ar.filter', filterSel.value); };
filterSel.onchange = applyFilter; applyFilter();
$('#occlude').onchange = (e) => rigs.forEach((r) => { r.occ.visible = e.target.checked || $('#guide').checked; });
$('#guide').onchange = (e) => rigs.forEach((r) => {
  r.occ.material = e.target.checked ? occGuide : occHidden;
  r.occ.visible = e.target.checked || $('#occlude').checked;
});

$('#snap').onclick = () => {
  const w = video.videoWidth, h = video.videoHeight; if (!w) return;
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d');
  g.translate(w, 0); g.scale(-1, 1);
  g.filter = filterSel.value; g.drawImage(video, 0, 0, w, h); g.filter = 'none';
  g.drawImage(glCanvas, 0, 0, w, h);
  c.toBlob((b) => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b); a.download = `face-ar-${Date.now()}.png`; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }, 'image/png');
};

/* ---------------- layout ---------------- */
function layout() {
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  const box = $('#main').getBoundingClientRect();
  const k = Math.min((box.width - 24) / vw, (box.height - 24) / vh);
  stage.style.width = Math.round(vw * k) + 'px';
  stage.style.height = Math.round(vh * k) + 'px';
  renderer.setSize(vw, vh, false);
  camera.aspect = vw / vh;
  camera.updateProjectionMatrix();
}
addEventListener('resize', layout);
layout();

/* ---------------- camera + face tracking ---------------- */
async function startCamera() {
  setStatus('Starting camera…');
  if (!navigator.mediaDevices?.getUserMedia) throw new Error('Camera needs https:// or http://localhost');
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  video.srcObject = stream;
  await new Promise((r) => (video.onloadedmetadata = r));
  await video.play();
  layout();
}

async function createLandmarker() {
  setStatus('Loading face tracking…');
  const { FaceLandmarker, FilesetResolver } = await import(`${MP_URL}/vision_bundle.mjs`);
  const fileset = await FilesetResolver.forVisionTasks(`${MP_URL}/wasm`);
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: FACE_MODEL, delegate },
    runningMode: 'VIDEO', numFaces: MAX_FACES,
    outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
  try { return await FaceLandmarker.createFromOptions(fileset, opts('GPU')); }
  catch (e) { console.warn('GPU delegate failed, using CPU', e); return await FaceLandmarker.createFromOptions(fileset, opts('CPU')); }
}

const tmpM = new THREE.Matrix4(), p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
function readMatrix(m) {
  const d = m.data;
  tmpM.fromArray(d);
  if (Math.abs(d[14]) < Math.abs(d[11])) tmpM.transpose(); // handle row-major data
  return tmpM;
}
function applyPose(rig, m, dt) {
  readMatrix(m).decompose(p, q, s);
  if (!rig.has) { rig.pos.copy(p); rig.quat.copy(q); rig.scl.copy(s); rig.has = true; }
  else {
    const a = 1 - Math.pow(0.0005, dt); // frame-rate independent smoothing
    rig.pos.lerp(p, a); rig.quat.slerp(q, a); rig.scl.lerp(s, a);
  }
  rig.group.matrix.compose(rig.pos, rig.quat, rig.scl);
  rig.group.matrixWorldNeedsUpdate = true;
}
const jawOpen = (bs) => bs?.categories?.find((c) => c.categoryName === 'jawOpen')?.score ?? 0;

let landmarker = null, lastVideoTime = -1, lastT = performance.now(), fpsAcc = 0, fpsN = 0, glow = 0;
function frame(t) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (t - lastT) / 1000); lastT = t;
  if (landmarker && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, t);
    const mats = res.facialTransformationMatrixes || [];
    rigs.forEach((rig, i) => {
      if (mats[i]) {
        applyPose(rig, mats[i], dt); rig.lost = 0; rig.group.visible = true;
        const target = jawOpen(res.faceBlendshapes?.[i]);
        rig.glow = (rig.glow || 0) + (target - (rig.glow || 0)) * 0.3;
        const lm = rig.items.glasses.userData.lensMat;
        lm.emissiveIntensity = 0.15 + rig.glow * 4;
        lm.emissive.setHSL((t / 4000) % 1, 1, 0.5);
      } else if (++rig.lost > 6) { rig.group.visible = false; rig.has = false; }
    });
    if (statusEl.textContent === '' || statusEl.dataset.face) {
      const none = !mats.length;
      statusEl.dataset.face = none ? '1' : '';
      setStatus(none ? 'Look at the camera 🙂' : '');
    }
  }
  renderer.render(scene, camera);
  fpsAcc += dt; fpsN++;
  if (fpsAcc > 0.5) { $('#fps').textContent = Math.round(fpsN / fpsAcc) + ' fps'; fpsAcc = 0; fpsN = 0; }
}
requestAnimationFrame(frame);

(async () => {
  try {
    await startCamera();
    landmarker = await createLandmarker();
    setStatus('');
    statusEl.dataset.face = '1';
  } catch (e) {
    console.error(e);
    const msg = e?.name === 'NotAllowedError' ? 'Camera permission was denied. Allow it in the address bar and reload.'
      : e?.name === 'NotFoundError' ? 'No camera found.'
      : 'Error: ' + (e?.message || e);
    setStatus(msg);
  }
})();

window.__ar = { THREE, scene, camera, rigs, renderer };
</script>
</body>
</html>
"""

MODELS_README = """Put your 3D models here.

* Best format: glTF Binary (.glb) - on Sketchfab choose Download > glTF Binary (.glb)
* Unzipped glTF folders (scene.gltf + scene.bin + textures/) also work.
* Reload the page and pick the model from the "Your models" list.
* Tip: put "glasses", "hat", "crown", "mask" etc. in the file name so the
  right anchor is picked automatically.
"""


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".glb": "model/gltf-binary",
        ".gltf": "model/gltf+json",
        ".bin": "application/octet-stream",
        ".ktx2": "image/ktx2",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(MODELS_DIR), **kwargs)

    def _send(self, body: bytes, ctype: str):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/models/index.json":
            self._send(json.dumps(models_index(editable=True)).encode(), "application/json")
        elif path.startswith("/models/"):
            self.path = self.path[len("/models"):]  # served from the models folder
            super().do_GET()
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.send_error(404)

    def do_POST(self):
        # "Save fit for everyone": stores a model's position/size in models/fits.json
        if urlparse(self.path).path != "/models/fits":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 100_000:
                raise ValueError("too large")
            data = json.loads(self.rfile.read(length))
            name, fit = str(data["name"]), dict(data["fit"])
        except (ValueError, KeyError, TypeError):
            return self.send_error(400)
        fits = load_fits()
        fits[name] = fit
        FITS_FILE.write_text(json.dumps(fits, indent=2), encoding="utf-8")
        self._send(b'{"ok":true}', "application/json")

    def log_message(self, fmt, *args):
        pass  # keep the console quiet


def find_free_port(host: str, start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port found from {start} to {start + 49}")


def main():
    ap = argparse.ArgumentParser(description="Web AR face filters with 3D models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cert", help="TLS certificate (PEM) for HTTPS")
    ap.add_argument("--key", help="TLS private key (PEM) for HTTPS")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--export", metavar="FOLDER", help="write a static website to FOLDER and exit")
    args = ap.parse_args()

    if args.export:
        export_site(Path(args.export))
        return

    MODELS_DIR.mkdir(exist_ok=True)
    readme = MODELS_DIR / "README.txt"
    if not readme.exists():
        readme.write_text(MODELS_README, encoding="utf-8")

    port = find_free_port(args.host, args.port)
    server = ThreadingHTTPServer((args.host, port), Handler)
    scheme = "http"
    if args.cert:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(args.cert, args.key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    shown_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0", "::") else args.host
    url = f"{scheme}://{shown_host}:{port}/"
    print(f"Face AR 3D running at {url}")
    print(f"3D models folder: {MODELS_DIR}")
    if args.host == "0.0.0.0":
        try:
            ip = socket.gethostbyname(socket.gethostname())
            print(f"On your network: {scheme}://{ip}:{port}/  (phones need HTTPS for the camera)")
        except OSError:
            pass
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
