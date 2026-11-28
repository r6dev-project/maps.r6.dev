// Maps Online page logic: folder picking, map list, viewer input. Map files are read with the
// browser's File API from the folder the visitor picks; nothing is sent anywhere.
import init, { Viewer } from "./pkg/maps_online.js";
import { TEXT } from "./i18n.js";

const $ = (s) => document.querySelector(s);
let lang = "en";
try { lang = localStorage.getItem("lang") || (navigator.language || "en").slice(0, 2); } catch { /* storage blocked */ }
if (!TEXT[lang]) lang = "en";

function t(key, vars = {}) {
  let s = (TEXT[lang] && TEXT[lang][key]) ?? TEXT.en[key] ?? key;
  for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, v);
  return s;
}

function applyLang() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll("[data-i18n-html]").forEach((el) => { el.innerHTML = t(el.dataset.i18nHtml); });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.placeholder = t(el.dataset.i18nPh); });
  document.querySelectorAll(".lang button").forEach((b) => b.classList.toggle("on", b.dataset.lang === lang));
  if (maps.length) renderLibrary();
  buildSettings();
}
document.querySelectorAll(".lang button").forEach((b) => b.addEventListener("click", () => {
  lang = b.dataset.lang;
  try { localStorage.setItem("lang", lang); } catch { /* storage blocked */ }
  applyLang();
}));

// ---------- WebGPU support ----------
const gpuWarn = $("#gpu-warn");
function warn(msg) { gpuWarn.hidden = false; gpuWarn.textContent = msg; }
if (!("gpu" in navigator)) warn(t("err.webgpu"));

// ---------- folder → map list ----------
/** @type {{dir:string, man:any, files:Map<string,File>, version:string, missing:string[]}[]} */
let maps = [];

$("#pick-folder").addEventListener("change", async (e) => {
  const files = [...e.target.files];
  const byDir = new Map();
  for (const f of files) {
    const p = f.webkitRelativePath || f.name;
    const i = p.lastIndexOf("/");
    const dir = i < 0 ? "" : p.slice(0, i);
    if (!byDir.has(dir)) byDir.set(dir, new Map());
    byDir.get(dir).set(f.name, f);
  }
  const found = [];
  for (const [dir, fm] of byDir) {
    const mj = fm.get("map.json");
    if (!mj) continue;
    try {
      const man = JSON.parse(await mj.text());
      const parent = dir.split("/").slice(-2, -1)[0] || "";
      const version = man.version || (/^Y\d+S\d+$/.test(parent) ? parent : "");
      const missing = (man.parts || []).map((p) => p.file).filter((f) => !fm.has(f));
      found.push({ dir, man, files: fm, version, missing });
    } catch { /* not a map.json of ours */ }
  }
  found.sort((a, b) => (a.man.name || a.man.key).localeCompare(b.man.name || b.man.key) || verOrder(a.version) - verOrder(b.version));
  maps = found;
  $("#library").hidden = false;
  renderLibrary();
  $("#library").scrollIntoView({ behavior: "smooth" });
  e.target.value = "";
});

function verOrder(v) { const m = /^Y(\d+)S(\d+)$/.exec(v || ""); return m ? +m[1] * 10 + +m[2] : 999; }
function fmtBytes(n) { return n > 1e9 ? (n / 1e9).toFixed(2) + " GB" : (n / 1e6).toFixed(0) + " MB"; }
function fmtNum(n) { return new Intl.NumberFormat(lang).format(n); }

function renderLibrary() {
  const sel = $("#ver-filter");
  const cur = sel.value;
  const vers = [...new Set(maps.map((m) => m.version).filter(Boolean))].sort((a, b) => verOrder(a) - verOrder(b));
  sel.innerHTML = `<option value="">${t("lib.all")}</option>` + vers.map((v) => `<option${v === cur ? " selected" : ""}>${v}</option>`).join("");
  const q = $("#search").value.trim().toLowerCase();
  const list = maps.filter((m) => (!sel.value || m.version === sel.value) && (!q || `${m.man.name} ${m.man.key}`.toLowerCase().includes(q)));
  const grid = $("#map-grid");
  if (!maps.length) { grid.innerHTML = `<p class="empty">${t("lib.none")}</p>`; return; }
  grid.innerHTML = "";
  for (const m of list) {
    const b = document.createElement("button");
    b.className = "map" + (m.missing.length ? " bad" : "");
    b.innerHTML = `<span class="ver">${esc(m.version || "—")}</span><h3>${esc(m.man.name || m.man.key)}</h3>
      <dl><dt>${t("lib.tris")}</dt><dd>${fmtNum(m.man.triangles || 0)}</dd>
      <dt>${t("lib.objects")}</dt><dd>${fmtNum(m.man.objects || 0)}</dd>
      <dt>${t("lib.size")}</dt><dd>${fmtBytes(m.man.total_bytes || 0)}</dd>
      ${m.missing.length ? `<dt>${t("lib.missing")}</dt><dd>${m.missing.length}</dd>` : ""}</dl>`;
    b.addEventListener("click", () => openMap(m));
    grid.appendChild(b);
  }
}
$("#ver-filter").addEventListener("change", renderLibrary);
$("#search").addEventListener("input", renderLibrary);
function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

// ---------- viewer ----------
const canvas = $("#gpu");
let viewer = null;
let running = false;
let last = 0;
let rightDown = false;
let rightMoved = 0;

function sizeCanvas() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  if (viewer) viewer.resize(w, h);
}
window.addEventListener("resize", sizeCanvas);

let wasmReady = null;
async function ensureViewer() {
  if (viewer) return viewer;
  if (!("gpu" in navigator)) throw new Error(t("err.webgpu"));
  wasmReady ??= init();
  await wasmReady;
  sizeCanvas();
  viewer = await Viewer.create(canvas);
  if (!viewer.has_bc()) warn(t("err.bc"));
  applySettings();
  return viewer;
}

function setLoad(frac, text) {
  $("#load-bar").style.width = `${Math.round(frac * 100)}%`;
  $("#load-text").textContent = text;
}

async function openMap(m) {
  $("#viewer").hidden = false;
  document.body.style.overflow = "hidden";
  $("#v-name").textContent = m.man.name || m.man.key;
  $("#v-ver").textContent = m.version;
  $("#load-name").textContent = m.man.name || m.man.key;
  $("#v-load").hidden = false;
  $("#v-info").hidden = true;
  setLoad(0, t("load.gpu"));
  try {
    const v = await ensureViewer();
    v.begin_load();
    // scene part first (it lists the textures), then geometry, then textures
    const rank = (f) => (f.startsWith("scene") ? 0 : f.startsWith("geo") ? 1 : 2);
    const parts = [...(m.man.parts || [])].sort((a, b) => rank(a.file) - rank(b.file) || a.file.localeCompare(b.file));
    for (let i = 0; i < parts.length; i++) {
      const f = m.files.get(parts[i].file);
      if (!f) throw new Error(t("err.part", { f: parts[i].file }));
      setLoad(i / (parts.length + 1), t("load.read", { f: parts[i].file, i: i + 1, n: parts.length }));
      const bytes = new Uint8Array(await f.arrayBuffer());
      v.add_part(bytes);
      await new Promise((r) => setTimeout(r, 0)); // let the progress bar paint
    }
    setLoad(parts.length / (parts.length + 1), t("load.build"));
    await new Promise((r) => setTimeout(r, 30));
    const info = JSON.parse(v.finish_load(await m.files.get("map.json").text()));
    if (info.name) $("#v-name").textContent = info.name;
    if (info.missing_textures > 0) console.info(t("err.textures", { n: info.missing_textures }));
    $("#v-load").hidden = true;
    $("#v-hint").hidden = false;
    startLoop();
  } catch (err) {
    setLoad(0, t("err.load", { e: err?.message ?? String(err) }));
  }
}

function closeViewer() {
  if (document.pointerLockElement) document.exitPointerLock();
  running = false;
  if (viewer) viewer.unload();
  $("#viewer").hidden = true;
  document.body.style.overflow = "";
}
$("#v-close").addEventListener("click", closeViewer);
$("#v-home").addEventListener("click", () => viewer?.reset_view());
$("#v-spawn").addEventListener("click", () => viewer?.go_spawn());
$("#v-settings-btn").addEventListener("click", () => {
  const p = $("#v-settings");
  p.hidden = !p.hidden;
  $("#v-settings-btn").classList.toggle("on", !p.hidden);
});

function startLoop() {
  if (running) return;
  running = true;
  last = performance.now();
  let hudT = 0;
  const tick = (now) => {
    if (!running) return;
    const dt = (now - last) / 1000;
    last = now;
    sizeCanvas();
    try { viewer.frame(dt); } catch (e) { console.error(e); }
    hudT += dt;
    if (hudT > 0.25) { hudT = 0; drawHud(); }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function drawHud() {
  const h = JSON.parse(viewer.hud());
  $("#v-hud").innerHTML = `x <b>${h.x.toFixed(1)}</b> &nbsp;y <b>${h.y.toFixed(1)}</b> &nbsp;z <b>${h.z.toFixed(1)}</b>
    &nbsp;·&nbsp; <b>${h.speed.toFixed(1)}</b> ${t("hud.speed")} &nbsp;·&nbsp; <b>${h.fps.toFixed(0)}</b> ${t("hud.fps")}
    &nbsp;·&nbsp; <b>${h.drawn}</b> ${t("hud.draws")} &nbsp;·&nbsp; <b>${(h.tris / 1e6).toFixed(1)}</b> ${t("hud.tris")}`;
}

// noclip: pointer lock while flying
canvas.addEventListener("click", () => { if (viewer && !document.pointerLockElement) canvas.requestPointerLock(); });
document.addEventListener("pointerlockchange", () => {
  const on = document.pointerLockElement === canvas;
  viewer?.set_flying(on);
  $("#v-hint").hidden = on;
  $("#v-cross").hidden = !on;
});
canvas.addEventListener("mousedown", (e) => { if (e.button === 2) { rightDown = true; rightMoved = 0; } });
window.addEventListener("mouseup", (e) => {
  if (e.button !== 2 || !rightDown) return;
  rightDown = false;
  // a right click without dragging: object info at that spot
  if (rightMoved < 4 && viewer && !document.pointerLockElement) {
    const r = canvas.getBoundingClientRect();
    const k = canvas.width / r.width;
    showPick(viewer.pick((e.clientX - r.left) * k, (e.clientY - r.top) * k));
  }
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
window.addEventListener("mousemove", (e) => {
  if (!viewer || $("#viewer").hidden) return;
  if (document.pointerLockElement === canvas) viewer.look(e.movementX, e.movementY, false);
  else if (rightDown) { rightMoved += Math.abs(e.movementX) + Math.abs(e.movementY); viewer.look(e.movementX, e.movementY, true); }
});
canvas.addEventListener("wheel", (e) => { e.preventDefault(); viewer?.wheel(e.deltaY); }, { passive: false });

// keys go to the viewer while it is open (Ctrl is left out: Ctrl+W would close the tab)
const FLY_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyE", "KeyQ", "KeyC", "Space", "ShiftLeft", "ShiftRight", "AltLeft", "AltRight"]);
window.addEventListener("keydown", (e) => {
  if (!viewer || $("#viewer").hidden || e.target.closest?.("input, select")) return;
  if (FLY_KEYS.has(e.code)) { e.preventDefault(); viewer.key(e.code, true); }
  if (e.code === "KeyF" && document.pointerLockElement === canvas) showPick(viewer.pick(-1, -1));
});
window.addEventListener("keyup", (e) => { if (viewer && FLY_KEYS.has(e.code)) { e.preventDefault(); viewer.key(e.code, false); } });
window.addEventListener("blur", () => viewer?.clear_keys());

function showPick(json) {
  const box = $("#v-info");
  box.hidden = false;
  if (!json) { box.innerHTML = `<h3>${t("info.title")}</h3><p>${t("info.none")}</p>`; return; }
  const h = JSON.parse(json);
  const tex = h.textures.map((x) => `<tr><td>${x.slot}</td><td><code>${esc(x.uid)}</code></td><td>${x.w ?? "?"}×${x.h ?? "?"}</td></tr>`).join("");
  box.innerHTML = `<h3>${t("info.title")}</h3>
    <p>${t("info.dist")}: <b>${h.dist.toFixed(1)} m</b></p>
    <p>${t("info.mesh")}: <code>${esc(h.mesh)}</code></p>
    <p>${t("info.mat")}: <code>${esc(h.material)}</code> · ${t("info.opacity")} ${h.opacity?.toFixed(2) ?? "?"}</p>
    ${tex ? `<p>${t("info.tex")}</p><table>${tex}</table>` : ""}`;
}

// ---------- view settings ----------
const SETTINGS = [
  { k: "sun_el", min: -5, max: 89, step: 1, v: 48 },
  { k: "sun_az", min: 0, max: 360, step: 1, v: 38 },
  { k: "sun", min: 0, max: 8, step: 0.1, v: 2.6 },
  { k: "shadows", check: true, v: 1 },
  { k: "ambient", min: 0, max: 3, step: 0.05, v: 0.9 },
  { k: "indoor", min: 0, max: 3, step: 0.05, v: 0.75 },
  { k: "cam_light", min: 0, max: 20, step: 0.5, v: 0 },
  { k: "exposure", min: 0.2, max: 4, step: 0.05, v: 1.075 },
  { k: "fog", min: 0, max: 0.02, step: 0.0002, v: 0.0006 },
  { k: "normals", min: 0, max: 2, step: 0.05, v: 1 },
  { k: "detail", min: 0, max: 0.01, step: 0.0005, v: 0.0015 },
  { k: "fov", min: 40, max: 110, step: 1, v: 87 },
  { k: "mouse", min: 0.2, max: 4, step: 0.05, v: 1 },
  { k: "glass", check: true, v: 1 },
  { k: "helpers", check: true, v: 0 },
  { k: "invert", check: true, v: 0 },
  { k: "view_mode", select: 5, v: 0 },
];
const values = Object.fromEntries(SETTINGS.map((s) => [s.k, s.v]));
try { Object.assign(values, JSON.parse(localStorage.getItem("view") || "{}")); } catch { /* storage blocked */ }

function saveSettings() { try { localStorage.setItem("view", JSON.stringify(values)); } catch { /* storage blocked */ } }
function applySettings() { if (viewer) for (const [k, v] of Object.entries(values)) viewer.set_option(k, +v); }

function buildSettings() {
  const list = $("#set-list");
  list.innerHTML = "";
  for (const s of SETTINGS) {
    const row = document.createElement("label");
    row.className = "row" + (s.check ? " check" : "");
    const name = `<span>${t("set." + s.k)}</span>`;
    if (s.check) {
      row.innerHTML = `${name}<input type="checkbox"${values[s.k] ? " checked" : ""}>`;
      row.querySelector("input").addEventListener("change", (e) => { values[s.k] = e.target.checked ? 1 : 0; viewer?.set_option(s.k, values[s.k]); saveSettings(); });
    } else if (s.select) {
      const opts = [...Array(s.select).keys()].map((i) => `<option value="${i}"${+values[s.k] === i ? " selected" : ""}>${t("set.vm" + i)}</option>`).join("");
      row.innerHTML = `${name}<select>${opts}</select>`;
      row.querySelector("select").addEventListener("change", (e) => { values[s.k] = +e.target.value; viewer?.set_option(s.k, values[s.k]); saveSettings(); });
    } else {
      row.innerHTML = `${name}<input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${values[s.k]}"><output>${fmt(values[s.k], s.step)}</output>`;
      const out = row.querySelector("output");
      row.querySelector("input").addEventListener("input", (e) => { values[s.k] = +e.target.value; out.textContent = fmt(values[s.k], s.step); viewer?.set_option(s.k, values[s.k]); saveSettings(); });
    }
    list.appendChild(row);
  }
}
function fmt(v, step) { const d = step < 0.001 ? 4 : step < 0.01 ? 3 : step < 1 ? 2 : 0; return (+v).toFixed(d); }

applyLang();
