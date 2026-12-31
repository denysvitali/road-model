import { colors, materials, outline, paintPath, projector, render } from "./world.js";
import { displayMask, maskControls } from "./mask.js";
const frames = [
  [514326, "Zebra crossing"],
  [361876, "Lane split"],
  [1238055, "Motorway exit"],
  [177931, "Wildlife warning"],
  [633282, "Sharp bend"],
  [155437, "Roundabout"],
  [630292, "Speed restriction"],
  [350877, "Bus shelter"],
  [1471960, "Roadworks"],
  [2218736, "Open motorway"],
  [2729611, "Hard shoulder"],
  [541325, "Village road"],
];
const paintKey = {
  lane: ["Lines", "#34eeee"],
  zebra: ["Crossing", "#ff80cd"],
  arrow: ["Arrow", "#ffad45"],
  hatch: ["Hatching", "#ad8aff"],
  stop: ["Stop line", "#ff625e"],
  give_way: ["Give way", "#ffe471"],
  symbol: ["Symbol", "#7b9bff"],
};
const $ = (id) => document.getElementById(id);
const canvas = $("overlay"),
  ctx = canvas.getContext("2d");
const results = { mask: new Map(), edges: new Map(), geometry: new Map() };
const masks = results.mask;
const sceneType = () => ($("useMask").checked ? "geometry" : "edges");
function nextJob(id) {
  if (mode === "mask" || ($("useMask").checked && !masks.has(id))) return "mask";
  return sceneType();
}
let index,
  worker,
  running = false,
  mode = "detections";

const samples = frames.length;
const file = (id) => (typeof id === "number" ? "./frames/" + id + ".jpg" : id);

const title = (kind) => {
  const name = (kind || "Unclassified")
    .replace("maxspeed:", "Speed limit ")
    .replaceAll("_", " ")
    .replace(":", " · ");
  return name[0].toUpperCase() + name.slice(1);
};

function selectedScene({ learned_signs, ...scene }) {
  if ($("learned").checked) {
    scene.signs = learned_signs;
    scene.learned_depth = true;
  }
  return scene;
}

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  canvas.style.background = mode === "world" || mode === "compare" ? "#101519" : "transparent";
  if (mode === "mask") {
    displayMask(ctx, masks.get(frames[index][0]));
    return;
  }
  $("results").replaceChildren();
  $("legend").replaceChildren();
  $("objects").replaceChildren();
  $("materials").replaceChildren();
  $("groundLayer").hidden = true;
  $("save").disabled = true;
  $("count").textContent = "–";
  $("percent").textContent = $("level").value + "%";
  const entry = results[sceneType()].get(frames[index][0]);
  if (!entry) return;
  const { camera, markings, signs, structures, surfaces = {} } = selectedScene(entry.result);
  const project = projector(camera);
  $("save").disabled = false;
  const visible = signs.filter(({ score }) => score * 100 >= $("level").value);
  const world = mode === "world" || mode === "compare";
  const objects = $("roadside").checked ? structures : [];
  if (world) {
    $("groundLayer").hidden = !Object.keys(surfaces).length;
    $("parkingNote").hidden = !$("ground").checked || !surfaces.parking;
    for (const [kind, color] of Object.entries(materials)) {
      if (!surfaces[kind]) continue;
      const key = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.style.backgroundColor = color;
      key.append(swatch, title(kind));
      $("materials").append(key);
    }
    render(
      ctx,
      camera,
      $("ground").checked ? surfaces : {},
      $("paint").checked ? markings : {},
      objects,
      $("signs").checked ? visible : [],
      mode === "world" ? Number($("shift").value) : 0,
      mode === "world" ? Number($("lift").value) : 0,
      draw,
    );
  } else outline(ctx, project, objects);
  for (const [kind, color] of Object.entries(colors)) {
    const items = structures.filter((o) => o.kind === kind);
    if (!items.length) continue;
    const row = document.createElement("div");
    const dot = document.createElement("i");
    dot.style.backgroundColor = color;
    const distance = document.createElement("span");
    const nearest = items.reduce((a, b) => (a.base[1][2] < b.base[1][2] ? a : b));
    distance.textContent = nearest.base[1][2].toFixed(1) + " ± " + nearest.depth_error[1].toFixed(1) + " m";
    const section = entry.result.mask_geometry && ["wall", "curb", "guardrail"].includes(kind);
    row.append(dot, title(kind) + (section ? " section" : "") + " × " + items.length, distance);
    $("objects").append(row);
  }
  if (!structures.length) $("objects").textContent = "No roadside candidates";
  for (const [kind, quads] of Object.entries(markings)) {
    const [label, color] = paintKey[kind];
    const key = document.createElement("span");
    key.innerHTML = "<i></i>" + label;
    key.firstChild.style.backgroundColor = color;
    $("legend").append(key);
    if (world || !$("paint").checked) continue;
    ctx.fillStyle = color + "c0";
    ctx.fill(paintPath(quads, project));
  }
  if (!$("legend").childElementCount) $("legend").textContent = "No paint detected";
  $("count").textContent = visible.length;
  if (!visible.length) $("results").textContent = "No signs at this threshold";
  const occupied = visible.map((s) => s.pixels);
  for (const {
    pixels: [x, y, w, h],
    score,
    kind,
    centre,
    depth_error,
  } of visible) {
    const label = title(kind);
    const row = document.createElement("div");
    row.className = "result";
    const side = Math.max(w, h) * 1.2;
    const crop = document.createElement("canvas");
    crop.width = crop.height = 80;
    if ($("source").complete && $("source").naturalWidth) {
      crop
        .getContext("2d")
        .drawImage($("source"), x + (w - side) / 2, y + (h - side) / 2, side, side, 0, 0, 80, 80);
    }
    const confidence = document.createElement("span");
    confidence.textContent = Math.round(score * 100) + "%";
    const details = document.createElement("div");
    const distance = document.createElement("div");
    distance.className = "range";
    distance.textContent = centre[2].toFixed(1) + " ± " + depth_error.toFixed(1) + " m";
    details.append(label, distance);
    row.append(crop, details, confidence);
    $("results").append(row);
    if (world || !$("signs").checked) continue;
    ctx.strokeStyle = ctx.fillStyle = "#c3fb65";
    ctx.lineWidth = 4;
    ctx.strokeRect(x, y, w, h);
    ctx.font = "bold 21px sans-serif";
    const width = Math.ceil(ctx.measureText(label).width) + 18;
    // Put text beside stacked signs if it would cover another box.
    const anchor = Math.max(0, Math.min(x - 2, canvas.width - width));
    const positions = [
      [anchor, y - 35],
      [anchor, y + h + 2],
      [x + w + 2, y],
      [x - width - 2, y],
    ];
    const free = ([l, t]) =>
      l >= 0 &&
      l + width <= canvas.width &&
      t >= 0 &&
      t + 33 <= canvas.height &&
      !occupied.some(([a, b, c, d]) => l < a + c && l + width > a && t < b + d && t + 33 > b);
    const position = positions.find(free);
    if (!position) continue;
    const [left, top] = position;
    occupied.push([left, top, width, 33]);
    ctx.fillRect(left, top, width, 33);
    ctx.fillStyle = "#101519";
    ctx.fillText(label, left + 9, top + 24);
  }
}

// Keep at most one inference in flight. A quick sequence of clicks skips intermediate frames.
function refresh() {
  const id = frames[index][0],
    job = nextJob(id),
    entry = results[job].get(id);
  draw();
  $("retry").hidden = true;
  $("status").className = entry ? "" : "busy";
  $("status").textContent = entry
    ? entry.ms + (job === "geometry" ? masks.get(id).ms : 0) + " ms · local"
    : !worker
      ? "Loading models…"
      : { mask: "Segmenting…", geometry: "Building scene…", edges: "Detecting…" }[job];
  if (entry || running) return;
  if (!worker) {
    worker = new Worker("./worker.js", { type: "module" });
    worker.onerror = fail;
    worker.onmessage = ({ data }) => {
      const current = data.id === frames[index][0] && data.job === nextJob(data.id);
      if (data.progress) {
        if (current) $("status").textContent = data.progress;
        return;
      }
      if (data.error) {
        if (current) return fail();
        running = false;
        return refresh();
      }
      if (typeof data.id !== "number" && data.id !== frames[samples]?.[0]) {
        running = false;
        return refresh();
      }
      results[data.job].set(data.id, data);
      running = false;
      refresh();
    };
  }
  running = true;
  // Keep the original mask available for display and PNG export.
  const labels = job === "geometry" ? masks.get(id).result.pixels : undefined;
  worker.postMessage({ id, src: file(id), job, labels });
}

function fail() {
  worker?.terminate();
  worker = null;
  running = false;
  $("status").textContent = "Detection failed";
  $("status").className = "";
  $("retry").hidden = false;
}
function select(i) {
  index = (i + frames.length) % frames.length;
  const [id, name] = frames[index];
  $("source").src = file(id);
  $("source").alt = name;
  $("counter").textContent =
    index === samples ? "ON THIS DEVICE" : "FRAME " + String(index + 1).padStart(2, "0") + " / " + samples;
  $("name").textContent = name;
  Array.from($("gallery").children).forEach((btn, j) => btn.setAttribute("aria-current", j === index));
  syncLink();
  compare();
  refresh();
}
frames.forEach(([id, name], i) => {
  const button = document.createElement("button");
  button.innerHTML = '<img alt="" src="' + file(id) + '"><span>' + name + "</span>";
  button.onclick = () => {
    select(i);
    $("stage").scrollIntoView({ block: "center" });
  };
  $("gallery").append(button);
});
$("open").onclick = () => $("jpeg").click();
$("jpeg").onchange = async () => {
  const photo = $("jpeg").files[0];
  if (!photo) return;
  $("jpeg").value = "";
  const url = URL.createObjectURL(photo);
  const preview = new Image();
  preview.src = url;
  try {
    await preview.decode();
    if (photo.type !== "image/jpeg" || preview.naturalWidth !== 1280 || preview.naturalHeight !== 960)
      throw Error();
  } catch {
    URL.revokeObjectURL(url);
    $("message").textContent = "Choose a 1280 × 960 JPEG from the calibrated front camera.";
    return;
  }
  $("message").textContent = "";
  if (frames.length > samples) {
    const [old] = frames.pop();
    for (const cache of Object.values(results)) cache.delete(old);
    URL.revokeObjectURL(old);
  }
  frames.push([url, "Local frame"]);
  select(samples);
};
$("prev").onclick = () => select(index - 1);
$("next").onclick = () => select(index + 1);
$("source").onload = draw;
$("retry").onclick = refresh;
for (const id of ["level", "signs", "paint", "roadside", "ground"]) $(id).oninput = draw;
$("learned").onchange = () => {
  $("depthNote").hidden = !$("learned").checked;
  draw();
};
document.onkeydown = (e) => {
  if (e.target.type === "range" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "ArrowRight") select(index + 1);
  if (e.key === "ArrowLeft") select(index - 1);
};

function syncLink() {
  if (index === samples) {
    history.replaceState(null, "", location.pathname);
    return;
  }
  const geometry = mode !== "mask" && $("useMask").checked;
  const suffix = mode === "detections" && !geometry ? "" : "/" + mode;
  history.replaceState(null, "", "#" + frames[index][0] + suffix + (geometry ? "/mask" : ""));
}
function compare() {
  const pair = mode === "compare" && $("pair").checked;
  const maskSplit = maskControls(mode === "mask", frames[index]?.[0]);
  const split = maskSplit || mode === "split" || (mode === "compare" && !pair);
  $("wipe").setAttribute("aria-label", maskSplit && $("manual").checked
    ? "Drag to reveal the manual segmentation"
    : "Drag to reveal the original frame");
  $("stage").classList.toggle("paired", pair);
  $("divider").hidden = $("wipe").hidden = !split;
  $("viewpoint").hidden = mode !== "world";
  $("comparison").hidden = mode !== "compare";
  $("stage").style.setProperty("--cut", (split ? $("wipe").value : mode === "original" ? 100 : 0) + "%");
  $("overlay").setAttribute(
    "aria-label",
    mode === "mask"
      ? "Predicted segmentation"
      : mode === "world" || mode === "compare"
        ? "Simulated road scene"
        : "Detection overlay",
  );
}
$("wipe").oninput = $("pair").onchange = compare;
$("manual").onchange = $("photoMask").onchange = ({ target }) => {
  if (target.checked) $(target.id === "manual" ? "photoMask" : "manual").checked = false;
  compare();
  draw();
};
function move() {
  for (const id of ["shift", "lift"]) $(id + "Value").textContent = Number($(id).value).toFixed(1) + " m";
  draw();
}
$("shift").oninput = $("lift").oninput = move;
$("reset").onclick = () => {
  $("shift").value = $("lift").value = 0;
  move();
};
$("save").onclick = () => {
  const entry = results[sceneType()].get(frames[index][0]);
  if (!entry) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(selectedScene(entry.result))], { type: "application/json" }));
  a.download = index === samples ? "scene.json" : "scene-" + entry.id + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
const buttons = [...document.querySelectorAll("[data-mode]")];
function setMode(next) {
  mode = next;
  buttons.forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  compare();
  if (index !== undefined) {
    syncLink();
    refresh();
  }
}
for (const b of buttons) b.onclick = () => setMode(b.dataset.mode);
function geometryNote() {
  $("geometryNote").textContent = $("useMask").checked
    ? "Vehicles face along the camera axis. Length is estimated at 2.2 times the visible width. " +
      "Curved barriers use multiple sections."
    : "Reconstruct vehicles, posts and barriers from segmentation. Loads 25 MB on first use.";
}
$("useMask").onchange = () => {
  geometryNote();
  syncLink();
  refresh();
};
$("rebuild").onclick = () => {
  $("useMask").checked = true;
  $("roadside").checked = true;
  geometryNote();
  setMode("compare");
};
const [requested, view, source] = location.hash.slice(1).split("/");
$("useMask").checked = source === "mask";
geometryNote();
if (buttons.some((b) => b.dataset.mode === view)) setMode(view);
select(
  Math.max(
    0,
    frames.findIndex(([id]) => String(id) === requested),
  ),
);
