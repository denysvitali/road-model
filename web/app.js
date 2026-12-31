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
const cache = new Map();
let index,
  worker,
  running = false,
  mode = "detections";
const file = (id) => "./frames/" + id + ".jpg";
const title = (kind) => {
  const name = (kind || "Unclassified")
    .replace("maxspeed:", "Speed limit ")
    .replaceAll("_", " ")
    .replace(":", " · ");
  return name[0].toUpperCase() + name.slice(1);
};

function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("results").replaceChildren();
  $("legend").replaceChildren();
  $("count").textContent = "–";
  $("percent").textContent = $("level").value + "%";
  const entry = cache.get(frames[index][0]);
  if (!entry) return;
  const { markings, signs } = entry.result;
  for (const [kind, quads] of Object.entries(markings)) {
    const [label, color] = paintKey[kind];
    const key = document.createElement("span");
    key.innerHTML = "<i></i>" + label;
    key.firstChild.style.backgroundColor = color;
    $("legend").append(key);
    if (!$("paint").checked) continue;
    ctx.fillStyle = color + "c0";
    ctx.beginPath();
    for (const [a, b, c, d] of quads) {
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.lineTo(...c);
      ctx.lineTo(...d);
      ctx.closePath();
    }
    ctx.fill();
  }
  if (!$("legend").childElementCount) $("legend").textContent = "No paint detected";
  const visible = signs.filter(([, score]) => score * 100 >= $("level").value);
  $("count").textContent = visible.length;
  if (!visible.length) $("results").textContent = "No signs at this threshold";
  const occupied = visible.map(([box]) => box);
  for (const [[x, y, w, h], score, kind] of visible) {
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
    row.append(crop, label, confidence);
    $("results").append(row);
    if (!$("signs").checked) continue;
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
    entry = cache.get(id);
  draw();
  $("retry").hidden = true;
  $("status").className = entry ? "" : "busy";
  $("status").textContent = entry ? entry.ms + " ms · local" : cache.size ? "Detecting…" : "Loading models…";
  if (entry || running) return;
  if (!worker) {
    worker = new Worker("./worker.js", { type: "module" });
    worker.onerror = fail;
    worker.onmessage = ({ data }) => {
      if (data.error) return fail();
      cache.set(data.id, data);
      running = false;
      refresh();
    };
  }
  running = true;
  worker.postMessage(id);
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
  $("counter").textContent = "FRAME " + String(index + 1).padStart(2, "0") + " / " + frames.length;
  $("name").textContent = name;
  Array.from($("gallery").children).forEach((btn, j) => btn.setAttribute("aria-current", j === index));
  history.replaceState(null, "", "#" + id);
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
$("prev").onclick = () => select(index - 1);
$("next").onclick = () => select(index + 1);
$("source").onload = draw;
$("retry").onclick = refresh;
for (const id of ["level", "signs", "paint"]) $(id).oninput = draw;
document.onkeydown = (e) => {
  if (e.target.type === "range" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "ArrowRight") select(index + 1);
  if (e.key === "ArrowLeft") select(index - 1);
};
function compare() {
  $("divider").hidden = $("wipe").hidden = mode !== "split";
  const cut = mode === "split" ? $("wipe").value : mode === "original" ? 100 : 0;
  $("stage").style.setProperty("--cut", cut + "%");
}
$("wipe").oninput = compare;
const buttons = document.querySelectorAll("[data-mode]");
for (const button of buttons)
  button.onclick = () => {
    mode = button.dataset.mode;
    buttons.forEach((b) => b.setAttribute("aria-pressed", b === button));
    compare();
  };
select(
  Math.max(
    0,
    frames.findIndex(([id]) => "#" + id === location.hash),
  ),
);
