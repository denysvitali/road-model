// Model output is a plane of class IDs. The reference is a separate image
// that is only requested for a user-initiated comparison.
const $ = (id) => document.getElementById(id);
const heldOut = new Set([514326, 541325, 2218736]);
let current;

function zoom(on, x = 0.5, y = 0.5) {
  const origin = (f) => Math.min(100, Math.max(0, 150 * f - 25));
  for (const layer of [$("source"), $("overlay")]) {
    layer.style.transformOrigin = origin(x) + "% " + origin(y) + "%";
    layer.style.transform = on ? "scale(3)" : "";
  }
  $("zoom").setAttribute("aria-pressed", on);
  $("zoom").textContent = on ? "Reset zoom" : "Zoom 3×";
}
$("zoom").onclick = () => zoom($("zoom").getAttribute("aria-pressed") === "false");

function opacity() {
  $("opacityValue").value = $("opacity").value + "%";
  $("overlay").style.opacity = $("opacity").value / 100;
}
$("opacity").oninput = opacity;

export function maskControls(active, id) {
  $("maskTools").hidden = $("maskPanel").hidden = !active;
  $("scenePanel").hidden = active;
  $("referenceLabel").hidden = id !== 155437;
  if (id !== 155437) $("manual").checked = false;
  const manual = active && $("manual").checked;
  const split = manual || (active && $("photoMask").checked);
  if (!active) {
    $("saveMask").onclick =
      $("overlay").onclick =
      $("overlay").onpointermove =
      $("overlay").onpointerdown =
        null;
    $("maskClasses").replaceChildren();
  }
  if (split || !active || id !== current) zoom(false);
  current = id;
  $("zoom").hidden = split;
  $("overlay").style.cursor = active && !split ? "crosshair" : "";
  $("reference").hidden = !manual;
  if (manual && !$("reference").src) $("reference").src = "./155437.svg";
  $("opacityLabel").hidden = split;
  $("splitName").textContent =
    typeof id !== "number" ? "Local frame" : heldOut.has(id) ? "Held out" : "Training example";
  if (active && !split) opacity();
  else $("overlay").style.opacity = 1;
  return split;
}

function download(image, id) {
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  canvas.getContext("2d").putImageData(image, 0, 0);
  canvas.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = typeof id === "number" ? "mask-" + id + ".png" : "mask.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
}

export function displayMask(ctx, entry) {
  const list = $("maskClasses");
  list.replaceChildren();
  $("pixel").value = "";
  $("saveMask").disabled = $("manual").disabled = $("photoMask").disabled = $("zoom").disabled = !entry;
  $("saveMask").onclick =
    $("overlay").onclick =
    $("overlay").onpointermove =
    $("overlay").onpointerdown =
      null;
  if (!entry) return;
  const { pixels, palette } = entry.result;
  const counts = new Uint32Array(palette.length);
  const image = ctx.createImageData(ctx.canvas.width, ctx.canvas.height);
  for (let i = 0; i < pixels.length; i++) {
    const id = pixels[i];
    counts[id]++;
    const rgb = palette[id][1];
    image.data[4 * i] = rgb >> 16;
    image.data[4 * i + 1] = (rgb >> 8) & 255;
    image.data[4 * i + 2] = rgb & 255;
    image.data[4 * i + 3] = 255;
  }
  $("saveMask").onclick = () => download(image, entry.id);
  $("overlay").onclick = ({ offsetX, offsetY }) => {
    zoom(
      $("zoom").getAttribute("aria-pressed") === "false",
      offsetX / ctx.canvas.clientWidth,
      offsetY / ctx.canvas.clientHeight,
    );
  };
  $("overlay").onpointermove = $("overlay").onpointerdown = ({ offsetX, offsetY }) => {
    const x = Math.floor((offsetX * image.width) / ctx.canvas.clientWidth);
    const y = Math.floor((offsetY * image.height) / ctx.canvas.clientHeight);
    const id = pixels[y * image.width + x];
    if (id !== undefined) $("pixel").value = palette[id][0];
  };

  let selected;
  function show(id) {
    selected = id === selected ? undefined : id;
    for (const button of list.children)
      button.setAttribute("aria-pressed", Number(button.dataset.id) === selected);
    if (selected === undefined) return ctx.putImageData(image, 0, 0);
    const filtered = new ImageData(image.data.slice(), image.width);
    // The reference underneath must never show through on the prediction side.
    const fill = $("manual").checked ? [18, 24, 29, 255] : [0, 0, 0, 0];
    for (let i = 0; i < pixels.length; i++) {
      if (pixels[i] !== selected) filtered.data.set(fill, i * 4);
    }
    ctx.putImageData(filtered, 0, 0);
  }
  for (const [id, [name, rgb]] of palette.entries()) {
    if (!counts[id]) continue;
    const button = document.createElement("button");
    const dot = document.createElement("i");
    dot.style.background = "#" + rgb.toString(16).padStart(6, "0");
    const share = document.createElement("span");
    const percent = (100 * counts[id]) / pixels.length;
    share.textContent = percent < 0.1 ? "<0.1%" : percent.toFixed(1) + "%";
    button.append(dot, name, share);
    button.dataset.id = id;
    button.onclick = () => show(id);
    list.append(button);
  }
  show();
}
