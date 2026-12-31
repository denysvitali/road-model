// The scene contains geometry only. Neither the camera JPEG nor any of its crops
// goes into the renderer. A lifted camera looks down toward a point 20 m ahead.
export function projector(camera, offset = 0, lift = 0) {
  const {
    centre: [cx, cy],
    height,
    focal,
  } = camera;
  const pitch = Math.atan2(lift, 20);
  const c = Math.cos(pitch),
    s = Math.sin(pitch);
  return ([x, y, z]) => {
    const down = height + lift - y;
    const scale = focal / Math.max(0.1, c * z + s * down);
    return [cx + (x - offset) * scale, cy + (c * down - s * z) * scale];
  };
}

export function paintPath(cells, project) {
  const path = new Path2D();
  for (const [l, f, r, n] of cells) {
    path.moveTo(...project([l, 0, f]));
    path.lineTo(...project([r, 0, f]));
    path.lineTo(...project([r, 0, n]));
    path.lineTo(...project([l, 0, n]));
    path.closePath();
  }
  return path;
}

export const colors = {
  pole: "#67baff",
  bollard: "#ff725b",
  wall: "#e79aff",
  guardrail: "#ffcf61",
  curb: "#66ffac",
  vehicle: "#74a2ff",
};
const up = ([x, y, z], h) => [x, y + h, z];
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

function polygon(ctx, project, vertices, color, stroke) {
  ctx.beginPath();
  ctx.moveTo(...project(vertices[0]));
  for (const point of vertices.slice(1)) ctx.lineTo(...project(point));
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  if (stroke) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
}

export function outline(ctx, project, structures) {
  for (const {
    kind,
    base: [a, b],
    width,
    height,
  } of structures) {
    // Vehicle footprints extend away from the visible face.
    const start = kind === "vehicle" ? b : a;
    const l = [start[0] - width / 2, 0, start[2]],
      r = [b[0] + width / 2, 0, b[2]];
    const color = colors[kind];
    polygon(ctx, project, [l, r, up(r, height), up(l, height)], color + "44", color);
  }
}

// Request the same artwork for every scene, including local photos.
const symbols = fetch("./signs.json")
  .then((r) => r.json())
  .catch(() => ({}));
const textures = new Map();
function signFace(kind, redraw) {
  if (!kind || kind === "direction") return;
  if (!textures.has(kind)) {
    const image = new Image();
    image.onload = redraw;
    symbols.then((art) => {
      const svg = art[kind.replace(":", ".") + ".svg"];
      if (svg) image.src = "data:image/svg+xml;base64," + svg;
    });
    textures.set(kind, image);
  }
  const image = textures.get(kind);
  if (image.naturalWidth) return image;
}

export const materials = {
  road: "#536170",
  sidewalk: "#b5ab97",
  parking: "#637ead",
  verge: "#6c9c5b",
};

export function render(ctx, camera, surfaces, markings, structures, signs, offset, lift, redraw) {
  const project = projector(camera, offset, lift);
  const horizon = project([0, 0, 1e6])[1];
  const gradient = ctx.createLinearGradient(0, 0, 0, Math.max(1, horizon));
  gradient.addColorStop(0, "#537ca7");
  gradient.addColorStop(1, "#dfeaf0");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 1280, 960);
  ctx.fillStyle = "#303a44";
  ctx.fillRect(0, horizon, 1280, 960 - horizon);
  // Every vertex is in the same ground frame as the roadside objects.
  // Unobserved ground, including holes behind occluders, keeps the grid.
  for (const [material, rings] of Object.entries(surfaces)) {
    const path = new Path2D();
    for (const ring of rings) {
      for (const [i, [x, z]] of ring.entries()) {
        const point = project([x, 0, z]);
        if (i === 0) path.moveTo(...point);
        else path.lineTo(...point);
      }
      path.closePath();
    }
    ctx.fillStyle = materials[material];
    ctx.fill(path, "evenodd");
  }
  ctx.beginPath();
  const line = (a, b) => {
    ctx.moveTo(...project(a));
    ctx.lineTo(...project(b));
  };
  for (let x = -56; x <= 56; x += 2) line([x, 0, 1], [x, 0, 140]);
  for (let z = 2; z <= 140; z += 2) line([-56, 0, z], [56, 0, z]);
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#c8e1f231";
  ctx.stroke();
  const haze = ctx.createLinearGradient(0, horizon, 0, horizon + 140);
  haze.addColorStop(0, "#dfeaf0");
  haze.addColorStop(1, "#dfeaf000");
  ctx.fillStyle = haze;
  ctx.fillRect(0, horizon, 1280, 140);
  ctx.fillStyle = "#f9f5df";
  for (const cells of Object.values(markings)) ctx.fill(paintPath(cells, project));

  // Split long solids into short sections for back-to-front drawing.
  const faces = [];
  function face(vertices, color, stroke) {
    const z = vertices.reduce((sum, p) => sum + p[2], 0) / vertices.length;
    faces.push({ z, draw: () => polygon(ctx, project, vertices, color, stroke) });
  }
  function beam(a, b, w, h, palette) {
    const dx = b[0] - a[0],
      dz = b[2] - a[2];
    const k = w / (2 * Math.hypot(dx, dz));
    const side = ([x, y, z], dir) => [x + dir * dz * k, y, z - dir * dx * k];
    const corners = [side(a, 1), side(b, 1), side(b, -1), side(a, -1)];
    const top = corners.map((p) => up(p, h));
    corners.forEach((v, i) => {
      const j = (i + 1) % 4;
      face([v, corners[j], top[j], top[i]], palette[i % 2]);
    });
    face(top, palette[2]);
  }
  const steel = ["#889dac", "#4f667a", "#d7e6ef"];
  const stone = ["#98a3ab", "#64747d", "#d6e0e4"];
  function post([x, , z], width, height, base = 0, palette = steel) {
    beam([x, base, z + width / 2], [x, base, z - width / 2], width, height, palette);
  }
  function shadow([x, , z], w, h) {
    polygon(
      ctx,
      project,
      [
        [x - w, 0, z],
        [x + w, 0, z],
        [x + w + h * 0.54, 0, z + 0.24 * h],
        [x - w + h * 0.54, 0, z + 0.24 * h],
      ],
      "#0a172563",
    );
  }
  for (const {
    kind,
    striped,
    base: [a, b],
    width: w,
    height: h,
  } of structures) {
    if (kind === "vehicle") {
      const body = ["#618acc", "#42659e", "#91b6e8"];
      const tyres = ["#1b2330", "#101721", "#30394a"];
      for (const t of [0.17, 0.83]) {
        const p = mix(a, b, t);
        for (const side of [-1, 1]) {
          const x = p[0] + side * w * 0.43;
          beam([x, 0, p[2] - w * 0.16], [x, 0, p[2] + w * 0.16], w * 0.15, h * 0.3, tyres);
        }
      }
      beam(up(a, h * 0.12), up(b, h * 0.12), w, h * 0.48, body);
      const cabin = (side, t, level) => {
        const [x, , z] = mix(a, b, t);
        return [x + side * w, level * h, z];
      };
      const roof = [];
      for (const side of [-1, 1]) {
        const front = cabin(side * 0.36, 0.3, 1);
        const back = cabin(side * 0.36, 0.81, 1);
        face([cabin(side * 0.47, 0.11, 0.6), front, back, cabin(side * 0.47, 0.98, 0.6)], "#223950");
        if (side < 0) roof.push(front, back);
        else roof.push(back, front);
        const x = b[0] + side * w * 0.36;
        beam([x, h * 0.4, b[2]], [x, h * 0.4, b[2] - 0.02], w * 0.19, h * 0.11, stone);
      }
      face([cabin(-0.47, 0.98, 0.6), roof[1], roof[2], cabin(0.47, 0.98, 0.6)], "#17293c");
      face(roof, body[2]);
      beam(up(b, h * 0.16), up([b[0], 0, b[2] - 0.025], h * 0.16), w * 0.88, h * 0.09, tyres);
      continue;
    }
    if (kind === "pole" || kind === "bollard") {
      shadow(a, w / 2, h);
      if (kind === "pole") post(a, w, h);
      else {
        const finish = striped ? ["#f4593b", "#be3c28", "#ffb29d"] : ["#26323f", "#1f2731", "#475967"];
        post(a, w * 1.6, 0.055, 0, steel);
        post(a, w, h * 0.65, 0, finish);
        post(a, w, h * 0.18, h * 0.65, ["#ffffee", "#d5dcd7", "#ffffff"]);
        post(a, w, h * 0.17, h * 0.83, finish);
      }
      continue;
    }
    const count = Math.ceil(Math.hypot(b[0] - a[0], b[2] - a[2]) / 2);
    for (let i = 0; i < count; i++) {
      const p = mix(a, b, i / count),
        q = mix(a, b, (i + 1) / count);
      if (kind === "guardrail") {
        const depth = Math.min(0.32, h * 0.65);
        post(p, 0.1, h);
        beam(up(p, h - depth), up(q, h - depth), w, depth, steel);
        beam(up(p, h - depth * 0.6), up(q, h - depth * 0.6), w + 0.035, 0.04, stone);
      } else {
        beam(p, q, w, h, stone);
        if (kind === "wall") {
          post(p, w + 0.04, h);
          beam(up(p, h), up(q, h), w + 0.06, 0.055, steel);
        }
      }
    }
  }
  for (const {
    centre: [x, y, z],
    width: w,
    height: h,
    kind,
    plate,
    stack,
  } of signs) {
    // Only the highest visible face in a stack needs an illustrative post.
    const supported = stack !== undefined && signs.some((s) => s.stack === stack && s.centre[1] > y);
    if (!supported && kind !== "direction" && y > h / 2 && y - h / 2 < 4.0) {
      const base = [x, 0, z + 0.07];
      shadow(base, 0.05, y);
      post(base, 0.075, y);
    }
    if (plate) {
      const [px, py, pz] = plate.centre;
      const l = [px - plate.width / 2, py - plate.height / 2, pz];
      const r = [px + plate.width / 2, l[1], pz];
      face([l, r, up(r, plate.height), up(l, plate.height)], "#f3f7fa", "#445566");
    }
    const [l, t] = project([x - w / 2, y + h / 2, z]);
    const [r, b] = project([x + w / 2, y - h / 2, z]);
    const image = signFace(kind, redraw);
    faces.push({
      z,
      draw: () => {
        if (image) ctx.drawImage(image, l, t, r - l, b - t);
        else {
          ctx.fillStyle = kind === "direction" ? "#1c7661" : "#8896a3";
          ctx.fillRect(l, t, r - l, b - t);
          ctx.strokeStyle = "#fcfcff";
          ctx.lineWidth = 2;
          ctx.strokeRect(l, t, r - l, b - t);
        }
      },
    });
  }
  faces.sort((a, b) => b.z - a.z);
  for (const f of faces) f.draw();
}
