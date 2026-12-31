import init, { Detector } from "./road_model.js";

let detector;
let hasContext = false;
onmessage = async ({ data: { id, src, job, labels } }) => {
  const mask = job === "mask";
  try {
    if (!detector) {
      await init();
      detector = new Detector();
    }
    if (mask && !hasContext) {
      postMessage({ id, job, progress: "Loading 25 MB…" });
      const weights = await fetch("./dino.safetensors");
      if (!weights.ok) throw Error("Missing segmentation weights");
      detector.load_context(new Uint8Array(await weights.arrayBuffer()));
      hasContext = true;
    }
    const response = await fetch(src);
    if (!response.ok) throw Error("Missing frame");
    const jpeg = new Uint8Array(await response.arrayBuffer());
    if (mask) postMessage({ id, job, progress: "Segmenting…" });
    const start = performance.now();
    const result = mask
      ? { pixels: detector.segment(jpeg), palette: JSON.parse(detector.palette()) }
      : JSON.parse(detector.detect(jpeg, labels || new Uint8Array()));
    postMessage(
      { id, job, result, ms: Math.round(performance.now() - start) },
      mask ? [result.pixels.buffer] : [],
    );
  } catch (error) {
    console.error(error);
    postMessage({ id, job, error: true });
  }
};
