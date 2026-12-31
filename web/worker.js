import init, { Detector } from "./road_model.js";

let detector;
onmessage = async ({ data: { id, src, mask } }) => {
  try {
    if (!detector) {
      await init();
      detector = new Detector();
    }
    const response = await fetch(src);
    if (!response.ok) throw Error("Missing frame");
    const jpeg = new Uint8Array(await response.arrayBuffer());
    const start = performance.now();
    const result = mask
      ? { pixels: detector.segment(jpeg), palette: JSON.parse(detector.palette()) }
      : JSON.parse(detector.detect(jpeg));
    postMessage(
      { id, mask, result, ms: Math.round(performance.now() - start) },
      mask ? [result.pixels.buffer] : [],
    );
  } catch (error) {
    console.error(error);
    postMessage({ id, mask, error: true });
  }
};
