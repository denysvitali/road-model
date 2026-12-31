import init, { Detector } from "./road_model.js";

let detector;
onmessage = async ({ data: id }) => {
  try {
    if (!detector) {
      await init();
      detector = new Detector();
    }
    const response = await fetch("./frames/" + id + ".jpg");
    if (!response.ok) throw Error("Missing frame");
    const jpeg = new Uint8Array(await response.arrayBuffer());
    const start = performance.now();
    const result = JSON.parse(detector.detect(jpeg));
    postMessage({ id, result, ms: Math.round(performance.now() - start) });
  } catch (error) {
    console.error(error);
    postMessage({ id, error: true });
  }
};
