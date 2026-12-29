// Menjalankan pendeteksi AI di browser pengunjung. Gambar tidak pernah dikirim ke server.
let base;
const sess = {};
onmessage = async ({ data: m }) => {
  try {
    if (m.base) {
      base = m.base; importScripts(base + "vendor/ort/ort.wasm.min.js");
      ort.env.wasm.wasmPaths = base + "vendor/ort/"; ort.env.wasm.numThreads = 1; return;
    }
    sess[m.k] ??= await ort.InferenceSession.create(`${base}detector/${m.k}.onnx?v=3`, { executionProviders: ["wasm"] });
    postMessage({ id: m.id, ready: m.k });
    let sum = 0;
    for (const v of m.views) {
      const r = await sess[m.k].run({ x: new ort.Tensor("float32", v, [1, 3, 512, 512]) });
      sum += r.p.data[0]; postMessage({ id: m.id, step: 1 });
    }
    if (m.free) { await sess[m.k].release(); delete sess[m.k]; } // HP: hemat memori
    postMessage({ id: m.id, k: m.k, p: sum / m.views.length });
  } catch (e) { postMessage({ id: m.id, error: String(e && e.message || e) }); }
};
