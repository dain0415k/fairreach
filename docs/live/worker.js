// Runs FairReach inside Pyodide (Python compiled to WebAssembly). Nothing leaves the browser.
importScripts("https://cdn.jsdelivr.net/pyodide/v0.27.7/full/pyodide.js");

let web = null;
const ready = (async () => {
  const py = await loadPyodide();
  const buf = await (await fetch("fairreach.zip")).arrayBuffer();
  py.unpackArchive(new Uint8Array(buf), "zip");
  web = py.pyimport("fairreach.web");
  postMessage({ type: "ready", data: JSON.parse(web.init_json(40, "moonboard")) });
})().catch((e) => postMessage({ type: "error", message: String(e) }));

onmessage = async (msg) => {
  await ready;
  const { kind, id, problem, n, wall, height, ape } = msg.data;
  const emit = (s) => postMessage({ type: "event", id, event: JSON.parse(s) });
  try {
    let out;
    if (kind === "wall") out = web.init_json(40, wall);
    else if (kind === "betas") out = web.betas_json(JSON.stringify(problem), height ?? null, ape ?? null);
    else if (kind === "personal") out = web.personal_json(height, ape);
    else if (kind === "fix") out = web.fix_json(JSON.stringify(problem), emit);
    else if (kind === "catalogue") out = web.catalogue_json(n, emit);
    postMessage({ type: "done", kind, id, data: JSON.parse(out) });
  } catch (e) {
    postMessage({ type: "error", id, message: String(e) });
  }
};
