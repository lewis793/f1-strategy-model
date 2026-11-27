/// <reference lib="webworker" />
// The Rust strategy engine (WebAssembly) in a background thread: the page never freezes while
// it computes. Grids (tyre-delta tables) are fetched here once per race and cached.
import init, { call } from "./pkg/f1core_wasm.js";
import wasmUrl from "./pkg/f1core_wasm_bg.wasm?url";

const ready = init({ module_or_path: wasmUrl });
const grids = new Map<string, Promise<Float64Array>>();

function grid(url: string): Promise<Float64Array> {
  let g = grids.get(url);
  if (!g) {
    g = fetch(url, { cache: "force-cache" })
      .then((r) => {
        if (!r.ok) throw new Error(`grid ${url}: HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then((b) => new Float64Array(b));
    g.catch(() => grids.delete(url));
    grids.set(url, g);
  }
  return g;
}

self.onmessage = async (ev: MessageEvent) => {
  const { id, input, gridUrl, warm } = ev.data as { id: number; input?: string; gridUrl?: string; warm?: boolean };
  try {
    await ready;
    if (warm) {
      if (gridUrl) await grid(gridUrl);
      (self as any).postMessage({ id, result: "{}", ms: 0 });
      return;
    }
    const g = gridUrl ? await grid(gridUrl) : new Float64Array(0);
    const t0 = performance.now();
    const result = call(input!, g);
    (self as any).postMessage({ id, result, ms: performance.now() - t0 });
  } catch (e) {
    (self as any).postMessage({ id, error: String(e) });
  }
};
