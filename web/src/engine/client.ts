// Promise API to the engine worker. A newer call in the same "lane" (e.g. the planner)
// supersedes older ones, so dragging a slider never shows stale results.
import { binURL } from "../lib/data";

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: any) => void }>();
const latest = new Map<string, number>();

function w(): Worker {
  if (!worker) {
    worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (ev) => {
      const { id, result, error, ms } = ev.data;
      const p = pending.get(id);
      if (!p) return;
      pending.delete(id);
      if (error) p.reject(new Error(error));
      else {
        const out = JSON.parse(result);
        if (out && out.error) p.reject(new Error(out.error));
        else p.resolve(Object.assign(out, { _ms: ms }));
      }
    };
  }
  return worker;
}

export class Superseded extends Error {}

/** Run an engine op. `grid` is a data path like "grid/2026-Las_Vegas.bin". */
export function engine(op: string, body: Record<string, any>, grid?: string, lane?: string): Promise<any> {
  const id = ++seq;
  if (lane) latest.set(lane, id);
  return new Promise((resolve, reject) => {
    pending.set(id, {
      resolve: (v) => (lane && latest.get(lane) !== id ? reject(new Superseded()) : resolve(v)),
      reject: (e) => (lane && latest.get(lane) !== id ? reject(new Superseded()) : reject(e)),
    });
    w().postMessage({ id, input: JSON.stringify({ op, ...body }), gridUrl: grid ? binURL(grid) : undefined });
  });
}

/** Start the worker + WASM (and optionally fetch a grid) ahead of time. */
export function warm(grid?: string): void {
  const id = ++seq;
  pending.set(id, { resolve: () => undefined, reject: () => undefined });
  w().postMessage({ id, warm: true, gridUrl: grid ? binURL(grid) : undefined });
}

/** The engine's race input, built exactly like f1strat.core.web_race on the Python side. */
export function webRace(
  meta: any,
  o: {
    temp: number;
    pit_loss: number;
    inventory: Record<string, number[]> | null;
    sc: any;
    sc_scale?: number;
    use_sc?: boolean;
    max_stops?: number;
    correction?: any;
    rows?: number;
  },
) {
  return {
    total: meta.total,
    pit_loss: o.pit_loss,
    min_stops: meta.min_stops,
    max_stops: o.max_stops ?? 3,
    min_stint: 5,
    limits: meta.limits,
    grids: meta.grids,
    inventory: o.inventory,
    start_tyre_age: 0,
    fuel_start_kg: meta.fuel_start_kg,
    fuel_effect: meta.fuel_effect,
    temp_x: (o.temp - 35) / 10,
    correction: o.correction ?? null,
    sc: o.sc,
    sc_scale: o.sc_scale ?? 1,
    use_sc: (o.use_sc ?? true) && !!o.sc,
    rows: o.rows ?? 30,
  };
}

/** Sum tyre corrections {off: {compound: s}, slope: {compound: s per 10 laps}} (team + race, ...). */
export function mergeCorr(...cs: any[]): any | null {
  const out: any = { off: {}, slope: {}, prog: {} };
  for (const c of cs) for (const k of ["off", "slope", "prog"]) for (const [comp, v] of Object.entries<number>(c?.[k] ?? {}))
    out[k][comp] = (out[k][comp] ?? 0) + v;
  return Object.keys(out.off).length || Object.keys(out.slope).length || Object.keys(out.prog).length ? out : null;
}
