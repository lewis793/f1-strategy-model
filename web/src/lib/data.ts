// Data layer: every JSON/binary file is fetched once, cached in memory as a promise, and can be
// prefetched (on hover, on idle) so that by the time you click, the data is already here.
import { useEffect, useState } from "react";

const BASE = "./data/";
const json = new Map<string, Promise<any>>();
const settled = new Map<string, any>();

export function slug(s: string): string {
  return s.replace(/[^A-Za-z0-9]/g, "_");
}

export function getJSON<T = any>(path: string): Promise<T> {
  let p = json.get(path);
  if (!p) {
    p = fetch(BASE + path, { cache: "force-cache" }).then((r) => {
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return r.json();
    });
    p.then((v) => settled.set(path, v)).catch(() => json.delete(path));
    json.set(path, p);
  }
  return p;
}

export function peek<T = any>(path: string): T | undefined {
  return settled.get(path);
}

export function binURL(path: string): string {
  return new URL(BASE + path, document.baseURI).href;
}

/** Fire-and-forget fetch so a later getJSON resolves instantly. */
export function prefetch(path: string): void {
  getJSON(path).catch(() => undefined);
}

export function idle(fn: () => void, timeout = 1500): void {
  const ric = (window as any).requestIdleCallback as ((cb: () => void, o?: any) => void) | undefined;
  if (ric) ric(fn, { timeout });
  else setTimeout(fn, 200);
}

/** React hook: synchronous if the file is already loaded (no flash), else loads it. */
export function useJSON<T = any>(path: string | null): { data: T | undefined; error?: string } {
  const [state, setState] = useState<{ path: string | null; data?: T; error?: string }>(() => ({
    path,
    data: path ? settled.get(path) : undefined,
  }));
  useEffect(() => {
    if (!path) return;
    if (settled.has(path)) {
      setState({ path, data: settled.get(path) });
      return;
    }
    let live = true;
    getJSON<T>(path)
      .then((d) => live && setState({ path, data: d }))
      .catch((e) => live && setState({ path, error: String(e) }));
    return () => {
      live = false;
    };
  }, [path]);
  if (state.path !== path) return { data: path ? settled.get(path) : undefined };
  return { data: state.data, error: state.error };
}
