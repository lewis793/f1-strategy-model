// Data layer: every JSON/binary file is fetched once, cached in memory as a promise, and can be
// prefetched (on hover, on idle) so that by the time you click, the data is already here.
import { useEffect, useState } from "react";

const BASE = "./data/";
const json = new Map<string, Promise<any>>();
const settled = new Map<string, any>();

export function slug(s: string): string {
  return s.replace(/[^A-Za-z0-9]/g, "_");
}

// Cache busting: index.json is always revalidated; every other file is requested as
// "file?v=<index.built>", so it comes straight from the browser cache until the next site
// build and is fetched fresh after it (a plain force-cache would serve stale data forever).
const INDEX = "index.json";

function version(): Promise<string> {
  return getJSON<any>(INDEX).then((ix) => String(ix?.built ?? ""));
}

function fetchJSON(url: string, cache: RequestCache): Promise<any> {
  return fetch(url, { cache }).then((r) => {
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  });
}

export function getJSON<T = any>(path: string): Promise<T> {
  let p = json.get(path);
  if (!p) {
    p = path === INDEX
      ? fetchJSON(BASE + path, "no-cache")
      : version().then((v) => fetchJSON(`${BASE}${path}?v=${encodeURIComponent(v)}`, "force-cache"));
    p.then((v) => settled.set(path, v)).catch(() => json.delete(path));
    json.set(path, p);
  }
  return p;
}

export function peek<T = any>(path: string): T | undefined {
  return settled.get(path);
}

export function binURL(path: string): string {
  const v = settled.get(INDEX)?.built;
  return new URL(BASE + path + (v ? `?v=${encodeURIComponent(v)}` : ""), document.baseURI).href;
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
