export const num = (v: any, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d);
export const signed = (v: any, d = 1) =>
  v === null || v === undefined || Number.isNaN(v)
    ? "–"
    : (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(d);
export const pct = (v: any, d = 0) => (v === null || v === undefined ? "–" : (v * 100).toFixed(d) + "%");
export const ABBR: Record<string, string> = { SOFT: "S", MEDIUM: "M", HARD: "H", INTERMEDIATE: "I", WET: "W" };
export const COMPOUNDS = ["SOFT", "MEDIUM", "HARD"] as const;
export const title = (s: string) => s.charAt(0) + s.slice(1).toLowerCase();

export function label(stints: (string | number)[][], ages: number[]): string {
  return stints.map((s, i) => ABBR[s[0] as string] + (ages[i] ? `(${ages[i]})` : "")).join("-");
}

/** seeded RNG (mulberry32) for reproducible field assignments */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function quantile(v: number[], q: number): number {
  const s = v.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const p = q * (s.length - 1);
  const lo = Math.floor(p),
    hi = Math.ceil(p);
  return s[lo] + (s[hi] - s[lo]) * (p - lo);
}

export const median = (v: number[]) => quantile(v, 0.5);
export const mean = (v: number[]) => {
  const f = v.filter((x) => Number.isFinite(x));
  return f.length ? f.reduce((a, b) => a + b, 0) / f.length : NaN;
};

/** stints as [compound, laps] → [compound, first, last] */
export function bounds(st: [string, number][]): [string, number, number][] {
  let s = 1;
  return st.map(([c, n]) => {
    const out: [string, number, number] = [c, s, s + n - 1];
    s += n;
    return out;
  });
}
