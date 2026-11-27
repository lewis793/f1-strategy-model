import { useEffect, useState } from "react";

type S = "loading" | "ready" | "busy";
let state: S = "loading";
let inflight = 0;
const subs = new Set<(s: S) => void>();

export const engineState = {
  set(s: S) {
    state = s;
    subs.forEach((f) => f(state));
  },
  begin() {
    inflight++;
    this.set("busy");
  },
  end(ms?: number) {
    inflight = Math.max(0, inflight - 1);
    if (!inflight) this.set("ready");
    if (ms !== undefined) window.dispatchEvent(new CustomEvent("engine-ms", { detail: ms }));
  },
};

export function useEngineState(): S {
  const [s, setS] = useState<S>(state);
  useEffect(() => {
    subs.add(setS);
    return () => {
      subs.delete(setS);
    };
  }, []);
  return s;
}
