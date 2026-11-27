// React hook around the engine: returns the latest result for the current inputs, keeps the
// previous result on screen while recomputing (no flashing), debounces rapid changes.
import { useEffect, useRef, useState } from "react";
import { engine, Superseded } from "./client";
import { engineState } from "./status";

export function useEngine<T = any>(
  lane: string,
  req: { op: string; body: Record<string, any>; grid?: string } | null,
  debounceMs = 60,
): { data: T | undefined; busy: boolean; error?: string } {
  const [state, setState] = useState<{ data?: T; busy: boolean; error?: string }>({ busy: false });
  const key = req ? JSON.stringify(req) : null;
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (!req) {
      setState({ busy: false });
      return;
    }
    setState((s) => ({ ...s, busy: true, error: undefined }));
    window.clearTimeout(timer.current);
    let live = true;
    timer.current = window.setTimeout(() => {
      engineState.begin();
      engine(req.op, req.body, req.grid, lane)
        .then((d) => {
          engineState.end(d._ms);
          if (live) setState({ data: d, busy: false });
        })
        .catch((e) => {
          engineState.end();
          if (e instanceof Superseded) return;
          if (live) setState((s) => ({ ...s, busy: false, error: String(e.message ?? e) }));
        });
    }, debounceMs);
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, lane]);
  return { data: state.data, busy: state.busy, error: state.error };
}
