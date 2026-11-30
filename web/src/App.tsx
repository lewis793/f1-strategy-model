import { lazy, Suspense, useEffect, useState } from "react";
import { idle, prefetch, slug, useJSON } from "./lib/data";
import { href, useRoute } from "./lib/router";
import { warm } from "./engine/client";
import { engineState, useEngineState } from "./engine/status";
import Planner from "./pages/Planner";

const Replay = lazy(() => import("./pages/Replay"));
const Evaluation = lazy(() => import("./pages/Evaluation"));
const Insights = lazy(() => import("./pages/Insights"));
const ModelPage = lazy(() => import("./pages/Model"));

const PAGES: { id: string; label: string; short?: string; icon: string }[] = [
  { id: "planner", label: "Planner", icon: "M4 3v18M4 4h12l-2 4 2 4H4" },
  { id: "replay", label: "Race replay", short: "Replay", icon: "M3 12a9 9 0 1 0 3-6.7M3 4v5h5" },
  { id: "eval", label: "Evaluation", short: "Results", icon: "M4 20V10M10 20V4M16 20v-7M22 20H2" },
  { id: "insights", label: "Insights", icon: "M3 17l6-6 4 4 8-8M15 7h6v6" },
  { id: "model", label: "Model", icon: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zm0 5a4 4 0 1 0 0 8 4 4 0 0 0 0-8z" },
];

/** What each page needs first: fetched on hover so the click is instant. */
function prefetchPage(id: string, index: any) {
  if (!index) return;
  const last = index.races[index.races.length - 1];
  if (id === "planner") prefetch(`planner/${last.season}-${slug(last.circuit)}.json`);
  if (id === "replay") prefetch(`replay/${last.sk}.json`);
  if (id === "eval") prefetch("eval.json");
  if (id === "insights") prefetch("insights.json");
  if (id === "model") prefetch(`model/${slug("Silverstone")}.json`);
  if (id !== "planner") import(`./pages/${{ replay: "Replay", eval: "Evaluation", insights: "Insights", model: "Model" }[id]}.tsx`);
}

export default function App() {
  const route = useRoute();
  const { data: index } = useJSON<any>("index.json");
  const eng = useEngineState();
  const [ms, setMs] = useState<number | null>(null);
  // Phones: the sidebar becomes a sheet that slides up from a Settings button.
  const [sheet, setSheet] = useState(false);
  const [hasControls, setHasControls] = useState(false);

  useEffect(() => {
    const slot = document.getElementById("side-slot");
    if (!slot) return;
    const check = () => setHasControls(slot.childElementCount > 0);
    check();
    const mo = new MutationObserver(check);
    mo.observe(slot, { childList: true });
    return () => mo.disconnect();
  }, []);

  useEffect(() => setSheet(false), [route.page]);

  useEffect(() => {
    if (!sheet) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setSheet(false); };
    window.addEventListener("keydown", onKey);
    document.documentElement.classList.add("sheet-open");
    return () => { window.removeEventListener("keydown", onKey); document.documentElement.classList.remove("sheet-open"); };
  }, [sheet]);

  useEffect(() => {
    // after first paint: start the engine and warm the other pages' data and code
    idle(() => {
      warm();
      engineState.set("ready");
      if (index) for (const p of PAGES) prefetchPage(p.id, index);
    }, 2500);
  }, [index]);

  useEffect(() => {
    const on = (e: Event) => setMs((e as CustomEvent).detail);
    window.addEventListener("engine-ms", on);
    return () => window.removeEventListener("engine-ms", on);
  }, []);

  const page = route.page;
  return (
    <div className="app">
      <header className="mhead">
        <div className="brand"><i />F1 STRATEGY</div>
        {hasControls && (
          <button type="button" className="btn mhead-btn" aria-expanded={sheet} aria-controls="side" onClick={() => setSheet(true)}>
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
            Settings
          </button>
        )}
      </header>
      <div className={"sheet-veil" + (sheet ? " on" : "")} onClick={() => setSheet(false)} aria-hidden="true" />
      <aside className={"side" + (sheet ? " open" : "")} id="side">
        <div className="sheet-head">
          <b>Settings</b>
          <button type="button" className="btn" onClick={() => setSheet(false)}>Done</button>
        </div>
        <div className="brand"><i />F1 STRATEGY</div>
        <div id="side-slot" className="stack" />
        <div className="side-foot">
          {index && (
            <>
              <b>{index.n_races} RACES · {index.seasons[0]}–{index.seasons[index.seasons.length - 1]}</b><br />
              data to {index.last_race.season} {index.last_race.circuit} ({index.last_race.date})<br />
            </>
          )}
          <span className={"engine-dot " + eng} />engine {eng === "busy" ? "computing" : eng === "ready" ? "ready (rust/wasm)" : "loading"}
          {ms !== null && <> · {ms < 1 ? "<1" : ms.toFixed(0)} ms</>}
        </div>
      </aside>
      <main className="main">
        <nav className="topnav">
          {PAGES.map((p) => (
            <a key={p.id} href={href(p.id)} className={page === p.id ? "on" : ""}
              onMouseEnter={() => prefetchPage(p.id, index)} onFocus={() => prefetchPage(p.id, index)}>
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d={p.icon} /></svg>
              <span className="lbl">{p.label}</span>
              {p.short && <span className="lbl-short">{p.short}</span>}
            </a>
          ))}
          <span className="sp" />
        </nav>
        {!index ? <div className="skeleton" /> : (
          <Suspense fallback={<div className="skeleton" />}>
            <div className="page" key={page}>
              {page === "planner" && <Planner index={index} />}
              {page === "replay" && <Replay index={index} />}
              {page === "eval" && <Evaluation />}
              {page === "insights" && <Insights />}
              {page === "model" && <ModelPage index={index} />}
            </div>
          </Suspense>
        )}
      </main>
    </div>
  );
}
