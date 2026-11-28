import { useEffect, useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { COMPOUND_COLOR, EC, PALETTE, stintChart } from "../charts/ec";
import { mergeCorr, warm, webRace } from "../engine/client";
import { useEngine } from "../engine/useEngine";
import { prefetch, slug, useJSON } from "../lib/data";
import { COMPOUNDS, num, pct, rng, signed, title } from "../lib/format";
import { setParams, useRoute } from "../lib/router";
import { Card, Field, Metric, MultiSelect, NumberInput, Options, Segmented, Select, SideSlot, Slider, Table, Toggle } from "../ui/controls";

type Sets = Record<string, number[]>;
const SOURCES = ["Driver (weekend)", "Typical front-runner", "Typical midfield", "Unlimited new"] as const;
type Source = (typeof SOURCES)[number];

const sameSets = (a: Sets | null, b: Sets | null) =>
  JSON.stringify(COMPOUNDS.map((c) => [...(a?.[c] ?? [])].sort((x, y) => x - y))) ===
  JSON.stringify(COMPOUNDS.map((c) => [...(b?.[c] ?? [])].sort((x, y) => x - y)));

export default function Planner({ index }: { index: any }) {
  const route = useRoute();
  const last = index.races[index.races.length - 1];
  const circuits: string[] = Object.keys(index.circuits).sort();
  const season = Number(route.params.season ?? last.season);
  const circuit = route.params.circuit && index.circuits[route.params.circuit] ? route.params.circuit : last.circuit;
  const ci = index.circuits[circuit];
  const key = `${season}-${slug(circuit)}`;
  const { data: base, error } = useJSON<any>(`planner/${key}.json`);
  const { data: invs } = useJSON<any[]>(`inv/${key}.json`);

  // ------------------------------------------------------------------ inputs
  const defPit = ci.pit_loss[String(season)] ?? 22;
  const [pit, setPit] = useState(defPit);
  const [temp, setTemp] = useState(ci.temp);
  const [maxStops, setMaxStops] = useState(3);
  const [source, setSource] = useState<Source>("Typical front-runner");
  const [driver, setDriver] = useState<number | null>(null);
  const [sets, setSets] = useState<Sets | null>(index.typical.front);
  const [useSc, setUseSc] = useState(true);
  const [scale, setScale] = useState(1);
  const teamCorr: Record<string, any> = index.team_corr?.[String(season)] ?? {};
  const cars = ["Average car", ...Object.keys(teamCorr).sort()];
  const [car, setCar] = useState("Average car");
  const carOk = cars.includes(car) ? car : "Average car";
  const practice = index.practice_corr?.[key] ?? null;
  const [usePractice, setUsePractice] = useState(false);
  const fpOn = usePractice && !!practice;
  useEffect(() => {
    setPit(defPit);
    setTemp(ci.temp);
    warm(`grid/${key}.bin`); // fetch this race's grid now, so the first what-if is instant
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (source === "Typical front-runner") setSets(index.typical.front);
    else if (source === "Typical midfield") setSets(index.typical.midfield);
    else if (source === "Unlimited new") setSets(null);
    else if (invs?.length) {
      const d = invs.find((x) => x.number === driver) ?? invs[0];
      setDriver(d.number);
      setSets(d.sets);
      const t = Object.keys(teamCorr).find((k) => d.team && (d.team === k || d.team.includes(k) || k.includes(d.team)));
      if (t) setCar(t);
    }
  }, [source, driver, invs, index]);

  const isDefault = !!base && Math.abs(pit - defPit) < 1e-9 && Math.abs(temp - ci.temp) < 1e-9 && maxStops === 3 &&
    useSc && Math.abs(scale - 1) < 1e-9 && sets !== null && sameSets(sets, index.typical.front) && carOk === "Average car" && !fpOn;
  const invOk = sets === null || COMPOUNDS.filter((c) => (sets[c] ?? []).length > 0).length >= 2;
  const race = base?.engine && invOk ? webRace(base.engine, { temp, pit_loss: pit, inventory: sets, max_stops: maxStops,
    sc: index.sc_params[circuit], sc_scale: scale, use_sc: useSc,
    correction: mergeCorr(carOk === "Average car" ? null : teamCorr[carOk], fpOn ? practice : null) }) : null;
  const eng = useEngine<any>("planner", !isDefault && race ? { op: "planner", body: { race }, grid: `grid/${key}.bin` } : null);
  const res = isDefault ? base : eng.data ?? base;
  const busy = !isDefault && eng.busy;
  // model uncertainty: the planner re-run once per bootstrap refit of the tyre model
  const [showUnc, setShowUnc] = useState(false);
  const reps = base?.replicates as any[] | undefined;
  const unc = useEngine<any>("unc", showUnc && race && reps?.length
    ? { op: "uncertainty", body: { race, replicates: reps }, grid: `grid/${key}.bin` } : null, 150);
  const uncLab: Record<string, any> = unc.data?.labels ?? {};

  // ------------------------------------------------------------------ table, filters, compare
  const strategies: any[] = (res?.strategies ?? []).map((s: any) => uncLab[s.label]
    ? { ...s, unc_lo: uncLab[s.label].gap_lo, unc_hi: uncLab[s.label].gap_hi, unc_p: uncLab[s.label].p_best } : s);
  const [fStops, setFStops] = useState<string[]>([]);
  const [fStart, setFStart] = useState<string[]>([]);
  const [fUses, setFUses] = useState<string[]>([]);
  const [rows, setRows] = useState(15);
  const filtered = strategies.filter((s) =>
    (!fStops.length || fStops.includes(String(s.stops))) &&
    (!fStart.length || fStart.includes(title(s.stints[0][0]))) &&
    (!fUses.length || fUses.every((u) => s.stints.some((x: any) => title(x[0]) === u))));
  const [compare, setCompare] = useState<string[]>([]);
  const labels = strategies.map((s) => s.label);
  const pick = compare.filter((l) => labels.includes(l));
  const chosenLabels = pick.length ? pick : filtered.slice(0, 3).map((s) => s.label);
  const chosen = chosenLabels.map((l) => strategies.find((s) => s.label === l)).filter(Boolean);
  const [hl, setHl] = useState<string>("none");
  const highlight = hl !== "none" && chosenLabels.includes(hl) ? hl : null;

  // ------------------------------------------------------------------ chart options
  const kinds = useMemo(() => ["SC", "VSC", "RED"].filter((k) => (res?.scenarios ?? []).some((s: any) => s.kind === k)), [res]);
  const [kind, setKind] = useState("SC");
  const [fuel, setFuel] = useState(true);
  const [ref, setRef] = useState<string | null>(null);
  const [degLap, setDegLap] = useState(5);
  const [cum, setCum] = useState(false);

  const total: number = ci.laps;
  const charts = useMemo(() => {
    if (!res || !chosen.length) return null;
    const color = (i: number) => PALETTE[i % PALETTE.length];
    const stint = stintChart(chosen.map((s: any) => [s.label, s.stints, s.ages]), total);

    let scen: EC | null = null;
    const sc = res.scenarios as any[] | undefined;
    const k = kinds.includes(kind) ? kind : kinds[0];
    if (sc && k && chosen[0].scenario_times) {
      const idx = sc.map((s, i) => (s.kind === k ? i : -1)).filter((i) => i >= 0);
      const x = idx.map((i) => sc[i].start);
      const refv = idx.map((i) => Math.min(...chosen.map((s: any) => s.scenario_times[i])));
      const nm = { SC: "a safety car", VSC: "a VSC", RED: "a red flag" }[k as "SC"];
      scen = new EC({ title: `If ${nm} starts on lap k (team re-plans)`, height: 320, xTitle: `${k} starts on lap`, yTitle: "s behind best", xMin: 1, xMax: total });
      chosen.forEach((s: any, j) => scen!.line(s.label, x, idx.map((i, q) => s.scenario_times[i] - refv[q]), { color: color(j) }));
    }

    const trace = new EC({ title: fuel ? "Predicted lap times (fuel + tyres)" : "Predicted tyre effect per lap", xTitle: "lap", yTitle: fuel ? "s vs empty-tank base" : "tyre effect (s)", xMin: 1, xMax: total });
    chosen.forEach((s: any, j) => {
      const y = s.trace.delta.map((d: number, i: number) => d + (fuel ? s.trace.fuel[i] : 0));
      const laps = y.map((_: any, i: number) => i + 1);
      trace.line(s.label, laps, y, { color: color(j) });
      trace.scatter(s.label, s.pit_laps, s.pit_laps.map((p: number) => y[p - 1]), { color: color(j), symbol: "triangle", size: 10, opacity: 1, labels: s.pit_laps.map((p: number) => `pit after lap ${p}`) });
    });

    const r = ref && chosenLabels.includes(ref) ? ref : chosen[0].label;
    const cumOf = (s: any) => {
      let acc = 0;
      return s.trace.delta.map((d: number, i: number) => (acc += d + (s.pit_laps.includes(i + 1) ? pit : 0)));
    };
    const refCum = cumOf(chosen.find((s: any) => s.label === r));
    const gap = new EC({ title: "Race trace (green race)", xTitle: "lap", yTitle: `s ahead of ${r}`, xMin: 1, xMax: total });
    chosen.forEach((s: any, j) => {
      const c = cumOf(s);
      gap.line(s.label, c.map((_: any, i: number) => i + 1), c.map((v: number, i: number) => -(v - refCum[i])), { color: color(j) });
    });
    gap.hline(0);

    const win = new EC({ title: "One-stop pit window (green race)", xTitle: "pit lap", yTitle: "s vs best pit lap", yMin: 0, yMax: 20, xMin: 1, xMax: total });
    chosen.forEach((s: any, j) => s.window_curve && win.line(s.label, s.window_curve.lap, s.window_curve.s, { color: color(j) }));

    const dl: number[] = res.deg.laps;
    const lap = dl[Math.min(degLap, dl.length - 1)];
    const deg = new EC({ title: `Tyre model at lap ${lap}`, xTitle: "tyre life (laps)", yTitle: "lap-time delta (s), fuel removed", xMin: 1 });
    for (const c of COMPOUNDS) {
      const v = res.deg.curves[c]?.[String(lap)];
      if (v) deg.line(title(c), v.map((_: any, i: number) => i + 1), v, { color: COMPOUND_COLOR[c], width: 2.5 });
    }

    let hz: EC | null = null;
    if (res.hazard && useSc) {
      hz = new EC({ title: "When the first neutralisation starts", xTitle: "lap", yTitle: cum ? "P(first event by lap) %" : "P(first event on lap) %",
        xCats: cum ? undefined : Array.from({ length: total }, (_, i) => String(i + 1)), yScale: false });
      const cols = { SC: "#FFC800", VSC: "#FF8C00", RED: "#E10600" } as Record<string, string>;
      for (const kk of ["SC", "VSC", "RED"]) {
        const p: number[] = res.hazard[kk];
        if (cum) {
          let a = 0;
          hz.line(kk, p.map((_, i) => i + 1), p.map((v) => (a += v)), { color: cols[kk], area: 0.35, width: 1, stack: "p" });
        } else hz.bar(kk, p.map((_, i) => i + 1), p, { color: cols[kk], stack: "p" });
      }
    }
    return { stint, scen, trace, gap, win, deg, hz };
  }, [res, chosenLabels.join("|"), kind, kinds, fuel, ref, degLap, cum, pit, total, useSc]); // eslint-disable-line react-hooks/exhaustive-deps

  const pAny = res?.p_any ?? base?.sc?.p_any;
  const cn = base?.compounds;
  const stopOpts = [...new Set(strategies.map((s) => String(s.stops)))].sort();

  return (
    <>
      <SideSlot>
        <h3>Race</h3>
        <Field label="Season">
          <Select value={season} options={index.seasons.slice().reverse()} onChange={(v) => setParams({ season: v })}
            onHover={(v) => prefetch(`planner/${v}-${slug(circuit)}.json`)} />
        </Field>
        <Field label="Circuit">
          <Select value={circuit} options={circuits} onChange={(v) => setParams({ circuit: v })}
            onHover={(v) => prefetch(`planner/${season}-${slug(v)}.json`)} />
        </Field>
        <div className="flex">
          <Field label="Laps"><NumberInput value={total} onChange={() => undefined} disabled /></Field>
          <Field label="Pit loss (s)" value={Math.abs(pit - defPit) > 1e-9 ? `default ${defPit}` : undefined}>
            <NumberInput value={pit} min={10} max={40} step={0.1} onChange={setPit} />
          </Field>
        </div>
        <Field label="Track temp (°C)" value={num(temp, 0)}><Slider value={temp} min={15} max={60} step={1} onChange={setTemp} /></Field>
        <Field label="Max stops" value={maxStops}><Slider value={maxStops} min={1} max={3} step={1} onChange={setMaxStops} /></Field>
        <Field label="Car (tyre behaviour)">
          <Select value={carOk} options={cars} onChange={setCar} />
        </Field>
        {practice ? (
          <>
            <Toggle on={usePractice} onChange={setUsePractice}>Calibrate wear on this weekend's practice</Toggle>
            {fpOn && (
              <div className="note" style={{ margin: 0 }}>
                {practice.runs} long runs: wear {COMPOUNDS.filter((c) => practice.slope[c] !== undefined)
                  .map((c) => `${c[0]} ${signed(practice.slope[c] / 10, 3)}`).join(" · ")} s/lap vs history
                {practice.upcoming ? ` (race not run yet; from ${(practice.sessions ?? []).join(", ").replace(/Practice /g, "FP")})` : ""}
              </div>
            )}
          </>
        ) : null}
        <h3>Tyre sets</h3>
        <Segmented value={source} options={invs?.length ? [...SOURCES] : SOURCES.slice(1) as any} onChange={setSource}
          format={(s) => ({ "Driver (weekend)": "Driver", "Typical front-runner": "Front", "Typical midfield": "Midfield", "Unlimited new": "New" }[s])} />
        {source === "Driver (weekend)" && invs?.length ? (
          <Field label="Driver">
            <Select value={driver ?? invs[0].number} options={invs.map((x) => x.number)} onChange={setDriver}
              format={(n) => { const d = invs.find((x) => x.number === n); return d ? `${d.grid ? `P${d.grid} ` : ""}${d.driver} · ${d.team}` : String(n); }} />
          </Field>
        ) : null}
        {sets && <SetsEditor sets={sets} onChange={setSets} />}
        <div className="note" style={{ margin: 0 }}>Numbers = laps already on a set (0 = new). Click to edit, + to add a set.</div>
        <h3>Risk</h3>
        <Toggle on={useSc} onChange={setUseSc}>Safety car / VSC / red flag risk</Toggle>
        <Field label="Risk multiplier" value={`×${scale.toFixed(1)}`}><Slider value={scale} min={0} max={3} step={0.1} onChange={setScale} /></Field>
      </SideSlot>

      <h1>{circuit} {season}</h1>
      {error && !base && <div className="err">No data for {circuit} {season}.</div>}
      <div className="metrics">
        <Metric k="Laps" v={total} />
        <Metric k="Pit loss" v={`${num(pit)}s`} />
        <Metric k="P(neutralisation)" v={useSc && pAny !== undefined ? pct(Math.min(1, pAny)) : "off"} title="probability of at least one SC/VSC/red flag" />
        <Metric k="Stop under SC / VSC" v={`${pct(index.pit_factor.SC)} / ${pct(index.pit_factor.VSC)}`} />
        <Metric k="Tyre-life caps S/M/H" v={res ? COMPOUNDS.map((c) => res.limits?.[c] ?? "–").join("/") : "–"}
          title={base?.rules?.stint_cap ? `Pirelli limit: ${base.rules.stint_cap} laps per set (laps from the whole weekend count)` : undefined} />
        {base?.rules?.stint_cap ? <Metric k="Pirelli set limit" v={`${base.rules.stint_cap} laps`} title="maximum laps on one set over the weekend" /> : null}
        {base?.rules?.min_stops > 1 ? <Metric k="Mandatory stops" v={`≥ ${base.rules.min_stops}`} /> : null}
        <Metric k="Compounds H/M/S" v={cn ? ["HARD", "MEDIUM", "SOFT"].map((c) => cn[c] ?? "?").join("/") : "–"} />
        <Metric k="Computed" v={isDefault ? "precomputed" : busy ? "…" : eng.data?._ms !== undefined ? `${Math.max(1, Math.round(eng.data._ms))} ms` : "–"} />
      </div>
      {!invOk && <div className="err">Need sets of at least two dry compounds.</div>}
      {eng.error && <div className="err">{eng.error}</div>}

      <div className="row r54">
        <div className="stack">
          <div className="flex">
            <Field label="Stops"><MultiSelect value={fStops} options={stopOpts} onChange={setFStops} /></Field>
            <Field label="Start on"><MultiSelect value={fStart} options={["Soft", "Medium", "Hard"]} onChange={setFStart} /></Field>
            <Field label="Must use"><MultiSelect value={fUses} options={["Soft", "Medium", "Hard"]} onChange={setFUses} /></Field>
            <Field label="Rows"><NumberInput value={rows} min={3} max={30} step={1} onChange={setRows} /></Field>
          </div>
          <Card busy={busy}>
            <Table rows={filtered.slice(0, rows)} rowKey={(r: any) => r.label} maxHeight={560}
              selected={pick} onSelect={(k) => setCompare(k.slice(0, 8))}
              cols={[
                { key: "label", label: "strategy" },
                { key: "stops", label: "stops", num: true },
                { key: "pit_laps", label: "pit laps", fmt: (v) => v.join(", ") },
                ...(useSc ? [{ key: "window", label: "1st stop window" }] : []),
                { key: "gap", label: useSc ? "expected Δ (s)" : "Δ (s)", num: true, fmt: (v) => signed(v) },
                ...(useSc ? [
                  { key: "green_gap", label: "green Δ (s)", num: true, fmt: (v: any) => signed(v) },
                  { key: "p_best", label: "P(best)", num: true, bar: [0, 1] as [number, number], fmt: (v: any) => pct(v) },
                ] : []),
                ...(showUnc && unc.data ? [
                  { key: "unc_lo", label: "Δ range, model (s)", num: true,
                    fmt: (v: any, r: any) => (v === undefined ? "–" : `${num(v, 1)} – ${num(r.unc_hi, 1)}`) },
                  { key: "unc_p", label: useSc ? "P(best) incl. model" : "P(best), model", num: true, bar: [0, 1] as [number, number],
                    fmt: (v: any) => (v === undefined ? "–" : pct(v)) },
                ] : []),
              ]} />
          </Card>
          <div className="note">Tick rows to compare them (else the top 3 are shown). (n) = set already has n laps. Expected Δ averages
            over neutralisation scenarios with the team re-planning when one happens; green Δ assumes no interruption; P(best)
            = probability this plan ends up fastest.</div>
          {reps?.length ? (
            <div className="flex" style={{ alignItems: "center", gap: 12 }}>
              <Toggle on={showUnc} onChange={setShowUnc}>Model uncertainty</Toggle>
              {showUnc && (
                <span className="note" style={{ margin: 0 }}>
                  {unc.busy ? "running…" : unc.data ? `${unc.data.replicates} refits of the tyre model on resampled races` +
                    (unc.data._ms ? ` · ${Math.round(unc.data._ms)} ms` : "") : ""}. Δ range = 90% interval of the gap to each
                  refit's best plan; P(best) incl. model also averages over the refits, so it is less sure than P(best) alone.
                </span>
              )}
            </div>
          ) : null}
        </div>
        <div className="stack">
          <div className="flex">
            <Field label="Compare"><MultiSelect value={chosenLabels} options={labels} onChange={(v) => setCompare(v.slice(0, 8))} max={8} /></Field>
            <Field label="Highlight"><Select value={hl} options={["none", ...chosenLabels]} onChange={setHl} /></Field>
          </div>
          {charts && <Card busy={busy}><Chart ec={charts.stint} highlight={highlight} /></Card>}
          {charts?.scen && (
            <Card busy={busy}>
              <div className="chart-head"><Segmented value={kinds.includes(kind) ? kind : kinds[0]} options={kinds} onChange={setKind} /></div>
              <Chart ec={charts.scen} highlight={highlight} />
            </Card>
          )}
        </div>
      </div>

      {charts && (
        <>
          <div className="row" style={{ marginTop: 18 }}>
            <Card busy={busy}>
              <div className="chart-head"><Options><Toggle on={fuel} onChange={setFuel}>Include fuel effect</Toggle></Options></div>
              <Chart ec={charts.trace} highlight={highlight} />
            </Card>
            <Card busy={busy}>
              <div className="chart-head"><Options><Field label="Reference (zero line)"><Select value={ref && chosenLabels.includes(ref) ? ref : chosenLabels[0]} options={chosenLabels} onChange={setRef} /></Field></Options></div>
              <Chart ec={charts.gap} highlight={highlight} />
            </Card>
          </div>
          <div className="row" style={{ marginTop: 18 }}>
            <Card busy={busy}><Chart ec={charts.win} highlight={highlight} /></Card>
            <Card busy={busy}>
              <div className="chart-head"><Options><Field label="At race lap" value={res.deg.laps[Math.min(degLap, res.deg.laps.length - 1)]}><Slider value={degLap} min={0} max={res.deg.laps.length - 1} step={1} onChange={setDegLap} /></Field></Options></div>
              <Chart ec={charts.deg} />
            </Card>
          </div>
          {charts.hz && (
            <div style={{ marginTop: 18 }}>
              <Card busy={busy}>
                <div className="chart-head"><Options><Toggle on={cum} onChange={setCum}>Cumulative</Toggle></Options></div>
                <Chart ec={charts.hz} />
              </Card>
            </div>
          )}
          <RaceSim index={index} base={base} res={res} circuit={circuit} season={season} gridKey={key} temp={temp} pit={pit}
            sets={sets} maxStops={maxStops} useSc={useSc} scale={scale} practice={fpOn ? practice : null} candidates={[...chosenLabels, ...filtered.slice(0, 6).map((s) => s.label)]}
            myDriver={source === "Driver (weekend)" ? invs?.find((x) => x.number === driver)?.driver : undefined} />
        </>
      )}
    </>
  );
}

function SetsEditor({ sets, onChange }: { sets: Sets; onChange: (s: Sets) => void }) {
  return (
    <div className="inv-editor">
      {COMPOUNDS.map((c) => (
        <div className="inv-row" key={c}>
          <span className="cmp-tag" style={{ background: COMPOUND_COLOR[c] }}>{title(c)}</span>
          <div className="ages">
            {(sets[c] ?? []).map((a, i) => (
              <span className="age" key={i}>
                <input type="number" value={a} min={0} max={40} onChange={(e) => {
                  const v = Math.max(0, Math.min(40, Number(e.target.value) || 0));
                  onChange({ ...sets, [c]: sets[c].map((x, j) => (j === i ? v : x)) });
                }} />
                <button title="remove set" onClick={() => onChange({ ...sets, [c]: sets[c].filter((_, j) => j !== i) })}>×</button>
              </span>
            ))}
            <button className="btn small" onClick={() => onChange({ ...sets, [c]: [...(sets[c] ?? []), 0] })}>+</button>
          </div>
        </div>
      ))}
    </div>
  );
}

function RaceSim(p: {
  index: any; base: any; res: any; circuit: string; season: number; gridKey: string; temp: number; pit: number;
  sets: Sets | null; maxStops: number; useSc: boolean; scale: number; practice: any; candidates: string[]; myDriver?: string;
}) {
  const [on, setOn] = useState(false);
  const field = p.base?.field;
  const drivers: string[] = field?.drivers?.map((d: any) => d.driver) ?? [];
  const [me, setMe] = useState<string | null>(null);
  const meD = me && drivers.includes(me) ? me : p.myDriver && drivers.includes(p.myDriver) ? p.myDriver : drivers[Math.min(3, drivers.length - 1)];
  const [start, setStart] = useState<number | null>(null);
  const startPos = start ?? drivers.indexOf(meD) + 1;
  const modes = ["mix", "best", ...(field?.this_race ? ["actual"] : [])];
  const [mode, setMode] = useState("mix");
  const [runs, setRuns] = useState(150);
  useEffect(() => setStart(null), [meD]);

  const req = useMemo(() => {
    if (!on || !field || !p.res?.strategies?.length || !meD) return null;
    const strategies = p.res.strategies;
    const ov = p.index.overtake;
    const others = drivers.filter((d) => d !== meD);
    const order = [...others.slice(0, startPos - 1), meD, ...others.slice(startPos - 1)];
    const top = strategies.slice(0, 6);
    const w = top.map((s: any) => Math.exp(-Math.max(0, s.gap) / 3));
    const ws = w.reduce((a: number, b: number) => a + b, 0);
    const rand = rng(11);
    const pace = Object.fromEntries(field.drivers.map((d: any) => [d.driver, d.pace]));
    const cars = order.map((d, k) => {
      let st = top[0];
      if (mode === "actual" && field.actual[d]) st = field.actual[d];
      else if (mode === "mix") {
        let u = rand() * ws, j = 0;
        while (j < w.length - 1 && u > w[j]) u -= w[j++];
        st = top[j];
      }
      const team = field.drivers.find((x: any) => x.driver === d)?.team;
      return { name: d, pace: pace[d], stints: st.stints, ages: st.ages, start_gap: ov.start_gaps[Math.min(k, ov.start_gaps.length - 1)],
        correction: mergeCorr(p.index.team_corr?.[String(p.season)]?.[team]) };
    });
    const labels = [...new Set(p.candidates)].filter((l) => strategies.some((s: any) => s.label === l)).slice(0, 8);
    const plans = labels.map((l) => strategies.find((s: any) => s.label === l)).map((s: any) => ({ label: s.label, stints: s.stints, ages: s.ages, gap: s.gap }));
    // race grid: average car + this weekend's practice wear (if on); every car adds its own team correction
    const race = webRace(p.base.engine, { temp: p.temp, pit_loss: p.pit, inventory: p.sets, max_stops: p.maxStops,
      sc: p.index.sc_params[p.circuit], sc_scale: p.scale, use_sc: p.useSc, correction: mergeCorr(p.practice) });
    const logit = ov.intercept + (ov.circuit[p.circuit] ?? 0) + (ov.season[String(p.season)] ?? 0);
    return { op: "simulate", grid: `grid/${p.gridKey}.bin`,
      body: { sim: { race, cars, focus: order.indexOf(meD), plans, runs, seed: 7,
        overtake: { logit, b_adv: ov.b_adv, b_gap: ov.b_gap, lap_noise: ov.lap_noise } } } };
  }, [on, field, p.res, meD, startPos, mode, runs, p.candidates.join("|"), p.temp, p.pit, p.sets, p.maxStops, p.useSc, p.scale, p.practice]); // eslint-disable-line react-hooks/exhaustive-deps
  const sim = useEngine<any>("sim", req, 120);
  const [band, setBand] = useState<string | null>(null);

  const charts = useMemo(() => {
    const rows = sim.data?.rows;
    if (!rows?.length) return null;
    const total = p.base.engine.total;
    const box = new EC({ title: "Finishing position over simulated races", height: 360, yTitle: "finishing position", yInverse: true, zoom: null });
    box.box("finish", Object.fromEntries(rows.map((r: any) => [r.strategy, r.pos])), { points: false });
    box.y[0].minInterval = 1;
    const lines = new EC({ title: "Running position by lap (median; band = 10–90% for the selected plan)", height: 360, xTitle: "lap", yTitle: "position", yInverse: true, xMin: 2, xMax: total });
    lines.y[0].minInterval = 1;
    const x = rows[0].lap_p50.map((_: any, i: number) => i + 2);
    const b = band && rows.some((r: any) => r.strategy === band) ? band : rows[0].strategy;
    rows.forEach((r: any, j: number) => {
      const col = PALETTE[j % PALETTE.length];
      if (r.strategy === b) lines.band(r.strategy, x, r.lap_p10, r.lap_p90, col);
      lines.line(r.strategy, x, r.lap_p50, { color: col, step: true });
    });
    lines.hline(startPos, `start P${startPos}`);
    return { box, lines, b };
  }, [sim.data, band, startPos, p.base]);

  return (
    <>
      <h2>Race simulation with track position</h2>
      <div className="note">The ranking above is time-only (clean air). Here the whole field is simulated lap by lap: cars get stuck
        behind slower cars unless an overtake succeeds (probability fitted from 15k real overtaking chances: pace advantage,
        gap, circuit), and safety cars bunch the field. Strategies are then ranked by where they finish.</div>
      <Toggle on={on} onChange={setOn}>Run the race simulation</Toggle>
      {on && field && (
        <div className="stack" style={{ marginTop: 12 }}>
          <div className="flex">
            <Field label="Your car"><Select value={meD} options={drivers} onChange={setMe}
              format={(d) => `${d} · ${field.drivers.find((x: any) => x.driver === d)?.team ?? ""}`} /></Field>
            <Field label="Start position"><NumberInput value={startPos} min={1} max={drivers.length} step={1} onChange={setStart} /></Field>
            <Field label="Rest of the field"><Segmented value={mode} options={modes} onChange={setMode}
              format={(m) => ({ mix: "Model mix", best: "All on model's best", actual: "What they ran" }[m] ?? m)} /></Field>
            <Field label="Runs" value={runs}><Slider value={runs} min={50} max={400} step={50} onChange={setRuns} /></Field>
          </div>
          <div className="note">Pace {field.source}, clean-air laps, relative to the fastest car. Grid: your car at P{startPos}, the rest in pace order.</div>
          {sim.error && <div className="err">{sim.error}</div>}
          {sim.data && (
            <div className="row r54">
              <div className="stack">
                <Card busy={sim.busy}>
                  <Table rows={sim.data.rows} rowKey={(r: any) => r.strategy} cols={[
                    { key: "strategy", label: "strategy" },
                    { key: "mean_pos", label: "mean pos", num: true, fmt: (v) => num(v, 2) },
                    { key: "p10", label: "P10–P90", num: true, fmt: (v, r: any) => `P${num(v, 0)}–P${num(r.p90, 0)}` },
                    { key: "p_win", label: "P(win)", num: true, fmt: (v) => pct(v) },
                    { key: "p_podium", label: "P(podium)", num: true, bar: [0, 1], fmt: (v) => pct(v) },
                    { key: "p_points", label: "P(points)", num: true, fmt: (v) => pct(v) },
                    { key: "time", label: "race Δ (s)", num: true, fmt: (v) => signed(v) },
                    { key: "time_only", label: "clean-air Δ", num: true, fmt: (v) => signed(v) },
                  ]} />
                </Card>
                <div className="note">~{num(sim.data.rows[0]?.passes, 0)} on-track passes per simulated race · {sim.data._ms ? `${Math.round(sim.data._ms)} ms in the browser engine` : ""}.
                  Race Δ includes time lost in traffic; clean-air Δ is the ranking above.</div>
              </div>
              {charts && <Card busy={sim.busy}><Chart ec={charts.box} /></Card>}
            </div>
          )}
          {charts && (
            <Card busy={sim.busy}>
              <div className="chart-head"><Options><Field label="Band for"><Select value={charts.b} options={sim.data.rows.map((r: any) => r.strategy)} onChange={setBand} /></Field></Options></div>
              <Chart ec={charts.lines} />
            </Card>
          )}
          {sim.busy && !sim.data && <div className="skeleton" style={{ height: 200 }} />}
        </div>
      )}
    </>
  );
}
