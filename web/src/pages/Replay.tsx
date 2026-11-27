import { useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { COMPOUND_COLOR, EC, EVENT_COLOR, PALETTE, stintChart, StintRow } from "../charts/ec";
import { mergeCorr, webRace } from "../engine/client";
import { useEngine } from "../engine/useEngine";
import { prefetch, useJSON } from "../lib/data";
import { bounds, COMPOUNDS, median, num, signed, title } from "../lib/format";
import { setParams, useRoute } from "../lib/router";
import { Card, Field, Metric, MultiSelect, Options, Segmented, Select, SideSlot, Slider, Table, Toggle } from "../ui/controls";

export default function Replay({ index }: { index: any }) {
  const route = useRoute();
  const races: any[] = index.races;
  const lastSk = races[races.length - 1].sk;
  const sk = Number(route.params.sk ?? lastSk);
  const race = races.find((r) => r.sk === sk) ?? races[races.length - 1];
  const seasons: number[] = index.seasons.slice().reverse();
  const inSeason = races.filter((r) => r.season === race.season).slice().reverse();
  const { data: R, error } = useJSON<any>(`replay/${race.sk}.json`);

  const sidebar = (
    <SideSlot>
      <h3>Race</h3>
      <Field label="Season">
        <Select value={race.season} options={seasons} onChange={(s) => {
          const rr = races.filter((r) => r.season === s);
          setParams({ sk: rr[rr.length - 1].sk });
        }} />
      </Field>
      <Field label="Race">
        <Select value={race.sk} options={inSeason.map((r) => r.sk)} onChange={(v) => setParams({ sk: v })}
          onHover={(v) => prefetch(`replay/${v}.json`)}
          format={(v) => { const r = races.find((x) => x.sk === v); return `${r.circuit} (${r.date.slice(5)})`; }} />
      </Field>
    </SideSlot>
  );
  if (error) return <>{sidebar}<div className="err">{error}</div></>;
  if (!R) return <>{sidebar}<div className="skeleton" /></>;
  return <>{sidebar}<ReplayBody R={R} index={index} /></>;
}

function ReplayBody({ R, index }: { R: any; index: any }) {
  const total: number = R.total;
  const events: [number, number, string][] = R.events;
  const drivers: any[] = R.drivers;
  const names = drivers.map((d) => d.driver);
  const rowName = (d: any) => (d.pos ? `P${d.pos} ${d.driver}` : d.driver);

  // ------------------------------------------------------------------ field stints
  const teams = [...new Set(drivers.map((d) => d.team).filter(Boolean))].sort() as string[];
  const strats = [...new Set(drivers.map((d) => d.strategy))] as string[];
  const [fTeam, setFTeam] = useState<string[]>([]);
  const [fStrat, setFStrat] = useState<string[]>([]);
  const [order, setOrder] = useState("Result");
  const view = useMemo(() => {
    let v = drivers.filter((d) => (!fTeam.length || fTeam.includes(d.team)) && (!fStrat.length || fStrat.includes(d.strategy)));
    const by = (f: (d: any) => any) => (v = [...v].sort((a, b) => (f(a) > f(b) ? 1 : f(a) < f(b) ? -1 : (a.pos ?? 99) - (b.pos ?? 99))));
    if (order === "Strategy") by((d) => d.strategy);
    if (order === "Team") by((d) => d.team);
    if (order === "First stop") by((d) => d.pit_laps[0] ?? 999);
    return v;
  }, [drivers, fTeam, fStrat, order]);
  const fieldChart = useMemo(() => stintChart(view.map((d) => [rowName(d), bounds(d.stints), d.ages] as StintRow), total, events),
    [view, total, events]);

  // ------------------------------------------------------------------ lap times
  const L = R.laps;
  const [sel, setSel] = useState<string[]>(names.slice(0, 3));
  const [mode, setMode] = useState("Lap time");
  const [refD, setRefD] = useState(names[0]);
  const [clean, setClean] = useState(false);
  const [smooth, setSmooth] = useState(1);
  const lapChart = useMemo(() => {
    const byDriver: Record<string, { lap: number[]; t: number[]; c: string[]; clean: boolean[]; life: number[] }> = {};
    const field: Record<number, number[]> = {};
    for (let i = 0; i < L.Driver.length; i++) {
      const d = L.Driver[i];
      (byDriver[d] ??= { lap: [], t: [], c: [], clean: [], life: [] });
      const b = byDriver[d];
      b.lap.push(L.LapNumber[i]); b.t.push(L.LapTimeFC[i]); b.c.push(L.Compound[i]); b.clean.push(L.IsClean[i]); b.life.push(L.TyreLife[i]);
      if (L.IsClean[i]) (field[L.LapNumber[i]] ??= []).push(L.LapTimeFC[i]);
    }
    const fmed: Record<number, number> = {};
    for (const k in field) fmed[k] = median(field[k]);
    const refMap: Record<number, number> = {};
    if (mode === "vs a driver" && byDriver[refD]) byDriver[refD].lap.forEach((l, i) => (refMap[l] = byDriver[refD].t[i]));
    const cleanAll = L.LapTimeFC.filter((_: any, i: number) => L.IsClean[i]).sort((a: number, b: number) => a - b);
    const q = (p: number) => cleanAll[Math.floor(p * (cleanAll.length - 1))];
    const ec = new EC({ title: "Lap times (dots = clean laps, coloured by compound)", height: 400, xTitle: "lap",
      yTitle: mode === "Lap time" ? "fuel-corrected lap time (s)" : `s slower than ${mode === "vs field median" ? "field median" : refD}`,
      xMin: 1, xMax: total, zoom: "xy",
      yMin: mode === "Lap time" ? Math.round((q(0.01) - 0.5) * 10) / 10 : -3, yMax: mode === "Lap time" ? Math.round((q(0.99) + 1.5) * 10) / 10 : 4 });
    sel.forEach((d, j) => {
      const b = byDriver[d];
      if (!b) return;
      const idx = b.lap.map((_, i) => i).filter((i) => !clean || b.clean[i]).sort((x, y) => b.lap[x] - b.lap[y]);
      let y = idx.map((i) => b.t[i]);
      if (smooth > 1) y = y.map((_, k) => median(y.slice(Math.max(0, k - (smooth >> 1)), k + (smooth >> 1) + 1)));
      const lap = idx.map((i) => b.lap[i]);
      y = y.map((v, k) => (mode === "vs field median" ? v - fmed[lap[k]] : mode === "vs a driver" ? v - refMap[lap[k]] : v));
      const col = PALETTE[j % PALETTE.length];
      ec.line(d, lap, y, { color: col, width: 1.4 });
      const ci = idx.map((i, k) => [i, k]).filter(([i]) => b.clean[i]);
      ec.scatter(d, ci.map(([, k]) => lap[k]), ci.map(([, k]) => y[k]), { colors: ci.map(([i]) => COMPOUND_COLOR[b.c[i]] ?? "#888"),
        size: 6, border: col, opacity: 1, labels: ci.map(([i]) => `lap ${b.lap[i]} · ${title(b.c[i] ?? "")} · life ${b.life[i]}`) });
    });
    for (const [k0, k1, kind] of events) ec.vband(k0 - 0.5, k1 + 0.5, kind, EVENT_COLOR[kind]);
    return ec;
  }, [L, sel, mode, refD, clean, smooth, total, events]);

  // ------------------------------------------------------------------ what would the model have done
  const [who, setWho] = useState(names[0]);
  const whoD = drivers.find((d) => d.driver === who) ?? drivers[0];
  const pre = R.picks?.[whoD?.driver];
  const eng = R.engine;
  const { data: planner } = useJSON<any>(eng ? `planner/${eng.grid}.json` : null);
  const sets = R.inventories.find((x: any) => x.number === whoD?.number)?.sets ?? index.typical.front;
  const replayReq = !pre && eng && planner?.engine ? (() => {
    const sc = index.sc_params[R.circuit];
    const teamCorr = eng.field.find((c: any) => c.name === whoD?.driver)?.correction;
    const base = { temp: eng.temp, pit_loss: eng.pit_loss, inventory: sets, sc };
    return { op: "replay", grid: `grid/${eng.grid}.bin`, body: { race: webRace(planner.engine, { ...base, correction: mergeCorr(teamCorr) }),
      oracle: webRace(planner.engine, { ...base, correction: mergeCorr(teamCorr, eng.correction) }), windows: eng.windows } };
  })() : null;
  const live = useEngine<any>("replay", replayReq);
  const picks = pre ?? live.data;
  const [simOn, setSimOn] = useState(false);
  const fieldNames = eng?.field?.map((c: any) => c.name) ?? [];
  const simReq = simOn && !pre?.sim && picks?.best && eng && planner?.engine && fieldNames.includes(whoD.driver) ? (() => {
    const ov = index.overtake;
    const idx = fieldNames.indexOf(whoD.driver);
    // the grid carries the race's own correction; each car adds its team correction itself
    const oracle = webRace(planner.engine, { temp: eng.temp, pit_loss: eng.pit_loss, inventory: sets, sc: index.sc_params[R.circuit],
      correction: eng.correction });
    return { op: "simulate", grid: `grid/${eng.grid}.bin`, body: { sim: {
      race: { ...oracle, use_sc: false }, cars: eng.field, focus: idx, runs: 150, seed: 7, events: eng.events,
      plans: [{ label: "actual", stints: eng.field[idx].stints, ages: eng.field[idx].ages },
        { ...picks.replanned, label: "model pick (re-planned at SC)" }, { ...picks.best, label: "best with hindsight (time)" }],
      overtake: { logit: ov.intercept + (ov.circuit[R.circuit] ?? 0) + (ov.season[String(R.season)] ?? 0), b_adv: ov.b_adv, b_gap: ov.b_gap, lap_noise: ov.lap_noise } } } };
  })() : null;
  const liveSim = useEngine<any>("replay-sim", simReq);
  const simData = simOn ? pre?.sim ?? liveSim.data : null;

  const cmpChart = useMemo(() => {
    if (!picks || !whoD) return null;
    const rows: StintRow[] = [[`${whoD.driver} actual`, bounds(whoD.stints), whoD.ages],
      ["model pick (pre-race)", picks.pre.stints, picks.pre.ages]];
    if (picks.best) rows.push(["best with hindsight", picks.best.stints, picks.best.ages]);
    return stintChart(rows, total, events);
  }, [picks, whoD, total, events]);

  const simCharts = useMemo(() => {
    const rows = simData?.rows;
    if (!rows?.length) return null;
    const box = new EC({ title: "Finishing position over simulated races", height: 340, yTitle: "finishing position", yInverse: true, zoom: null });
    box.box("finish", Object.fromEntries(rows.map((r: any) => [r.strategy, r.pos])), { points: false });
    const lines = new EC({ title: "Running position by lap (median)", height: 340, xTitle: "lap", yTitle: "position", yInverse: true, xMin: 2, xMax: total });
    const x = rows[0].lap_p50.map((_: any, i: number) => i + 2);
    rows.forEach((r: any, j: number) => lines.line(r.strategy, x, r.lap_p50, { color: PALETTE[j % PALETTE.length], step: true }));
    return { box, lines };
  }, [simData, total]);

  const winner = drivers.find((d) => d.pos === 1) ?? drivers[0];
  const counts: Record<string, number> = {};
  drivers.forEach((d) => (counts[d.strategy] = (counts[d.strategy] ?? 0) + 1));
  const common = Object.entries(counts).sort((a, b) => b[1] - a[1])[0]?.[0];

  return (
    <>
      <h1>{R.season} {R.circuit} — race replay</h1>
      <div className="metrics">
        <Metric k="Laps" v={total} />
        <Metric k="Neutralisations" v={events.map(([a, b, k]) => `${k} L${a}-${b}`).join(", ") || "none"} />
        <Metric k="Winner" v={winner ? `${winner.driver} ${winner.strategy}` : "–"} />
        <Metric k="Most common" v={common ?? "–"} />
      </div>
      <Card>
        <div className="chart-head">
          <Options>
            <Field label="Teams"><MultiSelect value={fTeam} options={teams} onChange={setFTeam} placeholder="all" /></Field>
            <Field label="Strategies"><MultiSelect value={fStrat} options={strats} onChange={setFStrat} placeholder="all" /></Field>
            <Field label="Order by"><Segmented value={order} options={["Result", "Strategy", "Team", "First stop"]} onChange={setOrder} /></Field>
          </Options>
        </div>
        <Chart ec={fieldChart} />
      </Card>
      <div className="note">Hatched = started the stint on a used set; label shows its age. Shaded = SC / VSC / red flag.</div>

      <div className="row r32" style={{ marginTop: 14 }}>
        <div className="stack">
          <div className="flex">
            <Field label="Drivers"><MultiSelect value={sel} options={names} onChange={setSel} /></Field>
            <Field label="Add a team"><Select value="–" options={["–", ...teams]} onChange={(t) => t !== "–" &&
              setSel([...new Set([...sel, ...drivers.filter((d) => d.team === t).map((d) => d.driver)])])} /></Field>
          </div>
          <Card>
            <div className="chart-head">
              <Options>
                <Field label="Show"><Segmented value={mode} options={["Lap time", "vs field median", "vs a driver"]} onChange={setMode} /></Field>
                {mode === "vs a driver" && <Field label="Reference driver"><Select value={refD} options={names} onChange={setRefD} /></Field>}
                <Toggle on={clean} onChange={setClean}>Clean laps only</Toggle>
                <Field label="Rolling median (laps)" value={smooth}><Slider value={smooth} min={1} max={9} step={2} onChange={setSmooth} /></Field>
              </Options>
            </div>
            <Chart ec={lapChart} />
          </Card>
        </div>
        <div className="stack">
          <h4>Race-start tyre sets <span className="note">(laps on each set, 0 = new; reconstructed)</span></h4>
          <Table maxHeight={430} rowKey={(r: any) => String(r.number)} sortable={false}
            rows={[...R.inventories].sort((a, b) => names.indexOf(a.driver) - names.indexOf(b.driver)).filter((x) => names.includes(x.driver))}
            cols={[{ key: "driver", label: "driver" }, ...COMPOUNDS.map((c) => ({ key: c, label: c[0], get: (r: any) => (r.sets[c] ?? []).join(" ") }))]} />
        </div>
      </div>

      <h2>What would the model have done?</h2>
      <div className="flex">
        <Field label="For driver"><Select value={whoD?.driver ?? names[0]} options={names} onChange={setWho}
          format={(d) => { const x = drivers.find((y) => y.driver === d); return x?.pos ? `P${x.pos} ${d}` : d; }} /></Field>
        <span className="note">{pre ? "precomputed" : live.busy ? "computing in the browser engine…" : live.data?._ms !== undefined ? `computed in ${Math.max(1, Math.round(live.data._ms))} ms (browser engine)` : ""}</span>
      </div>
      {!eng && <div className="note">Wet or mixed race: no dry tyre model for this one.</div>}
      {live.error && <div className="err">{live.error}</div>}
      {cmpChart && <Card busy={live.busy}><Chart ec={cmpChart} /></Card>}
      <div className="note">In-sample: the model was trained on all races including this one; for honest out-of-sample numbers see
        Evaluation. "Best with hindsight" knows when the neutralisations happened and how the tyres actually behaved here.</div>
      {eng && <Toggle on={simOn} onChange={setSimOn}>Simulate where each would have finished (track position)</Toggle>}
      {simOn && simData && (
        <div className="stack" style={{ marginTop: 10 }}>
          <Table rows={simData.rows} rowKey={(r: any) => r.strategy} cols={[
            { key: "strategy", label: "strategy" }, { key: "label", label: "plan" },
            { key: "mean_pos", label: "mean pos", num: true, fmt: (v) => num(v, 2) },
            { key: "p10", label: "P10–P90", num: true, fmt: (v, r: any) => `P${num(v, 0)}–P${num(r.p90, 0)}` },
            { key: "time", label: "race Δ (s)", num: true, fmt: (v) => signed(v) },
          ]} />
          <div className="note">Real result: {whoD?.pos ? `P${whoD.pos}` : "?"}. The rest of the field runs what it really ran, with its pace on the
            day and the real safety cars; only this driver's strategy changes.</div>
          {simCharts && <div className="row"><Card><Chart ec={simCharts.box} /></Card><Card><Chart ec={simCharts.lines} /></Card></div>}
        </div>
      )}
      {simOn && !simData && liveSim.busy && <div className="skeleton" style={{ height: 200, marginTop: 10 }} />}
    </>
  );
}
