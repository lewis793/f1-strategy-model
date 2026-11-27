import { useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { EC, PALETTE } from "../charts/ec";
import { useJSON } from "../lib/data";
import { mean, median, num, pct, signed } from "../lib/format";
import { records } from "../lib/records";
import { Card, Field, Metric, MultiSelect, Options, Segmented, Select, SideSlot, Slider, Table, Toggle } from "../ui/controls";

export default function Evaluation() {
  const { data: E, error } = useJSON<any>("eval.json");
  const side = (
    <SideSlot>
      <h3>Held-out evaluation</h3>
      <div className="note" style={{ margin: 0 }}>Trained on all races before the test window, tested on the most recent races (never
        seen in training). Recompute with <code>python -m f1strat evaluate</code>.</div>
    </SideSlot>
  );
  if (error) return <>{side}<div className="err">{error}</div></>;
  if (!E) return <>{side}<div className="skeleton" /></>;
  return <>{side}<Body E={E} /></>;
}

function Body({ E }: { E: any }) {
  const rs = records(E.regret_summary);
  const cc = records(E.cost_check_summary);
  const ag = records(E.agreement_summary);
  const rg = records(E.regrets);
  const ss = records(E.sim_summary);
  const sck = records(E.sim_check);
  const sim = records(E.sim).filter((r: any) => r.chooser !== "actual");
  const ccd = records(E.cost_check);
  const choosers = Object.keys(rg[0] ?? {}).filter((k) => k.endsWith("|regret")).map((k) => k.split("|")[0]);

  const [view, setView] = useState("Per race");
  const [fRaces, setFRaces] = useState<string[]>([]);
  const [sortBy, setSortBy] = useState("test order");
  const [cap, setCap] = useState(60);
  const regretChart = useMemo(() => {
    let d = rg.filter((r: any) => !fRaces.length || fRaces.includes(r.Circuit));
    if (sortBy !== "test order") d = [...d].sort((a: any, b: any) => (b[`${sortBy}|regret`] ?? -1) - (a[`${sortBy}|regret`] ?? -1));
    if (view === "Per race") {
      const ec = new EC({ title: "Regret per race (s lost vs best with hindsight)", height: 400, xCats: d.map((r: any) => r.Circuit), yTitle: "s lost", yMin: 0, yMax: cap });
      ec.x.axisLabel.rotate = 30;
      choosers.forEach((c, j) => ec.bar(c, d.map((r: any) => r.Circuit), d.map((r: any) => Math.min(cap, r[`${c}|regret`] ?? NaN)), { color: PALETTE[j % PALETTE.length] }));
      return ec;
    }
    const ec = new EC({ title: "Regret distribution", height: 400, yTitle: "s lost", zoom: null });
    ec.box("regret", Object.fromEntries(choosers.map((c) => [c, d.map((r: any) => r[`${c}|regret`] ?? NaN)])),
      { labels: Object.fromEntries(choosers.map((c) => [c, d.map((r: any) => r.Circuit)])) });
    return ec;
  }, [rg, view, fRaces, sortBy, cap]);

  const [simRaces, setSimRaces] = useState<string[]>([]);
  const simChart = useMemo(() => {
    const d = sim.filter((r: any) => !simRaces.length || simRaces.includes(r.Circuit));
    const groups: Record<string, number[]> = {}, labels: Record<string, string[]> = {};
    for (const r of d as any[]) {
      (groups[r.chooser] ??= []).push(r.d_pos);
      (labels[r.chooser] ??= []).push(`${r.Driver} ${r.Circuit}: ${r.plan}`);
    }
    const ec = new EC({ title: "Position change per driver-race (negative = gains places)", height: 380, yTitle: "Δ finishing position vs real strategy", zoom: null });
    ec.box("Δpos", groups, { labels });
    ec.hline(0);
    return ec;
  }, [sim, simRaces]);

  const models = ["m_hier", "m_hier+fp", "m_oracle", "m_stops"].filter((k) => ccd[0] && k in ccd[0]);
  const [xcol, setXcol] = useState("m_hier");
  const [ccRaces, setCcRaces] = useState<string[]>([]);
  const [byRace, setByRace] = useState(true);
  const scatter = useMemo(() => {
    const d = ccd.filter((r: any) => !ccRaces.length || ccRaces.includes(r.Circuit));
    const demean = (k: string) => {
      const m: Record<string, number> = {};
      const circ = [...new Set(d.map((r: any) => r.Circuit))] as string[];
      circ.forEach((c) => (m[c] = mean(d.filter((r: any) => r.Circuit === c).map((r: any) => r[k]))));
      return d.map((r: any) => r[k] - m[r.Circuit]);
    };
    const xs = demean(xcol), ys = demean("r");
    const ec = new EC({ title: "Per driver: predicted vs actual", height: 460, xTitle: "predicted strategy cost (s, vs race mean)",
      yTitle: "actual pace-adjusted time (s, vs race mean)", zoom: "xy", tooltip: "item" });
    const groups: Record<string, number[]> = {};
    d.forEach((r: any, i: number) => (groups[byRace ? r.Circuit : "drivers"] ??= []).push(i));
    Object.entries(groups).forEach(([g, idx], j) => ec.scatter(g, idx.map((i) => xs[i]), idx.map((i) => ys[i]),
      { color: PALETTE[j % PALETTE.length], labels: idx.map((i) => `${(d[i] as any).Driver} ${(d[i] as any).Circuit}`) }));
    const lim = Math.max(1, ...xs.concat(ys).filter(Number.isFinite).map(Math.abs));
    ec.line("y = x", [-lim, lim], [-lim, lim], { color: "#6B7280", width: 1, dash: "dashed", silent: true });
    return ec;
  }, [ccd, xcol, ccRaces, byRace]);

  const circuits = [...new Set(rg.map((r: any) => r.Circuit))] as string[];
  return (
    <>
      <h1>Held-out evaluation</h1>
      <h4>Time lost vs the best strategy with hindsight <span className="note">(realised safety cars, the race's own tyre behaviour, winner's tyre sets, re-planning at the first neutralisation)</span></h4>
      <Table rows={rs} rowKey={(r: any) => r.index} cols={[
        { key: "index", label: "chooser" }, { key: "mean", label: "mean (s)", num: true, fmt: (v) => num(v) },
        { key: "median", label: "median (s)", num: true, fmt: (v) => num(v) }, { key: "max", label: "max (s)", num: true, fmt: (v) => num(v) },
        { key: "within_5s", label: "races ≤5s", num: true }, { key: "races", label: "races", num: true },
      ]} />
      <div className="row" style={{ marginTop: 16 }}>
        <div className="stack">
          <h4>Does the tyre model explain real drivers' race times?</h4>
          <Table rows={cc} rowKey={(r: any) => r.index} cols={[
            { key: "index", label: "model" }, { key: "drivers", label: "drivers", num: true },
            { key: "median_race_corr", label: "median corr", num: true, fmt: (v) => num(v, 2) },
            { key: "races_corr_pos", label: "races > 0", num: true }, { key: "var_explained", label: "var. expl.", num: true, fmt: (v) => num(v, 2) },
            { key: "teammate_sign_acc", label: "teammate sign", num: true, fmt: (v) => num(v, 2) },
          ]} />
        </div>
        <div className="stack">
          <h4>Agreement with what the winner / top 5 ran</h4>
          <Table rows={ag} rowKey={(r: any) => r.index} cols={[
            { key: "index", label: "chooser" }, { key: "same_sequence_as_winner", label: "same sequence", num: true },
            { key: "same_stops_as_winner", label: "same stops", num: true }, { key: "same_start_compound", label: "same start", num: true },
            { key: "sequence_in_top5", label: "in top 5", num: true },
          ]} />
          {E.inventory_rate !== undefined && <div className="metrics"><Metric k="Race stints explained by reconstructed tyre sets" v={pct(E.inventory_rate)} /></div>}
        </div>
      </div>
      <h2>Regret per race</h2>
      <Card>
        <div className="chart-head">
          <Options>
            <Field label="View"><Segmented value={view} options={["Per race", "Distribution"]} onChange={setView} /></Field>
            <Field label="Races"><MultiSelect value={fRaces} options={circuits} onChange={setFRaces} placeholder="all" /></Field>
            <Field label="Sort races by"><Select value={sortBy} options={["test order", ...choosers]} onChange={setSortBy} /></Field>
            <Field label="Cap bars at (s)" value={cap}><Slider value={cap} min={5} max={120} step={5} onChange={setCap} /></Field>
          </Options>
        </div>
        <Chart ec={regretChart} />
      </Card>
      {ss.length > 0 && (
        <>
          <h2>Positions in a simulated race (track position)</h2>
          <div className="note">The real field, real safety cars, pace on the day; one top-5 driver's strategy swapped for each chooser's
            pick. Change in finishing position vs what they really ran; negative = gains places.</div>
          {sck.length > 0 && (
            <div className="metrics">
              <Metric k="Sim vs real result (Spearman)" v={num(median(sck.map((r: any) => r.spearman)), 2)} />
              <Metric k="Mean |position error|" v={num(mean(sck.map((r: any) => r.mae)), 2)} />
              <Metric k="Simulated passes / race" v={num(mean(sck.map((r: any) => r.passes)), 0)} />
            </div>
          )}
          <Table rows={ss} rowKey={(r: any) => r.index} cols={[
            { key: "index", label: "chooser" }, { key: "cases", label: "cases", num: true },
            { key: "mean_d_pos", label: "mean Δpos", num: true, fmt: (v) => signed(v, 2) },
            { key: "median_d_pos", label: "median Δpos", num: true, fmt: (v) => signed(v, 2) },
            { key: "gains_half_place", label: "gains ≥½ place", num: true, bar: [0, 1], fmt: (v) => pct(v) },
            { key: "loses_half_place", label: "loses ≥½ place", num: true, bar: [0, 1], fmt: (v) => pct(v) },
            { key: "mean_d_time", label: "mean Δtime (s)", num: true, fmt: (v) => signed(v) },
          ]} />
          <div style={{ marginTop: 14 }}>
            <Card>
              <div className="chart-head"><Options><Field label="Races"><MultiSelect value={simRaces} options={[...new Set(sim.map((r: any) => r.Circuit))] as string[]} onChange={setSimRaces} placeholder="all" /></Field></Options></div>
              <Chart ec={simChart} />
            </Card>
          </div>
        </>
      )}
      {ccd.length > 0 && (
        <>
          <h2>Real drivers: predicted vs actual</h2>
          <Card>
            <div className="chart-head">
              <Options>
                <Field label="Predictor"><Select value={xcol} options={models} onChange={setXcol} /></Field>
                <Field label="Races"><MultiSelect value={ccRaces} options={[...new Set(ccd.map((r: any) => r.Circuit))] as string[]} onChange={setCcRaces} placeholder="all" /></Field>
                <Toggle on={byRace} onChange={setByRace}>Colour by race</Toggle>
              </Options>
            </div>
            <Chart ec={scatter} />
          </Card>
        </>
      )}
    </>
  );
}
