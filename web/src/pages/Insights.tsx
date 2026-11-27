import { useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { EC, PALETTE } from "../charts/ec";
import { useJSON } from "../lib/data";
import { mean, median, num, pct, signed } from "../lib/format";
import { records } from "../lib/records";
import { setParams, useRoute } from "../lib/router";
import { Card, Field, Metric, MultiSelect, NumberInput, Options, Segmented, Select, SideSlot, Slider, Table, Tabs } from "../ui/controls";

const TABS = ["Team strategy scorecard", "Undercuts", "Overtaking"] as const;

export default function Insights() {
  const route = useRoute();
  const tab = (TABS as readonly string[]).includes(route.params.tab) ? (route.params.tab as (typeof TABS)[number]) : TABS[0];
  const { data: I, error } = useJSON<any>("insights.json");
  const side = (
    <SideSlot>
      <h3>Insights</h3>
      <div className="note" style={{ margin: 0 }}>Team strategy calls, undercut outcomes and overtaking difficulty from all races
        2023–2026. Rebuild with <code>python -m f1strat insights</code>.</div>
    </SideSlot>
  );
  if (error) return <>{side}<div className="err">{error}</div></>;
  if (!I) return <>{side}<div className="skeleton" /></>;
  return (
    <>
      {side}
      <h1>Insights</h1>
      <Tabs value={tab} options={[...TABS]} onChange={(t) => setParams({ tab: t })} />
      {tab === "Team strategy scorecard" && <Scorecard I={I} />}
      {tab === "Undercuts" && <Undercuts I={I} />}
      {tab === "Overtaking" && <Overtaking I={I} />}
    </>
  );
}

function Scorecard({ I }: { I: any }) {
  const card = records(I.scorecard);
  const seasons = [...new Set(card.map((r: any) => r.Season))].sort().reverse() as number[];
  const [season, setSeason] = useState(seasons[0]);
  const [view, setView] = useState("Mean");
  const [cap, setCap] = useState(40);
  const [fTeams, setFTeams] = useState<string[]>([]);
  const d = card.filter((r: any) => r.Season === season);
  const teams = useMemo(() => {
    const t: Record<string, any[]> = {};
    d.forEach((r: any) => (t[r.Team] ??= []).push(r));
    return Object.entries(t).map(([team, rr]) => ({
      team, races: new Set(rr.map((r: any) => r.SessionKey)).size, entries: rr.length,
      mean_vs_field: mean(rr.map((r: any) => r.lost_vs_field)), median_vs_field: median(rr.map((r: any) => r.lost_vs_field)),
      within2: rr.filter((r: any) => r.lost < 2).length / rr.length, mean_lost: mean(rr.map((r: any) => r.lost)),
    })).sort((a, b) => a.mean_vs_field - b.mean_vs_field);
  }, [d]);
  const chart = useMemo(() => {
    const names = teams.map((t) => t.team);
    if (view === "Mean") {
      const ec = new EC({ title: `${season}: strategy time lost, relative to the field (per race)`, height: 380, xCats: names, yTitle: "s vs field median", zoom: null, tooltip: "item", yScale: false });
      ec.bar("mean vs field", names, teams.map((t) => t.mean_vs_field), { colors: teams.map((t) => (t.mean_vs_field < 0 ? "#81C784" : "#FF8A65")),
        tips: teams.map((t) => `${t.team}: ${signed(t.mean_vs_field)}s per race (${t.races} races)`), barWidth: 36 });
      ec.hline(0);
      ec.x.axisLabel.rotate = 25;
      return ec;
    }
    const ec = new EC({ title: `${season}: every driver-race, vs field median`, height: 420, yTitle: "s vs field median", zoom: null });
    ec.box("lost", Object.fromEntries(names.map((t) => [t, d.filter((r: any) => r.Team === t).map((r: any) => Math.max(-cap, Math.min(cap, r.lost_vs_field)))])),
      { labels: Object.fromEntries(names.map((t) => [t, d.filter((r: any) => r.Team === t).map((r: any) => `${r.Driver} ${r.Circuit}: ${r.strategy}`)])) });
    ec.hline(0);
    ec.x.axisLabel.rotate = 25;
    return ec;
  }, [teams, view, cap, season, d]);
  const drivers = useMemo(() => {
    const t: Record<string, any[]> = {};
    d.forEach((r: any) => (t[r.Driver] ??= []).push(r));
    return Object.entries(t).map(([driver, rr]) => ({ driver, team: rr[0].Team, races: rr.length, mean_vs_field: mean(rr.map((r: any) => r.lost_vs_field)) }))
      .sort((a, b) => a.mean_vs_field - b.mean_vs_field);
  }, [d]);
  const worst = d.filter((r: any) => !fTeams.length || fTeams.includes(r.Team)).sort((a: any, b: any) => b.lost_vs_field - a.lost_vs_field).slice(0, 40);
  return (
    <div className="stack">
      <div className="flex"><Field label="Season"><Select value={season} options={seasons} onChange={setSeason} /></Field></div>
      <div className="note">Time each driver lost to strategy vs the best plan with hindsight for their own tyre sets (real safety cars,
        the race's own tyre behaviour), <b>relative to the field median in that race</b>. The yardstick ignores track position, so
        absolute numbers are inflated; the comparison between teams is the useful part. Below zero = better calls than the field.</div>
      <Card>
        <div className="chart-head">
          <Options>
            <Field label="View"><Segmented value={view} options={["Mean", "Distribution"]} onChange={setView} /></Field>
            <Field label="Clip at (s)" value={cap}><Slider value={cap} min={10} max={80} step={5} onChange={setCap} /></Field>
          </Options>
        </div>
        <Chart ec={chart} />
      </Card>
      <div className="row">
        <div className="stack"><h4>Teams</h4>
          <Table rows={teams} rowKey={(r) => r.team} cols={[
            { key: "team", label: "team" }, { key: "races", label: "races", num: true },
            { key: "mean_vs_field", label: "mean vs field (s)", num: true, fmt: (v) => signed(v) },
            { key: "median_vs_field", label: "median (s)", num: true, fmt: (v) => signed(v) },
            { key: "within2", label: "within 2 s of best", num: true, bar: [0, 1], fmt: (v) => pct(v) },
          ]} />
        </div>
        <div className="stack"><h4>Drivers</h4>
          <Table rows={drivers} rowKey={(r) => r.driver} maxHeight={420} cols={[
            { key: "driver", label: "driver" }, { key: "team", label: "team" }, { key: "races", label: "races", num: true },
            { key: "mean_vs_field", label: "mean vs field (s)", num: true, fmt: (v) => signed(v) },
          ]} />
        </div>
      </div>
      <h4>Biggest strategy losses</h4>
      <div className="flex"><Field label="Teams"><MultiSelect value={fTeams} options={teams.map((t) => t.team)} onChange={setFTeams} placeholder="all" /></Field></div>
      <Table rows={worst} rowKey={(r: any, i) => `${r.SessionKey}-${r.Driver}-${i}`} maxHeight={480} cols={[
        { key: "Circuit", label: "race" }, { key: "Driver", label: "driver" }, { key: "Team", label: "team" },
        { key: "pos", label: "pos", num: true }, { key: "strategy", label: "ran" }, { key: "pit_laps", label: "stops" },
        { key: "best", label: "best" }, { key: "best_pit_laps", label: "best stops" },
        { key: "lost", label: "lost (s)", num: true, fmt: (v) => signed(v) }, { key: "lost_vs_field", label: "vs field (s)", num: true, fmt: (v) => signed(v) },
      ]} />
    </div>
  );
}

function Undercuts({ I }: { I: any }) {
  const uc = records(I.undercuts);
  const seasons = [...new Set(uc.map((r: any) => r.Season))].sort() as number[];
  const circs = [...new Set(uc.map((r: any) => r.Circuit))].sort() as string[];
  const [fS, setFS] = useState<string[]>(seasons.map(String));
  const [fC, setFC] = useState<string[]>([]);
  const [minN, setMinN] = useState(3);
  const u = uc.filter((r: any) => fS.includes(String(r.Season)) && (!fC.length || fC.includes(r.Circuit)));
  const charts = useMemo(() => {
    const by: Record<number, any[]> = {};
    u.forEach((r: any) => (by[r.laps_later] ??= []).push(r));
    const ks = Object.keys(by).map(Number).sort((a, b) => a - b);
    const bar = new EC({ title: "The longer the target stays out, the more the undercut gains", height: 360, xCats: ks.map(String),
      xTitle: "laps the target stayed out", yTitle: "median gain (s)", y2Title: "success rate %", zoom: null, yScale: false });
    bar.bar("median gain (s)", ks.map(String), ks.map((k) => median(by[k].map((r) => r.gain))), { color: "#4FC3F7", barWidth: 34 });
    const ln = bar.line("success rate %", ks.map(String), ks.map((k) => (by[k].filter((r) => r.success).length / by[k].length) * 100), { color: "#FFD54F", symbol: "circle", yAxis: 1 });
    ln.data = ln.data.map((p: any) => p[1]);
    const sc = new EC({ title: "Gap before vs gain (above the line = passed)", height: 360, xTitle: "gap to the car ahead before the stop (s)", yTitle: "gain (s)", zoom: "xy", tooltip: "item" });
    for (const [ok, col, nm] of [[true, "#81C784", "worked"], [false, "#FF8A65", "failed"]] as const) {
      const q = u.filter((r: any) => !!r.success === ok);
      sc.scatter(nm, q.map((r: any) => r.gap_before), q.map((r: any) => r.gain), { color: col,
        labels: q.map((r: any) => `${r.Season} ${r.Circuit}: ${r.undercutter} on ${r.target} (+${r.laps_later} laps)`) });
    }
    sc.line("gain = gap", [0, 3.5], [0, 3.5], { color: "#6B7280", width: 1, dash: "dashed", silent: true });
    return { bar, sc };
  }, [u]);
  const byCirc = useMemo(() => {
    const t: Record<string, any[]> = {};
    u.forEach((r: any) => (t[r.Circuit] ??= []).push(r));
    return Object.entries(t).filter(([, rr]) => rr.length >= minN).map(([c, rr]) => ({
      circuit: c, attempts: rr.length, median_gain: median(rr.map((r) => r.gain)), mean_gain: mean(rr.map((r) => r.gain)),
      success: rr.filter((r) => r.success).length / rr.length, gap: median(rr.map((r) => r.gap_before)),
    })).sort((a, b) => b.median_gain - a.median_gain);
  }, [u, minN]);
  return (
    <div className="stack">
      <div className="note">A car pits while within 3.5 s of the car ahead, which pits 1–6 laps later. Gain = gap before − gap after both
        have stopped (positive = the undercut gained time); success = it ended up ahead. Green-flag stops only.</div>
      <div className="flex">
        <Field label="Seasons"><MultiSelect value={fS} options={seasons.map(String)} onChange={setFS} /></Field>
        <Field label="Circuits"><MultiSelect value={fC} options={circs} onChange={setFC} placeholder="all" /></Field>
        <Field label="Min attempts per circuit"><NumberInput value={minN} min={1} max={10} step={1} onChange={setMinN} /></Field>
      </div>
      <div className="metrics">
        <Metric k="Attempts" v={u.length} />
        <Metric k="Median gain" v={u.length ? `${signed(median(u.map((r: any) => r.gain)))}s` : "–"} />
        <Metric k="Success rate" v={u.length ? pct(u.filter((r: any) => r.success).length / u.length) : "–"} />
        <Metric k="Median gap before" v={u.length ? `${num(median(u.map((r: any) => r.gap_before)))}s` : "–"} />
      </div>
      <div className="row"><Card><Chart ec={charts.bar} /></Card><Card><Chart ec={charts.sc} /></Card></div>
      <h4>By circuit</h4>
      <Table rows={byCirc} rowKey={(r) => r.circuit} cols={[
        { key: "circuit", label: "circuit" }, { key: "attempts", label: "attempts", num: true },
        { key: "median_gain", label: "median gain (s)", num: true, fmt: (v) => signed(v, 2) },
        { key: "mean_gain", label: "mean gain (s)", num: true, fmt: (v) => signed(v, 2) },
        { key: "success", label: "success", num: true, bar: [0, 1], fmt: (v) => pct(v) },
        { key: "gap", label: "median gap before (s)", num: true, fmt: (v) => num(v, 2) },
      ]} />
    </div>
  );
}

function Overtaking({ I }: { I: any }) {
  const om = I.overtake;
  const seasons = Object.keys(om.season).map(Number).sort().reverse();
  const [season, setSeason] = useState(seasons[0]);
  const [adv, setAdv] = useState(0.5);
  const [gap, setGap] = useState(0.6);
  const p = (c: string, a: number, g: number) => 1 / (1 + Math.exp(-(om.intercept + (om.circuit[c] ?? 0) + (om.season[String(season)] ?? 0) + om.b_adv * a + om.b_gap * g)));
  const table = Object.keys(om.circuit).map((c) => ({ circuit: c, n: om.n[c] ?? 0, raw: om.rate[c], p: p(c, adv, gap) })).sort((a, b) => a.p - b.p);
  const [sel, setSel] = useState<string[]>([table[0].circuit, table[Math.floor(table.length / 2)].circuit, table[table.length - 1].circuit]);
  const chart = useMemo(() => {
    const xs = Array.from({ length: 81 }, (_, i) => -1 + i * 0.05);
    const ec = new EC({ title: `Overtaking probability at ${gap.toFixed(1)} s gap`, height: 400, xTitle: "pace advantage of the following car (s/lap)", yTitle: "P(pass this lap) %", yMin: 0 });
    sel.forEach((c, j) => ec.line(c, xs, xs.map((x) => p(c, x, gap) * 100), { color: PALETTE[j % PALETTE.length] }));
    ec.vline(adv, `${adv.toFixed(1)} s/lap`);
    return ec;
  }, [sel, gap, adv, season]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="stack">
      <div className="flex">
        <Field label="Season"><Select value={season} options={seasons} onChange={setSeason} /></Field>
        <Field label="Pace advantage (s/lap)"><NumberInput value={adv} min={0} max={3} step={0.1} onChange={setAdv} /></Field>
        <Field label="Gap (s)"><NumberInput value={gap} min={0.1} max={1} step={0.1} onChange={setGap} /></Field>
      </div>
      <div className="note">Probability that a car starting a lap this close behind, with this pace advantage, is ahead by the end of the
        lap. Logistic fit on every green-lap chance (gap &lt; 1 s): pace advantage from the lap model (car pace + tyres), circuit and
        season terms shrunk to the average. +1 s/lap multiplies the odds by {num(Math.exp(om.b_adv), 1)}; each 0.1 s of extra gap by
        {" "}{num(Math.exp(om.b_gap * 0.1), 2)}.</div>
      <div className="row r32">
        <Card>
          <div className="chart-head"><Options><Field label="Circuits"><MultiSelect value={sel} options={table.map((t) => t.circuit)} onChange={setSel} /></Field></Options></div>
          <Chart ec={chart} />
        </Card>
        <Table rows={table} rowKey={(r) => r.circuit} maxHeight={430} onRowClick={(r) => setSel(sel.includes(r.circuit) ? sel.filter((x) => x !== r.circuit) : [...sel, r.circuit])}
          selected={sel} cols={[
            { key: "circuit", label: "circuit" }, { key: "n", label: "chances", num: true },
            { key: "raw", label: "raw rate", num: true, fmt: (v) => num(v, 2) },
            { key: "p", label: "P(pass)", num: true, bar: [0, 0.4], fmt: (v) => pct(v) },
          ]} />
      </div>
    </div>
  );
}
