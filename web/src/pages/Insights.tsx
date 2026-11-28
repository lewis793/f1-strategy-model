import { useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { EC, PALETTE } from "../charts/ec";
import { useJSON } from "../lib/data";
import { mean, median, num, pct, signed } from "../lib/format";
import { records } from "../lib/records";
import { setParams, useRoute } from "../lib/router";
import { Card, Field, Metric, MultiSelect, NumberInput, Options, Segmented, Select, SideSlot, Slider, Table, Tabs } from "../ui/controls";

const TABS = ["Team strategy scorecard", "Undercuts", "Overtaking", "Wet races"] as const;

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
      {tab === "Wet races" && <WetRaces />}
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


const WET_COLOR = "#4FC3F7";
const SLICK_COLOR = "#FFB74D";

function WetRaces() {
  const { data: W, error } = useJSON<any>("wet.json");
  const route = useRoute();
  const races: any[] = W?.races ?? [];
  const key = races.some((r) => r.key === route.params.wet) ? route.params.wet : races[races.length - 1]?.key;
  const R = races.find((r) => r.key === key);
  const [dirF, setDirF] = useState("all");
  const charts = useMemo(() => {
    if (!R) return null;
    const L = R.laps;
    const pace = new EC({ title: `${R.race}: pace on each tyre type vs dry pace`, height: 360, xTitle: "lap", yTitle: "% slower than dry",
      y2Title: "share of field on inters/wets (%)", xMin: 1, xMax: R.total });
    let start: number | null = null;
    L.lap.forEach((lap: number, i: number) => {
      if (L.neutral[i] && start === null) start = lap;
      const last = i === L.lap.length - 1;
      if (start !== null && (!L.neutral[i] || last)) {
        pace.vband(start, L.neutral[i] ? lap : lap - 1, "SC/VSC");
        start = null;
      }
    });
    pace.line("share on inters/wets", L.lap, L.share_wet.map((v: number) => v * 100), { color: "#90A4AE", area: 0.12, yAxis: 1, width: 1, step: true });
    pace.line("inters/wets (median)", L.lap, L.wet_pct, { color: WET_COLOR, symbol: "circle" });
    pace.line("slicks (median)", L.lap, L.slick_pct, { color: SLICK_COLOR, symbol: "circle" });
    for (const [d, lap] of Object.entries<any>(R.signals ?? {})) {
      if (lap) pace.vline(lap, d === "to_wet" ? "inters faster" : "slicks faster", d === "to_wet" ? WET_COLOR : SLICK_COLOR);
    }
    const sw = R.switches.filter((x: any) => x.main && x.gain !== null && x.offset !== null && (dirF === "all" || x.dir === dirF));
    const gain = new EC({ title: "Switch timing vs time gained (vs field median, across the transition)", height: 320, tooltip: "item",
      xTitle: "laps after the first car was faster on the new tyre", yTitle: "s gained", zoom: null });
    for (const d of ["to_slick", "to_wet"]) {
      const x = sw.filter((e: any) => e.dir === d);
      if (x.length) {
        gain.scatter(d === "to_slick" ? "to slicks" : "to inters/wets", x.map((e: any) => e.offset), x.map((e: any) => e.gain),
          { color: d === "to_slick" ? SLICK_COLOR : WET_COLOR, labels: x.map((e: any) => `${e.driver} lap ${e.lap}`), size: 9 });
      }
    }
    gain.hline(0);
    return { pace, gain };
  }, [R, dirF]);
  const overlapRows = useMemo(() => records(W?.overlap), [W]);
  const overlap = useMemo(() => {
    if (!overlapRows.length) return null;
    const ec = new EC({ title: "Laps with both tyre types on track: which was faster?", height: 340, tooltip: "item",
      xTitle: "slicks: % slower than dry", yTitle: "inters/wets: % slower than dry", zoom: null });
    const groups: [string, boolean, string][] = [["slicks faster", true, SLICK_COLOR], ["inters/wets faster", false, WET_COLOR]];
    for (const [lab, val, c] of groups) {
      const x = overlapRows.filter((r: any) => r.slick_faster === val);
      ec.scatter(lab, x.map((r: any) => r.slick_pct), x.map((r: any) => r.wet_pct), { color: c, labels: x.map((r: any) => `${r.race} lap ${r.lap}`) });
    }
    return ec;
  }, [overlapRows]);
  if (error) return <div className="err">{error}</div>;
  if (!W) return <div className="skeleton" />;
  const rules = records(W.rules);
  const sw = (R?.switches ?? []).filter((x: any) => dirF === "all" || x.dir === dirF);
  const ruleName: Record<string, string> = { slick_pct: "slicks' % off dry pace", wet_pct: "inters' % off dry pace",
    rain3: "rain (last 3 laps)", share_wet: "share of field on inters" };
  const seasons = races.map((r) => r.season);
  return (
    <>
      <div className="note">{races.length} races with wet running ({Math.min(...seasons)}–{Math.max(...seasons)}). Pace is the median lap
        of cars on each tyre type (green laps, no pit laps) relative to a dry reference: the 25th percentile of clean dry laps in the same
        race, else the same circuit in the nearest season. The vertical line marks the first lap a car on the new tyre type beat the
        median car still on the old one.</div>
      <div className="flex">
        <Field label="Race">
          <Select value={key} options={races.map((r) => r.key)} onChange={(k) => setParams({ wet: k })}
            format={(k) => { const r = races.find((x) => x.key === k); return r ? `${r.race} · ${r.wet_laps} wet laps` : k; }} />
        </Field>
        <Field label="Switches">
          <Segmented value={dirF} options={["all", "to_wet", "to_slick"]} onChange={setDirF}
            format={(d) => ({ all: "All", to_wet: "To inters", to_slick: "To slicks" } as Record<string, string>)[d]} />
        </Field>
      </div>
      {R && (
        <div className="metrics">
          <Metric k="Laps" v={R.total} />
          <Metric k="Dry reference" v={R.ref ? `${num(R.ref, 1)} s` : "–"} title={R.ref_src} />
          <Metric k="Switches to inters" v={R.switches.filter((x: any) => x.dir === "to_wet").length} />
          <Metric k="Switches to slicks" v={R.switches.filter((x: any) => x.dir === "to_slick").length} />
          <Metric k="Source" v={R.source === "fastf1" ? "F1 archive" : "OpenF1"} />
        </div>
      )}
      {charts && <Card><Chart ec={charts.pace} /></Card>}
      <div className="row">
        {charts && <Card><Chart ec={charts.gain} /></Card>}
        <Card>
          <Table rows={sw} rowKey={(r: any) => `${r.driver}-${r.dir}-${r.lap}`} maxHeight={320} cols={[
            { key: "driver", label: "driver" },
            { key: "dir", label: "switch", fmt: (v) => (v === "to_wet" ? "→ inters/wets" : "→ slicks") },
            { key: "lap", label: "lap", num: true },
            { key: "offset", label: "vs first faster", num: true, fmt: (v) => (v === null ? "–" : signed(v, 0)) },
            { key: "gain", label: "gained (s)", num: true, fmt: (v) => (v === null ? "–" : signed(v, 1)) },
          ]} />
        </Card>
      </div>
      <h2>Can the crossover be predicted?</h2>
      <div className="note">{overlapRows.length} laps across {new Set(overlapRows.map((r: any) => r.race)).size} races had at least two
        cars on each tyre type: the only laps where the crossover is seen directly. Each rule below picks the faster tyre from one
        number (slicks faster below a threshold), fitted on all other races and tested on the held-out one. A rule worth trusting needs
        to beat the baseline clearly.</div>
      <div className="row">
        {overlap && <Card><Chart ec={overlap} /></Card>}
        <Card>
          <Table rows={rules} rowKey={(r: any) => r.feature} cols={[
            { key: "feature", label: "rule: slicks faster when … is low", fmt: (v) => ruleName[v] ?? v },
            { key: "races", label: "races", num: true },
            { key: "accuracy", label: "held-out accuracy", num: true, fmt: (v) => pct(v) },
            { key: "thr_min", label: "threshold range", num: true,
              fmt: (v, r: any) => (v === null ? "–" : `${num(v, 2)} – ${num(r.thr_max, 2)}`) },
          ]} />
        </Card>
      </div>
    </>
  );
}
