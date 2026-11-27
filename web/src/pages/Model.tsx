import { useEffect, useMemo, useState } from "react";
import { Chart } from "../charts/Chart";
import { COMPOUND_COLOR, EC } from "../charts/ec";
import { getJSON, prefetch, slug, useJSON } from "../lib/data";
import { COMPOUNDS, pct, title } from "../lib/format";
import { setParams, useRoute } from "../lib/router";
import { Card, Field, MultiSelect, Options, Select, SideSlot, Slider, Table, Toggle } from "../ui/controls";

const DASH: Record<string, any> = { "2023": "dotted", "2024": [8, 3, 2, 3], "2025": "dashed", "2026": "solid" };

export default function ModelPage({ index }: { index: any }) {
  const route = useRoute();
  const circuits: string[] = Object.keys(index.circuits).sort();
  const circuit = route.params.circuit && index.circuits[route.params.circuit] ? route.params.circuit : "Silverstone";
  const [frac, setFrac] = useState(0.5);
  const { data: M } = useJSON<any>(`model/${slug(circuit)}.json`);
  const seasons = index.seasons.map(String) as string[];
  const [fSeasons, setFSeasons] = useState<string[]>(seasons);
  const [fCmp, setFCmp] = useState<string[]>(["Soft", "Medium", "Hard"]);
  const [rel, setRel] = useState(false);
  const [raw, setRaw] = useState(false);
  const [others, setOthers] = useState<string[]>([]);
  const [otherData, setOtherData] = useState<Record<string, any>>({});
  useEffect(() => {
    others.forEach((c) => getJSON(`model/${slug(c)}.json`).then((d) => setOtherData((o) => ({ ...o, [c]: d }))));
  }, [others]);

  const curves = useMemo(() => {
    if (!M) return null;
    const f = String(M.fractions.reduce((a: number, b: number) => (Math.abs(b - frac) < Math.abs(a - frac) ? b : a)));
    const ec = new EC({ title: "Compound pace and degradation by season", height: 460, xTitle: "tyre life (laps), capped at observed life",
      yTitle: rel ? "vs medium of same age (s)" : "lap-time delta (s), fuel removed", xMin: 1, zoom: "xy" });
    for (const s of fSeasons) {
      const cur = M.curves[s]?.[f];
      if (!cur) continue;
      for (const c of COMPOUNDS) {
        if (!fCmp.includes(title(c)) || !cur[c]) continue;
        const y = cur[c].map((v: number, i: number) => (rel ? v - (cur.MEDIUM?.[i] ?? NaN) : v));
        ec.line(`${s} ${c[0]}`, y.map((_: any, i: number) => i + 1), y, { color: COMPOUND_COLOR[c], dash: DASH[s] });
        const r = M.raw[s]?.[c];
        if (raw && !rel && r) ec.scatter(`${s} ${c[0]}`, r.life, r.d, { color: COMPOUND_COLOR[c], symbol: "emptyCircle", size: 9, labels: r.n.map((n: number) => `real laps, n=${n}`) });
      }
    }
    return ec;
  }, [M, frac, fSeasons, fCmp, rel, raw]);

  const pitChart = useMemo(() => {
    if (!M) return null;
    const groups: Record<string, number[]> = {};
    for (const [c, d] of [[circuit, M] as const, ...others.filter((o) => o !== circuit && otherData[o]).map((o) => [o, otherData[o]] as const)])
      for (const [s, v] of Object.entries<number[]>(d.pit_loss)) groups[`${c.slice(0, 10)} ${s.slice(2)}`] = v;
    const ec = new EC({ title: "Green-flag pit loss", height: 320, yTitle: "s", zoom: null });
    ec.box("pit loss", groups, { pointSize: 4 });
    if (Object.keys(groups).length > 6) ec.x.axisLabel.rotate = 30;
    return ec;
  }, [M, others, otherData, circuit]);

  const sc = circuits.map((c) => ({ circuit: c, races: index.circuits[c].sc.races_observed, ...index.circuits[c].sc }))
    .sort((a, b) => b.p_any - a.p_any);

  return (
    <>
      <SideSlot>
        <h3>Circuit</h3>
        <Field label="Circuit"><Select value={circuit} options={circuits} onChange={(v) => setParams({ circuit: v })} onHover={(v) => prefetch(`model/${slug(v)}.json`)} /></Field>
        <Field label="Race progress" value={frac.toFixed(1)}><Slider value={frac} min={0.1} max={0.9} step={0.1} onChange={setFrac} /></Field>
      </SideSlot>
      <h1>Tyre model — {circuit}</h1>
      {!M ? <div className="skeleton" /> : (
        <>
          <Card>
            <div className="chart-head">
              <Options>
                <Field label="Seasons"><MultiSelect value={fSeasons} options={seasons} onChange={setFSeasons} /></Field>
                <Field label="Compounds"><MultiSelect value={fCmp} options={["Soft", "Medium", "Hard"]} onChange={setFCmp} /></Field>
                <Toggle on={rel} onChange={setRel}>Relative to medium</Toggle>
                <Toggle on={raw} onChange={setRaw}>Overlay the real laps</Toggle>
              </Options>
            </div>
            {curves && <Chart ec={curves} />}
          </Card>
          {raw && <div className="note">Open circles: real clean laps, median per 3-lap tyre-life bin, relative to each driver's median lap in
            that race. Only drivers who ran long stints reach the right side.</div>}
          <div className="row" style={{ marginTop: 16 }}>
            <div className="stack">
              <h4>Clean laps in the data</h4>
              <Table rows={M.counts} rowKey={(r: any) => `${r.season}-${r.compound}`} cols={[
                { key: "season", label: "season" }, { key: "compound", label: "compound", fmt: (v) => title(v) },
                { key: "laps", label: "laps", num: true }, { key: "max_life", label: "max life", num: true },
              ]} maxHeight={300} />
              <Card>
                <div className="chart-head"><Options><Field label="Compare circuits"><MultiSelect value={others} options={circuits.filter((c) => c !== circuit)} onChange={setOthers} placeholder="just this one" /></Field></Options></div>
                {pitChart && <Chart ec={pitChart} />}
              </Card>
            </div>
            <div className="stack">
              <h4>Neutralisation risk by circuit <span className="note">(per race, shrunk to the average)</span></h4>
              <Table rows={sc} rowKey={(r: any) => r.circuit} maxHeight={640} onRowClick={(r: any) => setParams({ circuit: r.circuit })} selected={[circuit]} cols={[
                { key: "circuit", label: "circuit" }, { key: "races", label: "races", num: true },
                { key: "p_any", label: "any", num: true, bar: [0, 1], fmt: (v) => pct(v) },
                { key: "p_SC", label: "SC", num: true, fmt: (v) => pct(v) }, { key: "p_VSC", label: "VSC", num: true, fmt: (v) => pct(v) },
                { key: "p_RED", label: "red", num: true, fmt: (v) => pct(v) },
              ]} />
            </div>
          </div>
        </>
      )}
    </>
  );
}
