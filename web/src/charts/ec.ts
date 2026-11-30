// ECharts option builder with one consistent technical style (port of f1strat/echarts.py).
// In-chart interactivity: crosshair tooltips, scroll/drag zoom + range slider, box zoom,
// reset, data view, PNG export, legend all/inverse, hover-to-focus. Entrance animation:
// lines draw left→right, bars grow, points pop, series staggered.

export const MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
export const FG = "#C9CED6";
export const MUTED = "#7D8590";
export const GRID = "#222731";
export const AXIS = "#3A404C";
export const BG_TIP = "#11141A";
export const PALETTE = ["#4FC3F7", "#FF8A65", "#BA68C8", "#81C784", "#F06292", "#FFD54F", "#4DB6AC", "#A1887F",
  "#90A4AE", "#DCE775", "#7986CB", "#E57373"];
export const COMPOUND_COLOR: Record<string, string> = {
  SOFT: "#E8002D", MEDIUM: "#FFD12E", HARD: "#E6E6E6", INTERMEDIATE: "#43B02A", WET: "#0067AD",
};
export const EVENT_COLOR: Record<string, string> = {
  SC: "rgba(255,200,0,0.14)", VSC: "rgba(255,140,0,0.11)", RED: "rgba(225,6,0,0.16)",
};
const ABBR: Record<string, string> = { SOFT: "S", MEDIUM: "M", HARD: "H", INTERMEDIATE: "I", WET: "W" };
const DECAL = { symbol: "rect", symbolSize: 1, dashArrayX: [1, 0], dashArrayY: [2, 5], rotation: 0.8,
  color: "rgba(0,0,0,0.38)" };

const r3 = (v: any) => (v === null || v === undefined || !Number.isFinite(v) ? null : Math.round(v * 1000) / 1000);

function axis(kind: "value" | "category", name: string, o: any = {}): any {
  const a: any = {
    type: kind, name, nameLocation: "middle", nameTextStyle: { color: MUTED, fontFamily: MONO },
    axisLine: { lineStyle: { color: AXIS } }, axisTick: { lineStyle: { color: AXIS } },
    axisLabel: { color: MUTED, fontFamily: MONO, fontSize: 11 },
    splitLine: { lineStyle: { color: GRID, type: "dashed" } }, inverse: !!o.inverse,
  };
  if (o.data) {
    a.data = o.data;
    a.splitLine = { show: false };
  }
  if (kind === "value") a.scale = o.scale ?? true;
  if (o.min !== undefined && o.min !== null) a.min = o.min;
  if (o.max !== undefined && o.max !== null) a.max = o.max;
  if (o.position) a.position = o.position;
  return a;
}

export type ECOpts = {
  title?: string; height?: number; xTitle?: string; yTitle?: string; xCats?: string[]; yCats?: string[];
  yInverse?: boolean; xMin?: number; xMax?: number; yMin?: number; yMax?: number; zoom?: "x" | "xy" | null; left?: number;
  tooltip?: "axis" | "item"; legend?: boolean; y2Title?: string; yScale?: boolean;
};

export class EC {
  title: string; height: number; tooltip: "axis" | "item"; legend: boolean; zoom: "x" | "xy" | null; left: number;
  x: any; y: any[]; xExtra: any[] = []; series: any[] = []; areas: any[] = []; lines: any[] = [];

  constructor(o: ECOpts = {}) {
    this.title = o.title ?? "";
    this.height = o.height ?? 340;
    this.tooltip = o.tooltip ?? "axis";
    this.legend = o.legend ?? true;
    this.zoom = o.zoom === undefined ? "x" : o.zoom;
    this.left = o.left ?? 64;
    this.x = axis(o.xCats ? "category" : "value", o.xTitle ?? "", { data: o.xCats, min: o.xMin, max: o.xMax });
    this.x.nameGap = 26;
    this.y = [axis(o.yCats ? "category" : "value", o.yTitle ?? "",
      { data: o.yCats, inverse: o.yInverse, min: o.yMin, max: o.yMax, scale: o.yScale ?? true })];
    this.y[0].nameGap = 44;
    if (o.y2Title !== undefined) {
      const y2 = axis("value", o.y2Title, { position: "right" });
      y2.splitLine = { show: false };
      y2.nameGap = 40;
      this.y.push(y2);
    }
  }

  private add(s: any, group?: string | null) {
    s._group = group === undefined ? s.name : group;
    this.series.push(s);
    return s;
  }

  line(name: string, x: number[] | string[], y: number[], o: any = {}) {
    const data = (x as any[]).map((xi, i) => [xi, r3(y[i])]);
    const w = o.width ?? 2;
    const s: any = {
      type: "line", name, data, yAxisIndex: o.yAxis ?? 0, z: o.z ?? 2, showSymbol: !!o.symbol,
      symbol: o.symbol ?? "circle", symbolSize: 5, smooth: !!o.smooth, step: o.step ? "end" : false,
      lineStyle: { width: w, type: o.dash ?? "solid" }, emphasis: { focus: "series", lineStyle: { width: w + 1 } },
    };
    if (o.color) {
      s.itemStyle = { color: o.color };
      s.lineStyle.color = o.color;
    }
    if (o.area) s.areaStyle = { opacity: o.area };
    if (o.stack) s.stack = o.stack;
    if (o.silent) s.silent = true;
    return this.add(s, o.group);
  }

  scatter(name: string, x: (number | string)[], y: number[], o: any = {}) {
    const data = x.map((xi, i) => {
      const it: any = { value: [xi, r3(y[i])] };
      if (o.labels) it.name = String(o.labels[i]);
      if (o.colors) it.itemStyle = { color: o.colors[i] };
      return it;
    });
    const s: any = {
      type: "scatter", name, data, symbol: o.symbol ?? "circle", symbolSize: o.size ?? 7, z: o.z ?? 3,
      yAxisIndex: o.yAxis ?? 0, xAxisIndex: o.xAxis ?? 0, itemStyle: { opacity: o.opacity ?? 0.85 },
      emphasis: { focus: "series" }, animationEasing: "elasticOut",
    };
    if (o.color) s.itemStyle.color = o.color;
    if (o.border) Object.assign(s.itemStyle, { borderColor: o.border, borderWidth: 1 });
    if (o.labels) s.tooltip = { trigger: "item", formatter: "{a}<br/>{b}<br/>{c}" };
    return this.add(s, o.group);
  }

  bar(name: string, x: (number | string)[], y: number[], o: any = {}) {
    let data: any[] = y.map((v, i) => {
      const it: any = { value: r3(v) };
      if (o.colors) it.itemStyle = { color: o.colors[i] };
      if (o.tips) it.name = String(o.tips[i]);
      return it;
    });
    if (this.x.type === "value" && this.y[0].type === "value") data = data.map((d, i) => ({ ...d, value: [x[i], d.value] }));
    const s: any = { type: "bar", name, data, yAxisIndex: o.yAxis ?? 0, emphasis: { focus: "series" } };
    if (o.stack) s.stack = o.stack;
    if (o.color) s.itemStyle = { color: o.color };
    if (o.barWidth) s.barMaxWidth = o.barWidth;
    if (o.tips) s.tooltip = { trigger: "item", formatter: "{b}" };
    return this.add(s, o.group);
  }

  /** shaded band between lo and hi (stacked areas, hidden from the tooltip) */
  band(name: string, x: number[], lo: number[], hi: number[], color: string, opacity = 0.13) {
    const key = "band:" + name;
    const base = { type: "line", stack: key, symbol: "none", silent: true, z: 1, lineStyle: { opacity: 0 },
      tooltip: { show: false }, emphasis: { disabled: true } };
    this.add({ ...base, name, data: x.map((xi, i) => [xi, r3(lo[i])]) }, name);
    this.add({ ...base, name, data: x.map((xi, i) => [xi, r3(hi[i] - lo[i])]),
      areaStyle: { color, opacity } }, name);
  }

  /** box plot per category, optional jittered points with labels */
  box(name: string, groups: Record<string, number[]>, o: { points?: boolean; labels?: Record<string, string[]>;
      colors?: string[]; pointSize?: number } = {}) {
    const cats = Object.keys(groups);
    const prevName = this.x.name;
    this.x = { ...axis("category", prevName, { data: cats }), nameGap: 26 };
    const pal = o.colors ?? PALETTE;
    const data = cats.map((c, i) => {
      const v = groups[c].filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
      if (!v.length) return [null, null, null, null, null];
      const q = (p: number) => {
        const k = p * (v.length - 1), lo = Math.floor(k), hi = Math.ceil(k);
        return v[lo] + (v[hi] - v[lo]) * (k - lo);
      };
      const q1 = q(0.25), med = q(0.5), q3 = q(0.75), iqr = q3 - q1;
      const lo = v.find((x) => x >= q1 - 1.5 * iqr)!, hi = [...v].reverse().find((x) => x <= q3 + 1.5 * iqr)!;
      const col = pal[i % pal.length];
      return { value: [lo, q1, med, q3, hi].map(r3), itemStyle: { color: col + "33", borderColor: col } };
    });
    this.add({ type: "boxplot", name, data, boxWidth: [8, 36], tooltip: { trigger: "item" } }, name);
    if (o.points !== false) {
      this.xExtra.push({ type: "value", show: false, min: -0.5, max: cats.length - 0.5 });
      let seed = 1;
      const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
      cats.forEach((c, i) => {
        const v = groups[c];
        const col = pal[i % pal.length];
        this.scatter(c, v.map(() => i + (rnd() - 0.5) * 0.44), v, { color: col, size: o.pointSize ?? 5, xAxis: 1,
          opacity: 0.55, labels: o.labels?.[c], group: name });
      });
    }
    this.tooltip = "item";
  }

  vband(x0: number, x1: number, label = "", color = "rgba(255,200,0,0.14)") {
    this.areas.push([{ name: label, xAxis: x0, itemStyle: { color } }, { xAxis: x1 }]);
  }

  hline(y: number, label = "", color = "#6B7280") {
    this.lines.push({ yAxis: y, name: label, lineStyle: { color, type: "dashed" } });
  }

  vline(x: number, label = "", color = "#6B7280") {
    this.lines.push({ xAxis: x, name: label, lineStyle: { color, type: "dashed" } });
  }

  option(highlight?: string | null): any {
    const series = this.series.map((s0, idx) => {
      const { _group: g, ...s } = s0;
      if (highlight && g !== null && g !== undefined && g !== highlight && s.type !== "boxplot") {
        s.lineStyle = { ...(s.lineStyle || {}), opacity: 0.15 };
        s.itemStyle = { ...(s.itemStyle || {}), opacity: 0.15 };
        if (s.areaStyle) s.areaStyle = { ...s.areaStyle, opacity: 0.04 };
      }
      if (!s.silent && s.animationDelay === undefined) s.animationDelay = 70 * Math.min(idx, 10);
      return s;
    });
    if (series.length && (this.areas.length || this.lines.length)) {
      const f = series[0];
      if (this.areas.length)
        f.markArea = { silent: true, data: this.areas,
          label: { color: MUTED, fontFamily: MONO, fontSize: 10, position: "insideTop" } };
      if (this.lines.length)
        f.markLine = { silent: true, symbol: "none", data: this.lines,
          label: { color: MUTED, fontFamily: MONO, fontSize: 10, formatter: "{b}" } };
    }
    const names: string[] = [];
    for (const s of series) if (s.name && !names.includes(s.name) && !s.silent && s.type !== "boxplot") names.push(s.name);
    const top = this.title ? 30 : 8;
    const hasLegend = this.legend && names.length > 1;
    const small = this.height < 240;
    // Phones: no toolbox (box zoom and data view are desktop tools), tighter margins, and no
    // drag-to-pan inside the plot, which would fight with scrolling the page.
    const phone = typeof window !== "undefined" && window.matchMedia("(max-width: 600px)").matches;
    const feature: any = small
      ? { restore: { title: "reset" }, saveAsImage: { title: "png", backgroundColor: "#0E1014", pixelRatio: 2 } }
      : {
          dataZoom: { yAxisIndex: "none", title: { zoom: "box zoom", back: "undo zoom" } },
          restore: { title: "reset" },
          dataView: { readOnly: true, title: "data", backgroundColor: BG_TIP, textareaColor: BG_TIP, textColor: FG,
            buttonColor: "#E10600" },
          saveAsImage: { title: "png", backgroundColor: "#0E1014", pixelRatio: 2 },
        };
    const xAxes = [this.x, ...this.xExtra];
    const o: any = {
      backgroundColor: "transparent", animation: true, animationDuration: 1100, animationEasing: "cubicOut",
      animationDurationUpdate: 380, animationEasingUpdate: "cubicInOut", animationThreshold: 4000,
      textStyle: { fontFamily: MONO, color: FG },
      title: { text: this.title, left: 4, top: 2, textStyle: { color: FG, fontFamily: MONO, fontSize: phone ? 12 : 13, fontWeight: "normal",
        width: phone ? window.innerWidth - 70 : undefined, overflow: phone ? "truncate" : undefined } },
      grid: { left: this.left, right: this.y.length > 1 ? (phone ? 70 : 96) : (phone ? 16 : 40), top: top + (hasLegend ? 26 : 8), bottom: this.zoom ? 68 : 44 },
      tooltip: { trigger: this.tooltip, confine: true, backgroundColor: BG_TIP, borderColor: AXIS,
        textStyle: { color: FG, fontFamily: MONO, fontSize: 11 },
        axisPointer: { type: "cross", lineStyle: { color: MUTED, type: "dashed" }, crossStyle: { color: MUTED },
          label: { backgroundColor: "#2A2F3A", fontFamily: MONO } } },
      toolbox: { show: !phone, orient: "vertical", right: 0, top: "middle", itemSize: 12, itemGap: 9,
        iconStyle: { borderColor: MUTED }, emphasis: { iconStyle: { borderColor: FG } }, feature },
      xAxis: xAxes.length > 1 ? xAxes : xAxes[0],
      yAxis: this.y.length > 1 ? this.y : this.y[0],
      series, color: PALETTE,
    };
    if (hasLegend)
      o.legend = { type: "scroll", data: names, top: top - 2, left: 4, right: phone ? 4 : 40,
        textStyle: { color: FG, fontFamily: MONO, fontSize: 11 }, inactiveColor: "#444A55",
        pageTextStyle: { color: MUTED }, selector: [{ type: "all", title: "all" }, { type: "inverse", title: "inv" }],
        selectorLabel: { color: MUTED, borderColor: AXIS, fontFamily: MONO, fontSize: 10 }, itemWidth: 14, itemHeight: 8 };
    if (this.zoom) {
      o.dataZoom = [
        ...(phone ? [] : [{ type: "inside", xAxisIndex: 0, filterMode: "none" }]),
        { type: "slider", xAxisIndex: 0, height: 14, bottom: 6, filterMode: "none", borderColor: AXIS,
          backgroundColor: "#14171D", fillerColor: "rgba(79,195,247,0.12)",
          handleStyle: { color: "#2A2F3A", borderColor: MUTED }, moveHandleSize: 4,
          dataBackground: { lineStyle: { color: AXIS }, areaStyle: { color: "#1B1F27" } },
          textStyle: { color: MUTED, fontFamily: MONO, fontSize: 10 } },
      ];
      if (this.zoom === "xy" && !phone)
        o.dataZoom.push({ type: "inside", yAxisIndex: 0, filterMode: "none", zoomOnMouseWheel: "shift",
          moveOnMouseMove: false });
    }
    return o;
  }
}

export type StintRow = [name: string, stints: [string, number, number][], ages: number[]];

/** Stint bars. Hatched = the stint started on a used set. Shaded = SC / VSC / red flag. */
export function stintChart(rows: StintRow[], total: number, events: [number, number, string][] = [],
                           highlight?: string | null, title = ""): EC {
  const names = rows.map((r) => r[0]);
  const left = Math.max(64, 14 + 7 * Math.max(0, ...names.map((n) => n.length)));
  const ec = new EC({ title, left, height: Math.max(150, 25 * rows.length + (title ? 96 : 74)), xTitle: "lap",
    yCats: names, yInverse: true, xMin: 0, xMax: total, tooltip: "item", legend: false });
  const kMax = Math.max(0, ...rows.map((r) => r[1].length));
  for (let k = 0; k < kMax; k++) {
    const data = rows.map(([name, stints, ages0]) => {
      if (k >= stints.length) return { value: null };
      const ages = ages0?.length ? ages0 : stints.map(() => 0);
      const [c, s, e] = stints[k];
      const a = ages[k] ?? 0, n = e - s + 1;
      const it: any = {
        value: n, name: `${name}<br/>${c.charAt(0) + c.slice(1).toLowerCase()}  laps ${s}–${e}  (${n})<br/>set age at start: ${a}`,
        itemStyle: { color: COMPOUND_COLOR[c] ?? "#888", borderColor: "#0E1014", borderWidth: 1,
          opacity: highlight && name !== highlight ? 0.18 : 1 },
        label: { show: n >= 3, position: "inside", formatter: `${ABBR[c] ?? "?"}${a ? `(${a})` : ""} ${n}`,
          color: c === "SOFT" || c === "WET" ? "#FFFFFF" : "#111111", fontFamily: MONO, fontSize: 10 },
      };
      if (a) it.itemStyle.decal = DECAL;
      return it;
    });
    ec.series.push({ type: "bar", stack: "stints", name: `stint ${k + 1}`, data, barMaxWidth: 18,
      tooltip: { formatter: "{b}" }, _group: null });
  }
  for (const [k0, k1, kind] of events) ec.vband(k0 - 1, k1, kind, EVENT_COLOR[kind] ?? "rgba(255,255,255,.08)");
  ec.y[0].axisLabel.fontSize = 11;
  return ec;
}
