"""Apache ECharts charts for the Streamlit app (``st.echarts_chart``).

Everything interactive happens inside the chart, in the browser, without a Streamlit
rerun: crosshair tooltips, scroll/drag zoom on the lap axis plus a range slider, box
zoom and reset from the toolbox, click a legend entry to hide a series (or "all" /
"inverse" to isolate one), hover a series to fade the others, a data view and PNG
export. Specs are plain JSON (no JS callbacks), so they also work in the static stlite
build.

    ec = EC("Race trace", x_title="lap", y_title="s")
    ec.line("M-H", laps, gap, color="#4FC3F7")
    show(ec, key="trace")
"""

from __future__ import annotations

import math

import numpy as np

MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
FG = "#C9CED6"
MUTED = "#7D8590"
GRID = "#222731"
AXIS = "#3A404C"
BG_TIP = "#11141A"

PALETTE = ["#4FC3F7", "#FF8A65", "#BA68C8", "#81C784", "#F06292", "#FFD54F", "#4DB6AC", "#A1887F",
           "#90A4AE", "#DCE775", "#7986CB", "#E57373"]


def _py(v):
    """JSON-safe: numpy → python, NaN/inf → None, rounded floats."""
    if isinstance(v, dict):
        return {k: _py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_py(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_py(x) for x in v.tolist()]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not math.isfinite(f) else round(f, 3)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _axis(kind, title, cats=None, inverse=False, scale=True, minv=None, maxv=None, pos=None, show=True):
    a = {"type": kind, "name": title, "nameLocation": "middle", "nameTextStyle": {"color": MUTED, "fontFamily": MONO},
         "axisLine": {"lineStyle": {"color": AXIS}}, "axisTick": {"lineStyle": {"color": AXIS}},
         "axisLabel": {"color": MUTED, "fontFamily": MONO, "fontSize": 11},
         "splitLine": {"lineStyle": {"color": GRID, "type": "dashed"}}, "inverse": inverse, "show": show}
    if cats is not None:
        a["data"] = list(cats)
        a["splitLine"] = {"show": False}
    if kind == "value":
        a["scale"] = scale
    if minv is not None:
        a["min"] = minv
    if maxv is not None:
        a["max"] = maxv
    if pos:
        a["position"] = pos
    return a


class EC:
    """A small builder for ECharts option objects with a consistent technical style."""

    def __init__(self, title: str = "", height: int = 340, x_title: str = "", y_title: str = "",
                 x_cats=None, y_cats=None, y_inverse: bool = False, x_min=None, x_max=None, y_min=None, y_max=None,
                 zoom: str | None = "x", tooltip: str = "axis", legend: bool = True, y2_title: str | None = None,
                 horizontal: bool = False, y_scale: bool = True):
        self.title, self.height, self.tooltip, self.legend = title, height, tooltip, legend
        self.zoom, self.horizontal = zoom, horizontal
        self.x = _axis("category" if x_cats is not None else "value", x_title, x_cats, minv=x_min, maxv=x_max)
        self.y = [_axis("category" if y_cats is not None else "value", y_title, y_cats, inverse=y_inverse,
                        minv=y_min, maxv=y_max, scale=y_scale)]
        self.x["nameGap"] = 26
        self.y[0]["nameGap"] = 44
        if y2_title is not None:
            y2 = _axis("value", y2_title, pos="right")
            y2["splitLine"] = {"show": False}
            y2["nameGap"] = 40
            self.y.append(y2)
        self.x_extra: list[dict] = []
        self.series: list[dict] = []
        self.marks: dict = {"area": [], "line": []}

    # ------------------------------------------------------------------ series
    def _add(self, s: dict, group: str | None):
        s["_group"] = group or s.get("name")
        self.series.append(s)
        return s

    def line(self, name, x, y, color=None, width=2.0, dash=None, step=False, symbol=None, smooth=False,
             area=None, y_axis=0, group=None, z=2):
        data = [[a, b] for a, b in zip(_py(list(x)), _py(list(y)))]
        s = {"type": "line", "name": name, "data": data, "yAxisIndex": y_axis, "z": z,
             "showSymbol": symbol is not None, "symbol": symbol or "circle", "symbolSize": 5,
             "smooth": smooth, "step": "end" if step else False,
             "lineStyle": {"width": width, "type": dash or "solid"},
             "emphasis": {"focus": "series", "lineStyle": {"width": width + 1}}}
        if color:
            s["itemStyle"] = {"color": color}
            s["lineStyle"]["color"] = color
        if area:
            s["areaStyle"] = {"opacity": area}
        return self._add(s, group)

    def scatter(self, name, x, y, color=None, colors=None, size=7, symbol="circle", labels=None, border=None,
                group=None, y_axis=0, x_axis=0, opacity=0.85, z=3):
        xs, ys = _py(list(x)), _py(list(y))
        data = []
        for i, (a, b) in enumerate(zip(xs, ys)):
            item = {"value": [a, b]}
            if labels is not None:
                item["name"] = str(labels[i])
            if colors is not None:
                item["itemStyle"] = {"color": colors[i]}
            data.append(item)
        s = {"type": "scatter", "name": name, "data": data, "symbol": symbol, "symbolSize": size, "z": z,
             "yAxisIndex": y_axis, "xAxisIndex": x_axis, "itemStyle": {"opacity": opacity},
             "emphasis": {"focus": "series"}}
        if color:
            s["itemStyle"]["color"] = color
        if border:
            s["itemStyle"].update({"borderColor": border, "borderWidth": 1})
        if labels is not None:
            s["tooltip"] = {"trigger": "item", "formatter": "{a}<br/>{b}<br/>{c}"}
        return self._add(s, group)

    def bar(self, name, cats_or_x, y, color=None, colors=None, stack=None, labels=None, y_axis=0, group=None,
            bar_width=None, tips=None):
        data = []
        for i, v in enumerate(_py(list(y))):
            item = {"value": v}
            if colors is not None:
                item["itemStyle"] = {"color": colors[i]}
            if tips is not None:
                item["name"] = str(tips[i])
            data.append(item)
        if self.x["type"] == "value" and self.y[0]["type"] == "value":
            data = [{**d, "value": [a, d["value"]]} for a, d in zip(_py(list(cats_or_x)), data)]
        s = {"type": "bar", "name": name, "data": data, "yAxisIndex": y_axis, "emphasis": {"focus": "series"}}
        if stack:
            s["stack"] = stack
        if color:
            s["itemStyle"] = {"color": color}
        if bar_width:
            s["barMaxWidth"] = bar_width
        if tips is not None:
            s["tooltip"] = {"trigger": "item", "formatter": "{b}"}
        return self._add(s, group)

    def band(self, name, x, lo, hi, color, opacity=0.13, group=None):
        """Shaded band between ``lo`` and ``hi`` (stacked areas; hidden from the tooltip)."""
        xs = _py(list(x))
        lo_, hi_ = np.asarray(lo, float), np.asarray(hi, float)
        key = f"band:{name}"
        base = {"type": "line", "stack": key, "symbol": "none", "silent": True, "z": 1,
                "lineStyle": {"opacity": 0}, "tooltip": {"show": False}, "emphasis": {"disabled": True}}
        self._add({**base, "name": name, "data": [[a, b] for a, b in zip(xs, _py(lo_))]}, group or name)
        self._add({**base, "name": name, "data": [[a, b] for a, b in zip(xs, _py(hi_ - lo_))],
                   "areaStyle": {"color": color, "opacity": opacity}}, group or name)

    def box(self, name, groups: dict, colors=None, points: bool = True, labels: dict | None = None,
            point_size=5):
        """Box plot per category (keys of ``groups``) with optional jittered points."""
        cats = list(groups)
        self.x = {**_axis("category", self.x.get("name", ""), cats), "nameGap": 26}
        rng = np.random.default_rng(0)
        data = []
        for i, c in enumerate(cats):
            v = np.asarray(groups[c], float)
            v = v[np.isfinite(v)]
            if not len(v):
                data.append([None] * 5)
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            iqr = q3 - q1
            lo, hi = v[v >= q1 - 1.5 * iqr].min(), v[v <= q3 + 1.5 * iqr].max()
            col = (colors or PALETTE)[i % len(colors or PALETTE)]
            data.append({"value": _py([lo, q1, med, q3, hi]), "itemStyle": {"color": col + "33", "borderColor": col}})
        self._add({"type": "boxplot", "name": name, "data": data, "boxWidth": [8, 36],
                   "tooltip": {"trigger": "item"}}, name)
        if points:
            self.x_extra.append({"type": "value", "show": False, "min": -0.5, "max": len(cats) - 0.5})
            for i, c in enumerate(cats):
                v = np.asarray(groups[c], float)
                col = (colors or PALETTE)[i % len(colors or PALETTE)]
                jit = i + rng.uniform(-0.22, 0.22, len(v))
                self.scatter(c, jit, v, color=col, size=point_size, x_axis=1, opacity=0.55,
                             labels=(labels or {}).get(c), group=name)
        self.tooltip = "item"

    # ------------------------------------------------------------------ decorations
    def vband(self, x0, x1, label="", color="rgba(255,200,0,0.14)"):
        self.marks["area"].append([{"name": label, "xAxis": _py(x0), "itemStyle": {"color": color}},
                                   {"xAxis": _py(x1)}])

    def hline(self, y, color="#6B7280", label=""):
        self.marks["line"].append({"yAxis": _py(y), "name": label, "lineStyle": {"color": color, "type": "dashed"}})

    def vline(self, x, color="#6B7280", label=""):
        self.marks["line"].append({"xAxis": _py(x), "name": label, "lineStyle": {"color": color, "type": "dashed"}})

    # ------------------------------------------------------------------ spec
    def spec(self, highlight: str | None = None) -> dict:
        series = []
        for s in self.series:
            s = dict(s)
            g = s.pop("_group", None)
            if highlight and g is not None and g != highlight and s.get("type") != "boxplot":
                s["lineStyle"] = {**s.get("lineStyle", {}), "opacity": 0.15}
                s["itemStyle"] = {**s.get("itemStyle", {}), "opacity": 0.15}
                if "areaStyle" in s:
                    s["areaStyle"] = {**s["areaStyle"], "opacity": 0.04}
            if not s.get("silent"):
                s.setdefault("animationDelay", 70 * min(len(series), 10))
            if s.get("type") == "scatter":
                s.setdefault("animationEasing", "elasticOut")
            series.append(s)
        if series and (self.marks["area"] or self.marks["line"]):
            first = series[0]
            if self.marks["area"]:
                first["markArea"] = {"silent": True, "data": self.marks["area"],
                                     "label": {"color": MUTED, "fontFamily": MONO, "fontSize": 10,
                                               "position": "insideTop"}}
            if self.marks["line"]:
                first["markLine"] = {"silent": True, "symbol": "none", "data": self.marks["line"],
                                     "label": {"color": MUTED, "fontFamily": MONO, "fontSize": 10,
                                               "formatter": "{b}"}}
        names = []
        for s in series:
            if s.get("name") and s["name"] not in names and not s.get("silent") and s.get("type") != "boxplot":
                names.append(s["name"])
        top = 30 if self.title else 8
        has_legend = self.legend and len(names) > 1
        x_axes = [self.x] + self.x_extra
        o = {
            "backgroundColor": "transparent",
            # entrance: lines draw left to right, bars grow, points pop in; series staggered
            "animation": True, "animationDuration": 1100, "animationEasing": "cubicOut",
            "animationDurationUpdate": 380, "animationEasingUpdate": "cubicInOut", "animationThreshold": 4000,
            "textStyle": {"fontFamily": MONO, "color": FG},
            "title": {"text": self.title, "left": 4, "top": 2,
                      "textStyle": {"color": FG, "fontFamily": MONO, "fontSize": 13, "fontWeight": "normal"}},
            "grid": {"left": 64, "right": 96 if len(self.y) > 1 else 40, "top": top + (26 if has_legend else 8),
                     "bottom": 68 if self.zoom else 44, "containLabel": False},
            "tooltip": {"trigger": self.tooltip, "confine": True, "backgroundColor": BG_TIP, "borderColor": AXIS,
                        "textStyle": {"color": FG, "fontFamily": MONO, "fontSize": 11},
                        "axisPointer": {"type": "cross", "lineStyle": {"color": MUTED, "type": "dashed"},
                                        "crossStyle": {"color": MUTED},
                                        "label": {"backgroundColor": "#2A2F3A", "fontFamily": MONO}}},
            "toolbox": {"orient": "vertical", "right": 0, "top": "middle", "itemSize": 12, "itemGap": 9,
                        "iconStyle": {"borderColor": MUTED},
                        "emphasis": {"iconStyle": {"borderColor": FG}},
                        "feature": {"dataZoom": {"yAxisIndex": "none", "title": {"zoom": "box zoom", "back": "undo zoom"}},
                                    "restore": {"title": "reset"},
                                    "dataView": {"readOnly": True, "title": "data", "backgroundColor": BG_TIP,
                                                 "textareaColor": BG_TIP, "textColor": FG, "buttonColor": "#E10600"},
                                    "saveAsImage": {"title": "png", "backgroundColor": "#0E1014", "pixelRatio": 2}}},
            "xAxis": x_axes if len(x_axes) > 1 else x_axes[0],
            "yAxis": self.y if len(self.y) > 1 else self.y[0],
            "series": series,
            "color": PALETTE,
        }
        if self.height < 240:      # little room: keep reset and PNG only
            feat = o["toolbox"]["feature"]
            o["toolbox"]["feature"] = {"restore": feat["restore"], "saveAsImage": feat["saveAsImage"]}
        if has_legend:
            o["legend"] = {"type": "scroll", "data": names, "top": top - 2, "left": 4, "right": 40,
                           "textStyle": {"color": FG, "fontFamily": MONO, "fontSize": 11},
                           "inactiveColor": "#444A55", "pageTextStyle": {"color": MUTED},
                           "selector": [{"type": "all", "title": "all"}, {"type": "inverse", "title": "inv"}],
                           "selectorLabel": {"color": MUTED, "borderColor": AXIS, "fontFamily": MONO, "fontSize": 10},
                           "itemWidth": 14, "itemHeight": 8}
        if self.zoom:
            idx = {"xAxisIndex": 0}
            o["dataZoom"] = [
                {"type": "inside", **idx, "filterMode": "none"},
                {"type": "slider", **idx, "height": 14, "bottom": 6, "filterMode": "none",
                 "borderColor": AXIS, "backgroundColor": "#14171D", "fillerColor": "rgba(79,195,247,0.12)",
                 "handleStyle": {"color": "#2A2F3A", "borderColor": MUTED}, "moveHandleSize": 4,
                 "dataBackground": {"lineStyle": {"color": AXIS}, "areaStyle": {"color": "#1B1F27"}},
                 "textStyle": {"color": MUTED, "fontFamily": MONO, "fontSize": 10}},
            ]
            if self.zoom == "xy":
                o["dataZoom"].append({"type": "inside", "yAxisIndex": 0, "filterMode": "none",
                                      "zoomOnMouseWheel": "shift", "moveOnMouseMove": False})
        return _py(o)


def show(ec: EC, key: str, highlight: str | None = None) -> None:
    import streamlit as st
    st.echarts_chart(ec.spec(highlight), height=ec.height, theme=None, key=key)


COMPOUND_COLOR = {"SOFT": "#E8002D", "MEDIUM": "#FFD12E", "HARD": "#E6E6E6", "INTERMEDIATE": "#43B02A",
                  "WET": "#0067AD"}
EVENT_COLOR = {"SC": "rgba(255,200,0,0.14)", "VSC": "rgba(255,140,0,0.11)", "RED": "rgba(225,6,0,0.16)"}
_ABBR = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}
USED_SET_DECAL = {"symbol": "rect", "symbolSize": 1, "dashArrayX": [1, 0], "dashArrayY": [2, 5],
                  "rotation": 0.8, "color": "rgba(0,0,0,0.38)"}


def stint_chart(rows, total: int, events=None, highlight: str | None = None, title: str = "") -> EC:
    """Stint bars. rows: (name, [(compound, first lap, last lap)], [set age per stint]).
    Hatched = the stint started on a used set. Shaded = SC / VSC / red flag."""
    names = [r[0] for r in rows]
    ec = EC(title, height=max(150, 25 * len(rows) + (96 if title else 74)), x_title="lap", y_cats=names,
            y_inverse=True, x_min=0, x_max=total, tooltip="item", legend=False)
    ec.y[0]["axisLabel"]["fontSize"] = 11
    k_max = max((len(r[1]) for r in rows), default=0)
    for k in range(k_max):
        data = []
        for name, stints, ages in rows:
            ages = list(ages) if ages is not None and len(ages) else [0] * len(stints)
            if k >= len(stints):
                data.append({"value": None})
                continue
            c, s, e = stints[k]
            a, n = int(ages[k]) if k < len(ages) else 0, int(e - s + 1)
            item = {"value": n,
                    "name": f"{name}<br/>{c.title()}  laps {s}–{e}  ({n})<br/>set age at start: {a}",
                    "itemStyle": {"color": COMPOUND_COLOR.get(c, "#888"), "borderColor": "#0E1014", "borderWidth": 1,
                                  "opacity": 0.18 if highlight and name != highlight else 1},
                    "label": {"show": n >= 3, "position": "inside",
                              "formatter": f"{_ABBR.get(c, '?')}{f'({a})' if a else ''} {n}",
                              "color": "#FFFFFF" if c in ("SOFT", "WET") else "#111111",
                              "fontFamily": MONO, "fontSize": 10}}
            if a:
                item["itemStyle"]["decal"] = USED_SET_DECAL
            data.append(item)
        ec.series.append({"type": "bar", "stack": "stints", "name": f"stint {k + 1}", "data": data,
                          "barMaxWidth": 18, "tooltip": {"formatter": "{b}"}, "_group": None})
    for k0, k1, kind in events or ():
        ec.vband(k0 - 1, k1, kind, EVENT_COLOR.get(kind, "rgba(255,255,255,.08)"))
    return ec
