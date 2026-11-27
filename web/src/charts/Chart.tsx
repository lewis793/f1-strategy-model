// One ECharts instance per component: created once, updated in place (smooth morph on data
// changes, full entrance animation only on first mount), resized with its container.
// Only the chart types and components the app uses are bundled (about half of full ECharts).
import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { BarChart, BoxplotChart, LineChart, ScatterChart } from "echarts/charts";
import {
  DataZoomComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, TitleComponent,
  ToolboxComponent, TooltipComponent, AriaComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import { EC } from "./ec";

echarts.use([
  LineChart, BarChart, ScatterChart, BoxplotChart, GridComponent, TooltipComponent, LegendComponent, DataZoomComponent,
  ToolboxComponent, TitleComponent, MarkAreaComponent, MarkLineComponent, AriaComponent, CanvasRenderer,
]);

export function Chart({ ec, highlight, className }: { ec: EC; highlight?: string | null; className?: string }) {
  const el = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!el.current) return;
    const c = echarts.init(el.current, undefined, { renderer: "canvas" });
    inst.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current);
    return () => {
      ro.disconnect();
      c.dispose();
      inst.current = null;
    };
  }, []);

  useEffect(() => {
    inst.current?.setOption(ec.option(highlight), { notMerge: true, lazyUpdate: false });
  }, [ec, highlight]);

  return <div ref={el} className={"chart " + (className ?? "")} style={{ height: ec.height }} />;
}
