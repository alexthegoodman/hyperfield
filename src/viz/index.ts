/**
 * Hyperfield widgets. Importing this module registers the custom elements:
 * `<hf-line-chart>`, `<hf-progress>`, `<hf-network>`, `<hf-heatmap>`. Each works on its
 * own; `dashboard()` just lays a few out together.
 */
import type { Metrics } from "../metrics.ts";
import type { Module } from "../nn/module.ts";
import { Heatmap } from "./heatmap.ts";
import { LineChart } from "./line-chart.ts";
import { NetworkView } from "./network.ts";
import { ProgressBar } from "./progress.ts";

export { LineChart, ProgressBar, NetworkView, Heatmap };
export { progress, ProgressTracker } from "./progress.ts";
export type { ProgressOptions, ProgressHandle, ProgressState } from "./progress.ts";
export type { SeriesData } from "./line-chart.ts";
export type { HeatmapOptions, ColorMap } from "./heatmap.ts";
export { PALETTE, fmtNum } from "./base.ts";

export interface DashboardOptions {
  metrics: Metrics;
  /** One chart per entry; each entry is the series it plots. */
  charts?: { title: string; series: string[]; logScale?: boolean }[];
  model?: Module<any, any>;
}

export interface Dashboard {
  root: HTMLElement;
  progress: ProgressBar;
  charts: LineChart[];
  network: NetworkView | null;
}

/** A ready-made training dashboard: progress bar, charts and (optionally) the network. */
export function dashboard(container: HTMLElement, { metrics, charts = [{ title: "loss", series: ["loss"] }], model }: DashboardOptions): Dashboard {
  const root = document.createElement("div");
  root.style.cssText = "display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))";
  const progress = new ProgressBar();
  progress.style.gridColumn = "1 / -1";
  root.append(progress);
  const chartEls = charts.map((c) => {
    const el = new LineChart();
    el.heading = c.title;
    el.series = c.series;
    el.logScale = !!c.logScale;
    el.metrics = metrics;
    root.append(el);
    return el;
  });
  let network: NetworkView | null = null;
  if (model) {
    network = new NetworkView();
    network.heading = "network";
    network.model = model;
    root.append(network);
  }
  container.append(root);
  return { root, progress, charts: chartEls, network };
}
