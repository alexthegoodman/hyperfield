import type { Metrics } from "../metrics.ts";
import { CanvasWidget, define, fmtNum, niceTicks } from "./base.ts";

export interface SeriesData {
  name: string;
  /** [step, value] pairs, in step order. */
  points: [number, number][];
}

/**
 * Live line chart. Point it at a `Metrics` log (`chart.metrics = m; chart.series = ["loss"]`)
 * or hand it data directly with `setData`. Raw values draw faintly under an EMA-smoothed line.
 *
 * Attributes: `title`, `series` (comma separated), `smoothing` (0-0.99), `log-scale`.
 */
export class LineChart extends CanvasWidget {
  private _metrics: Metrics | null = null;
  private unsubscribe: (() => void) | null = null;
  private manual: SeriesData[] | null = null;
  private _series: string[] = [];
  smoothing = 0.6;
  logScale = false;

  static get observedAttributes(): string[] {
    return ["title", "series", "smoothing", "log-scale"];
  }

  attributeChangedCallback(name: string, old: string | null, value: string | null): void {
    super.attributeChangedCallback(name, old, value);
    if (name === "series") this.series = (value ?? "").split(",").map((s) => s.trim()).filter(Boolean);
    if (name === "smoothing") this.smoothing = Number(value ?? 0.6);
    if (name === "log-scale") this.logScale = value !== null;
    this.requestDraw();
  }

  get metrics(): Metrics | null {
    return this._metrics;
  }
  set metrics(m: Metrics | null) {
    this.unsubscribe?.();
    this._metrics = m;
    this.manual = null;
    this.unsubscribe = m ? m.subscribe((name) => (!this._series.length || this._series.includes(name)) && this.requestDraw()) : null;
    this.requestDraw();
  }

  /** Series names to plot from `metrics`. Empty = all. */
  get series(): string[] {
    return this._series;
  }
  set series(names: string[]) {
    this._series = names;
    this.requestDraw();
  }

  setData(series: SeriesData[]): void {
    this.manual = series;
    this.requestDraw();
  }

  private data(): SeriesData[] {
    if (this.manual) return this.manual;
    const m = this._metrics;
    if (!m) return [];
    const names = this._series.length ? this._series : [...m.series.keys()];
    return names.map((name) => ({ name, points: m.get(name).map((p) => [p.step, p.value] as [number, number]) }));
  }

  protected draw(ctx: CanvasRenderingContext2D, width: number, height: number): void {
    const c = this.colors();
    const series = this.data().filter((s) => s.points.length);
    const pad = { l: 44, r: 10, t: series.length > 1 || series[0]?.name ? 18 : 8, b: 20 };
    const pw = width - pad.l - pad.r;
    const ph = height - pad.t - pad.b;
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    if (!series.length || pw <= 0 || ph <= 0) {
      ctx.fillStyle = c.muted;
      ctx.textAlign = "center";
      ctx.fillText("waiting for data...", width / 2, height / 2);
      return;
    }
    const tf = (v: number) => (this.logScale ? Math.log10(Math.max(v, 1e-12)) : v);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of series) {
      for (const [x, y] of s.points) {
        if (!Number.isFinite(y)) continue;
        x0 = Math.min(x0, x); x1 = Math.max(x1, x);
        y0 = Math.min(y0, tf(y)); y1 = Math.max(y1, tf(y));
      }
    }
    if (x1 === x0) x1 = x0 + 1;
    if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
    const yPad = (y1 - y0) * 0.05;
    y0 -= yPad; y1 += yPad;
    const sx = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * pw;
    const sy = (y: number) => pad.t + (1 - (tf(y) - y0) / (y1 - y0)) * ph;

    // Grid + axis labels.
    ctx.lineWidth = 1;
    ctx.strokeStyle = c.grid;
    ctx.fillStyle = c.muted;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = this.logScale ? niceTicks(Math.floor(y0), Math.ceil(y1), 4).filter((t) => t >= y0 && t <= y1) : niceTicks(y0, y1, 4);
    for (const t of yTicks) {
      const py = pad.t + (1 - (t - y0) / (y1 - y0)) * ph;
      ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
      ctx.fillText(fmtNum(this.logScale ? 10 ** t : t), pad.l - 6, py);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(x0, x1, Math.max(2, Math.floor(pw / 80)))) {
      ctx.fillText(fmtNum(t), sx(t), pad.t + ph + 5);
    }

    // Lines: faint raw, solid EMA.
    ctx.save();
    ctx.beginPath(); ctx.rect(pad.l - 4, pad.t - 4, pw + 8, ph + 8); ctx.clip();
    series.forEach((s, i) => {
      const color = c.series(i);
      const line = (pts: [number, number][], alpha: number, w: number) => {
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = color;
        ctx.lineWidth = w;
        ctx.lineJoin = "round";
        ctx.beginPath();
        let started = false;
        for (const [x, y] of pts) {
          if (!Number.isFinite(y)) continue;
          if (started) ctx.lineTo(sx(x), sy(y)); else { ctx.moveTo(sx(x), sy(y)); started = true; }
        }
        ctx.stroke();
      };
      // A marker on the latest point keeps one-point series (e.g. per-epoch eval) visible.
      const [lastX, lastY] = s.points[s.points.length - 1];
      if (Number.isFinite(lastY)) {
        ctx.globalAlpha = 1;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(sx(lastX), sy(lastY), 3, 0, Math.PI * 2);
        ctx.fill();
      }
      const a = this.smoothing;
      if (a > 0 && s.points.length > 2) {
        line(s.points, 0.25, 1);
        let acc = 0;
        const smooth = s.points.map(([x, y], k) => {
          acc = a * acc + (1 - a) * y;
          return [x, acc / (1 - a ** (k + 1))] as [number, number];
        });
        line(smooth, 1, 2);
      } else {
        line(s.points, 1, 2);
      }
    });
    ctx.restore();
    ctx.globalAlpha = 1;

    // Legend with latest values.
    ctx.textBaseline = "top";
    ctx.textAlign = "right";
    let lx = width - pad.r;
    for (let i = series.length - 1; i >= 0; i--) {
      const s = series[i];
      const label = `${s.name} ${fmtNum(s.points[s.points.length - 1][1])}`;
      ctx.fillStyle = c.fg;
      ctx.fillText(label, lx, 2);
      const w = ctx.measureText(label).width;
      ctx.fillStyle = c.series(i);
      ctx.fillRect(lx - w - 14, 6, 10, 3);
      lx -= w + 24;
    }
  }
}

define("hf-line-chart", LineChart);
