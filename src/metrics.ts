export interface MetricPoint {
  step: number;
  value: number;
  /** ms since the Metrics object was created. */
  time: number;
}

export type MetricsListener = (name: string, point: MetricPoint, metrics: Metrics) => void;

/**
 * A training log: named series of (step, value) points with listeners. Charts and progress
 * bars subscribe to one of these, so anything that logs here can drive a dashboard.
 */
export class Metrics {
  readonly series = new Map<string, MetricPoint[]>();
  private listeners = new Set<MetricsListener>();
  private start = performance.now();
  private steps = new Map<string, number>();

  /** Log one or more values. `step` defaults to the series' previous step + 1. */
  log(values: Record<string, number>, step?: number): void {
    for (const [name, value] of Object.entries(values)) {
      const s = step ?? (this.steps.get(name) ?? -1) + 1;
      this.steps.set(name, s);
      const point = { step: s, value, time: performance.now() - this.start };
      let list = this.series.get(name);
      if (!list) this.series.set(name, (list = []));
      list.push(point);
      for (const l of this.listeners) l(name, point, this);
    }
  }

  subscribe(fn: MetricsListener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  get(name: string): readonly MetricPoint[] {
    return this.series.get(name) ?? [];
  }

  last(name: string): number | undefined {
    const s = this.series.get(name);
    return s?.[s.length - 1]?.value;
  }

  /** Exponential moving average of a series (bias-corrected), same length as the series. */
  smoothed(name: string, alpha = 0.9): number[] {
    let acc = 0;
    return this.get(name).map((p, i) => {
      acc = alpha * acc + (1 - alpha) * p.value;
      return acc / (1 - alpha ** (i + 1));
    });
  }

  clear(): void {
    this.series.clear();
    this.steps.clear();
    this.start = performance.now();
  }

  toJSON(): Record<string, MetricPoint[]> {
    return Object.fromEntries(this.series);
  }

  /** Long-format CSV: name,step,value,time. */
  toCSV(): string {
    const rows = ["name,step,value,time"];
    for (const [name, pts] of this.series) for (const p of pts) rows.push(`${name},${p.step},${p.value},${p.time.toFixed(1)}`);
    return rows.join("\n");
  }
}
