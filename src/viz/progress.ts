import { BASE_CSS, define, fmtNum } from "./base.ts";

export interface ProgressState {
  value: number;
  total: number;
  label: string;
  /** Iterations per second, from a moving window. */
  rate: number;
  /** Seconds remaining, NaN until known. */
  eta: number;
  postfix: Record<string, number | string>;
}

function fmtTime(s: number): string {
  if (!Number.isFinite(s)) return "--:--";
  s = Math.round(s);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(sec).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

/** Tracks progress, rate and ETA. Drives both the element and the console output. */
export class ProgressTracker {
  value = 0;
  total: number;
  label: string;
  postfix: Record<string, number | string> = {};
  private start = performance.now();
  private window: [number, number][] = [];

  constructor(total = 0, label = "") {
    this.total = total;
    this.label = label;
  }

  reset(total = this.total, label = this.label): void {
    this.value = 0;
    this.total = total;
    this.label = label;
    this.postfix = {};
    this.start = performance.now();
    this.window = [];
  }

  update(value: number, postfix?: Record<string, number | string>): ProgressState {
    this.value = value;
    if (postfix) this.postfix = { ...this.postfix, ...postfix };
    const now = performance.now();
    this.window.push([now, value]);
    while (this.window.length > 2 && now - this.window[0][0] > 5000) this.window.shift();
    return this.state();
  }

  state(): ProgressState {
    const [t0, v0] = this.window[0] ?? [this.start, 0];
    const [t1, v1] = this.window[this.window.length - 1] ?? [this.start, 0];
    const dt = (t1 - t0) / 1000;
    const rate = dt > 0 ? (v1 - v0) / dt : 0;
    const eta = rate > 0 && this.total ? (this.total - this.value) / rate : NaN;
    return { value: this.value, total: this.total, label: this.label, rate, eta, postfix: this.postfix };
  }

  elapsed(): number {
    return (performance.now() - this.start) / 1000;
  }

  /** tqdm-style one-liner. */
  format(): string {
    const s = this.state();
    const pct = s.total ? Math.floor((100 * s.value) / s.total) : 0;
    const width = 20;
    const filled = s.total ? Math.round((width * s.value) / s.total) : 0;
    const bar = "#".repeat(filled) + "-".repeat(width - filled);
    const post = Object.entries(s.postfix).map(([k, v]) => `${k}=${typeof v === "number" ? fmtNum(v) : v}`).join(" ");
    return `${s.label ? s.label + ": " : ""}${String(pct).padStart(3)}% [${bar}] ${s.value}/${s.total || "?"} [${fmtTime(this.elapsed())}<${fmtTime(s.eta)}, ${fmtNum(s.rate)} it/s]${post ? " " + post : ""}`;
  }
}

/**
 * `<hf-progress>`: bar + count + rate + ETA + live metrics. Set `total`/`label` and call
 * `update(value, postfix)`, or let `hf.viz.progress()` drive it.
 */
export class ProgressBar extends HTMLElement {
  readonly tracker = new ProgressTracker();
  private els: Record<"label" | "fill" | "count" | "timing" | "post", HTMLElement>;

  constructor() {
    super();
    const root = this.attachShadow({ mode: "open" });
    root.innerHTML = `<style>${BASE_CSS}
      :host { padding: 4px 0; }
      .row { display: flex; align-items: center; gap: 8px; }
      .label { font-weight: 600; white-space: nowrap; }
      .track { flex: 1; height: 8px; border-radius: 4px; background: var(--hf-track, rgba(127,127,127,0.2)); overflow: hidden; min-width: 60px; }
      .fill { height: 100%; width: 0; background: var(--hf-accent, #3b82f6); transition: width 120ms linear; }
      .count, .timing { font-variant-numeric: tabular-nums; white-space: nowrap; }
      .meta { display: flex; justify-content: space-between; gap: 8px; color: var(--hf-muted, #6b7280); font-variant-numeric: tabular-nums; margin-top: 2px; flex-wrap: wrap; }
    </style>
    <div class="row" role="progressbar" aria-valuemin="0"><span class="label"></span><div class="track"><div class="fill"></div></div><span class="count"></span></div>
    <div class="meta"><span class="post"></span><span class="timing"></span></div>`;
    const q = (c: string) => root.querySelector<HTMLElement>(`.${c}`)!;
    this.els = { label: q("label"), fill: q("fill"), count: q("count"), timing: q("timing"), post: q("post") };
    this.render();
  }

  static get observedAttributes(): string[] {
    return ["label", "total"];
  }

  attributeChangedCallback(name: string, _o: string | null, v: string | null): void {
    if (name === "label") this.tracker.label = v ?? "";
    if (name === "total") this.tracker.total = Number(v ?? 0);
    this.render();
  }

  get total(): number {
    return this.tracker.total;
  }
  set total(n: number) {
    this.tracker.total = n;
    this.render();
  }

  get label(): string {
    return this.tracker.label;
  }
  set label(s: string) {
    this.tracker.label = s;
    this.render();
  }

  reset(total?: number, label?: string): void {
    this.tracker.reset(total, label);
    this.render();
  }

  update(value: number, postfix?: Record<string, number | string>): void {
    this.tracker.update(value, postfix);
    this.render();
  }

  private render(): void {
    const s = this.tracker.state();
    const frac = s.total ? Math.min(1, s.value / s.total) : 0;
    this.els.label.textContent = s.label;
    this.els.label.style.display = s.label ? "" : "none";
    this.els.fill.style.width = `${(frac * 100).toFixed(2)}%`;
    this.els.count.textContent = `${s.value}/${s.total || "?"}`;
    this.els.timing.textContent = `${fmtTime(this.tracker.elapsed())} elapsed · ${fmtTime(s.eta)} left · ${fmtNum(s.rate)} it/s`;
    this.els.post.textContent = Object.entries(s.postfix).map(([k, v]) => `${k} ${typeof v === "number" ? fmtNum(v) : v}`).join("   ");
    const row = this.els.fill.parentElement!.parentElement!;
    row.setAttribute("aria-valuemax", String(s.total));
    row.setAttribute("aria-valuenow", String(s.value));
    row.setAttribute("aria-label", s.label || "progress");
  }
}

define("hf-progress", ProgressBar);

export interface ProgressOptions {
  /** Defaults to `iterable.length` when present. */
  total?: number;
  label?: string;
  /** Element to drive. Without one, progress prints to the console every `logEvery` steps. */
  element?: ProgressBar;
  logEvery?: number;
  /** Yield to the event loop when a step ran longer than this, so the page can repaint. Default 16 ms. */
  frameBudgetMs?: number;
}

/** Live view of a wrapped loop: set `postfix` from inside the loop body. */
export interface ProgressHandle {
  postfix: Record<string, number | string>;
}

/**
 * tqdm for the browser: wraps any iterable and advances a progress bar per item. The handle
 * from `progress.handle` lets the loop body attach metrics to the bar.
 *
 *   const bar = progress(loader, { element: el, label: "epoch 1" });
 *   for await (const batch of bar) { ...; bar.postfix.loss = lossValue; }
 */
export function progress<T>(iterable: Iterable<T> & { length?: number }, opts: ProgressOptions = {}): AsyncIterable<T> & ProgressHandle {
  const total = opts.total ?? iterable.length ?? 0;
  const el = opts.element;
  const tracker = el ? el.tracker : new ProgressTracker(total, opts.label ?? "");
  if (el) el.reset(total, opts.label ?? el.label);
  const logEvery = opts.logEvery ?? Math.max(1, Math.floor(total / 10));
  const budget = opts.frameBudgetMs ?? 16;
  const handle: AsyncIterable<T> & ProgressHandle = {
    postfix: {},
    async *[Symbol.asyncIterator]() {
      let i = 0;
      let lastYield = performance.now();
      for (const item of iterable) {
        yield item;
        i++;
        if (el) el.update(i, handle.postfix);
        else {
          tracker.update(i, handle.postfix);
          if (i % logEvery === 0 || i === total) console.log(tracker.format());
        }
        if (performance.now() - lastYield > budget) {
          await new Promise((r) => setTimeout(r, 0));
          lastYield = performance.now();
        }
      }
    },
  };
  return handle;
}
