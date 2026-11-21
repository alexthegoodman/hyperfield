/**
 * Shared plumbing for the widgets: a shadow root, a HiDPI canvas that tracks its box, and
 * colors read from CSS custom properties so pages can theme every widget at once:
 *
 *   hf-line-chart { --hf-fg: #222; --hf-bg: white; --hf-series-0: crimson; }
 */

export const BASE_CSS = /* css */ `
:host {
  display: block;
  position: relative;
  font: 12px/1.4 var(--hf-font, ui-sans-serif, system-ui, sans-serif);
  color: var(--hf-fg, #1f2328);
  background: var(--hf-bg, transparent);
  --hf-muted-default: #6b7280;
  --hf-grid-default: rgba(127, 127, 127, 0.18);
}
@media (prefers-color-scheme: dark) {
  :host { color: var(--hf-fg, #e6edf3); }
}
canvas { display: block; width: 100%; height: 100%; }
.title { font-weight: 600; margin: 0 0 4px; }
`;

/** Default categorical palette (works on light and dark backgrounds). */
export const PALETTE = ["#3b82f6", "#f97316", "#10b981", "#e11d48", "#8b5cf6", "#eab308", "#06b6d4", "#64748b"];

export abstract class CanvasWidget extends HTMLElement {
  protected root: ShadowRoot;
  protected canvas: HTMLCanvasElement;
  protected ctx: CanvasRenderingContext2D;
  protected titleEl: HTMLDivElement;
  private resizeObs: ResizeObserver | null = null;
  private frame = 0;

  constructor(extraCss = "", defaultHeight = 220) {
    super();
    this.root = this.attachShadow({ mode: "open" });
    const style = document.createElement("style");
    style.textContent = BASE_CSS + `:host { height: ${defaultHeight}px; } .wrap { position: absolute; inset: 0; display: flex; flex-direction: column; } .plot { flex: 1; min-height: 0; }` + extraCss;
    this.titleEl = document.createElement("div");
    this.titleEl.className = "title";
    this.canvas = document.createElement("canvas");
    this.canvas.className = "plot";
    const wrap = document.createElement("div");
    wrap.className = "wrap";
    wrap.append(this.titleEl, this.canvas);
    this.root.append(style, wrap);
    this.ctx = this.canvas.getContext("2d")!;
  }

  static get observedAttributes(): string[] {
    return ["title"];
  }

  attributeChangedCallback(name: string, _old: string | null, value: string | null): void {
    if (name === "title") this.heading = value ?? "";
  }

  /** Text above the plot. Also settable with the `title` attribute. */
  get heading(): string {
    return this.titleEl.textContent ?? "";
  }
  set heading(v: string) {
    this.titleEl.textContent = v;
    this.titleEl.style.display = v ? "" : "none";
  }

  connectedCallback(): void {
    if (!this.heading) this.titleEl.style.display = "none";
    this.resizeObs = new ResizeObserver(() => this.requestDraw());
    this.resizeObs.observe(this.canvas);
    this.requestDraw();
  }

  disconnectedCallback(): void {
    this.resizeObs?.disconnect();
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  /** Coalesce redraws to one per animation frame. */
  requestDraw(): void {
    if (this.frame || !this.isConnected) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.drawNow();
    });
  }

  /** Draw synchronously (tests and screenshots use this). */
  drawNow(): void {
    const { width, height } = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(width * dpr));
    const h = Math.max(1, Math.round(height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.ctx.clearRect(0, 0, width, height);
    this.draw(this.ctx, width, height);
  }

  protected abstract draw(ctx: CanvasRenderingContext2D, width: number, height: number): void;

  protected cssVar(name: string, fallback: string): string {
    return getComputedStyle(this).getPropertyValue(name).trim() || fallback;
  }

  protected colors() {
    const cs = getComputedStyle(this);
    return {
      fg: cs.color,
      muted: cs.getPropertyValue("--hf-muted").trim() || cs.getPropertyValue("--hf-muted-default").trim(),
      grid: cs.getPropertyValue("--hf-grid").trim() || cs.getPropertyValue("--hf-grid-default").trim(),
      series: (i: number) => cs.getPropertyValue(`--hf-series-${i}`).trim() || PALETTE[i % PALETTE.length],
    };
  }
}

export function define(tag: string, ctor: CustomElementConstructor): void {
  if (typeof customElements !== "undefined" && !customElements.get(tag)) customElements.define(tag, ctor);
}

/** Short human number: 0.00123 -> "1.23e-3", 1234 -> "1.23k". */
export function fmtNum(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e4) return a >= 1e6 ? `${(v / 1e6).toFixed(2)}M` : `${(v / 1e3).toFixed(1)}k`;
  if (a < 1e-3) return v.toExponential(1);
  return Number(v.toPrecision(3)).toString();
}

/** "Nice" tick values covering [lo, hi]. */
export function niceTicks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(Number(t.toPrecision(12)));
  return ticks;
}
