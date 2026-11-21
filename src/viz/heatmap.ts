import type { Tensor } from "../tensor.ts";
import { CanvasWidget, define, fmtNum } from "./base.ts";

export type ColorMap = "diverging" | "sequential";

export interface HeatmapOptions {
  /**
   * Show each row as a [h, w] tile in a grid, e.g. `[28, 28]` to see a first-layer MNIST
   * weight matrix [hidden, 784] as images. Without it the matrix draws as one image.
   */
  tile?: [number, number];
  /** Max tiles to draw. */
  maxTiles?: number;
  /** Normalize each tile on its own range (shows shape over magnitude). Default true for tiles. */
  perTile?: boolean;
  colorMap?: ColorMap;
}

/** Diverging map: orange (negative) -> neutral -> blue (positive), t in [-1, 1]. */
function diverging(t: number): [number, number, number] {
  const neutral = [245, 245, 245];
  const pos = [37, 99, 235];
  const neg = [234, 88, 12];
  const c = t >= 0 ? pos : neg;
  const a = Math.min(1, Math.abs(t));
  return [0, 1, 2].map((i) => Math.round(neutral[i] + (c[i] - neutral[i]) * a)) as [number, number, number];
}

/** Sequential dark-to-bright map, t in [0, 1]. */
function sequential(t: number): [number, number, number] {
  const stops = [
    [13, 8, 135],
    [126, 3, 168],
    [204, 71, 120],
    [248, 149, 64],
    [240, 249, 33],
  ];
  const x = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(x);
  const f = x - i;
  return [0, 1, 2].map((k) => Math.round(stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f)) as [number, number, number];
}

/**
 * `<hf-heatmap>`: a matrix as an image, or a grid of tiles (one per row). Values come from
 * `setMatrix` (host data) or `setTensor` (reads the tensor back).
 */
export class Heatmap extends CanvasWidget {
  private data: Float32Array | null = null;
  private rows = 0;
  private cols = 0;
  private opts: HeatmapOptions = {};
  private image: HTMLCanvasElement | null = null;
  private range: [number, number] = [0, 0];

  constructor() {
    super("", 240);
  }

  setMatrix(data: Float32Array, rows: number, cols: number, opts: HeatmapOptions = {}): void {
    if (data.length < rows * cols) throw new Error(`setMatrix: ${data.length} values for ${rows}x${cols}`);
    this.data = data;
    this.rows = rows;
    this.cols = cols;
    this.opts = opts;
    this.image = null;
    this.requestDraw();
  }

  /** Read a 2D tensor (or anything reshaped to [rows, -1]) and show it. */
  async setTensor(t: Tensor, opts: HeatmapOptions = {}): Promise<void> {
    const rows = t.rank >= 2 ? t.shape[0] : 1;
    const cols = t.size / rows;
    this.setMatrix(await t.data(), rows, cols, opts);
  }

  private buildImage(): HTMLCanvasElement | null {
    const { data, rows, cols, opts } = this;
    if (!data) return null;
    const tile = opts.tile;
    const nTiles = tile ? Math.min(rows, opts.maxTiles ?? 64) : 1;
    const [th, tw] = tile ?? [rows, cols];
    if (tile && th * tw !== cols) throw new Error(`Heatmap tile ${th}x${tw} does not match row length ${cols}`);
    const gridCols = tile ? Math.ceil(Math.sqrt(nTiles)) : 1;
    const gridRows = Math.ceil(nTiles / gridCols);
    const gap = tile ? 1 : 0;
    const W = gridCols * (tw + gap) - gap;
    const H = gridRows * (th + gap) - gap;
    const img = document.createElement("canvas");
    img.width = W;
    img.height = H;
    const ctx = img.getContext("2d")!;
    const px = ctx.createImageData(W, H);
    const map = opts.colorMap ?? "diverging";
    const perTile = opts.perTile ?? !!tile;
    const rangeOf = (from: number, to: number): [number, number] => {
      let lo = Infinity, hi = -Infinity;
      for (let i = from; i < to; i++) {
        lo = Math.min(lo, data[i]);
        hi = Math.max(hi, data[i]);
      }
      return [lo, hi];
    };
    const global = rangeOf(0, (tile ? nTiles : 1) * th * tw);
    this.range = global;
    for (let t = 0; t < nTiles; t++) {
      const base = t * th * tw;
      const [lo, hi] = perTile ? rangeOf(base, base + th * tw) : global;
      const absMax = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
      const ox = (t % gridCols) * (tw + gap);
      const oy = Math.floor(t / gridCols) * (th + gap);
      for (let y = 0; y < th; y++) {
        for (let x = 0; x < tw; x++) {
          const v = data[base + y * tw + x];
          const rgb = map === "diverging" ? diverging(v / absMax) : sequential(hi > lo ? (v - lo) / (hi - lo) : 0);
          const o = ((oy + y) * W + ox + x) * 4;
          px.data[o] = rgb[0];
          px.data[o + 1] = rgb[1];
          px.data[o + 2] = rgb[2];
          px.data[o + 3] = 255;
        }
      }
    }
    ctx.putImageData(px, 0, 0);
    return img;
  }

  protected draw(ctx: CanvasRenderingContext2D, width: number, height: number): void {
    const c = this.colors();
    this.image ??= this.buildImage();
    const img = this.image;
    if (!img) {
      ctx.fillStyle = c.muted;
      ctx.textAlign = "center";
      ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
      ctx.fillText("no data", width / 2, height / 2);
      return;
    }
    const footer = 16;
    const scale = Math.min(width / img.width, (height - footer) / img.height);
    const w = img.width * scale;
    const h = img.height * scale;
    const x = (width - w) / 2;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, x, 0, w, h);
    ctx.fillStyle = c.muted;
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const shown = this.opts.tile ? `${Math.min(this.rows, this.opts.maxTiles ?? 64)} of ${this.rows} rows` : `${this.rows}x${this.cols}`;
    ctx.fillText(`${shown} · min ${fmtNum(this.range[0])} · max ${fmtNum(this.range[1])}`, width / 2, h + 3);
  }
}

define("hf-heatmap", Heatmap);
