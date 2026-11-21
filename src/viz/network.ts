import { noGrad, scope } from "../engine.ts";
import { Linear } from "../nn/layers.ts";
import type { Module } from "../nn/module.ts";
import type { Tensor } from "../tensor.ts";
import { CanvasWidget, define } from "./base.ts";

interface LayerView {
  name: string;
  size: number;
  /** Activation applied after this column (ReLU, Tanh...), if any. */
  activation?: string;
}

interface Snapshot {
  layers: LayerView[];
  /** weights[i] is [out, in] between column i and i+1. */
  weights: { data: Float32Array; inF: number; outF: number }[];
  /** Per-column activations for one sample, if `refresh` got an input. */
  activations: (Float32Array | null)[];
}

/** Linear layers (and the activation module after each) in forward order. */
function linearChain(model: Module<any, any>): { linear: Linear; act?: Module<any, any> }[] {
  const flat: Module<any, any>[] = [];
  const walk = (m: Module<any, any>) => {
    const kids = m.children();
    if (!kids.length) flat.push(m);
    else kids.forEach(walk);
  };
  walk(model);
  const out: { linear: Linear; act?: Module<any, any> }[] = [];
  for (const m of flat) {
    if (m instanceof Linear) out.push({ linear: m });
    else if (out.length && !out[out.length - 1].act && m.parameters().length === 0) out[out.length - 1].act = m;
  }
  return out;
}

/**
 * `<hf-network>`: a feed-forward net as columns of neurons. Edge color is weight sign
 * (blue +, orange -), opacity is magnitude. Big layers show their first and last few units.
 * Call `refresh(sample?)` to re-read weights; with a sample (a [1, in] tensor) node fill
 * shows that input's activations.
 */
export class NetworkView extends CanvasWidget {
  model: Module<any, any> | null = null;
  /** Units drawn per column before eliding the middle. */
  maxNodes = 12;
  private snap: Snapshot | null = null;

  constructor() {
    super("", 260);
  }

  async refresh(sample?: Tensor): Promise<void> {
    const model = this.model;
    if (!model) return;
    const chain = linearChain(model);
    if (!chain.length) throw new Error("NetworkView: the model has no Linear layers");
    const layers: LayerView[] = [{ name: "input", size: chain[0].linear.inFeatures }];
    chain.forEach(({ linear, act }, i) =>
      layers.push({ name: i === chain.length - 1 ? "output" : `hidden ${i + 1}`, size: linear.outFeatures, activation: act?.typeName }),
    );
    const weights = await Promise.all(chain.map(async ({ linear }) => ({ data: await linear.weight.data(), inF: linear.inFeatures, outF: linear.outFeatures })));
    let activations: (Float32Array | null)[] = layers.map(() => null);
    if (sample) {
      activations = await scope(async () => {
        const input = sample.reshape([1, -1]);
        const captured: Tensor[] = [input];
        // Each column shows the output after its activation module, if it has one.
        const offs = chain.map(({ linear, act }) => (act ?? linear).onForward((_m, _x, y) => void captured.push(y)));
        try {
          noGrad(() => model.call(input));
        } finally {
          offs.forEach((off) => off());
        }
        return Promise.all(captured.slice(0, layers.length).map((t) => t.data()));
      });
    }
    this.snap = { layers, weights, activations };
    this.drawNow();
  }

  private shownIndices(size: number): (number | null)[] {
    if (size <= this.maxNodes) return Array.from({ length: size }, (_, i) => i);
    const head = Math.ceil((this.maxNodes - 1) / 2);
    const tail = this.maxNodes - 1 - head;
    return [...Array.from({ length: head }, (_, i) => i), null, ...Array.from({ length: tail }, (_, i) => size - tail + i)];
  }

  protected draw(ctx: CanvasRenderingContext2D, width: number, height: number): void {
    const c = this.colors();
    ctx.font = "11px ui-sans-serif, system-ui, sans-serif";
    const snap = this.snap;
    if (!snap) {
      ctx.fillStyle = c.muted;
      ctx.textAlign = "center";
      ctx.fillText(this.model ? "call refresh() to draw" : "set .model", width / 2, height / 2);
      return;
    }
    const top = 26;
    const bottom = 30;
    const cols = snap.layers.length;
    const colX = (i: number) => 30 + (i * (width - 60)) / Math.max(1, cols - 1);
    const shown = snap.layers.map((l) => this.shownIndices(l.size));
    const nodeY = (col: number, k: number) => {
      const n = shown[col].length;
      const span = height - top - bottom;
      return top + (n === 1 ? span / 2 : (k * span) / (n - 1));
    };
    const r = Math.max(3, Math.min(9, (height - top - bottom) / (this.maxNodes * 2.6)));

    // Edges.
    snap.weights.forEach((w, li) => {
      let maxAbs = 0;
      for (const v of w.data) maxAbs = Math.max(maxAbs, Math.abs(v));
      shown[li].forEach((src, a) => {
        if (src === null) return;
        shown[li + 1].forEach((dst, b) => {
          if (dst === null) return;
          const v = w.data[dst * w.inF + src];
          const mag = maxAbs ? Math.abs(v) / maxAbs : 0;
          ctx.strokeStyle = v >= 0 ? `rgba(37, 99, 235, ${0.08 + 0.8 * mag})` : `rgba(234, 88, 12, ${0.08 + 0.8 * mag})`;
          ctx.lineWidth = 0.5 + 2 * mag;
          ctx.beginPath();
          ctx.moveTo(colX(li), nodeY(li, a));
          ctx.lineTo(colX(li + 1), nodeY(li + 1, b));
          ctx.stroke();
        });
      });
    });

    // Nodes and labels.
    snap.layers.forEach((layer, li) => {
      const acts = snap.activations[li];
      let actMax = 0;
      if (acts) for (const v of acts) actMax = Math.max(actMax, Math.abs(v));
      shown[li].forEach((idx, k) => {
        const x = colX(li);
        const y = nodeY(li, k);
        if (idx === null) {
          ctx.fillStyle = c.muted;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText("⋮", x, y);
          return;
        }
        const t = acts && actMax ? Math.abs(acts[idx]) / actMax : 0;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = acts ? `rgba(16, 185, 129, ${0.1 + 0.9 * t})` : "rgba(127, 127, 127, 0.25)";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = c.fg;
        ctx.globalAlpha = 0.6;
        ctx.stroke();
        ctx.globalAlpha = 1;
      });
      ctx.fillStyle = c.fg;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(layer.name, colX(li), 2);
      ctx.fillStyle = c.muted;
      ctx.textBaseline = "bottom";
      ctx.fillText(`${layer.size}${layer.activation ? ` · ${layer.activation}` : ""}`, colX(li), height - 4);
    });
  }
}

define("hf-network", NetworkView);
