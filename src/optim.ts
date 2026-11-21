import { keep, noGrad, scope } from "./engine.ts";
import { type Tensor, zerosLike } from "./tensor.ts";

export abstract class Optimizer {
  readonly params: Tensor[];
  /** Steps taken so far. */
  t = 0;

  constructor(params: Iterable<Tensor>) {
    this.params = [...params];
    if (!this.params.length) throw new Error("Optimizer got no parameters");
  }

  /** Drop every parameter's gradient. */
  zeroGrad(): void {
    for (const p of this.params) {
      p.grad?.dispose();
      p.grad = null;
    }
  }

  /** Apply one update from the current gradients. Parameters without a grad are skipped. */
  step(): void {
    this.t++;
    noGrad(() =>
      scope(() => {
        this.params.forEach((p, i) => p.grad && this.update(p, p.grad, i));
      }),
    );
  }

  protected abstract update(p: Tensor, grad: Tensor, index: number): void;

  /** Release optimizer state (momentum buffers etc.). */
  dispose(): void {}
}

export interface SGDOptions {
  lr: number;
  momentum?: number;
  weightDecay?: number;
}

export class SGD extends Optimizer {
  lr: number;
  readonly momentum: number;
  readonly weightDecay: number;
  private velocity: (Tensor | null)[];

  constructor(params: Iterable<Tensor>, { lr, momentum = 0, weightDecay = 0 }: SGDOptions) {
    super(params);
    this.lr = lr;
    this.momentum = momentum;
    this.weightDecay = weightDecay;
    this.velocity = this.params.map(() => null);
  }

  protected update(p: Tensor, grad: Tensor, i: number): void {
    let g = this.weightDecay ? grad.add(p.mul(this.weightDecay)) : grad;
    if (this.momentum) {
      const v = this.velocity[i];
      if (v) g = v.assign_(v.mul(this.momentum).add(g));
      else g = this.velocity[i] = keep(g.clone());
    }
    p.assign_(p.sub(g.mul(this.lr)));
  }

  dispose(): void {
    for (const v of this.velocity) v?.dispose();
    this.velocity = this.params.map(() => null);
  }
}

export interface AdamOptions {
  lr?: number;
  betas?: [number, number];
  eps?: number;
  weightDecay?: number;
  /** Decoupled weight decay (AdamW) instead of L2 added to the gradient. */
  decoupled?: boolean;
}

export class Adam extends Optimizer {
  lr: number;
  readonly betas: [number, number];
  readonly eps: number;
  readonly weightDecay: number;
  readonly decoupled: boolean;
  private m: Tensor[];
  private v: Tensor[];

  constructor(params: Iterable<Tensor>, { lr = 1e-3, betas = [0.9, 0.999], eps = 1e-8, weightDecay = 0, decoupled = false }: AdamOptions = {}) {
    super(params);
    this.lr = lr;
    this.betas = betas;
    this.eps = eps;
    this.weightDecay = weightDecay;
    this.decoupled = decoupled;
    this.m = this.params.map((p) => keep(zerosLike(p)));
    this.v = this.params.map((p) => keep(zerosLike(p)));
  }

  protected update(p: Tensor, grad: Tensor, i: number): void {
    const [b1, b2] = this.betas;
    let g = grad;
    if (this.weightDecay && !this.decoupled) g = g.add(p.mul(this.weightDecay));
    const m = this.m[i].assign_(this.m[i].mul(b1).add(g.mul(1 - b1)));
    const v = this.v[i].assign_(this.v[i].mul(b2).add(g.square().mul(1 - b2)));
    const stepSize = this.lr / (1 - b1 ** this.t);
    const denom = v.div(1 - b2 ** this.t).sqrt().add(this.eps);
    let next = p.sub(m.div(denom).mul(stepSize));
    if (this.weightDecay && this.decoupled) next = next.sub(p.mul(this.lr * this.weightDecay));
    p.assign_(next);
  }

  dispose(): void {
    for (const t of [...this.m, ...this.v]) t.dispose();
  }
}
