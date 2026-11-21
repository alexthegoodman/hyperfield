import type { Shape } from "./shape.ts";
import { numel } from "./shape.ts";
import { type Tensor, type TensorOptions, tensor } from "./tensor.ts";

/** Small seedable PRNG (mulberry32). Values are generated on the host and uploaded. */
export class Rng {
  private s: number;
  constructor(seed = 0) {
    this.s = seed >>> 0;
  }
  /** Uniform in [0, 1). */
  next(): number {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  normal(): number {
    const u = 1 - this.next();
    const v = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  int(n: number): number {
    return Math.floor(this.next() * n);
  }
  /** Fisher-Yates shuffle in place. */
  shuffle<T extends { length: number; [i: number]: unknown }>(arr: T): T {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = this.int(i + 1);
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }
}

let globalRng = new Rng(42);

/** Seed the global generator used by `randn`, `rand` and layer initialization. */
export function manualSeed(seed: number): void {
  globalRng = new Rng(seed);
}

export function getRng(): Rng {
  return globalRng;
}

export interface RandomOptions extends TensorOptions {
  rng?: Rng;
}

export function randn(shape: Shape, opts: RandomOptions = {}): Tensor {
  const rng = opts.rng ?? globalRng;
  return tensor(Float32Array.from({ length: numel(shape) }, () => rng.normal()), shape, opts);
}

/** Uniform in [low, high). */
export function uniform(shape: Shape, low = 0, high = 1, opts: RandomOptions = {}): Tensor {
  const rng = opts.rng ?? globalRng;
  return tensor(Float32Array.from({ length: numel(shape) }, () => low + (high - low) * rng.next()), shape, opts);
}

export function rand(shape: Shape, opts?: RandomOptions): Tensor {
  return uniform(shape, 0, 1, opts);
}
