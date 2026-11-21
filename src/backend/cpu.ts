import { numel } from "../shape.ts";
import type { Backend, BackendStats, BinaryOp, MatmulDims, ReduceOp, Storage, UnaryOp } from "./types.ts";

class CpuStorage implements Storage {
  readonly data: Float32Array;
  constructor(data: Float32Array) {
    this.data = data;
  }
  get size(): number {
    return this.data.length;
  }
}

function sto(s: Storage): Float32Array {
  return (s as CpuStorage).data;
}

export const unaryFns: Record<UnaryOp, (x: number, p: number) => number> = {
  neg: (x) => -x,
  exp: (x) => Math.exp(x),
  log: (x) => Math.log(x),
  sqrt: (x) => Math.sqrt(x),
  relu: (x) => (x > 0 ? x : 0),
  step: (x) => (x > 0 ? 1 : 0),
  sigmoid: (x) => 1 / (1 + Math.exp(-x)),
  tanh: (x) => Math.tanh(x),
  abs: (x) => Math.abs(x),
  sign: (x) => Math.sign(x),
  square: (x) => x * x,
  recip: (x) => 1 / x,
  pow: (x, p) => Math.pow(x, p),
};

export const binaryFns: Record<BinaryOp, (a: number, b: number) => number> = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  div: (a, b) => a / b,
  max: (a, b) => (a > b ? a : b),
  min: (a, b) => (a < b ? a : b),
  eq: (a, b) => (a === b ? 1 : 0),
  gt: (a, b) => (a > b ? 1 : 0),
  ge: (a, b) => (a >= b ? 1 : 0),
  lt: (a, b) => (a < b ? 1 : 0),
};

/** Offset of linear index `i` (row-major over `shape`) under `strides`. */
function offsetOf(i: number, shape: number[], strides: number[]): number {
  let off = 0;
  for (let d = shape.length - 1; d >= 0; d--) {
    const c = i % shape[d];
    i = (i - c) / shape[d];
    off += c * strides[d];
  }
  return off;
}

/** Reference implementation: plain loops, correctness over speed. */
export class CpuBackend implements Backend {
  readonly name = "cpu";
  private live = 0;
  private liveBytes = 0;
  private dispatches = 0;

  private make(data: Float32Array): Storage {
    this.live++;
    this.liveBytes += data.byteLength;
    return new CpuStorage(data);
  }

  private alloc(n: number): [Storage, Float32Array] {
    this.dispatches++;
    const data = new Float32Array(n);
    return [this.make(data), data];
  }

  upload(data: Float32Array): Storage {
    return this.make(new Float32Array(data));
  }

  fill(size: number, value: number): Storage {
    const [s, out] = this.alloc(size);
    out.fill(value);
    return s;
  }

  async read(s: Storage): Promise<Float32Array> {
    return this.readSync(s);
  }

  readSync(s: Storage): Float32Array {
    return new Float32Array(sto(s));
  }

  release(s: Storage): void {
    this.live--;
    this.liveBytes -= sto(s).byteLength;
  }

  unary(op: UnaryOp, a: Storage, n: number, param = 0): Storage {
    const [s, out] = this.alloc(n);
    const x = sto(a);
    const f = unaryFns[op];
    for (let i = 0; i < n; i++) out[i] = f(x[i], param);
    return s;
  }

  binary(op: BinaryOp, a: Storage, b: Storage | number, shape: number[], aStrides: number[], bStrides: number[]): Storage {
    const n = numel(shape);
    const [s, out] = this.alloc(n);
    const x = sto(a);
    const f = binaryFns[op];
    if (typeof b === "number") {
      for (let i = 0; i < n; i++) out[i] = f(x[offsetOf(i, shape, aStrides)], b);
    } else {
      const y = sto(b);
      for (let i = 0; i < n; i++) out[i] = f(x[offsetOf(i, shape, aStrides)], y[offsetOf(i, shape, bStrides)]);
    }
    return s;
  }

  stridedCopy(a: Storage, shape: number[], strides: number[]): Storage {
    const n = numel(shape);
    const [s, out] = this.alloc(n);
    const x = sto(a);
    for (let i = 0; i < n; i++) out[i] = x[offsetOf(i, shape, strides)];
    return s;
  }

  reduce(op: ReduceOp, a: Storage, kept: number[], keptStrides: number[], red: number[], redStrides: number[]): Storage {
    const nOut = numel(kept);
    const nRed = numel(red);
    const [s, out] = this.alloc(nOut);
    const x = sto(a);
    for (let o = 0; o < nOut; o++) {
      const base = offsetOf(o, kept, keptStrides);
      if (op === "sum") {
        let acc = 0;
        for (let r = 0; r < nRed; r++) acc += x[base + offsetOf(r, red, redStrides)];
        out[o] = acc;
      } else {
        let best = -Infinity;
        let bestIdx = 0;
        for (let r = 0; r < nRed; r++) {
          const v = x[base + offsetOf(r, red, redStrides)];
          if (v > best) {
            best = v;
            bestIdx = r;
          }
        }
        out[o] = op === "max" ? best : bestIdx;
      }
    }
    return s;
  }

  matmul(a: Storage, b: Storage, d: MatmulDims): Storage {
    const [s, out] = this.alloc(d.batch * d.m * d.n);
    const x = sto(a);
    const y = sto(b);
    const [aB, aM, aK] = d.aStrides;
    const [bB, bK, bN] = d.bStrides;
    for (let t = 0; t < d.batch; t++) {
      for (let i = 0; i < d.m; i++) {
        for (let j = 0; j < d.n; j++) {
          let acc = 0;
          for (let k = 0; k < d.k; k++) acc += x[t * aB + i * aM + k * aK] * y[t * bB + k * bK + j * bN];
          out[(t * d.m + i) * d.n + j] = acc;
        }
      }
    }
    return s;
  }

  oneHot(labels: Storage, n: number, classes: number): Storage {
    const [s, out] = this.alloc(n * classes);
    const l = sto(labels);
    for (let i = 0; i < n; i++) {
      const c = Math.round(l[i]);
      if (c >= 0 && c < classes) out[i * classes + c] = 1;
    }
    return s;
  }

  gather(a: Storage, index: Storage, outer: number, dim: number, inner: number, n: number): Storage {
    const [s, out] = this.alloc(outer * n * inner);
    const x = sto(a);
    const idx = sto(index);
    for (let o = 0; o < outer; o++) {
      for (let i = 0; i < n; i++) {
        const r = Math.round(idx[i]);
        if (r < 0 || r >= dim) continue;
        const src = (o * dim + r) * inner;
        out.set(x.subarray(src, src + inner), (o * n + i) * inner);
      }
    }
    return s;
  }

  flush(): void {}

  stats(): BackendStats {
    return { liveStorages: this.live, liveBytes: this.liveBytes, pooledBytes: 0, dispatches: this.dispatches };
  }
}
