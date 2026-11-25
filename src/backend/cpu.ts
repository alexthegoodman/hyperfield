import { numel } from "../shape.ts";
import type { Backend, BackendStats, BinaryOp, MatmulDims, QuantFormat, ReduceOp, Storage, UnaryOp } from "./types.ts";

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

/** The same bytes as u32 words. */
function words(s: Storage): Uint32Array {
  const d = sto(s);
  return new Uint32Array(d.buffer, d.byteOffset, d.length);
}

/** Row `r` of a quantized [rows, cols] matrix into `out` (cols values). */
function dequantRow(q: Uint32Array, scales: Float32Array, r: number, cols: number, { bits, groupSize }: QuantFormat, out: Float32Array): void {
  const per = 32 / bits;
  const base = r * cols;
  for (let j = 0; j < cols; j++) {
    const e = base + j;
    const shift = (e % per) * bits;
    // Shift the lane to the top, then arithmetic-shift back down to sign-extend it.
    const v = (q[(e / per) | 0] << (32 - shift - bits)) >> (32 - bits);
    out[j] = v * scales[(e / groupSize) | 0];
  }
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

  uploadU32(data: Uint32Array): Storage {
    return this.make(new Float32Array(data.slice().buffer));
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

  scatterAdd(g: Storage, index: Storage, outer: number, dim: number, inner: number, n: number): Storage {
    const [s, out] = this.alloc(outer * dim * inner);
    const x = sto(g);
    const idx = sto(index);
    for (let o = 0; o < outer; o++) {
      for (let i = 0; i < n; i++) {
        const r = Math.round(idx[i]);
        if (r < 0 || r >= dim) continue;
        const dst = (o * dim + r) * inner;
        const src = (o * n + i) * inner;
        for (let j = 0; j < inner; j++) out[dst + j] += x[src + j];
      }
    }
    return s;
  }

  concat(a: Storage, b: Storage, outer: number, aInner: number, bInner: number): Storage {
    const w = aInner + bInner;
    const [s, out] = this.alloc(outer * w);
    const x = sto(a);
    const y = sto(b);
    for (let o = 0; o < outer; o++) {
      out.set(x.subarray(o * aInner, (o + 1) * aInner), o * w);
      out.set(y.subarray(o * bInner, (o + 1) * bInner), o * w + aInner);
    }
    return s;
  }

  qgather(q: Storage, scales: Storage, index: Storage, rows: number, cols: number, n: number, fmt: QuantFormat): Storage {
    const [s, out] = this.alloc(n * cols);
    const w = words(q);
    const sc = sto(scales);
    const idx = sto(index);
    const row = new Float32Array(cols);
    for (let i = 0; i < n; i++) {
      const r = Math.round(idx[i]);
      if (r < 0 || r >= rows) continue;
      dequantRow(w, sc, r, cols, fmt, row);
      out.set(row, i * cols);
    }
    return s;
  }

  qmatmul(x: Storage, q: Storage, scales: Storage, m: number, k: number, n: number, fmt: QuantFormat): Storage {
    const [s, out] = this.alloc(m * n);
    const a = sto(x);
    const w = words(q);
    const sc = sto(scales);
    const row = new Float32Array(k);
    for (let j = 0; j < n; j++) {
      dequantRow(w, sc, j, k, fmt, row);
      for (let i = 0; i < m; i++) {
        let acc = 0;
        for (let t = 0; t < k; t++) acc += a[i * k + t] * row[t];
        out[i * n + j] = acc;
      }
    }
    return s;
  }

  flush(): void {}

  stats(): BackendStats {
    return { liveStorages: this.live, liveBytes: this.liveBytes, pooledBytes: 0, dispatches: this.dispatches };
  }
}
