/**
 * The backend contract. Backends are deliberately dumb: they see flat f32 storage plus the
 * shapes/strides the tensor layer already worked out (broadcasting, transposes and dim
 * collapsing happen above this line), so a new backend only has to implement these kernels.
 */

/** Opaque handle to a backend's flat f32 buffer. */
export interface Storage {
  readonly size: number;
}

export const UNARY_OPS = [
  "neg", "exp", "log", "sqrt", "relu", "step", "sigmoid", "tanh", "abs", "sign", "square", "recip", "pow",
] as const;
export type UnaryOp = (typeof UNARY_OPS)[number];

export const BINARY_OPS = ["add", "sub", "mul", "div", "max", "min", "eq", "gt", "ge", "lt"] as const;
export type BinaryOp = (typeof BINARY_OPS)[number];

export type ReduceOp = "sum" | "max" | "argmax";

export interface MatmulDims {
  batch: number;
  m: number;
  k: number;
  n: number;
  /** Element strides for a[batch, m, k]. */
  aStrides: [number, number, number];
  /** Element strides for b[batch, k, n]. */
  bStrides: [number, number, number];
}

export interface BackendStats {
  /** Storages handed out and not yet released. */
  liveStorages: number;
  liveBytes: number;
  /** Bytes sitting in the reuse pool (WebGPU only). */
  pooledBytes: number;
  /** Kernel launches since the backend was created. */
  dispatches: number;
}

export interface Backend {
  readonly name: string;

  upload(data: Float32Array): Storage;
  fill(size: number, value: number): Storage;
  read(s: Storage): Promise<Float32Array>;
  /** Only backends with host-visible memory (CPU) implement this. */
  readSync?(s: Storage): Float32Array;
  release(s: Storage): void;

  /** out[i] = op(a[i]); `param` is the exponent for `pow`. */
  unary(op: UnaryOp, a: Storage, n: number, param?: number): Storage;
  /** Contiguous out of `shape`, a/b read through strides (0 = broadcast). `b` may be a scalar. */
  binary(op: BinaryOp, a: Storage, b: Storage | number, shape: number[], aStrides: number[], bStrides: number[]): Storage;
  /** Contiguous copy of `a` read through strides - covers permute and expand. */
  stridedCopy(a: Storage, shape: number[], strides: number[]): Storage;
  /**
   * Reduce over the `red` dims, one output per index of the `kept` dims (contiguous). For
   * argmax the output is the linear index within the reduced dims.
   */
  reduce(op: ReduceOp, a: Storage, kept: number[], keptStrides: number[], red: number[], redStrides: number[]): Storage;
  /** out[batch, m, n] contiguous. */
  matmul(a: Storage, b: Storage, dims: MatmulDims): Storage;
  /** labels[n] (integer-valued f32) -> out[n, classes]. */
  oneHot(labels: Storage, n: number, classes: number): Storage;
  /**
   * Index select on a contiguous a[outer, dim, inner]: out[o, i, j] = a[o, index[i], j] for
   * `index[n]` (integer-valued f32). Out-of-range indices give zeros.
   */
  gather(a: Storage, index: Storage, outer: number, dim: number, inner: number, n: number): Storage;

  /** Submit queued work. No-op for synchronous backends. */
  flush(): void;
  stats(): BackendStats;
}
