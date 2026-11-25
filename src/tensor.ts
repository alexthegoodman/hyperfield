import type { Backend, BinaryOp, ReduceOp, Storage, UnaryOp } from "./backend/types.ts";
import { StorageRef, finalizer, getBackend, isGradEnabled, keep, noGrad, track } from "./engine.ts";
import {
  type Shape,
  broadcastShapes,
  broadcastStrides,
  collapseDims,
  contiguousStrides,
  fmtShape,
  normAxis,
  numel,
  shapeEq,
} from "./shape.ts";

/** Nested JS arrays of numbers, any depth. */
export type NestedArray = number | NestedArray[];

type GradFn = (grad: Tensor) => (Tensor | null)[];

interface Node {
  inputs: Tensor[];
  backward: GradFn;
  op: string;
}

let nextId = 0;

export class Tensor implements Disposable {
  readonly isTensor = true;
  readonly id = nextId++;
  readonly shape: Shape;
  readonly size: number;
  requiresGrad: boolean;
  /** Accumulated gradient after `backward()`. Owned by this tensor - not cleaned up by scopes. */
  grad: Tensor | null = null;
  /** Optional label, shown by visualizations and errors. */
  name?: string;
  /** @internal */
  _node: Node | null = null;
  private ref: StorageRef | null;

  /** @internal - use `hf.tensor`, `hf.zeros`, ... */
  constructor(ref: StorageRef, shape: Shape, requiresGrad = false) {
    if (numel(shape) !== ref.storage.size) {
      throw new Error(`Shape ${fmtShape(shape)} does not match storage of ${ref.storage.size} elements`);
    }
    this.ref = ref;
    this.shape = Object.freeze([...shape]);
    this.size = ref.storage.size;
    this.requiresGrad = requiresGrad;
    finalizer.register(this, ref, this);
    track(this);
  }

  /** @internal */
  static fromStorage(backend: Backend, storage: Storage, shape: Shape, requiresGrad = false): Tensor {
    return new Tensor(new StorageRef(backend, storage), shape, requiresGrad);
  }

  get rank(): number {
    return this.shape.length;
  }

  get backend(): Backend {
    return this.live().backend;
  }

  get disposed(): boolean {
    return this.ref === null;
  }

  /** @internal */
  get storage(): Storage {
    return this.live().storage;
  }

  /** @internal - a new reference onto this tensor's storage. */
  _retainRef(): StorageRef {
    return this.live().retain();
  }

  private live(): StorageRef {
    if (!this.ref) throw new Error(`Tensor${this.name ? ` "${this.name}"` : ""} ${fmtShape(this.shape)} was used after being disposed`);
    return this.ref;
  }

  /** Release the storage now. Safe to call twice. Also runs at the end of a `using` block. */
  dispose(): void {
    if (!this.ref) return;
    finalizer.unregister(this);
    this.ref.release();
    this.ref = null;
    this._node = null;
    if (this.grad) {
      this.grad.dispose();
      this.grad = null;
    }
  }

  [Symbol.dispose](): void {
    this.dispose();
  }

  toString(): string {
    return `Tensor(${fmtShape(this.shape)}${this.requiresGrad ? ", requiresGrad" : ""}${this.disposed ? ", disposed" : ""})`;
  }

  // ---- reading -----------------------------------------------------------------------

  /** Copy the values to the host. */
  async data(): Promise<Float32Array> {
    return this.backend.read(this.storage);
  }

  /** Synchronous read. Only available on the CPU backend. */
  dataSync(): Float32Array {
    const b = this.backend;
    if (!b.readSync) throw new Error(`dataSync() is not supported on the ${b.name} backend - use await t.data()`);
    return b.readSync(this.storage);
  }

  async item(): Promise<number> {
    if (this.size !== 1) throw new Error(`item() needs a single-element tensor, got ${fmtShape(this.shape)}`);
    return (await this.data())[0];
  }

  /** Values as nested arrays matching the shape. */
  async array(): Promise<NestedArray> {
    return nest(await this.data(), this.shape);
  }

  // ---- autograd ------------------------------------------------------------------------

  requiresGrad_(value = true): this {
    this.requiresGrad = value;
    return this;
  }

  /** Same storage, no graph history. */
  detach(): Tensor {
    return new Tensor(this.live().retain(), this.shape);
  }

  /**
   * Backpropagate from this tensor. With no argument it must be a scalar (seeded with 1).
   * The graph is freed afterwards unless `retainGraph` is set.
   */
  backward(grad?: Tensor, { retainGraph = false } = {}): void {
    if (!grad && this.size !== 1) throw new Error(`backward() without a gradient needs a scalar, got ${fmtShape(this.shape)}`);
    noGrad(() => {
      const seed = grad ?? full(this.shape, 1, { backend: this.backend });
      const order = topoSort(this);
      const grads = new Map<number, Tensor>([[this.id, seed]]);
      for (const t of order) {
        const g = grads.get(t.id);
        if (!g) continue;
        grads.delete(t.id);
        if (t._node) {
          const inputGrads = t._node.backward(g);
          t._node.inputs.forEach((inp, i) => {
            const ig = inputGrads[i];
            if (!ig || !inp.requiresGrad) return;
            const prev = grads.get(inp.id);
            grads.set(inp.id, prev ? prev.add(ig) : ig);
          });
          if (!retainGraph) t._node = null;
        } else if (t.requiresGrad) {
          // Backward fns may hand the same tensor to several inputs (e.g. add), so a leaf
          // always gets its own handle onto the storage.
          const acc = t.grad ? t.grad.add(g) : g.detach();
          t.grad?.dispose();
          t.grad = keep(acc);
        }
      }
    });
  }

  // ---- elementwise -------------------------------------------------------------------

  private unary(op: UnaryOp, back: GradFn | null, param?: number): Tensor {
    const out = Tensor.fromStorage(this.backend, this.backend.unary(op, this.storage, this.size, param), this.shape);
    return record(out, op, [this], back);
  }

  neg(): Tensor {
    return this.unary("neg", (g) => [g.neg()]);
  }
  exp(): Tensor {
    const out: Tensor = this.unary("exp", (g) => [g.mul(out)]);
    return out;
  }
  log(): Tensor {
    return this.unary("log", (g) => [g.div(this)]);
  }
  sqrt(): Tensor {
    const out: Tensor = this.unary("sqrt", (g) => [g.div(out).mul(0.5)]);
    return out;
  }
  relu(): Tensor {
    return this.unary("relu", (g) => [g.mul(this.unaryRaw("step"))]);
  }
  sigmoid(): Tensor {
    const out: Tensor = this.unary("sigmoid", (g) => [g.mul(out).mul(out.neg().add(1))]);
    return out;
  }
  tanh(): Tensor {
    const out: Tensor = this.unary("tanh", (g) => [g.mul(out.square().neg().add(1))]);
    return out;
  }
  abs(): Tensor {
    return this.unary("abs", (g) => [g.mul(this.unaryRaw("sign"))]);
  }
  sign(): Tensor {
    return this.unaryRaw("sign");
  }
  square(): Tensor {
    return this.unary("square", (g) => [g.mul(this).mul(2)]);
  }
  reciprocal(): Tensor {
    const out: Tensor = this.unary("recip", (g) => [g.mul(out.square()).neg()]);
    return out;
  }
  pow(exponent: number): Tensor {
    if (exponent === 2) return this.square();
    return this.unary("pow", (g) => [g.mul(this.pow(exponent - 1)).mul(exponent)], exponent);
  }

  private unaryRaw(op: UnaryOp): Tensor {
    return Tensor.fromStorage(this.backend, this.backend.unary(op, this.storage, this.size), this.shape);
  }

  private binary(op: BinaryOp, other: Tensor | number, back: ((g: Tensor, b: Tensor | number) => (Tensor | null)[]) | null): Tensor {
    const be = this.backend;
    let out: Tensor;
    if (typeof other === "number") {
      out = Tensor.fromStorage(be, be.binary(op, this.storage, other, [this.size], [1], [0]), this.shape);
    } else {
      if (other.backend !== be) throw new Error(`Tensors are on different backends (${be.name} vs ${other.backend.name})`);
      const shape = broadcastShapes(this.shape, other.shape);
      const c = collapseDims(shape, broadcastStrides(this.shape, shape), broadcastStrides(other.shape, shape));
      out = Tensor.fromStorage(be, be.binary(op, this.storage, other.storage, c.shape, c.strides[0], c.strides[1]), shape);
    }
    return record(out, op, typeof other === "number" ? [this] : [this, other], back && ((g) => back(g, other)));
  }

  add(other: Tensor | number): Tensor {
    return this.binary("add", other, (g, b) => [g.sumTo(this.shape), isT(b) ? g.sumTo(b.shape) : null]);
  }
  sub(other: Tensor | number): Tensor {
    return this.binary("sub", other, (g, b) => [g.sumTo(this.shape), isT(b) ? g.neg().sumTo(b.shape) : null]);
  }
  mul(other: Tensor | number): Tensor {
    return this.binary("mul", other, (g, b) => [g.mul(b).sumTo(this.shape), isT(b) ? g.mul(this).sumTo(b.shape) : null]);
  }
  div(other: Tensor | number): Tensor {
    return this.binary("div", other, (g, b) => [
      g.div(b).sumTo(this.shape),
      isT(b) ? g.mul(this).div(b.square()).neg().sumTo(b.shape) : null,
    ]);
  }
  /** Elementwise max. Ties send the gradient to `this`. */
  maximum(other: Tensor | number): Tensor {
    return this.binary("max", other, (g, b) => {
      const mask = this.compare("ge", b);
      return [g.mul(mask).sumTo(this.shape), isT(b) ? g.mul(mask.neg().add(1)).sumTo(b.shape) : null];
    });
  }
  minimum(other: Tensor | number): Tensor {
    return this.binary("min", other, (g, b) => {
      const mask = this.compare("lt", b).add(this.compare("eq", b));
      return [g.mul(mask).sumTo(this.shape), isT(b) ? g.mul(mask.neg().add(1)).sumTo(b.shape) : null];
    });
  }

  private compare(op: BinaryOp, other: Tensor | number): Tensor {
    return noGrad(() => this.binary(op, other, null));
  }
  /** 1 where equal, else 0. Not differentiable. */
  eq(other: Tensor | number): Tensor {
    return this.compare("eq", other);
  }
  gt(other: Tensor | number): Tensor {
    return this.compare("gt", other);
  }
  ge(other: Tensor | number): Tensor {
    return this.compare("ge", other);
  }
  lt(other: Tensor | number): Tensor {
    return this.compare("lt", other);
  }

  // ---- reductions --------------------------------------------------------------------

  private reduceRaw(op: ReduceOp, axes: number[]): Tensor {
    const strides = contiguousStrides(this.shape);
    const isRed = this.shape.map((_, i) => axes.includes(i));
    const keptShape = this.shape.filter((_, i) => !isRed[i]);
    const keptStrides = strides.filter((_, i) => !isRed[i]);
    const redShape = this.shape.filter((_, i) => isRed[i]);
    const redStrides = strides.filter((_, i) => isRed[i]);
    const k = collapseDims(keptShape, keptStrides);
    // argmax reports a linear index in the reduced dims, so those must keep their layout.
    const r = op === "argmax" ? { shape: redShape, strides: [redStrides] } : collapseDims(redShape, redStrides);
    const outShape = this.shape.map((d, i) => (isRed[i] ? 1 : d));
    const s = this.backend.reduce(op, this.storage, k.shape, k.strides[0], r.shape, r.strides[0]);
    return Tensor.fromStorage(this.backend, s, outShape);
  }

  private axesOf(dim?: number | number[]): number[] {
    if (dim === undefined) return this.shape.map((_, i) => i);
    return (Array.isArray(dim) ? dim : [dim]).map((d) => normAxis(d, this.rank));
  }

  private dropAxes(t: Tensor, axes: number[], keepdim: boolean): Tensor {
    if (keepdim) return t;
    return t.reshape(this.shape.filter((_, i) => !axes.includes(i)));
  }

  sum(dim?: number | number[], keepdim = false): Tensor {
    const axes = this.axesOf(dim);
    const raw = record(this.reduceRaw("sum", axes), "sum", [this], (g) => [g.expand(this.shape)]);
    return this.dropAxes(raw, axes, keepdim);
  }

  mean(dim?: number | number[], keepdim = false): Tensor {
    const axes = this.axesOf(dim);
    const count = axes.reduce((n, a) => n * this.shape[a], 1);
    return this.sum(dim, keepdim).div(count);
  }

  /** Max values along `dim` (all dims if omitted). The gradient flows to every tied maximum. */
  max(dim?: number | number[], keepdim = false): Tensor {
    const axes = this.axesOf(dim);
    const raw: Tensor = record(this.reduceRaw("max", axes), "max", [this], (g) => [g.mul(this.eq(raw))]);
    return this.dropAxes(raw, axes, keepdim);
  }

  /** Index of the max along `dim`, as integer-valued floats. Not differentiable. */
  argmax(dim = -1, keepdim = false): Tensor {
    const axes = [normAxis(dim, this.rank)];
    return this.dropAxes(this.reduceRaw("argmax", axes), axes, keepdim);
  }

  /** Sum the broadcast dims away so a gradient matches `shape`. */
  sumTo(shape: Shape): Tensor {
    if (shapeEq(this.shape, shape)) return this;
    const lead = this.rank - shape.length;
    const axes: number[] = [];
    this.shape.forEach((d, i) => {
      if (i < lead || (shape[i - lead] === 1 && d !== 1)) axes.push(i);
    });
    return this.sum(axes, true).reshape(shape);
  }

  // ---- shape ops -------------------------------------------------------------------------

  /** Free view with a new shape. One dim may be -1. */
  reshape(shape: Shape): Tensor {
    const s = [...shape];
    const hole = s.indexOf(-1);
    if (hole >= 0) s[hole] = this.size / numel(s.filter((_, i) => i !== hole));
    if (numel(s) !== this.size) throw new Error(`Cannot reshape ${fmtShape(this.shape)} to ${fmtShape(shape)}`);
    const out = new Tensor(this.live().retain(), s);
    return record(out, "reshape", [this], (g) => [g.reshape(this.shape)]);
  }
  view(shape: Shape): Tensor {
    return this.reshape(shape);
  }

  flatten(startDim = 0, endDim = -1): Tensor {
    const s = normAxis(startDim, this.rank);
    const e = normAxis(endDim, this.rank);
    return this.reshape([...this.shape.slice(0, s), numel(this.shape.slice(s, e + 1)), ...this.shape.slice(e + 1)]);
  }

  unsqueeze(dim: number): Tensor {
    const d = dim < 0 ? dim + this.rank + 1 : dim;
    return this.reshape([...this.shape.slice(0, d), 1, ...this.shape.slice(d)]);
  }

  squeeze(dim?: number): Tensor {
    if (dim === undefined) return this.reshape(this.shape.filter((d) => d !== 1));
    const d = normAxis(dim, this.rank);
    if (this.shape[d] !== 1) return this;
    return this.reshape(this.shape.filter((_, i) => i !== d));
  }

  /** Materialized permutation of dims. */
  permute(dims: number[]): Tensor {
    const perm = dims.map((d) => normAxis(d, this.rank));
    const strides = contiguousStrides(this.shape);
    const shape = perm.map((p) => this.shape[p]);
    const c = collapseDims(shape, perm.map((p) => strides[p]));
    const out = Tensor.fromStorage(this.backend, this.backend.stridedCopy(this.storage, c.shape, c.strides[0]), shape);
    const inv = perm.map((_, i) => perm.indexOf(i));
    return record(out, "permute", [this], (g) => [g.permute(inv)]);
  }

  transpose(dim0 = -2, dim1 = -1): Tensor {
    const perm = this.shape.map((_, i) => i);
    const a = normAxis(dim0, this.rank);
    const b = normAxis(dim1, this.rank);
    [perm[a], perm[b]] = [perm[b], perm[a]];
    return this.permute(perm);
  }

  /** Transpose of a 2D tensor. */
  get T(): Tensor {
    if (this.rank !== 2) throw new Error(`.T needs a 2D tensor, got ${fmtShape(this.shape)}`);
    return this.transpose(0, 1);
  }

  /** Materialized broadcast to `shape`. */
  expand(shape: Shape): Tensor {
    if (shapeEq(this.shape, shape)) return this;
    const target = broadcastShapes(this.shape, shape);
    if (!shapeEq(target, shape)) throw new Error(`Cannot expand ${fmtShape(this.shape)} to ${fmtShape(shape)}`);
    const c = collapseDims(target, broadcastStrides(this.shape, target));
    const out = Tensor.fromStorage(this.backend, this.backend.stridedCopy(this.storage, c.shape, c.strides[0]), target);
    return record(out, "expand", [this], (g) => [g.sumTo(this.shape)]);
  }

  /** Deep copy (new storage), differentiable. */
  clone(): Tensor {
    const out = Tensor.fromStorage(this.backend, this.backend.stridedCopy(this.storage, [this.size], [1]), this.shape);
    return record(out, "clone", [this], (g) => [g]);
  }

  // ---- linear algebra ----------------------------------------------------------------

  /**
   * Matrix product with PyTorch semantics: 1D vectors are promoted and squeezed back, leading
   * batch dims broadcast. Transposed inputs are read through strides on the backward pass.
   */
  matmul(other: Tensor): Tensor {
    if (this.rank === 0 || other.rank === 0) throw new Error("matmul needs at least 1D tensors");
    const a = this.rank === 1 ? this.unsqueeze(0) : this;
    const b = other.rank === 1 ? other.unsqueeze(1) : other;
    let out = matmulRaw(a, b, false, false);
    out = record(out, "matmul", [a, b], (g) => [
      matmulRaw(g, b, false, true).sumTo(a.shape),
      matmulRaw(a, g, true, false).sumTo(b.shape),
    ]);
    if (this.rank === 1) out = out.squeeze(-2);
    if (other.rank === 1) out = out.squeeze(-1);
    return out;
  }

  /** Replace this tensor's values with `src`'s (same shape). Used by optimizers. Shares storage. */
  assign_(src: Tensor): this {
    if (!shapeEq(src.shape, this.shape)) throw new Error(`assign_: shape ${fmtShape(src.shape)} != ${fmtShape(this.shape)}`);
    const next = src.live().retain();
    this.live().release();
    finalizer.unregister(this);
    this.ref = next;
    finalizer.register(this, next, this);
    return this;
  }

  /** One-hot encode integer labels: [...] -> [..., classes]. */
  oneHot(classes: number): Tensor {
    const s = this.backend.oneHot(this.storage, this.size, classes);
    return Tensor.fromStorage(this.backend, s, [...this.shape, classes]);
  }

  /**
   * Rows of `dim` picked by a 1D tensor of integer indices (as floats), like
   * `torch.index_select`. Out-of-range indices (e.g. -1) give zeros. Differentiable in
   * `this`; the backward pass scatter-adds the gradient rows (index.size * inner work).
   */
  indexSelect(dim: number, index: Tensor): Tensor {
    if (index.rank !== 1) throw new Error(`indexSelect needs a 1D index, got ${fmtShape(index.shape)}`);
    const d = normAxis(dim, this.rank);
    const outer = numel(this.shape.slice(0, d));
    const inner = numel(this.shape.slice(d + 1));
    const rows = this.shape[d];
    const n = index.size;
    const s = this.backend.gather(this.storage, index.storage, outer, rows, inner, n);
    const shape = this.shape.map((v, i) => (i === d ? n : v));
    const out = Tensor.fromStorage(this.backend, s, shape);
    return record(out, "indexSelect", [this], (g) => {
      return [Tensor.fromStorage(this.backend, this.backend.scatterAdd(g.storage, index.storage, outer, rows, inner, n), this.shape)];
    });
  }

  /** 1 / sqrt(x). */
  rsqrt(): Tensor {
    return this.sqrt().reciprocal();
  }
}

/**
 * y = x @ weightᵀ + bias, with weight stored [out, in] as in PyTorch. Leading dims of `x` are
 * flattened for the product and restored after. The transpose is a stride trick, not a copy.
 */
export function linear(x: Tensor, weight: Tensor, bias?: Tensor | null): Tensor {
  const inF = x.shape[x.rank - 1];
  if (weight.rank !== 2 || weight.shape[1] !== inF) {
    throw new Error(`linear: input ${fmtShape(x.shape)} does not match weight ${fmtShape(weight.shape)}`);
  }
  const lead = x.shape.slice(0, -1);
  const x2 = x.rank === 2 ? x : x.reshape([-1, inF]);
  let y = matmulRaw(x2, weight, false, true);
  y = record(y, "linear", [x2, weight], (g) => [matmulRaw(g, weight, false, false), matmulRaw(g, x2, true, false)]);
  if (bias) y = y.add(bias);
  return x.rank === 2 ? y : y.reshape([...lead, weight.shape[0]]);
}

/**
 * Join tensors along `dim` (like `torch.cat`). Every other dim must match. Differentiable;
 * each input's gradient is its slice of the output's, picked with indexSelect.
 */
export function cat(tensors: Tensor[], dim = 0): Tensor {
  if (!tensors.length) throw new Error("cat needs at least one tensor");
  const first = tensors[0];
  const d = normAxis(dim, first.rank);
  for (const t of tensors) {
    if (t.rank !== first.rank || t.shape.some((v, i) => i !== d && v !== first.shape[i])) {
      throw new Error(`cat: ${fmtShape(t.shape)} does not match ${fmtShape(first.shape)} outside dim ${d}`);
    }
  }
  const parts = tensors.filter((t) => t.shape[d] > 0);
  if (parts.length === 1) return parts[0];
  if (parts.length === 0) return first;
  const outer = numel(first.shape.slice(0, d));
  const inner = numel(first.shape.slice(d + 1));
  const b = first.backend;
  let s = parts[0].storage;
  let rows = parts[0].shape[d];
  for (const t of parts.slice(1)) {
    const next = b.concat(s, t.storage, outer, rows * inner, t.shape[d] * inner);
    if (s !== parts[0].storage) b.release(s);
    s = next;
    rows += t.shape[d];
  }
  const out = Tensor.fromStorage(b, s, first.shape.map((v, i) => (i === d ? rows : v)));
  return record(out, "cat", parts, (g) => {
    let start = 0;
    return parts.map((t) => {
      const n = t.shape[d];
      const idx = arange(start, start + n, 1, { backend: b });
      start += n;
      return g.indexSelect(d, idx);
    });
  });
}

function isT(x: Tensor | number): x is Tensor {
  return typeof x !== "number";
}

/** a[..., m, k] @ b[..., k, n], with optional transposes read through strides. */
function matmulRaw(a: Tensor, b: Tensor, transA: boolean, transB: boolean): Tensor {
  const [am, ak] = transA ? [a.shape[a.rank - 1], a.shape[a.rank - 2]] : [a.shape[a.rank - 2], a.shape[a.rank - 1]];
  const [bk, bn] = transB ? [b.shape[b.rank - 1], b.shape[b.rank - 2]] : [b.shape[b.rank - 2], b.shape[b.rank - 1]];
  if (ak !== bk) throw new Error(`matmul: inner dims differ, ${fmtShape(a.shape)}${transA ? "ᵀ" : ""} @ ${fmtShape(b.shape)}${transB ? "ᵀ" : ""}`);
  const aBatch = a.shape.slice(0, -2);
  const bBatch = b.shape.slice(0, -2);
  const batchShape = broadcastShapes(aBatch, bBatch);
  const batch = numel(batchShape);
  // Batch strides: only support either a full batch or a fully broadcast one per operand,
  // after flattening; mixed partial broadcasts are expanded first.
  const flatBatch = (t: Tensor, tb: Shape): [Tensor, number] => {
    const n = numel(tb);
    if (n === batch) return [t, t.shape[t.rank - 1] * t.shape[t.rank - 2]];
    if (n === 1) return [t, 0];
    return [t.expand([...batchShape, t.shape[t.rank - 2], t.shape[t.rank - 1]]), t.shape[t.rank - 1] * t.shape[t.rank - 2]];
  };
  const [aa, aBS] = flatBatch(a, aBatch);
  const [bb, bBS] = flatBatch(b, bBatch);
  const aCols = a.shape[a.rank - 1];
  const bCols = b.shape[b.rank - 1];
  const s = a.backend.matmul(aa.storage, bb.storage, {
    batch,
    m: am,
    k: ak,
    n: bn,
    aStrides: [aBS, transA ? 1 : aCols, transA ? aCols : 1],
    bStrides: [bBS, transB ? 1 : bCols, transB ? bCols : 1],
  });
  const out = Tensor.fromStorage(a.backend, s, [...batchShape, am, bn]);
  if (aa !== a) aa.dispose();
  if (bb !== b) bb.dispose();
  return out;
}

/** @internal - attach a backward function to `out` when grad mode is on and an input needs it. */
export function record(out: Tensor, op: string, inputs: Tensor[], backward: GradFn | null): Tensor {
  if (backward && isGradEnabled() && inputs.some((t) => t.requiresGrad)) {
    out.requiresGrad = true;
    out._node = { inputs, backward, op };
  }
  return out;
}

/** Reverse topological order from `root` (root first). */
function topoSort(root: Tensor): Tensor[] {
  const order: Tensor[] = [];
  const seen = new Set<number>();
  const stack: [Tensor, boolean][] = [[root, false]];
  while (stack.length) {
    const [t, done] = stack.pop()!;
    if (done) {
      order.push(t);
      continue;
    }
    if (seen.has(t.id)) continue;
    seen.add(t.id);
    stack.push([t, true]);
    for (const inp of t._node?.inputs ?? []) if (!seen.has(inp.id)) stack.push([inp, false]);
  }
  return order.reverse();
}

function nest(data: Float32Array, shape: Shape): NestedArray {
  if (shape.length === 0) return data[0];
  const [d, ...rest] = shape;
  const step = numel(rest);
  return Array.from({ length: d }, (_, i) => nest(data.subarray(i * step, (i + 1) * step), rest));
}

// ---- creation --------------------------------------------------------------------------

export interface TensorOptions {
  requiresGrad?: boolean;
  backend?: Backend;
}

function flattenNested(data: NestedArray, shape: number[], out: number[], depth = 0): void {
  if (typeof data === "number") {
    out.push(data);
    return;
  }
  if (shape.length === depth) shape.push(data.length);
  else if (shape[depth] !== data.length) throw new Error("Ragged nested array - every row must have the same length");
  for (const v of data) flattenNested(v, shape, out, depth + 1);
}

/** Create a tensor from nested arrays, or from a flat typed array plus a shape. */
export function tensor(data: NestedArray | ArrayLike<number>, shape?: Shape, opts: TensorOptions = {}): Tensor {
  const backend = opts.backend ?? getBackend();
  let flat: Float32Array;
  let s: number[];
  if (typeof data === "number" || Array.isArray(data)) {
    const values: number[] = [];
    s = [];
    flattenNested(data as NestedArray, s, values);
    flat = Float32Array.from(values);
    if (shape) s = [...shape];
  } else {
    flat = data instanceof Float32Array ? data : Float32Array.from(data);
    s = shape ? [...shape] : [flat.length];
  }
  if (numel(s) !== flat.length) throw new Error(`${flat.length} values do not fit shape ${fmtShape(s)}`);
  return Tensor.fromStorage(backend, backend.upload(flat), s, opts.requiresGrad);
}

export function full(shape: Shape, value: number, opts: TensorOptions = {}): Tensor {
  const backend = opts.backend ?? getBackend();
  return Tensor.fromStorage(backend, backend.fill(numel(shape), value), shape, opts.requiresGrad);
}

export function zeros(shape: Shape, opts?: TensorOptions): Tensor {
  return full(shape, 0, opts);
}

export function ones(shape: Shape, opts?: TensorOptions): Tensor {
  return full(shape, 1, opts);
}

export function zerosLike(t: Tensor): Tensor {
  return full(t.shape, 0, { backend: t.backend });
}

export function arange(start: number, end?: number, step = 1, opts?: TensorOptions): Tensor {
  if (end === undefined) [start, end] = [0, start];
  const n = Math.max(0, Math.ceil((end - start) / step));
  return tensor(Float32Array.from({ length: n }, (_, i) => start + i * step), [n], opts);
}
