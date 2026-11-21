import type { Backend, QuantFormat } from "../backend/types.ts";
import { getBackend, keep } from "../engine.ts";
import { f16Round } from "../io/dtype.ts";
import type { StateDict, TensorEntry } from "../nn/module.ts";
import { fmtShape, numel } from "../shape.ts";
import { Tensor, arange, record } from "../tensor.ts";

export type { QuantFormat } from "../backend/types.ts";

/**
 * A quantized [rows, cols] matrix on the host (see `QuantFormat`): `packed` holds the signed
 * integers, `scales` one value per group ([rows, cols / groupSize], f16-representable).
 */
export interface QuantizedData extends QuantFormat {
  shape: [number, number];
  packed: Uint32Array;
  scales: Float32Array;
}

export interface QuantizeOptions {
  /** 8 (default) or 4. */
  bits?: 4 | 8;
  /** Values per scale. Default 32, or the row width for rows narrower than that. */
  groupSize?: number;
}

export function isQuantized(e: TensorEntry | QuantizedData): e is QuantizedData {
  return "packed" in e;
}

function checkFormat(shape: readonly number[], bits: number, groupSize: number): void {
  if (shape.length !== 2) throw new Error(`quantize: expected a 2D weight, got ${fmtShape(shape)}`);
  if (bits !== 4 && bits !== 8) throw new Error(`quantize: bits must be 4 or 8, got ${bits}`);
  const cols = shape[1];
  if (cols % (32 / bits) || cols % groupSize) {
    throw new Error(`quantize: ${fmtShape(shape)} rows must split into whole u32 words and groups of ${groupSize}`);
  }
}

/** The group size `quantize` uses for rows of `cols` values. */
export function defaultGroupSize(cols: number, groupSize?: number): number {
  return groupSize ?? (cols < 32 ? cols : 32);
}

/**
 * Symmetric round-to-nearest quantization per group, as in llama.cpp's Q8_0 / Q4_0: the
 * value with the largest magnitude maps to the most negative integer (-128 or -8) exactly,
 * so every one of the 2^bits levels is usable. Scales are rounded to f16 first, so files can
 * store them as f16 with no further loss.
 */
export function quantize(data: Float32Array, shape: readonly number[], { bits = 8, groupSize }: QuantizeOptions = {}): QuantizedData {
  const [rows, cols] = shape;
  const group = defaultGroupSize(cols, groupSize);
  checkFormat(shape, bits, group);
  if (data.length !== rows * cols) throw new Error(`quantize: ${data.length} values do not fill ${fmtShape(shape)}`);
  const qmin = -(2 ** (bits - 1));
  const qmax = -qmin - 1;
  const per = 32 / bits;
  const mask = 2 ** bits - 1;
  const packed = new Uint32Array(data.length / per);
  const scales = new Float32Array(data.length / group);
  for (let g = 0; g < scales.length; g++) {
    const start = g * group;
    let peak = 0;
    for (let i = start; i < start + group; i++) if (Math.abs(data[i]) > Math.abs(peak)) peak = data[i];
    const d = f16Round(peak / qmin);
    scales[g] = d;
    if (d === 0) continue;
    for (let i = start; i < start + group; i++) {
      const v = Math.min(qmax, Math.max(qmin, Math.round(data[i] / d)));
      packed[(i / per) | 0] |= (v & mask) << ((i % per) * bits);
    }
  }
  return { shape: [rows, cols], bits, groupSize: group, packed, scales };
}

/** Back to f32 values (row-major [rows, cols]). */
export function dequantize({ shape, bits, groupSize, packed, scales }: QuantizedData): Float32Array {
  const per = 32 / bits;
  const out = new Float32Array(shape[0] * shape[1]);
  for (let i = 0; i < out.length; i++) {
    const shift = (i % per) * bits;
    out[i] = ((packed[(i / per) | 0] << (32 - shift - bits)) >> (32 - bits)) * scales[(i / groupSize) | 0];
  }
  return out;
}

/** Bytes a quantized matrix takes with f16 scales (as stored in a safetensors file). */
export function quantizedBytes(q: QuantFormat & { shape: readonly number[] }): number {
  const n = q.shape[0] * q.shape[1];
  return (n * q.bits) / 8 + (n / q.groupSize) * 2;
}

/**
 * A quantized weight matrix on a backend. Not a `Tensor`: the only ops are the ones that
 * dequantize on the fly (`qlinear`, `qembedding`, `dequantize`). Lives until disposed,
 * like a parameter.
 */
export class QTensor implements Disposable {
  readonly isQTensor = true;
  readonly shape: readonly [number, number];
  readonly bits: 4 | 8;
  readonly groupSize: number;
  /** Packed words, [rows * cols * bits / 32]. */
  readonly packed: Tensor;
  /** [rows, cols / groupSize]. */
  readonly scales: Tensor;
  name?: string;

  private constructor(shape: [number, number], fmt: QuantFormat, packed: Tensor, scales: Tensor) {
    this.shape = Object.freeze(shape);
    this.bits = fmt.bits;
    this.groupSize = fmt.groupSize;
    this.packed = keep(packed);
    this.scales = keep(scales);
  }

  static from(q: QuantizedData, { backend = getBackend() }: { backend?: Backend } = {}): QTensor {
    checkFormat(q.shape, q.bits, q.groupSize);
    const n = q.shape[0] * q.shape[1];
    if (q.packed.length * (32 / q.bits) !== n || q.scales.length * q.groupSize !== n) {
      throw new Error(`QTensor.from: packed/scales sizes do not match ${fmtShape(q.shape)}`);
    }
    const packed = Tensor.fromStorage(backend, backend.uploadU32(q.packed), [q.packed.length]);
    const scales = Tensor.fromStorage(backend, backend.upload(q.scales), [q.shape[0], q.shape[1] / q.groupSize]);
    return new QTensor([q.shape[0], q.shape[1]], q, packed, scales);
  }

  get format(): QuantFormat {
    return { bits: this.bits, groupSize: this.groupSize };
  }

  /** Number of (logical) elements. */
  get size(): number {
    return this.shape[0] * this.shape[1];
  }

  /** Device bytes: packed words plus f32 scales. */
  get byteSize(): number {
    return (this.packed.size + this.scales.size) * 4;
  }

  get backend(): Backend {
    return this.packed.backend;
  }

  get disposed(): boolean {
    return this.packed.disposed;
  }

  /** The f32 matrix, as a new tensor. */
  dequantize(): Tensor {
    using rows = arange(this.shape[0], undefined, 1, { backend: this.backend });
    return qgather(this, rows);
  }

  async data(): Promise<QuantizedData> {
    const [p, s] = await Promise.all([this.packed.data(), this.scales.data()]);
    return { shape: [this.shape[0], this.shape[1]], ...this.format, packed: new Uint32Array(p.buffer, p.byteOffset, p.length), scales: s };
  }

  dispose(): void {
    this.packed.dispose();
    this.scales.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }

  toString(): string {
    return `QTensor(${fmtShape(this.shape)}, int${this.bits}, group ${this.groupSize}${this.disposed ? ", disposed" : ""})`;
  }
}

function qgather(w: QTensor, flat: Tensor): Tensor {
  const be = w.backend;
  const [rows, cols] = w.shape;
  const s = be.qgather(w.packed.storage, w.scales.storage, flat.storage, rows, cols, flat.size, w.format);
  return Tensor.fromStorage(be, s, [flat.size, cols]);
}

/** Rows of a quantized `weight` [num, dim] for integer ids of any shape -> [...ids.shape, dim]. */
export function qembedding(ids: Tensor, weight: QTensor): Tensor {
  const rows = qgather(weight, ids.rank === 1 ? ids : ids.reshape([-1]));
  return ids.rank === 1 ? rows : rows.reshape([...ids.shape, weight.shape[1]]);
}

/**
 * y = x @ weightᵀ + bias with a quantized weight [out, in]. The weight is dequantized inside
 * the matmul kernel. Differentiable in `x` (and `bias`), not in the weight.
 */
export function qlinear(x: Tensor, weight: QTensor, bias?: Tensor | null): Tensor {
  const [outF, inF] = weight.shape;
  if (x.shape[x.rank - 1] !== inF) throw new Error(`qlinear: input ${fmtShape(x.shape)} does not match weight ${fmtShape(weight.shape)}`);
  const lead = x.shape.slice(0, -1);
  const m = numel(lead);
  const be = x.backend;
  const s = be.qmatmul(x.storage, weight.packed.storage, weight.scales.storage, m, inF, outF, weight.format);
  let y = Tensor.fromStorage(be, s, [m, outF]);
  y = record(y, "qlinear", [x], (g) => {
    using w = weight.dequantize();
    return [g.matmul(w).reshape(x.shape)];
  });
  if (bias) y = y.add(bias);
  return y.reshape([...lead, outF]);
}

/** Whether a weight of `shape` can be quantized with these options. */
export function fitsFormat(shape: readonly number[], { bits = 8, groupSize }: QuantizeOptions = {}): boolean {
  if (shape.length !== 2) return false;
  const g = defaultGroupSize(shape[1], groupSize);
  return shape[1] % (32 / bits) === 0 && shape[1] % g === 0;
}

export interface QuantizeStateDictOptions extends QuantizeOptions {
  /**
   * Which entries to quantize. Default: 2D `*weight` entries whose rows fit the format
   * (Linear and Embedding weights, in most models).
   */
  include?: (name: string, shape: readonly number[]) => boolean;
}

/**
 * Quantize the matching f32 entries of a state dict, on the host. `module.loadStateDict` of
 * the result swaps each Linear / Embedding with a quantized one.
 */
export function quantizeStateDict(state: StateDict, opts: QuantizeStateDictOptions = {}): StateDict {
  const bits = opts.bits ?? 8;
  const include = opts.include ?? ((name, shape) => name.endsWith("weight") && fitsFormat(shape, opts));
  const out: StateDict = {};
  for (const [name, e] of Object.entries(state)) {
    out[name] = !isQuantized(e) && include(name, e.shape) ? quantize(e.data, e.shape, { bits, groupSize: opts.groupSize }) : e;
  }
  return out;
}
