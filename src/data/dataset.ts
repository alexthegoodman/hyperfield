import { Rng } from "../random.ts";
import { fmtShape } from "../shape.ts";
import { keep } from "../engine.ts";
import { type Tensor, tensor } from "../tensor.ts";

/** Host-side array with a shape. The first dim is the sample count. */
export interface HostArray {
  data: Float32Array;
  shape: number[];
}

export function hostArray(data: ArrayLike<number>, shape: number[]): HostArray {
  return { data: data instanceof Float32Array ? data : Float32Array.from(data), shape };
}

/**
 * Named fields kept on the host until batched, e.g. `{ x: images, y: labels }`. Batches are
 * gathered on the host and uploaded once per batch.
 */
export class TensorDataset<K extends string = string> {
  readonly length: number;
  private sampleSize: Record<K, number>;

  readonly fields: Record<K, HostArray>;

  constructor(fields: Record<K, HostArray>) {
    this.fields = fields;
    const entries = Object.entries(fields) as [K, HostArray][];
    if (!entries.length) throw new Error("TensorDataset needs at least one field");
    this.length = entries[0][1].shape[0];
    this.sampleSize = {} as Record<K, number>;
    for (const [k, a] of entries) {
      if (a.shape[0] !== this.length) throw new Error(`Field "${k}" has ${a.shape[0]} samples, expected ${this.length}`);
      const per = a.shape.slice(1).reduce((n, d) => n * d, 1);
      if (per * this.length !== a.data.length) throw new Error(`Field "${k}": ${a.data.length} values do not fit ${fmtShape(a.shape)}`);
      this.sampleSize[k] = per;
    }
  }

  /** Gather rows `indices` of every field into new host arrays. */
  gather(indices: ArrayLike<number>): Record<K, HostArray> {
    const out = {} as Record<K, HostArray>;
    for (const k of Object.keys(this.fields) as K[]) {
      const src = this.fields[k];
      const per = this.sampleSize[k];
      const data = new Float32Array(indices.length * per);
      for (let i = 0; i < indices.length; i++) data.set(src.data.subarray(indices[i] * per, (indices[i] + 1) * per), i * per);
      out[k] = { data, shape: [indices.length, ...src.shape.slice(1)] };
    }
    return out;
  }

  /** A view over a contiguous range of samples (no copy). */
  slice(start: number, end = this.length): TensorDataset<K> {
    const out = {} as Record<K, HostArray>;
    for (const k of Object.keys(this.fields) as K[]) {
      const per = this.sampleSize[k];
      const src = this.fields[k];
      out[k] = { data: src.data.subarray(start * per, end * per), shape: [end - start, ...src.shape.slice(1)] };
    }
    return new TensorDataset(out);
  }

  /** Split into [first n samples, the rest]. Shuffle first if the data is ordered. */
  split(n: number): [TensorDataset<K>, TensorDataset<K>] {
    return [this.slice(0, n), this.slice(n)];
  }
}

export interface DataLoaderOptions {
  batchSize?: number;
  shuffle?: boolean;
  /** Seed for shuffling, so runs are reproducible. Each epoch advances the generator. */
  seed?: number;
  dropLast?: boolean;
  /**
   * Dispose each batch's tensors when the loop moves to the next batch (or exits). Default
   * true - a batch is only valid for its own iteration; `clone()` anything you keep.
   */
  autoDispose?: boolean;
}

export type Batch<K extends string> = Record<K, Tensor>;

/** Iterates a dataset in batches of tensors. Each `for..of` is one epoch. */
export class DataLoader<K extends string> implements Iterable<Batch<K>> {
  readonly batchSize: number;
  readonly shuffle: boolean;
  readonly dropLast: boolean;
  readonly autoDispose: boolean;
  readonly dataset: TensorDataset<K>;
  private rng: Rng;

  constructor(dataset: TensorDataset<K>, { batchSize = 32, shuffle = false, seed = 0, dropLast = false, autoDispose = true }: DataLoaderOptions = {}) {
    this.dataset = dataset;
    this.batchSize = batchSize;
    this.shuffle = shuffle;
    this.dropLast = dropLast;
    this.autoDispose = autoDispose;
    this.rng = new Rng(seed);
  }

  /** Batches per epoch. */
  get length(): number {
    const n = this.dataset.length / this.batchSize;
    return this.dropLast ? Math.floor(n) : Math.ceil(n);
  }

  *[Symbol.iterator](): Iterator<Batch<K>> {
    const order = Uint32Array.from({ length: this.dataset.length }, (_, i) => i);
    if (this.shuffle) this.rng.shuffle(order);
    let prev: Batch<K> | null = null;
    const release = () => {
      if (prev && this.autoDispose) for (const t of Object.values<Tensor>(prev)) t.dispose();
      prev = null;
    };
    try {
      for (let b = 0; b < this.length; b++) {
        const idx = order.subarray(b * this.batchSize, Math.min((b + 1) * this.batchSize, order.length));
        const host = this.dataset.gather(idx);
        const batch = {} as Batch<K>;
        for (const k of Object.keys(host) as K[]) batch[k] = keep(tensor(host[k].data, host[k].shape));
        release();
        yield (prev = batch);
      }
    } finally {
      release();
    }
  }
}
