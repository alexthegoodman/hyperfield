// Engram (DeepSeek, "Conditional Memory via Scalable Lookup", arXiv 2601.07372): hashed
// n-gram embeddings of the surface tokens, gated by the hidden state, then a short causal
// conv. Module and parameter names follow deepseek-ai/Engram `engram_demo_v1.py`, so its
// state dicts load as they are (`key_projs.0.weight`, `short_conv.conv.weight`, ...).
import { Rng, uniform } from "../random.ts";
import { type Tensor, cat, tensor, zeros } from "../tensor.ts";
import type { KVCache } from "./cache.ts";
import { causalConv1d, silu } from "./functional.ts";
import { Embedding, Linear, RMSNorm } from "./layers.ts";
import { Buffer, Module, Parameter } from "./module.ts";

const INT64_MAX = (1n << 63n) - 1n;
const PRIME_1 = 10007;

function isPrime(n: number): boolean {
  if (n < 2) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
}

export interface NgramHashOptions {
  /** Largest n-gram order; orders 2..maxNgram are hashed (default 3). */
  maxNgram?: number;
  /** Hash heads per order (default 8). */
  headsPerNgram?: number;
  /** Rows per head for each order 2..maxNgram, rounded up to distinct primes (the demo's `engram_vocab_size`). */
  tableSizes: number[];
  /** Every layer that has an Engram: primes are distinct across all of them. */
  layerIds: number[];
  /** Size of the (compressed) vocabulary the ids come from. Bounds the multipliers. */
  vocabSize: number;
  /** Token before the start of the sequence (after compression). Default 0. */
  padId?: number;
  /** Seed of the multipliers; layer l draws from seed + 10007 l. */
  seed?: number;
  /**
   * Multipliers per layer (one odd number per shift 0..maxNgram-1), e.g. the ones the demo's
   * numpy generator drew. Without them they come from Hyperfield's own Rng, which is not numpy's.
   */
  multipliers?: Record<number, readonly (number | bigint)[]>;
  /** Raw token id -> compressed id (`hf.text.compressVocab(tok).lookup`), applied before hashing. */
  lookup?: ArrayLike<number>;
}

/**
 * Engram's addressing, on the host: for every order n, `mix = t[0]*m0 ^ t[-1]*m1 ^ ...` over
 * the current and n-1 previous token ids (int64, exact via BigInt), and head j reads row
 * `mix mod p_j` of its own prime-sized table. The ids are known before the forward pass, which
 * is what lets the real model prefetch rows from host memory.
 */
export class NgramHash {
  readonly maxNgram: number;
  readonly headsPerNgram: number;
  readonly padId: number;
  readonly vocabSize: number;
  readonly lookup?: ArrayLike<number>;
  /** layer -> [order - 2][head] table sizes. */
  readonly primes = new Map<number, number[][]>();
  /** layer -> multiplier per shift. */
  readonly multipliers = new Map<number, bigint[]>();

  constructor(opts: NgramHashOptions) {
    this.maxNgram = opts.maxNgram ?? 3;
    this.headsPerNgram = opts.headsPerNgram ?? 8;
    this.padId = opts.padId ?? 0;
    this.vocabSize = opts.vocabSize;
    this.lookup = opts.lookup;
    if (opts.tableSizes.length !== this.maxNgram - 1) throw new Error(`NgramHash: tableSizes needs ${this.maxNgram - 1} entries (orders 2..${this.maxNgram})`);
    const seed = opts.seed ?? 0;
    // As the demo: half = (int64 max / vocab) / 2, multiplier = 2 r + 1 with r in [0, half).
    const half = INT64_MAX / BigInt(this.vocabSize) / 2n || 1n;
    const seen = new Set<number>();
    for (const layer of opts.layerIds) {
      const given = opts.multipliers?.[layer];
      let ms: bigint[];
      if (given) {
        ms = given.map((m) => BigInt(m));
        if (ms.length !== this.maxNgram) throw new Error(`NgramHash: layer ${layer} needs ${this.maxNgram} multipliers`);
      } else {
        const rng = new Rng(seed + PRIME_1 * layer);
        const draw = () => (BigInt(Math.floor(rng.next() * 2 ** 32)) << 32n) | BigInt(Math.floor(rng.next() * 2 ** 32));
        ms = Array.from({ length: this.maxNgram }, () => (draw() % half) * 2n + 1n);
      }
      this.multipliers.set(layer, ms);
      // As the demo's calculate_vocab_size_across_layers: each order starts its search at
      // its table size and skips primes any earlier head took.
      const orders: number[][] = [];
      for (let n = 2; n <= this.maxNgram; n++) {
        const heads: number[] = [];
        let start = opts.tableSizes[n - 2] - 1;
        for (let j = 0; j < this.headsPerNgram; j++) {
          let p = start + 1;
          while (!isPrime(p) || seen.has(p)) p++;
          seen.add(p);
          heads.push(p);
          start = p;
        }
        orders.push(heads);
      }
      this.primes.set(layer, orders);
    }
  }

  /** Heads over all orders (the width of `hash`'s last dim). */
  get totalHeads(): number {
    return (this.maxNgram - 1) * this.headsPerNgram;
  }

  /** Table sizes of `layer`, order-major (order 2's heads first). */
  sizes(layer: number): number[] {
    return this.layerPrimes(layer).flat();
  }

  private layerPrimes(layer: number): number[][] {
    const p = this.primes.get(layer);
    if (!p) throw new Error(`NgramHash: layer ${layer} is not in layerIds`);
    return p;
  }

  private compress(id: number): number {
    return this.lookup ? this.lookup[id] : id;
  }

  /**
   * Head-local row ids [batch, seq, totalHeads] for `ids` [batch, seq] (row-major). `prev`
   * [batch, maxNgram - 1] holds the raw ids before the chunk, oldest first (-1 = before the
   * start); without it the sequence starts with PAD.
   */
  hash(ids: ArrayLike<number>, batch: number, seq: number, layer: number, prev?: ArrayLike<number>): Int32Array {
    const primes = this.layerPrimes(layer).map((o) => o.map((p) => BigInt(p)));
    const ms = this.multipliers.get(layer)!;
    const n = this.maxNgram;
    const h = this.totalHeads;
    const out = new Int32Array(batch * seq * h);
    const pad = BigInt(this.padId);
    for (let b = 0; b < batch; b++) {
      const tok = (t: number): bigint => {
        if (t >= 0) return BigInt(this.compress(ids[b * seq + t]));
        if (!prev) return pad;
        const raw = prev[b * (n - 1) + (n - 1) + t];
        return raw < 0 ? pad : BigInt(this.compress(raw));
      };
      for (let t = 0; t < seq; t++) {
        let mix = tok(t) * ms[0];
        let o = (b * seq + t) * h;
        for (let order = 2; order <= n; order++) {
          mix ^= tok(t - (order - 1)) * ms[order - 1];
          for (const p of primes[order - 2]) out[o++] = Number(mix % p);
        }
      }
    }
    return out;
  }
}

/** One table for many heads: head i's rows start at `offsets[i]` (the demo's MultiHeadEmbedding). */
export class MultiHeadEmbedding extends Module {
  readonly embedding: Embedding;
  readonly offsets: Buffer;

  constructor(sizes: number[], dim: number) {
    super();
    this.embedding = new Embedding(sizes.reduce((a, b) => a + b, 0), dim);
    const off: number[] = [];
    sizes.reduce((acc, n) => (off.push(acc), acc + n), 0);
    using o = tensor(off, [off.length]);
    this.offsets = new Buffer(o);
  }

  /** Head-local ids [..., heads] -> rows [..., heads, dim]. */
  forward(ids: Tensor): Tensor {
    return this.embedding.call(ids.add(this.offsets));
  }
}

export interface CausalConv1dOptions {
  dilation?: number;
  /** "zeros" (the paper: a fresh conv is the identity) or "uniform" (PyTorch's Conv1d default, as the demo). */
  init?: "zeros" | "uniform";
}

/** Depthwise causal Conv1d without bias over [b, s, channels]; weight [channels, 1, kernel] as PyTorch. */
export class CausalConv1d extends Module {
  readonly weight: Parameter;
  readonly dilation: number;
  readonly kernel: number;

  constructor(channels: number, kernel: number, { dilation = 1, init = "zeros" }: CausalConv1dOptions = {}) {
    super();
    this.dilation = dilation;
    this.kernel = kernel;
    const bound = 1 / Math.sqrt(kernel);
    using w = init === "zeros" ? zeros([channels, 1, kernel]) : uniform([channels, 1, kernel], -bound, bound);
    this.weight = new Parameter(w);
    this.weight.name = "weight";
  }

  /** Positions of history a cached step needs: (kernel - 1) * dilation. */
  get history(): number {
    return (this.kernel - 1) * this.dilation;
  }

  forward(x: Tensor, history?: Tensor): Tensor {
    return causalConv1d(x, this.weight, { dilation: this.dilation, history });
  }
}

export interface ShortConvOptions extends CausalConv1dOptions {
  kernel?: number;
  normEps?: number;
  hcMult?: number;
  activation?: boolean;
}

/** The demo's ShortConv: RMSNorm per stream, one depthwise causal conv over all streams, SiLU. */
export class ShortConv extends Module {
  readonly conv: CausalConv1d;
  readonly norms: RMSNorm[];
  readonly activation: boolean;

  constructor(hiddenSize: number, { kernel = 4, dilation = 1, normEps = 1e-5, hcMult = 4, activation = true, init }: ShortConvOptions = {}) {
    super();
    this.conv = new CausalConv1d(hiddenSize * hcMult, kernel, { dilation, init });
    this.norms = Array.from({ length: hcMult }, () => new RMSNorm(hiddenSize, { eps: normEps }));
    this.activation = activation;
  }

  /** x [b, s, streams, d] -> [b, s, streams, d]. */
  forward(x: Tensor): Tensor {
    return this.run(x).y;
  }

  /** Also returns the normed conv input [b, s, streams * d], which a cached step keeps as history. */
  run(x: Tensor, history?: Tensor): { y: Tensor; normed: Tensor } {
    const [b, s, g, d] = x.shape;
    const parts = this.norms.map((norm, i) => norm.call(x.indexSelect(2, tensor([i], [1], { backend: x.backend })).reshape([b, s, d])));
    const normed = parts.length === 1 ? parts[0] : cat(parts, -1);
    let y = this.conv.forward(normed, history);
    if (this.activation) y = silu(y);
    return { y: y.reshape([b, s, g, d]), normed };
  }
}

export interface EngramOptions extends Omit<NgramHashOptions, "layerIds"> {
  /** This layer's id (picks its multipliers and primes). */
  layerId: number;
  /** All Engram layers of the model (default [layerId]); needed so primes match the demo's. */
  layerIds?: number[];
  /** Width of the residual stream. */
  hiddenSize: number;
  /** Hyper-connection streams (the paper uses 4 with mHC; 1 = a plain residual). */
  hcMult?: number;
  /** Width of all heads of one order together (the demo's n_embed_per_ngram). */
  embedPerNgram: number;
  /** Short conv kernel (default 4); dilation is maxNgram. */
  kernel?: number;
  /** Conv weight init (default "zeros", as the paper). */
  convInit?: "zeros" | "uniform";
  /** Bias on the key and value projections (default true, as the demo). */
  bias?: boolean;
  /** Eps of the key, query and conv RMSNorms (default: RMSNorm's for key/query, 1e-5 for the conv, as the demo). */
  normEps?: number;
}

export interface EngramInput {
  /** [b, s, d] when hcMult is 1, else [b, s, hcMult, d]. */
  hidden: Tensor;
  /** Raw token ids [b, s], row-major (host side - they are hashed before any GPU work). */
  ids: ArrayLike<number>;
  /** Carries the last token ids and conv inputs between generation steps. */
  cache?: KVCache;
}

/**
 * The Engram layer. Returns the update only; the block adds it: `h = engram({ hidden: h, ids }) + h`.
 * memory e = concat over orders and heads of table rows; per stream m the gate is
 * `sigmoid(signed_sqrt(<norm1_m(W_K,m e), norm2_m(h_m)> / sqrt(d)))`, value = gate * W_V e,
 * out = value + SiLU(conv(norm(value))) with a depthwise causal conv of dilation maxNgram.
 */
export class Engram extends Module<EngramInput, Tensor> {
  readonly layerId: number;
  readonly hiddenSize: number;
  readonly hcMult: number;
  readonly hash: NgramHash;
  readonly multi_head_embedding: MultiHeadEmbedding;
  readonly short_conv: ShortConv;
  readonly value_proj: Linear;
  readonly key_projs: Linear[];
  readonly norm1: RMSNorm[];
  readonly norm2: RMSNorm[];

  constructor(opts: EngramOptions) {
    super();
    const { layerId, hiddenSize, embedPerNgram, hcMult = 1, kernel = 4, bias = true, normEps } = opts;
    this.layerId = layerId;
    this.hiddenSize = hiddenSize;
    this.hcMult = hcMult;
    this.hash = new NgramHash({ ...opts, layerIds: opts.layerIds ?? [layerId] });
    const heads = this.hash.headsPerNgram;
    if (embedPerNgram % heads) throw new Error(`Engram: embedPerNgram ${embedPerNgram} must divide by ${heads} heads`);
    this.multi_head_embedding = new MultiHeadEmbedding(this.hash.sizes(layerId), embedPerNgram / heads);
    this.short_conv = new ShortConv(hiddenSize, { kernel, dilation: this.hash.maxNgram, hcMult, init: opts.convInit ?? "zeros", normEps: normEps ?? 1e-5 });
    const memory = (this.hash.maxNgram - 1) * embedPerNgram;
    this.value_proj = new Linear(memory, hiddenSize, { bias });
    this.key_projs = Array.from({ length: hcMult }, () => new Linear(memory, hiddenSize, { bias }));
    const eps = normEps === undefined ? {} : { eps: normEps };
    this.norm1 = Array.from({ length: hcMult }, () => new RMSNorm(hiddenSize, eps));
    this.norm2 = Array.from({ length: hcMult }, () => new RMSNorm(hiddenSize, eps));
  }

  /** Head-local row ids [b, s, heads] for these tokens, as the forward pass computes them. */
  rows(ids: ArrayLike<number>, batch: number, seq: number, prev?: ArrayLike<number>): Int32Array {
    return this.hash.hash(ids, batch, seq, this.layerId, prev);
  }

  /** The per-stream gate [b, s, hcMult] and the memory read, for inspection. */
  gates({ hidden, ids, cache }: EngramInput): { gate: Tensor; memory: Tensor } {
    const { gate, memory } = this.read(this.streams(hidden), ids, cache, false);
    return { gate: gate.reshape(gate.shape.slice(0, 3)), memory };
  }

  forward({ hidden, ids, cache }: EngramInput): Tensor {
    const h = this.streams(hidden);
    const [b, s, g, d] = h.shape;
    const { gate, memory } = this.read(h, ids, cache, true);
    const value = gate.mul(this.value_proj.call(memory).unsqueeze(2)); // [b, s, g, d]
    const key = `engram.${this.layerId}.conv`;
    const history = cache?.get(key);
    const { y, normed } = this.short_conv.run(value, history);
    if (cache) {
      const keep = this.short_conv.conv.history;
      const all = cat([history ?? zeros([b, keep, g * d], { backend: h.backend }), normed], 1);
      cache.set(key, all.indexSelect(1, tensor(Array.from({ length: keep }, (_, i) => all.shape[1] - keep + i), [keep], { backend: h.backend })));
    }
    const out = value.add(y);
    return hidden.rank === 3 ? out.reshape([b, s, d]) : out;
  }

  private streams(hidden: Tensor): Tensor {
    if (hidden.rank === 3 && this.hcMult === 1) return hidden.unsqueeze(2);
    if (hidden.rank !== 4 || hidden.shape[2] !== this.hcMult) throw new Error(`Engram: hidden [${hidden.shape}] does not match hcMult ${this.hcMult}`);
    return hidden;
  }

  private read(h: Tensor, ids: ArrayLike<number>, cache: KVCache | undefined, advance: boolean): { gate: Tensor; memory: Tensor } {
    const [b, s, g, d] = h.shape;
    if (ids.length !== b * s) throw new Error(`Engram: ${ids.length} ids for hidden [${h.shape}]`);
    const n = this.hash.maxNgram;
    const idsKey = `engram.${this.layerId}.ids`;
    const prev = cache?.getHost<Int32Array>(idsKey);
    const rows = this.rows(ids, b, s, prev);
    if (cache && advance) {
      // Keep the last n - 1 raw ids of (prev ++ ids) per sequence.
      const next = new Int32Array(b * (n - 1));
      for (let i = 0; i < b; i++) {
        for (let k = 0; k < n - 1; k++) {
          const t = s - (n - 1) + k;
          next[i * (n - 1) + k] = t >= 0 ? ids[i * s + t] : prev ? prev[i * (n - 1) + (n - 1) + t] : -1;
        }
      }
      cache.setHost(idsKey, next);
    }
    const heads = this.hash.totalHeads;
    const memory = this.multi_head_embedding.call(tensor(rows, [b, s, heads], { backend: h.backend })).reshape([b, s, -1]);
    const gates = this.key_projs.map((proj, m) => {
      const k = this.norm1[m].call(proj.call(memory));
      const q = this.norm2[m].call(g === 1 ? h.reshape([b, s, d]) : h.indexSelect(2, tensor([m], [1], { backend: h.backend })).reshape([b, s, d]));
      const dot = k.mul(q).sum(-1).div(Math.sqrt(d));
      // signed sqrt: keeps the sign, compresses large dot products before the sigmoid.
      return dot.abs().maximum(1e-6).sqrt().mul(dot.sign()).sigmoid().reshape([b, s, 1, 1]);
    });
    return { gate: gates.length === 1 ? gates[0] : cat(gates, 2), memory };
  }
}
