import * as hf from "../../src/index.ts";

const { nn } = hf;
type Tensor = hf.Tensor;

/**
 * The Yumon decoder (yumon-pet python-train/dec_model.py, `YumonDec`) in Hyperfield, for
 * inference. Parameter names match the PyTorch state dict, so `model.pt` loads strictly.
 * Covers what the RunPod configs use: tied, factorized embeddings (token_embed_dim), a frozen
 * JL map in front of each SwiGLU MLP, an N-Grammer layer, elementwise attention gates,
 * interleaved-pair RoPE and RMSNorm (eps 1e-6). Burn-trained checkpoints
 * (yumon-pet `export_dec_safetensors`) also bring Engram layers (engram.rs) and a looped
 * core (looped.rs), squared-ReLU MLPs (mlp_kind relu2) and Engram SOM heads over a torus
 * N-Grammer (docs/SOM.md); their config.json names a `model.safetensors`.
 */

export interface NgramConfig {
  layers: number[];
  num_clusters: number;
  heads: number;
  /** Ids on a rows x cols torus (id = row * cols + col); only Engram SOM heads read it. */
  torus?: [number, number] | null;
}

/** The "model" section of a train_dec.py config.json. */
export interface YumonConfig {
  vocab_size: number;
  embed_dim: number;
  n_layers: number;
  attn_heads: number;
  ff_dim: number;
  max_seq_len: number;
  token_embed_dim?: number | null;
  tie_embeddings?: boolean;
  jl_ffn_dim?: number | null;
  jl_from_layer?: number;
  ngram?: NgramConfig | null;
  gated_attention?: "none" | "headwise" | "elementwise";
  /** Block MLP: SwiGLU (default) or Primer's squared ReLU, w2(relu(w1 x)^2). */
  mlp_kind?: "swiglu" | "relu2";
  engram?: EngramConfig | null;
  loop?: LoopConfig | null;
  /** f32 weights file (default model.pt). */
  weights?: string;
}

/** yumon-pet engram.rs, as written by export_dec_safetensors (hash constants included). */
export interface EngramConfig {
  layers: number[];
  max_ngram: number;
  heads: number;
  head_dim: number;
  table_rows: number;
  kernel: number;
  pad_id: number;
  /** Per layer: the StdRng multipliers and each head's prime table size (order-major). */
  hash: Record<string, { multipliers: number[]; primes: number[] }>;
  /**
   * SOM keys: n-grams of `coarsen x coarsen` blocks of the N-Grammer's torus ids, one lookup per
   * N-Grammer head, `size` rows each (exact when (blocks + 1)^order fits, else the key mod a prime).
   */
  som?: { order: number; coarsen: number; size: number }[];
}

/** yumon-pet looped.rs: blocks core[0]..=core[1] run `passes` times. */
export interface LoopConfig {
  core: [number, number];
  passes: number;
  inject: "none" | "add" | "add_norm";
}

/** One block application: block, pass, KV cache slot (looped.rs `steps`). */
export interface LoopStep {
  layer: number;
  pass: number;
  slot: number;
}

export function loopSteps(loop: LoopConfig | null | undefined, nLayers: number): LoopStep[] {
  const once = (layer: number): LoopStep => ({ layer, pass: 0, slot: layer });
  if (!loop) return Array.from({ length: nLayers }, (_, l) => once(l));
  const [a, b] = loop.core;
  const len = b - a + 1;
  const out: LoopStep[] = [];
  for (let l = 0; l < a; l++) out.push(once(l));
  for (let pass = 0; pass < loop.passes; pass++) {
    for (let l = a; l <= b; l++) out.push({ layer: l, pass, slot: pass === 0 ? l : nLayers + (pass - 1) * len + l - a });
  }
  for (let l = b + 1; l < nLayers; l++) out.push(once(l));
  return out;
}

const EPS = 1e-6;
const ROPE_THETA = 10_000;

/** looped.rs `inject`: x is the state after a pass, e the prelude output. */
function inject(mode: LoopConfig["inject"], x: Tensor, e: Tensor): Tensor {
  if (mode === "none") return x;
  if (mode === "add") return x.add(e);
  const rms = (t: Tensor) => t.square().mean(-1, true).add(EPS).sqrt();
  const y = x.add(e);
  return y.mul(rms(x).div(rms(y)));
}

const linear = (i: number, o: number) => new nn.Linear(i, o, { bias: false });
/** Linear layers become QLinear when a quantized checkpoint is loaded. */
type Lin = hf.nn.Linear | hf.nn.QLinear;
type Emb = hf.nn.Embedding | hf.nn.QEmbedding;

/**
 * RoPE on interleaved pairs (x[2i], x[2i+1]), as x * cos + rot(x) * sin. rot swaps each pair
 * with a sign, done as a matmul with a fixed [d, d] matrix, so no slicing is needed.
 */
class Rope extends nn.Module {
  readonly cos: hf.nn.Buffer;
  readonly sin: hf.nn.Buffer;
  readonly rot: hf.nn.Buffer;

  constructor(seq: number, dim: number) {
    super();
    const cos = new Float32Array(seq * dim);
    const sin = new Float32Array(seq * dim);
    for (let p = 0; p < seq; p++) {
      for (let i = 0; i < dim / 2; i++) {
        // f64 angles rounded to f32 once, like rope_tables.
        const a = p * ROPE_THETA ** (-(2 * i) / dim);
        cos[p * dim + 2 * i] = cos[p * dim + 2 * i + 1] = Math.cos(a);
        sin[p * dim + 2 * i] = sin[p * dim + 2 * i + 1] = Math.sin(a);
      }
    }
    const rot = new Float32Array(dim * dim);
    for (let i = 0; i < dim / 2; i++) {
      rot[(2 * i + 1) * dim + 2 * i] = -1; // out[2i] = -x[2i+1]
      rot[2 * i * dim + 2 * i + 1] = 1; // out[2i+1] = x[2i]
    }
    const buf = (d: Float32Array, shape: number[]) => {
      using t = hf.tensor(d, shape);
      return new nn.Buffer(t, { persistent: false });
    };
    this.cos = buf(cos, [seq, dim]);
    this.sin = buf(sin, [seq, dim]);
    this.rot = buf(rot, [dim, dim]);
  }

  /** x [batch, heads, seq, dim] at positions offset, offset + 1, ... */
  forward(x: Tensor, offset = 0): Tensor {
    const s = x.shape[2];
    const pos = hf.arange(offset, offset + s);
    const cos = this.cos.indexSelect(0, pos);
    const sin = this.sin.indexSelect(0, pos);
    return x.mul(cos).add(x.matmul(this.rot).mul(sin));
  }
}

class SwiGLU extends nn.Module {
  readonly w1: Lin;
  readonly w3: Lin;
  readonly w2: Lin;
  constructor(dIn: number, hidden: number, dOut: number) {
    super();
    this.w1 = linear(dIn, hidden);
    this.w3 = linear(dIn, hidden);
    this.w2 = linear(hidden, dOut);
  }
  forward(x: Tensor): Tensor {
    return this.w2.call(nn.F.silu(this.w1.call(x)).mul(this.w3.call(x)));
  }
}

class Relu2 extends nn.Module {
  readonly w1: Lin;
  readonly w2: Lin;
  constructor(dIn: number, hidden: number, dOut: number) {
    super();
    this.w1 = linear(dIn, hidden);
    this.w2 = linear(hidden, dOut);
  }
  forward(x: Tensor): Tensor {
    return this.w2.call(this.w1.call(x).relu().square());
  }
}

/** What a forward pass shares with every layer. */
interface Step {
  rope: Rope;
  /** Positions before this call's tokens (the cache length). */
  offset: number;
  cache?: hf.nn.KVCache;
  /** KV cache slot of this application (a looped block has one per pass). */
  slot: number;
}

/** Causal mask for `s` new queries at `offset` over offset + s keys (bottom-right aligned). */
function causalMask(s: number, offset: number): Tensor {
  const total = offset + s;
  const m = new Float32Array(s * total);
  for (let i = 0; i < s; i++) m.fill(-1e30, i * total + offset + i + 1, (i + 1) * total);
  return hf.tensor(m, [s, total]);
}

class Block extends nn.Module<[Tensor, Step], Tensor> {
  readonly heads: number;
  readonly attn_norm: hf.nn.RMSNorm;
  readonly q: Lin;
  readonly k: Lin;
  readonly v: Lin;
  readonly o: Lin;
  readonly ffn_norm: hf.nn.RMSNorm;
  readonly gate: Lin | null;
  readonly jl: hf.nn.Buffer | null;
  readonly mlp: SwiGLU | Relu2;

  constructor(cfg: YumonConfig, layer: number) {
    super();
    const w = cfg.embed_dim;
    this.heads = cfg.attn_heads;
    const hd = w / this.heads;
    this.attn_norm = new nn.RMSNorm(w, { eps: EPS });
    this.q = linear(w, w);
    this.k = linear(w, w);
    this.v = linear(w, w);
    this.o = linear(w, w);
    this.ffn_norm = new nn.RMSNorm(w, { eps: EPS });
    const gated = cfg.gated_attention ?? "none";
    const gateW = gated === "elementwise" ? this.heads * hd : gated === "headwise" ? this.heads : 0;
    this.gate = gateW ? linear(w, gateW) : null;
    let mlpIn = w;
    if (cfg.jl_ffn_dim != null && layer >= (cfg.jl_from_layer ?? 0)) {
      mlpIn = cfg.jl_ffn_dim;
      using r = hf.zeros([w, mlpIn]); // loaded from the checkpoint
      this.jl = new nn.Buffer(r);
    } else this.jl = null;
    this.mlp = cfg.mlp_kind === "relu2" ? new Relu2(mlpIn, cfg.ff_dim, w) : new SwiGLU(mlpIn, cfg.ff_dim, w);
  }

  forward([x, { rope, offset, cache, slot }]: [Tensor, Step]): Tensor {
    const [b, s, w] = x.shape;
    const n = this.attn_norm.call(x);
    const split = (t: Tensor) => t.reshape([b, s, this.heads, -1]).transpose(1, 2);
    const q = rope.forward(split(this.q.call(n)), offset);
    let k = rope.forward(split(this.k.call(n)), offset);
    let v = split(this.v.call(n));
    if (cache) [k, v] = cache.append(slot, k, v);
    // One new token sees every cached key; a prompt after cached tokens needs the offset mask.
    const opts = offset === 0 ? { isCausal: s > 1 } : s > 1 ? { attnMask: causalMask(s, offset) } : {};
    let attn = nn.F.scaledDotProductAttention(q, k, v, opts);
    // headwise gates are [b, heads, s, 1] and broadcast over the head dim.
    if (this.gate) attn = attn.mul(split(this.gate.call(n)).sigmoid());
    x = x.add(this.o.call(attn.transpose(1, 2).reshape([b, s, w])));
    let m = this.ffn_norm.call(x);
    if (this.jl) m = m.matmul(this.jl);
    return x.add(this.mlp.call(m));
  }
}

/**
 * N-Grammer (ngrammer.rs): each head's RMS-normalized slice of the residual is snapped to its
 * nearest centroid; the (previous id, id) bigram picks an embedding that is added back
 * through `out`. The centroid loss only matters for training and is not computed.
 */
class Ngram extends nn.Module {
  readonly k: number;
  readonly h: number;
  readonly dh: number;
  readonly centroids: hf.nn.Parameter;
  readonly bigrams: Emb;
  readonly norm: hf.nn.RMSNorm;
  readonly out: Lin;

  constructor(cfg: NgramConfig, width: number) {
    super();
    this.k = cfg.num_clusters;
    this.h = cfg.heads;
    this.dh = width / this.h;
    using c = hf.zeros([this.h, this.k, this.dh]);
    this.centroids = new nn.Parameter(c);
    this.bigrams = new nn.Embedding(this.h * (this.k + 1) * this.k, this.dh);
    this.norm = new nn.RMSNorm(this.dh, { eps: EPS });
    this.out = linear(width, width);
  }

  /** Cluster id per (position, head): [b, s, h], integer-valued. */
  clusterIds(x: Tensor): Tensor {
    const [b, s] = x.shape;
    let h = x.reshape([b, s, this.h, this.dh]);
    h = h.mul(h.square().mean(-1, true).add(EPS).rsqrt());
    h = h.reshape([b * s, this.h, this.dh]).transpose(0, 1); // [heads, rows, dh]
    const c = this.centroids;
    // |c|² - 2 h·c, the row's |h|² is constant per row and dropped (as in PyTorch).
    const dist = c.square().sum(-1).unsqueeze(1).sub(h.matmul(c.transpose(1, 2)).mul(2)); // [heads, rows, k]
    return dist.neg().argmax(-1).transpose(0, 1).reshape([b, s, this.h]);
  }

  /**
   * With a cache, `key` holds the last position's cluster ids from the previous call, so the
   * first new token pairs with them instead of the "no previous" row.
   */
  forward(x: Tensor, cache?: hf.nn.KVCache, key = "ngram"): Tensor {
    return this.run(x, cache, key).x;
  }

  /** `forward` plus the cluster ids [b, s, h] (Engram SOM heads read them). */
  run(x: Tensor, cache?: hf.nn.KVCache, key = "ngram"): { x: Tensor; ids: Tensor } {
    const [b, s, w] = x.shape;
    const ids = this.clusterIds(x);
    // prev id: the id one position back, `k` (the "no previous" row) at position 0.
    const last = cache?.get(key); // [b, 1, h]
    let prev: Tensor;
    if (last) prev = s === 1 ? last : hf.cat([last, ids.indexSelect(1, hf.arange(s - 1))], 1);
    else {
      const back = hf.tensor(Float32Array.from({ length: s }, (_, i) => i - 1)); // -1 selects zeros
      const first = hf.tensor(Float32Array.from({ length: s }, (_, i) => (i === 0 ? this.k : 0)), [1, s, 1]);
      prev = ids.indexSelect(1, back).add(first);
    }
    const off = hf.arange(this.h).mul((this.k + 1) * this.k);
    const flat = prev.mul(this.k).add(ids).add(off); // exact: ids < 2^24
    const emb = this.norm.call(this.bigrams.call(flat)).reshape([b, s, w]);
    // Replaced only now: `last` (= prev) is used above and is disposed by the swap.
    if (cache) cache.set(key, s === 1 ? ids : ids.indexSelect(1, hf.tensor([s - 1])));
    return { x: x.add(this.out.call(emb)), ids };
  }
}

/** Integer-valued f32 table that is not part of the state dict. */
function lookupBuffer(values: ArrayLike<number>): hf.nn.Buffer {
  using t = hf.tensor(Float32Array.from(values), [values.length]);
  return new nn.Buffer(t, { persistent: false });
}

/** One SOM key of `SomEngram`: row = offset + head * size + (key mod size). */
class SomKey extends nn.Module {
  readonly order: number;
  readonly radix: number;
  /** key -> key mod size, when the key space does not fit (null = dense). */
  readonly rows: hf.nn.Buffer | null;
  /** First row of each N-Grammer head's table [heads]. */
  readonly heads: hf.nn.Buffer;

  constructor(order: number, radix: number, size: number, offset: number, ngHeads: number) {
    super();
    this.order = order;
    this.radix = radix;
    const space = radix ** order;
    this.rows = space === size ? null : lookupBuffer(Array.from({ length: space }, (_, k) => k % size));
    this.heads = lookupBuffer(Array.from({ length: ngHeads }, (_, h) => offset + h * size));
  }

  /** Keys [b, s, heads] -> table rows. */
  forward(key: Tensor): Tensor {
    const k = this.rows ? this.rows.indexSelect(0, key.reshape([-1])).reshape(key.shape) : key;
    return k.add(this.heads);
  }
}

/** nn.MultiHeadEmbedding with room for the SOM rows after the hash heads'. */
class EngramTable extends nn.Module {
  readonly embedding: Emb;
  readonly offsets: hf.nn.Buffer;
  constructor(primes: number[], rows: number, dim: number) {
    super();
    this.embedding = new nn.Embedding(rows, dim);
    const off: number[] = [];
    primes.reduce((acc, p) => (off.push(acc), acc + p), 0);
    using o = hf.tensor(off, [off.length]);
    this.offsets = new nn.Buffer(o);
  }

  /** Head-local hash rows [b, s, heads] -> [b, s, heads * dim]. */
  forward(rows: Tensor): Tensor {
    const [b, s] = rows.shape;
    return this.embedding.call(rows.add(this.offsets)).reshape([b, s, -1]);
  }
}

/**
 * Engram with SOM heads (engram.rs `som`, docs/SOM.md). Besides nn.Engram's hashed token
 * n-grams, each SOM key reads, per N-Grammer head, the n-gram of coarse torus blocks of the
 * cluster ids up to this position; those rows follow the hash heads' in the same table, and the
 * memory is [hash heads, SOM keys x N-Grammer heads] wide. Parameter names are nn.Engram's
 * (hcMult 1). Returns the update; the caller adds it to the residual.
 */
interface SomEngramInput {
  x: Tensor;
  /** Token ids on the host. */
  ids: ArrayLike<number>;
  /** The N-Grammer's cluster ids [b, s, ngHeads]. */
  codes: Tensor;
  cache?: hf.nn.KVCache;
}

class SomEngram extends nn.Module<SomEngramInput, Tensor> {
  readonly layer: number;
  readonly hash: hf.nn.NgramHash;
  /** Cluster ids kept from earlier calls (largest order - 1). */
  readonly history: number;
  /** Cluster id standing for "before the sequence". */
  readonly bos: number;
  readonly ngHeads: number;
  readonly multi_head_embedding: EngramTable;
  readonly key_projs: Lin[];
  readonly value_proj: Lin;
  readonly norm1: hf.nn.RMSNorm[];
  readonly norm2: hf.nn.RMSNorm[];
  readonly short_conv: hf.nn.ShortConv;
  /** Block of each cluster id, and of `bos` last (SomGrid::coarse_map). */
  readonly cells: hf.nn.Buffer;
  readonly keys: SomKey[];

  constructor(cfg: YumonConfig, layer: number) {
    super();
    const e = cfg.engram!;
    const ng = cfg.ngram;
    if (!ng?.torus) throw new Error("Engram SOM heads need an N-Grammer torus");
    const w = cfg.embed_dim;
    this.layer = layer;
    const hash = e.hash[String(layer)];
    this.hash = new nn.NgramHash({
      maxNgram: e.max_ngram, headsPerNgram: e.heads, tableSizes: Array(e.max_ngram - 1).fill(e.table_rows),
      layerIds: e.layers, vocabSize: cfg.vocab_size, padId: e.pad_id, multipliers: { [layer]: hash.multipliers },
    });
    if (this.hash.sizes(layer).join() !== hash.primes.join()) throw new Error(`engram.${layer}: primes ${this.hash.sizes(layer)} differ from the checkpoint's ${hash.primes}`);
    const [rows, cols] = ng.torus;
    this.ngHeads = ng.heads;
    this.bos = rows * cols;
    const som = e.som!;
    const f = som[0].coarsen;
    if (som.some((k) => k.coarsen !== f)) throw new Error("Engram SOM keys with different coarsen values are not supported");
    const bc = cols / f;
    const blocks = (rows / f) * bc;
    this.cells = lookupBuffer([...Array.from({ length: rows * cols }, (_, id) => Math.floor(id / cols / f) * bc + Math.floor((id % cols) / f)), blocks]);
    let total = hash.primes.reduce((a, b) => a + b, 0);
    this.keys = som.map((k) => {
      const key = new SomKey(k.order, blocks + 1, k.size, total, ng.heads);
      total += k.size * ng.heads;
      return key;
    });
    this.history = Math.max(...som.map((k) => k.order - 1));
    this.multi_head_embedding = new EngramTable(hash.primes, total, e.head_dim);
    const memory = (this.hash.totalHeads + som.length * ng.heads) * e.head_dim;
    this.key_projs = [linear(memory, w)];
    this.value_proj = linear(memory, w);
    this.norm1 = [new nn.RMSNorm(w, { eps: EPS })];
    this.norm2 = [new nn.RMSNorm(w, { eps: EPS })];
    this.short_conv = new nn.ShortConv(w, { kernel: e.kernel, dilation: e.max_ngram, hcMult: 1, normEps: EPS });
  }

  forward({ x, ids, codes, cache }: SomEngramInput): Tensor {
    const [b, s, w] = x.shape;
    const n = this.hash.maxNgram;
    const be = { backend: x.backend };
    // Hash heads, as nn.Engram (the last n - 1 raw ids carry over in the cache).
    const idsKey = `engram.${this.layer}.ids`;
    const prev = cache?.getHost<Int32Array>(idsKey);
    const hashRows = this.hash.hash(ids, b, s, this.layer, prev);
    if (cache) {
      const next = new Int32Array(b * (n - 1));
      for (let i = 0; i < b; i++) {
        for (let k = 0; k < n - 1; k++) {
          const t = s - (n - 1) + k;
          next[i * (n - 1) + k] = t >= 0 ? ids[i * s + t] : prev ? prev[i * (n - 1) + (n - 1) + t] : -1;
        }
      }
      cache.setHost(idsKey, next);
    }
    const table = this.multi_head_embedding;
    const parts = [table.call(hf.tensor(hashRows, [b, s, this.hash.totalHeads], be))];
    // SOM keys: key = sum_k cell[t - k] * radix^k over the blocks of the cluster ids.
    const h = this.history;
    const codesKey = `engram.${this.layer}.codes`;
    const prevCodes = cache?.get(codesKey) ?? hf.full([b, h, this.ngHeads], this.bos, be);
    const all = hf.cat([prevCodes, codes], 1); // [b, h + s, heads]
    const cells = this.cells.indexSelect(0, all.reshape([-1])).reshape([b, h + s, this.ngHeads]);
    const back = (k: number) => cells.indexSelect(1, hf.arange(h - k, h - k + s, 1, be));
    for (const k of this.keys) {
      let key = back(0);
      for (let j = 1, r = 1; j < k.order; j++) key = key.add(back(j).mul((r *= k.radix)));
      parts.push(table.embedding.call(k.call(key)).reshape([b, s, -1]));
    }
    if (cache) cache.set(codesKey, all.indexSelect(1, hf.arange(s, s + h, 1, be)));
    const memory = hf.cat(parts, -1);
    const key = this.norm1[0].call(this.key_projs[0].call(memory));
    const dot = key.mul(this.norm2[0].call(x)).sum(-1, true).div(Math.sqrt(w));
    const gate = dot.abs().maximum(1e-6).sqrt().mul(dot.sign()).sigmoid();
    const value = this.value_proj.call(memory).mul(gate);
    const convKey = `engram.${this.layer}.conv`;
    const history = cache?.get(convKey);
    const { y, normed } = this.short_conv.run(value.unsqueeze(2), history);
    if (cache) {
      const keep = this.short_conv.conv.history;
      const c = hf.cat([history ?? hf.zeros([b, keep, w], be), normed], 1);
      cache.set(convKey, c.indexSelect(1, hf.arange(c.shape[1] - keep, c.shape[1], 1, be)));
    }
    return value.add(y.reshape([b, s, w]));
  }
}

export interface ForwardOptions {
  /** Only compute logits for the last position (generation). */
  lastOnly?: boolean;
  /** Called with each stage's hidden state [b, s, w] (embed_in, ngram.N, blocks.N, norm). */
  onStage?: (name: string, h: Tensor) => void;
  /**
   * Keys / values (and N-Grammer ids) of earlier calls. `tokens` are the ones after the
   * cached positions; the cache grows by their count.
   */
  cache?: hf.nn.KVCache;
  /** The token ids as numbers: Engram hashes them on the host. Required when the model has Engram layers. */
  ids?: ArrayLike<number>;
}

export class YumonDec extends nn.Module<Tensor, Tensor> {
  readonly cfg: YumonConfig;
  readonly embedding: Emb;
  readonly embed_in: Lin | null;
  readonly blocks: Block[];
  readonly ngram: Ngram[];
  readonly engram: (hf.nn.Engram | SomEngram)[];
  readonly steps: LoopStep[];
  readonly norm: hf.nn.RMSNorm;
  readonly head_down: Lin | null;
  readonly token_head: Lin | null;
  readonly rope: Rope;

  constructor(cfg: YumonConfig) {
    super();
    const w = cfg.embed_dim;
    if (w % cfg.attn_heads || (w / cfg.attn_heads) % 2) throw new Error("embed_dim must split into attn_heads even-width heads");
    this.cfg = cfg;
    const t = cfg.token_embed_dim ?? w;
    const tied = cfg.tie_embeddings ?? false;
    this.embedding = new nn.Embedding(cfg.vocab_size, t);
    this.embed_in = t !== w ? linear(t, w) : null;
    this.blocks = Array.from({ length: cfg.n_layers }, (_, l) => new Block(cfg, l));
    // Sparse array indexed by layer, so names come out as "ngram.<layer>" like the ModuleDict.
    this.ngram = [];
    for (const l of cfg.ngram?.layers ?? []) this.ngram[l] = new Ngram(cfg.ngram!, w);
    this.engram = [];
    const e = cfg.engram;
    for (const l of e?.layers ?? []) {
      if (e!.som?.length) {
        this.engram[l] = new SomEngram(cfg, l);
        continue;
      }
      const hash = e!.hash[String(l)];
      const layer = new nn.Engram({
        layerId: l, layerIds: e!.layers, hiddenSize: w, hcMult: 1, maxNgram: e!.max_ngram, headsPerNgram: e!.heads,
        embedPerNgram: e!.heads * e!.head_dim, tableSizes: Array(e!.max_ngram - 1).fill(e!.table_rows), vocabSize: cfg.vocab_size,
        padId: e!.pad_id, multipliers: { [l]: hash.multipliers }, kernel: e!.kernel, bias: false, normEps: EPS,
      });
      // engram.rs takes consecutive primes over all heads and layers; NgramHash must agree.
      if (layer.hash.sizes(l).join() !== hash.primes.join()) throw new Error(`engram.${l}: primes ${layer.hash.sizes(l)} differ from the checkpoint's ${hash.primes}`);
      this.engram[l] = layer;
    }
    this.steps = loopSteps(cfg.loop, cfg.n_layers);
    this.norm = new nn.RMSNorm(w, { eps: EPS });
    this.head_down = tied && t !== w ? linear(w, t) : null;
    this.token_head = tied ? null : new nn.Linear(w, cfg.vocab_size);
    this.rope = new Rope(cfg.max_seq_len, w / cfg.attn_heads);
  }

  /** Token ids [b, s] (integer-valued floats) -> logits [b, s, vocab] (or [b, 1, vocab]). */
  forward(tokens: Tensor, { lastOnly = false, onStage, cache, ids }: ForwardOptions = {}): Tensor {
    const offset = cache?.length ?? 0;
    if (offset + tokens.shape[1] > this.cfg.max_seq_len) throw new Error(`${offset + tokens.shape[1]} positions exceed the context of ${this.cfg.max_seq_len}`);
    if (this.cfg.engram && !ids) throw new Error("this checkpoint has Engram layers: pass the token ids (logitsFor, or ForwardOptions.ids)");
    let x = this.embedding.call(tokens);
    if (this.embed_in) x = this.embed_in.call(x);
    onStage?.("embed_in", x);
    const loop = this.cfg.loop;
    let prelude: Tensor | undefined;
    // Cluster ids of the latest N-Grammer layer, for Engram SOM heads.
    let codes: Tensor | undefined;
    for (const { layer: l, pass, slot } of this.steps) {
      if (pass === 0) {
        const ng = this.ngram[l];
        if (ng) {
          ({ x, ids: codes } = ng.run(x, cache, `ngram.${l}`));
          onStage?.(`ngram.${l}`, x);
        }
        const en = this.engram[l];
        if (en) {
          if (en instanceof SomEngram) {
            if (!codes) throw new Error(`engram.${l}: SOM heads need an N-Grammer layer at or before it`);
            x = x.add(en.call({ x, ids: ids!, codes, cache }));
          } else x = x.add(en.call({ hidden: x, ids: ids!, cache }));
          onStage?.(`engram.${l}`, x);
        }
      }
      // looped.rs loop_entry: keep the prelude output, re-inject it on later passes.
      if (loop && l === loop.core[0] && loop.passes > 1 && loop.inject !== "none") {
        if (pass === 0) prelude = x;
        else x = inject(loop.inject, x, prelude!);
      }
      x = this.blocks[l].call([x, { rope: this.rope, offset, cache, slot }]);
      onStage?.(pass === 0 ? `blocks.${l}` : `blocks.${l}.pass${pass}`, x);
    }
    if (lastOnly && x.shape[1] > 1) x = x.indexSelect(1, hf.tensor([x.shape[1] - 1]));
    x = this.norm.call(x);
    onStage?.("norm", x);
    if (this.token_head) return this.token_head.call(x);
    if (this.head_down) x = this.head_down.call(x);
    return nn.F.linear(x, this.embedding.weight); // tied (and possibly quantized) table
  }

  /** `forward` with options (Module.call only passes the input). */
  logits(tokens: Tensor, opts: ForwardOptions = {}): Tensor {
    return this.forward(tokens, opts);
  }

  /** Logits for one sequence of token ids [1, ids.length]; passes the ids on for Engram. */
  logitsFor(ids: ArrayLike<number>, opts: Omit<ForwardOptions, "ids"> = {}): Tensor {
    return this.forward(hf.tensor(Float32Array.from(ids), [1, ids.length]), { ...opts, ids });
  }
}

export const PAD = 0;
export const BOS = 1;
export const EOS = 2;
/** samples.rs LANGUAGE_SEPARATOR. */
export const SEPARATOR = "\nYumon: ";

/** f32 (model.pt, or config.weights) or the quantized copies from `npm run quantize:yumon`. */
export type Variant = "f32" | "int8" | "int4";
export const VARIANTS: Variant[] = ["f32", "int8", "int4"];

/** `f32File`: config.weights for Burn exports (model.safetensors). */
export function weightsFile(variant: Variant, f32File = "model.pt"): string {
  return variant === "f32" ? f32File : `model-${variant}.safetensors`;
}

/** The checkpoint's config.json "model" section. */
export async function fetchConfig(baseUrl: string): Promise<YumonConfig> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  return fetch(base + "config.json").then((r) => r.json()).then((c) => c.model as YumonConfig);
}

/** Everything needed to chat with a checkpoint directory (model.pt, config.json, tokenizer.json). */
export interface Yumon {
  model: YumonDec;
  tokenizer: hf.text.Tokenizer;
  config: YumonConfig;
  variant: Variant;
  /** Size of the weights file. */
  fileBytes: number;
}

export async function loadYumon(baseUrl: string, variant: Variant = "f32"): Promise<Yumon> {
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const config = await fetchConfig(base);
  const file = weightsFile(variant, config.weights);
  const [tokenizer, bytes] = await Promise.all([hf.text.Tokenizer.fromUrl(base + "tokenizer.json"), hf.data.fetchBytes(base + file)]);
  const weights = file.endsWith(".pt") ? hf.io.loadTorch(bytes) : hf.io.loadSafetensors(bytes);
  return { config, tokenizer, variant, fileBytes: bytes.byteLength, model: fromStateDict(config, weights) };
}

/** Bytes the weights occupy on the backend (quantized: packed ints + f32 scales). */
export function weightBytes(model: hf.nn.Module<any, any>): number {
  return model.namedState().reduce((n, [, t]) => n + (t instanceof hf.quant.QTensor ? t.byteSize : t.size * 4), 0);
}

export function fromStateDict(config: YumonConfig, weights: hf.nn.StateDict): YumonDec {
  const model = new YumonDec(config).eval();
  model.loadStateDict(weights);
  return model;
}

/** samples.rs human_prefix_for (non-Yumon-Talk tokenizers). */
export const HUMAN = "Human: ";

/** [BOS] "Human: <prompt>" SEPARATOR, the way the training cache lays out a turn. */
export function promptIds(tok: hf.text.Tokenizer, prompt: string): number[] {
  return [BOS, ...tok.encode(HUMAN + prompt, { addSpecialTokens: false }), ...tok.encode(SEPARATOR, { addSpecialTokens: false })];
}

/** [BOS] text, for checkpoints trained on plain continuations (Gherkin, pseudo-code): no turn labels. */
export function rawPromptIds(tok: hf.text.Tokenizer, text: string): number[] {
  return [BOS, ...tok.encode(text, { addSpecialTokens: false })];
}

/**
 * Text of `ids` without PAD/BOS/EOS. "\n", ":", "," and the brackets are special tokens in this
 * vocabulary, so skipSpecialTokens would drop them too.
 */
export function decodeText(tok: hf.text.Tokenizer, ids: number[]): string {
  return tok.decode(ids.filter((t) => t > EOS), { skipSpecialTokens: false });
}

/** One complete earlier exchange. */
export interface Memory {
  human: string;
  yumon: string;
}

export interface ChatPrompt {
  ids: number[];
  /** The message as sent (shortened when it did not fit). */
  message: string;
  /** How many of the memories made it in, newest first. */
  memories: number;
}

/** Tokens kept free for the reply (incl. EOS), like yumon_portal.rs chat_prompt. */
export const replyReserve = (context: number) => Math.min(256, Math.max(8, Math.floor(context / 4)));

/**
 * yumon_portal.rs chat_prompt + samples.rs language_prompt: earlier turns as
 * "Human: ..\nYumon: ..\n" before the message, adding the newest first until the context minus
 * BOS, separator and the reply reserve is full, then laid out oldest first. A message too long
 * on its own is cut from the end; one that cannot fit at all throws.
 */
export function chatPromptIds(tok: hf.text.Tokenizer, message: string, memories: Memory[], context: number): ChatPrompt {
  const count = (s: string) => tok.encode(s, { addSpecialTokens: false }).length;
  const sep = tok.encode(SEPARATOR, { addSpecialTokens: false });
  const budget = context - 1 - sep.length - replyReserve(context);
  if (budget <= count(HUMAN)) throw new Error("Checkpoint context is too short");
  // Longest prefix (by code point) that fits; binary search instead of popping one char at a time.
  const chars = [...message.trim()];
  let [lo, hi] = [0, chars.length];
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (count(HUMAN + chars.slice(0, mid).join("")) <= budget) lo = mid;
    else hi = mid - 1;
  }
  const fitted = chars.slice(0, lo).join("");
  if (!fitted.trim()) throw new Error("Checkpoint context cannot fit your message");
  const current = HUMAN + fitted;
  let prompt = current;
  let turns = "";
  let used = 0;
  for (let i = memories.length - 1; i >= 0; i--) {
    const candidateTurns = `${HUMAN}${memories[i].human}${SEPARATOR}${memories[i].yumon}\n` + turns;
    if (count(candidateTurns + current) > budget) break;
    turns = candidateTurns;
    prompt = turns + current;
    used++;
  }
  return { ids: [BOS, ...tok.encode(prompt, { addSpecialTokens: false }), ...sep], message: fitted, memories: used };
}

/** Where a reply runs on into the next turn (the tokenizer lowercases, so both cases). */
export const TURN_STOPS = ["\nHuman:", "\nhuman:", "\nperson:"];
const NEXT_TURN = /\n(?:human|person):/i;
const STRAY_MARKER = /\n(?:human|person|input|rejected|chosen):/i;

function stripOuterQuotes(s: string): string {
  let t = s.trim();
  for (const [open, close] of [['"', '"'], ["“", "”"], ["'", "'"]]) {
    if (t.startsWith(open)) t = t.slice(open.length);
    if (t.endsWith(close)) t = t.slice(0, -close.length);
  }
  return t.trim();
}

/**
 * yumon_portal.rs reply cleanup: cut at the next turn, then parse_chat_response_loose (drop a
 * leading "reply:" / "speak:" / "yumon:" label, stray INPUT:/REJECTED:/CHOSEN: lines and outer quotes).
 */
export function cleanReply(raw: string): string {
  let text = raw.split(NEXT_TURN)[0].trim();
  const lower = text.toLowerCase();
  for (const label of ["reply:", "speak:", "yumon:"]) {
    const i = lower.indexOf(label);
    if (i >= 0) {
      text = text.slice(i + label.length);
      break;
    }
  }
  text = text.trim().split(STRAY_MARKER)[0].trim();
  return stripOuterQuotes(text) || text;
}

export interface GenerateOptions {
  maxTokens?: number;
  /** 0 = greedy (argmax). Default 0.9. */
  temperature?: number;
  topK?: number;
  rng?: hf.Rng;
  /** Reuse keys / values between steps (default). false recomputes the whole prefix each step. */
  kvCache?: boolean;
  /** Called after each new token with the ids so far and the text. */
  onToken?: (ids: number[], text: string) => void;
  /** End early once the text contains one of these (e.g. TURN_STOPS). */
  stop?: string[];
}

export interface Generation {
  ids: number[];
  text: string;
  /** Seconds per token, by step. */
  stepTimes: number[];
}

/**
 * Top-k sampling like dec_model.generate (temperature 0.9, k 10), stopping at EOS/PAD or the
 * context length. With the KV cache (default) the first step runs the prompt and every later
 * step only the newest token; stepTimes[0] is that prefill.
 */
export async function generate({ model, tokenizer }: Yumon, prompt: number[], opts: GenerateOptions = {}): Promise<Generation> {
  const { maxTokens = 200, temperature = 0.9, topK = 10, rng = new hf.Rng(Date.now() >>> 0), kvCache = true, onToken, stop = [] } = opts;
  const ids = [...prompt];
  const out: number[] = [];
  const stepTimes: number[] = [];
  const decode = () => decodeText(tokenizer, out);
  using cache = new hf.nn.KVCache();
  for (let step = 0; step < maxTokens && ids.length < model.cfg.max_seq_len; step++) {
    const t0 = performance.now();
    const feed = kvCache ? ids.slice(cache.length) : ids;
    const logits = await hf.scope(async () => hf.noGrad(() => model.logitsFor(feed, { lastOnly: true, cache: kvCache ? cache : undefined })).data());
    const next = temperature <= 0 ? argmax(logits) : sampleTopK(logits, temperature, topK, rng);
    stepTimes.push((performance.now() - t0) / 1000);
    if (next === PAD || next === EOS) break;
    ids.push(next);
    out.push(next);
    const text = decode();
    onToken?.(out, text);
    if (stop.some((s) => text.includes(s))) break;
  }
  return { ids: out, text: decode(), stepTimes };
}

export function argmax(v: Float32Array): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/** The k largest logits as (id, probability) after temperature, highest first. */
export function topK(logits: Float32Array, k: number, temperature = 1): { id: number; p: number }[] {
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, k);
  const scaled = idx.map((i) => logits[i] / temperature);
  const m = Math.max(...scaled);
  const e = scaled.map((v) => Math.exp(v - m));
  const z = e.reduce((a, b) => a + b, 0);
  return idx.map((id, i) => ({ id, p: e[i] / z }));
}

function sampleTopK(logits: Float32Array, temperature: number, k: number, rng: hf.Rng): number {
  const cands = topK(logits, k, temperature);
  let r = rng.next();
  for (const c of cands) {
    if ((r -= c.p) <= 0) return c.id;
  }
  return cands[cands.length - 1].id;
}
