// nn.Engram against DeepSeek's Engram demo (tests/fixtures/engram-reference.json, written by
// scripts/engram_reference.py with PyTorch): hashes, forward output and every gradient.
import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { close, gradcheck, vals } from "./helpers.ts";

const { nn } = hf;
// node:fs without @types/node (the project typechecks against the DOM only).
const { readFileSync }: { readFileSync(p: URL, enc: "utf8"): string } = await import("node:" + "fs");

interface RefLayer {
  multipliers: string[];
  primes: number[][];
  hash: number[];
  state: Record<string, { shape: number[]; data: number[] }>;
  y: number[];
  r: number[];
  grads: Record<string, number[]>;
  hidden_grad: number[];
}
const ref = JSON.parse(readFileSync(new URL("../fixtures/engram-reference.json", import.meta.url), "utf8")) as {
  vocab: number;
  batch: number;
  seq: number;
  hidden_size: number;
  hc_mult: number;
  cfg: { engram_vocab_size: number[]; max_ngram_size: number; n_embed_per_ngram: number; n_head_per_ngram: number; layer_ids: number[]; pad_id: number; kernel_size: number };
  ids: number[];
  hidden: number[];
  layers: Record<string, RefLayer>;
};

function demoLayer(layerId: number, opts: Partial<hf.nn.EngramOptions> = {}) {
  const c = ref.cfg;
  return new nn.Engram({
    layerId,
    layerIds: c.layer_ids,
    hiddenSize: ref.hidden_size,
    hcMult: ref.hc_mult,
    maxNgram: c.max_ngram_size,
    headsPerNgram: c.n_head_per_ngram,
    embedPerNgram: c.n_embed_per_ngram,
    tableSizes: c.engram_vocab_size,
    kernel: c.kernel_size,
    vocabSize: ref.vocab,
    padId: c.pad_id,
    multipliers: Object.fromEntries(Object.entries(ref.layers).map(([l, r]) => [Number(l), r.multipliers.map(BigInt)])),
    ...opts,
  });
}

const stateDict = (r: RefLayer): hf.nn.StateDict =>
  Object.fromEntries(Object.entries(r.state).map(([k, v]) => [k, { shape: v.shape, data: Float32Array.from(v.data) }]));

beforeEach(async () => {
  await hf.init({ backend: "cpu" });
  hf.manualSeed(0);
});

describe("NgramHash", () => {
  it("finds the demo's distinct primes across layers", () => {
    for (const id of ref.cfg.layer_ids) expect(demoLayer(id).hash.primes.get(id)).toEqual(ref.layers[id].primes);
  });

  it("hashes exactly like the demo's numpy int64 code", () => {
    for (const id of ref.cfg.layer_ids) {
      const e = demoLayer(id);
      expect(Array.from(e.rows(ref.ids, ref.batch, ref.seq))).toEqual(ref.layers[id].hash);
    }
  });

  it("a chunk with prev ids hashes like the full sequence", () => {
    const e = demoLayer(1);
    const s = ref.seq;
    const full = e.rows(ref.ids, 1, s);
    const h = e.hash.totalHeads;
    const tail = e.rows(ref.ids.slice(5, s), 1, s - 5, ref.ids.slice(3, 5));
    expect(Array.from(tail)).toEqual(Array.from(full.slice(5 * h)));
  });

  it("own multipliers are odd and below the demo's bound", () => {
    const h = new nn.NgramHash({ tableSizes: [1000, 1000], layerIds: [1, 15], vocabSize: 129280 });
    for (const ms of h.multipliers.values()) for (const m of ms) expect(m % 2n === 1n && m < ((1n << 63n) - 1n) / 129280n).toBe(true);
    expect(new Set(h.sizes(1).concat(h.sizes(15))).size).toBe(32); // 2 layers x 2 orders x 8 heads
  });
});

describe("Engram vs the DeepSeek demo", () => {
  for (const id of [1, 3]) {
    it(`layer ${id}: forward and gradients match PyTorch`, () => {
      const r = ref.layers[id];
      const e = demoLayer(id, { convInit: "uniform" });
      e.loadStateDict(stateDict(r));
      const hidden = hf.tensor(Float32Array.from(ref.hidden), [ref.batch, ref.seq, ref.hc_mult, ref.hidden_size], { requiresGrad: true });
      const y = e.call({ hidden, ids: ref.ids });
      close(vals(y), r.y, 1e-5);
      y.mul(hf.tensor(Float32Array.from(r.r), y.shape)).sum().backward();
      close(vals(hidden.grad!), r.hidden_grad, 1e-4);
      for (const [name, p] of e.namedParameters()) close(vals(p.grad!), r.grads[name], 1e-4);
    });
  }

  it("cached chunks give the same output as one pass", () => {
    const r = ref.layers[1];
    const e = demoLayer(1, { convInit: "uniform" });
    e.loadStateDict(stateDict(r));
    const [b, s, g, d] = [ref.batch, ref.seq, ref.hc_mult, ref.hidden_size];
    const hidden = hf.tensor(Float32Array.from(ref.hidden), [b, s, g, d]);
    const full = vals(e.call({ hidden, ids: ref.ids }));
    using cache = new nn.KVCache();
    const parts: number[][] = [];
    for (const [from, to] of [[0, 4], [4, 5], [5, 12]]) {
      const ids = Array.from({ length: b * (to - from) }, (_, i) => ref.ids[Math.floor(i / (to - from)) * s + from + (i % (to - from))]);
      const h = hidden.indexSelect(1, hf.arange(from, to));
      parts.push(vals(e.call({ hidden: h, ids, cache })));
    }
    // Reassemble [b, s, g, d] from the chunks.
    const got: number[] = [];
    for (let i = 0; i < b; i++) {
      for (const [k, [from, to]] of ([[0, 4], [4, 5], [5, 12]] as const).entries()) {
        const n = (to - from) * g * d;
        got.push(...parts[k].slice(i * n, (i + 1) * n));
      }
    }
    close(got, full, 1e-5);
  });

  it("a fresh layer with a zero conv is gate * value only, and hcMult 1 takes [b, s, d]", () => {
    const e = new nn.Engram({ layerId: 0, hiddenSize: 8, embedPerNgram: 8, headsPerNgram: 2, tableSizes: [31, 37], vocabSize: 20 });
    expect(vals(e.short_conv.conv.weight).every((v) => v === 0)).toBe(true);
    const x = hf.randn([1, 5, 8]);
    const y = e.call({ hidden: x, ids: [1, 2, 3, 1, 2] });
    expect(y.shape).toEqual([1, 5, 8]);
    expect(e.gates({ hidden: x, ids: [1, 2, 3, 1, 2] }).gate.shape).toEqual([1, 5, 1]);
  });
});

describe("causalConv1d and scatter-add", () => {
  it("matches a direct dilated sum", () => {
    const x = hf.randn([1, 7, 3]);
    const w = hf.randn([3, 1, 3]);
    const y = vals(nn.F.causalConv1d(x, w, { dilation: 2 }));
    const xs = vals(x);
    const ws = vals(w);
    for (let t = 0; t < 7; t++) {
      for (let c = 0; c < 3; c++) {
        let want = 0;
        for (let j = 0; j < 3; j++) {
          const src = t - (2 - j) * 2;
          if (src >= 0) want += ws[c * 3 + j] * xs[src * 3 + c];
        }
        expect(y[t * 3 + c]).toBeCloseTo(want, 5);
      }
    }
  });

  it("gradcheck causalConv1d with history", () => {
    gradcheck((x, w, h) => nn.F.causalConv1d(x, w, { dilation: 2, history: h }), [[2, 4, 3], [3, 1, 2], [2, 2, 3]]);
  });

  it("indexSelect backward accumulates repeated rows", () => {
    const t = hf.zeros([4, 2], { requiresGrad: true });
    t.indexSelect(0, hf.tensor([1, 3, 1, 1])).sum().backward();
    expect(vals(t.grad!)).toEqual([0, 0, 3, 3, 0, 0, 1, 1]);
  });
});

describe("compressVocab", () => {
  it("normalizes like the demo", () => {
    expect(hf.text.engramNormalize(" Apple")).toBe("apple");
    expect(hf.text.engramNormalize("ÉCOLE")).toBe("ecole");
    expect(hf.text.engramNormalize(" ")).toBe(" ");
    expect(hf.text.engramNormalize("\n\n")).toBe(" "); // any whitespace run becomes the space token
    expect(hf.text.engramNormalize("ﬁ")).toBe("fi");
    // Found against DeepSeek-V3's vocab: spacing marks (Mc) go too, U+FEFF is not whitespace.
    expect(hf.text.engramNormalize("ার")).toBe("র");
    expect(hf.text.engramNormalize("﻿using")).toBe("﻿using");
  });

  it("Split pre-tokenizer isolates matches (DeepSeek-V3's digit groups)", () => {
    const tok = hf.text.Tokenizer.fromJSON({
      model: { type: "BPE", vocab: { "1": 0, "2": 1, "3": 2, "4": 3, "12": 4, "123": 5, "34": 6 }, merges: ["3 4", "1 2", "12 3"] },
      pre_tokenizer: {
        type: "Sequence",
        pretokenizers: [
          { type: "Split", pattern: { Regex: "\\p{N}{1,3}" }, behavior: "Isolated", invert: false },
          { type: "ByteLevel", add_prefix_space: false, use_regex: false },
        ],
      },
      decoder: { type: "ByteLevel" },
    });
    // Without the split, "3 4" (the first merge) would win: [12, 34].
    expect(tok.encode("1234")).toEqual([5, 3]);
    expect(tok.decode([5, 3])).toBe("1234");
  });

  it("merges tokens with the same normalized text", () => {
    const toks = ["Apple", " apple", "APPLE", "pear", "\n", " ", "  "];
    const c = hf.text.compressVocab({ vocabSize: toks.length, decode: ([i]) => toks[i], tokenOf: (i) => toks[i] });
    expect(Array.from(c.lookup)).toEqual([0, 0, 0, 1, 2, 2, 2]);
    expect(c.size).toBe(3);
  });
});
