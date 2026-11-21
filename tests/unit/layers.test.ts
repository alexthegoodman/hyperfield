import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { close, gradcheck, vals } from "./helpers.ts";

const { nn } = hf;

beforeEach(async () => {
  await hf.init({ backend: "cpu" });
  hf.manualSeed(0);
});

describe("indexSelect and embeddings", () => {
  it("selects along any dim, zeros for out-of-range", () => {
    const x = hf.arange(24).reshape([2, 3, 4]);
    expect(vals(x.indexSelect(1, hf.tensor([2, -1, 0])))).toEqual([8, 9, 10, 11, 0, 0, 0, 0, 0, 1, 2, 3, 20, 21, 22, 23, 0, 0, 0, 0, 12, 13, 14, 15]);
    expect(x.indexSelect(-1, hf.tensor([3, 3])).shape).toEqual([2, 3, 2]);
    expect(vals(x.indexSelect(0, hf.tensor([1])).sum())).toEqual([12 * 23 - 66]);
  });

  it("gradcheck indexSelect (repeated and missing rows)", () => {
    gradcheck((x) => x.indexSelect(0, hf.tensor([2, 0, 2, 5])), [[4, 3]]);
    gradcheck((x) => x.indexSelect(1, hf.tensor([1, 1, 0])), [[2, 3, 2]]);
  });

  it("Embedding maps id tensors of any shape", () => {
    const emb = new nn.Embedding(10, 4);
    const out = emb.call(hf.tensor([[1, 2, 3], [9, 0, 1]]));
    expect(out.shape).toEqual([2, 3, 4]);
    expect(vals(out).slice(0, 4)).toEqual(vals(emb.weight).slice(4, 8));
  });
});

describe("norms and activations", () => {
  it("RMSNorm matches the formula", () => {
    const norm = new nn.RMSNorm(3, { eps: 1e-6 });
    const x = [1, -2, 4];
    const r = 1 / Math.sqrt((1 + 4 + 16) / 3 + 1e-6);
    close(vals(norm.call(hf.tensor([x]))), x.map((v) => v * r));
    gradcheck((x, w) => x.mul(x.square().mean(-1, true).add(1e-6).rsqrt()).mul(w), [[2, 5], [5]]);
  });

  it("SiLU", () => {
    close(vals(new nn.SiLU().call(hf.tensor([-1, 0, 2]))), [-1, 0, 2].map((v) => v / (1 + Math.exp(-v))));
  });
});

describe("attention", () => {
  it("causal SDPA matches a hand loop", () => {
    const [L, E] = [5, 3];
    const rng = new hf.Rng(4);
    const mk = () => Float32Array.from({ length: L * E }, () => rng.normal());
    const [q, k, v] = [mk(), mk(), mk()];
    const out = nn.F.scaledDotProductAttention(hf.tensor(q, [1, L, E]), hf.tensor(k, [1, L, E]), hf.tensor(v, [1, L, E]), { isCausal: true });
    const expected: number[] = [];
    for (let i = 0; i < L; i++) {
      const s = Array.from({ length: i + 1 }, (_, j) => q.slice(i * E, i * E + E).reduce((a, x, e) => a + x * k[j * E + e], 0) / Math.sqrt(E));
      const m = Math.max(...s);
      const w = s.map((x) => Math.exp(x - m));
      const z = w.reduce((a, b) => a + b, 0);
      for (let e = 0; e < E; e++) expected.push(w.reduce((a, wj, j) => a + (wj / z) * v[j * E + e], 0));
    }
    close(vals(out), expected, 1e-5);
  });

  it("gradcheck causal SDPA", () => {
    gradcheck((q, k, v) => nn.F.scaledDotProductAttention(q, k, v, { isCausal: true }), [[2, 4, 3], [2, 4, 3], [2, 4, 2]]);
  });
});

describe("buffers", () => {
  it("are in state dicts but not parameters", async () => {
    class M extends nn.Module {
      lin = new nn.Linear(2, 2);
      fixed = new nn.Buffer(hf.ones([3]));
      scratch = new nn.Buffer(hf.ones([1]), { persistent: false });
      forward(x: hf.Tensor) {
        return x;
      }
    }
    const a = new M();
    expect(a.parameters().length).toBe(2);
    const sd = await a.stateDict();
    expect(Object.keys(sd).sort()).toEqual(["fixed", "lin.bias", "lin.weight"]);
    (sd.fixed as hf.nn.TensorEntry).data.fill(7);
    const b = new M();
    b.loadStateDict(sd);
    expect(vals(b.fixed)).toEqual([7, 7, 7]);
    expect(() => b.loadStateDict({ ...sd, fixed: { shape: [1, 3], data: new Float32Array(3) } })).toThrow(/expected \[3\]/);
  });
});
