import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { broadcastShapes, collapseDims } from "../../src/shape.ts";
import { close, gradcheck, vals } from "./helpers.ts";

beforeEach(async () => {
  await hf.init({ backend: "cpu" });
});

describe("shapes", () => {
  it("broadcasts like numpy", () => {
    expect(broadcastShapes([3, 1, 5], [4, 1])).toEqual([3, 4, 5]);
    expect(() => broadcastShapes([2, 3], [4])).toThrow(/Cannot broadcast/);
  });

  it("collapses contiguous dims", () => {
    expect(collapseDims([2, 3, 4], [12, 4, 1])).toEqual({ shape: [24], strides: [[1]] });
    // A broadcast middle dim stays separate.
    expect(collapseDims([2, 3, 4], [4, 0, 1]).shape).toEqual([2, 3, 4]);
  });
});

describe("creation", () => {
  it("builds from nested arrays", () => {
    const t = hf.tensor([[1, 2, 3], [4, 5, 6]]);
    expect(t.shape).toEqual([2, 3]);
    expect(vals(t)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it("rejects ragged arrays and bad shapes", () => {
    expect(() => hf.tensor([[1, 2], [3]])).toThrow(/Ragged/);
    expect(() => hf.tensor([1, 2, 3], [2, 2])).toThrow(/do not fit/);
  });

  it("array() nests by shape", async () => {
    expect(await hf.arange(6).reshape([3, 2]).array()).toEqual([[0, 1], [2, 3], [4, 5]]);
  });

  it("seeded randn is reproducible", () => {
    hf.manualSeed(7);
    const a = vals(hf.randn([5]));
    hf.manualSeed(7);
    expect(vals(hf.randn([5]))).toEqual(a);
  });
});

describe("elementwise", () => {
  it("computes unary ops", () => {
    const x = hf.tensor([-2, -0.5, 0, 1.5]);
    expect(vals(x.relu())).toEqual([0, 0, 0, 1.5]);
    close(vals(x.sigmoid()), [-2, -0.5, 0, 1.5].map((v) => 1 / (1 + Math.exp(-v))));
    close(vals(x.tanh()), [-2, -0.5, 0, 1.5].map(Math.tanh));
    expect(vals(x.abs())).toEqual([2, 0.5, 0, 1.5]);
    close(vals(x.pow(3)), [-8, -0.125, 0, 3.375]);
  });

  it("broadcasts binary ops", () => {
    const a = hf.tensor([[1, 2, 3], [4, 5, 6]]);
    const b = hf.tensor([10, 20, 30]);
    const c = hf.tensor([[100], [200]]);
    expect(vals(a.add(b))).toEqual([11, 22, 33, 14, 25, 36]);
    expect(vals(a.mul(c))).toEqual([100, 200, 300, 800, 1000, 1200]);
    expect(vals(a.sub(1))).toEqual([0, 1, 2, 3, 4, 5]);
    expect(vals(b.add(c)).length).toBe(6);
  });

  it("compares", () => {
    const a = hf.tensor([1, 2, 3]);
    expect(vals(a.gt(2))).toEqual([0, 0, 1]);
    expect(vals(a.eq(hf.tensor([1, 0, 3])))).toEqual([1, 0, 1]);
  });
});

describe("reductions", () => {
  const x = () => hf.arange(24).reshape([2, 3, 4]);

  it("sums over any axes", () => {
    expect(vals(x().sum())).toEqual([276]);
    expect(x().sum(1).shape).toEqual([2, 4]);
    expect(vals(x().sum(1))).toEqual([12, 15, 18, 21, 48, 51, 54, 57]);
    expect(x().sum([0, 2], true).shape).toEqual([1, 3, 1]);
    expect(vals(x().sum([0, 2]))).toEqual([60, 92, 124]);
  });

  it("means, maxes and argmaxes", () => {
    close(vals(x().mean(-1)), [1.5, 5.5, 9.5, 13.5, 17.5, 21.5]);
    expect(vals(x().max(0))).toEqual(vals(hf.arange(12, 24)));
    const t = hf.tensor([[1, 9, 3], [7, 2, 7]]);
    expect(vals(t.argmax(-1))).toEqual([1, 0]);
    expect(vals(t.argmax(0))).toEqual([1, 0, 1]);
  });
});

describe("shape ops", () => {
  it("reshape shares storage, permute copies", () => {
    const t = hf.arange(6).reshape([2, 3]);
    expect(t.reshape([3, -1]).shape).toEqual([3, 2]);
    expect(vals(t.T)).toEqual([0, 3, 1, 4, 2, 5]);
    expect(vals(hf.arange(24).reshape([2, 3, 4]).permute([2, 0, 1])).slice(0, 6)).toEqual([0, 4, 8, 12, 16, 20]);
  });

  it("expands", () => {
    expect(vals(hf.tensor([[1], [2]]).expand([2, 3]))).toEqual([1, 1, 1, 2, 2, 2]);
  });
});

describe("matmul", () => {
  it("2D, vector and batched", () => {
    const a = hf.tensor([[1, 2], [3, 4], [5, 6]]);
    const b = hf.tensor([[1, 0, 2], [0, 1, 3]]);
    expect(vals(a.matmul(b))).toEqual([1, 2, 8, 3, 4, 18, 5, 6, 28]);
    expect(vals(a.matmul(hf.tensor([1, 1])))).toEqual([3, 7, 11]);
    const batch = hf.arange(12).reshape([2, 3, 2]);
    const out = batch.matmul(b);
    expect(out.shape).toEqual([2, 3, 3]);
    expect(vals(out).slice(9, 12)).toEqual([6, 7, 33]);
  });

  it("linear matches matmul with transposed weight", () => {
    const x = hf.randn([4, 3]);
    const w = hf.randn([5, 3]);
    const b = hf.randn([5]);
    close(vals(hf.linear(x, w, b)), vals(x.matmul(w.T).add(b)));
  });
});

describe("autograd", () => {
  it("simple chain", () => {
    const x = hf.tensor([2, 3], undefined, { requiresGrad: true });
    x.mul(x).add(x.mul(3)).sum().backward(); // d/dx (x^2 + 3x) = 2x + 3
    expect(vals(x.grad!)).toEqual([7, 9]);
  });

  it("accumulates across backward calls until zeroed", () => {
    const x = hf.tensor([1], undefined, { requiresGrad: true });
    x.mul(2).sum().backward();
    x.mul(2).sum().backward();
    expect(vals(x.grad!)).toEqual([4]);
  });

  it("shared gradient handles do not alias between leaves", () => {
    const a = hf.tensor([1, 2], undefined, { requiresGrad: true });
    const b = hf.tensor([3, 4], undefined, { requiresGrad: true });
    a.add(b).sum().backward();
    a.grad!.dispose();
    expect(vals(b.grad!)).toEqual([1, 1]);
  });

  it("noGrad records nothing", () => {
    const x = hf.tensor([1], undefined, { requiresGrad: true });
    const y = hf.noGrad(() => x.mul(2));
    expect(y.requiresGrad).toBe(false);
  });

  const unary: [string, (x: hf.Tensor) => hf.Tensor, boolean?][] = [
    ["neg", (x) => x.neg()],
    ["exp", (x) => x.exp()],
    ["log", (x) => x.log(), true],
    ["sqrt", (x) => x.sqrt(), true],
    ["relu", (x) => x.relu()],
    ["sigmoid", (x) => x.sigmoid()],
    ["tanh", (x) => x.tanh()],
    ["abs", (x) => x.abs()],
    ["square", (x) => x.square()],
    ["reciprocal", (x) => x.reciprocal(), true],
    ["pow 3", (x) => x.pow(3)],
    ["pow 0.5", (x) => x.pow(0.5), true],
  ];
  for (const [name, f, positive] of unary) {
    it(`gradcheck ${name}`, () => gradcheck(f, [[3, 4]], { positive }));
  }

  it("gradcheck broadcasting binary ops", () => {
    gradcheck((a, b) => a.add(b), [[3, 4], [4]]);
    gradcheck((a, b) => a.sub(b), [[3, 1], [1, 4]]);
    gradcheck((a, b) => a.mul(b), [[2, 3, 4], [3, 1]]);
    gradcheck((a, b) => a.div(b), [[3, 4], [4]], { positive: true });
    gradcheck((a, b) => a.maximum(b), [[3, 4], [3, 4]]);
    gradcheck((a, b) => a.minimum(b), [[3, 4], [4]]);
  });

  it("gradcheck reductions", () => {
    gradcheck((x) => x.sum(1), [[3, 4, 2]]);
    gradcheck((x) => x.mean([0, 2], true), [[3, 4, 2]]);
    gradcheck((x) => x.max(-1), [[3, 5]]);
  });

  it("gradcheck shape ops", () => {
    gradcheck((x) => x.reshape([6, 2]), [[3, 4]]);
    gradcheck((x) => x.permute([2, 0, 1]), [[2, 3, 4]]);
    gradcheck((x) => x.expand([3, 4]), [[1, 4]]);
  });

  it("gradcheck matmul and linear", () => {
    gradcheck((a, b) => a.matmul(b), [[3, 4], [4, 5]]);
    gradcheck((a, b) => a.matmul(b), [[2, 3, 4], [4, 2]]);
    gradcheck((a, b) => a.matmul(b), [[4], [4, 3]]);
    gradcheck((x, w, b) => hf.linear(x, w, b), [[5, 3], [2, 3], [2]]);
    gradcheck((x, w) => hf.linear(x, w), [[2, 5, 3], [4, 3]]);
  });

  it("gradcheck losses", () => {
    const { F } = hf.nn;
    gradcheck((x) => F.logSoftmax(x), [[3, 5]]);
    gradcheck((x) => F.softmax(x), [[3, 5]]);
    const labels = hf.tensor([0, 4, 2]);
    gradcheck((x) => F.crossEntropy(x, labels), [[3, 5]]);
    const target = hf.tensor([[0.2], [0.9]]);
    gradcheck((x) => F.mseLoss(x, target), [[2, 1]]);
  });
});

describe("cross entropy", () => {
  it("matches a hand computation", () => {
    const logits = hf.tensor([[2, 1, 0.1]]);
    const lse = Math.log(Math.exp(2) + Math.exp(1) + Math.exp(0.1));
    close(vals(hf.nn.F.crossEntropy(logits, hf.tensor([0]))), [lse - 2]);
  });
});
