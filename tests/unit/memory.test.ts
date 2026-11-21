import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";

const live = () => hf.getBackend().stats().liveStorages;

beforeEach(async () => {
  await hf.init({ backend: "cpu" });
});

describe("resource management", () => {
  it("scope frees everything it does not return", () => {
    const before = live();
    const kept = hf.scope(() => {
      const a = hf.randn([10]);
      const b = a.mul(2).add(1).exp();
      return b.sum();
    });
    expect(live()).toBe(before + 1);
    kept.dispose();
    expect(live()).toBe(before);
  });

  it("scope returns tensors nested in objects", () => {
    const before = live();
    const out = hf.scope(() => ({ loss: hf.ones([1]), parts: [hf.zeros([2])] }));
    expect(live()).toBe(before + 2);
    out.loss.dispose();
    out.parts[0].dispose();
    expect(live()).toBe(before);
  });

  it("async scope waits for the promise", async () => {
    const before = live();
    const v = await hf.scope(async () => {
      const t = hf.ones([4]).mul(3);
      return (await t.sum().item()) as number;
    });
    expect(v).toBe(12);
    expect(live()).toBe(before);
  });

  it("scope cleans up when fn throws", () => {
    const before = live();
    expect(() =>
      hf.scope(() => {
        hf.ones([3]);
        throw new Error("boom");
      }),
    ).toThrow("boom");
    expect(live()).toBe(before);
  });

  it("`using` disposes at block end", () => {
    const before = live();
    {
      using t = hf.ones([3]);
      expect(t.size).toBe(3);
      expect(live()).toBe(before + 1);
    }
    expect(live()).toBe(before);
  });

  it("views share storage until the last one goes", () => {
    const before = live();
    const a = hf.arange(6);
    const v = a.reshape([2, 3]);
    a.dispose();
    expect(live()).toBe(before + 1);
    expect(Array.from(v.dataSync())).toEqual([0, 1, 2, 3, 4, 5]);
    v.dispose();
    expect(live()).toBe(before);
  });

  it("use after dispose throws a clear error", () => {
    const t = hf.ones([2]);
    t.name = "w";
    t.dispose();
    expect(() => t.add(1)).toThrow(/"w" \[2\] was used after being disposed/);
  });

  it("a full training step inside a scope leaks nothing", () => {
    const model = new hf.nn.Sequential(new hf.nn.Linear(3, 8), new hf.nn.ReLU(), new hf.nn.Linear(8, 2));
    const opt = new hf.optim.Adam(model.parameters(), { lr: 1e-2 });
    const step = () =>
      hf.scope(() => {
        const x = hf.randn([4, 3]);
        const y = hf.tensor([0, 1, 1, 0]);
        opt.zeroGrad();
        const loss = hf.nn.F.crossEntropy(model.call(x), y);
        loss.backward();
        opt.step();
      });
    step();
    const steady = live();
    for (let i = 0; i < 5; i++) step();
    expect(live()).toBe(steady);
    opt.zeroGrad();
    opt.dispose();
    model.dispose();
  });
});
