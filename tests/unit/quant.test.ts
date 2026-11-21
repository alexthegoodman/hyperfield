import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { close, vals } from "./helpers.ts";

const { quant, nn, io } = hf;

beforeEach(() => {
  hf.useBackend("cpu");
  hf.manualSeed(3);
});

function randomData(n: number, seed = 1, spread = 1): Float32Array {
  const rng = new hf.Rng(seed);
  return Float32Array.from({ length: n }, () => rng.normal() * spread);
}

describe("f16 conversion", () => {
  it("rounds like Math.f16round, including subnormals, ties and overflow", () => {
    const f16round = (Math as unknown as { f16round: (v: number) => number }).f16round;
    const rng = new hf.Rng(9);
    const cases = [0, -0, 1, -1, 65504, 65520, 65519.99, 1e6, -1e6, 2 ** -14, 2 ** -24, 2 ** -25, 3 * 2 ** -26, 1e-8, 5.960464477539063e-8, 1 + 2 ** -11, 1 + 3 * 2 ** -11, NaN, Infinity];
    for (let i = 0; i < 20000; i++) cases.push(Math.fround(rng.normal() * 2 ** Math.floor(rng.next() * 40 - 28)));
    for (const v of cases) {
      const got = io.f16Round(v);
      const want = f16round(Math.fround(v));
      if (!Object.is(got, want) && !(Number.isNaN(got) && Number.isNaN(want))) throw new Error(`f16Round(${v}) = ${got}, expected ${want}`);
    }
  });
});

describe("quantize", () => {
  it("packs signed lanes low bits first", () => {
    // One group of 8: peak 1 -> scale 1 / -8, so the integers are -8 * x.
    const x = Float32Array.from([1, -0.5, 0.25, 0, -0.125, 0.75, -0.875, 0.375]);
    const q = quant.quantize(x, [1, 8], { bits: 4 });
    expect(q.groupSize).toBe(8);
    expect(Array.from(q.scales)).toEqual([-0.125]);
    const ints = [-8, 4, -2, 0, 1, -6, 7, -3];
    const word = ints.reduce((w, v, i) => w | ((v & 15) << (4 * i)), 0) >>> 0;
    expect(Array.from(q.packed)).toEqual([word]);
    expect(Array.from(quant.dequantize(q), (v) => v + 0)).toEqual(Array.from(x));
  });

  it("stays within half a step per group, int8 and int4", () => {
    const x = randomData(64 * 96, 2);
    for (const bits of [8, 4] as const) {
      const q = quant.quantize(x, [64, 96], { bits });
      expect(q.scales.length).toBe(64 * 3);
      const d = quant.dequantize(q);
      for (let i = 0; i < x.length; i++) {
        const step = Math.abs(q.scales[Math.floor(i / 32)]);
        // Only a value of the peak's magnitude but opposite sign clamps, one level short.
        expect(Math.abs(d[i] - x[i])).toBeLessThanOrEqual(step * 1.0001);
        if (Math.abs(d[i] - x[i]) > step / 2 + 1e-7) expect(Math.round(x[i] / q.scales[Math.floor(i / 32)])).toBeGreaterThan(2 ** (bits - 1) - 1);
      }
    }
  });

  it("rejects rows that do not split into words and groups", () => {
    expect(() => quant.quantize(new Float32Array(12), [2, 6], { bits: 4 })).toThrow(/whole u32 words/);
    expect(() => quant.quantize(new Float32Array(48), [1, 48], { bits: 8, groupSize: 32 })).toThrow(/groups of 32/);
    expect(quant.fitsFormat([10, 16], { bits: 4 })).toBe(true);
    expect(quant.fitsFormat([10, 20], { bits: 4 })).toBe(false);
  });
});

describe("quantized ops (CPU)", () => {
  it("qembedding gathers dequantized rows, zeros out of range", () => {
    const x = randomData(10 * 16, 4);
    const q = quant.quantize(x, [10, 16], { bits: 4 });
    using w = quant.QTensor.from(q);
    const ids = hf.tensor([3, -1, 9, 10, 0], [5]);
    const rows = vals(quant.qembedding(ids, w));
    const d = quant.dequantize(q);
    const want = [3, -1, 9, 10, 0].flatMap((r) => (r >= 0 && r < 10 ? Array.from(d.subarray(r * 16, r * 16 + 16)) : new Array(16).fill(0)));
    expect(rows).toEqual(want);
    expect(vals(w.dequantize())).toEqual(Array.from(d));
  });

  it("qlinear matches linear on the dequantized weight, with bias and batch dims", () => {
    for (const bits of [8, 4] as const) {
      const q = quant.quantize(randomData(24 * 64, 5), [24, 64], { bits });
      using w = quant.QTensor.from(q);
      const x = hf.tensor(randomData(2 * 3 * 64, 6), [2, 3, 64]);
      const b = hf.tensor(randomData(24, 7), [24]);
      const y = quant.qlinear(x, w, b);
      expect(y.shape).toEqual([2, 3, 24]);
      close(vals(y), vals(hf.linear(x, hf.tensor(quant.dequantize(q), [24, 64]), b)), 1e-5);
      close(vals(nn.F.linear(x, w, b)), vals(y), 0);
    }
  });

  it("qlinear is differentiable in its input", () => {
    const q = quant.quantize(randomData(8 * 32, 8), [8, 32], { bits: 4 });
    using w = quant.QTensor.from(q);
    const wf = hf.tensor(quant.dequantize(q), [8, 32]);
    const x1 = hf.tensor(randomData(3 * 32, 9), [3, 32], { requiresGrad: true });
    const x2 = hf.tensor(randomData(3 * 32, 9), [3, 32], { requiresGrad: true });
    quant.qlinear(x1, w).square().sum().backward();
    hf.linear(x2, wf).square().sum().backward();
    close(vals(x1.grad!), vals(x2.grad!), 1e-5);
  });

  it("round-trips packed words bit for bit through a backend", () => {
    const words = Uint32Array.from([0, 1, 0xffffffff, 0x7fc00001, 0xff800000, 0x80000000, 0x12345678]);
    const be = hf.getBackend();
    const s = be.uploadU32(words);
    expect(Array.from(new Uint32Array(be.readSync!(s).buffer))).toEqual(Array.from(words));
    be.release(s);
  });
});

class Net extends nn.Module {
  readonly emb = new nn.Embedding(16, 32);
  readonly layers = [new nn.Linear(32, 32), new nn.Linear(32, 8)];
  readonly norm = new nn.RMSNorm(32);
  forward(ids: hf.Tensor): hf.Tensor {
    const h = this.norm.call(this.layers[0].call(this.emb.call(ids)).relu());
    // Tied head: the (possibly quantized) embedding table as a linear weight.
    return nn.F.linear(h, this.emb.weight).add(this.layers[1].call(h).sum(-1, true));
  }
}

describe("quantized modules", () => {
  it("loadStateDict swaps Linear and Embedding for quantized ones", async () => {
    const a = new Net();
    const sd = await a.stateDict();
    const qsd = quant.quantizeStateDict(sd, { bits: 4 });
    expect(Object.entries(qsd).filter(([, e]) => quant.isQuantized(e)).map(([n]) => n).sort()).toEqual(["emb.weight", "layers.0.weight", "layers.1.weight"]);
    const b = new Net();
    const before = hf.getBackend().stats().liveBytes;
    b.loadStateDict(qsd);
    expect(hf.getBackend().stats().liveBytes).toBeLessThan(before);
    expect(b.emb).toBeInstanceOf(nn.QEmbedding);
    expect(b.layers[0]).toBeInstanceOf(nn.QLinear);
    expect(b.layers[1]).toBeInstanceOf(nn.QLinear);
    expect(b.numParameters()).toBe(a.numParameters());
    expect(b.parameters().map((p) => p.shape)).toEqual([[32], [8], [32]]); // biases + norm only

    // Same outputs as the f32 model loaded with the dequantized weights.
    const deq: hf.nn.StateDict = Object.fromEntries(Object.entries(qsd).map(([n, e]) => [n, quant.isQuantized(e) ? { shape: e.shape, data: quant.dequantize(e) } : e]));
    const c = new Net();
    c.loadStateDict(deq);
    const ids = hf.tensor([1, 5, 15, 0], [2, 2]);
    close(vals(b.call(ids)), vals(c.call(ids)), 1e-5);

    // The quantized state dict round-trips, and a quantized model loads it.
    const again = await b.stateDict();
    expect(quant.isQuantized(again["layers.1.weight"])).toBe(true);
    const d = new Net();
    d.loadStateDict(again);
    close(vals(d.call(ids)), vals(b.call(ids)), 0);
    expect(() => d.loadStateDict(deq)).toThrow(/quantized in the model/);
    b.dispose();
  });

  it("quantize_ converts a loaded model in place", async () => {
    const m = new Net();
    const ids = hf.tensor([2, 3], [2]);
    const ref = vals(m.call(ids));
    await quant.quantize_(m, { bits: 8, include: (name) => name !== "emb.weight" });
    expect(m.emb).toBeInstanceOf(nn.Embedding);
    expect(m.layers[0]).toBeInstanceOf(nn.QLinear);
    close(vals(m.call(ids)), ref, 0.05);
  });

  it("refuses quantized weights for modules that cannot hold them", () => {
    const m = new Net();
    const q = quant.quantize(new Float32Array(32 * 32), [32, 32]);
    expect(() => m.loadStateDict({ "norm.weight": q }, { strict: false })).toThrow(/expected \[32\]/);
    class Raw extends nn.Module {
      readonly w = new nn.Parameter(hf.zeros([4, 8]));
      forward(x: hf.Tensor) {
        return x;
      }
    }
    expect(() => new Raw().loadStateDict({ w: quant.quantize(new Float32Array(32), [4, 8]) })).toThrow(/cannot hold a quantized weight/);
  });
});

describe("safetensors", () => {
  it("round-trips f32 and quantized entries", () => {
    const sd: hf.nn.StateDict = {
      "a.weight": quant.quantize(randomData(6 * 32, 1), [6, 32], { bits: 4 }),
      "b.weight": quant.quantize(randomData(5 * 64, 2), [5, 64], { bits: 8 }),
      "c.bias": { shape: [3], data: Float32Array.from([1.5, -2, 3]) },
    };
    const file = io.saveSafetensors(sd, { note: "test" });
    const raw = io.readSafetensors(file);
    expect(raw.metadata.note).toBe("test");
    expect(raw.tensors["a.weight"].dtype).toBe("U8");
    expect(raw.tensors["a.weight"].shape).toEqual([6, 16]);
    expect(raw.tensors["b.weight"].dtype).toBe("I8");
    expect(raw.tensors["b.weight.scales"]).toMatchObject({ dtype: "F16", shape: [5, 2] });
    const headerLen = Number(new DataView(file.buffer).getBigUint64(0, true));
    expect((8 + headerLen) % 8).toBe(0);

    // Also from an unaligned copy, which forces the copying paths.
    const shifted = new Uint8Array(file.length + 1);
    shifted.set(file, 1);
    for (const bytes of [file, shifted.subarray(1)]) {
      const back = io.loadSafetensors(bytes);
      for (const name of ["a.weight", "b.weight"]) {
        const want = sd[name] as hf.quant.QuantizedData;
        const got = back[name] as hf.quant.QuantizedData;
        expect(got.shape).toEqual(want.shape);
        expect([got.bits, got.groupSize]).toEqual([want.bits, want.groupSize]);
        expect(Array.from(got.packed)).toEqual(Array.from(want.packed));
        expect(Array.from(got.scales)).toEqual(Array.from(want.scales));
      }
      expect(Array.from((back["c.bias"] as hf.nn.TensorEntry).data)).toEqual([1.5, -2, 3]);
    }
  });

  it("reads other dtypes as f32", () => {
    const header = JSON.stringify({ h: { dtype: "F16", shape: [2], data_offsets: [0, 4] }, i: { dtype: "I64", shape: [1], data_offsets: [4, 12] } });
    const head = new TextEncoder().encode(header);
    const file = new Uint8Array(8 + head.length + 12);
    const v = new DataView(file.buffer);
    v.setBigUint64(0, BigInt(head.length), true);
    file.set(head, 8);
    const at = 8 + head.length;
    v.setUint16(at, io.f32ToF16(0.5), true);
    v.setUint16(at + 2, io.f32ToF16(-3), true);
    v.setBigInt64(at + 4, -7n, true);
    const sd = io.loadSafetensors(file);
    expect(Array.from((sd.h as hf.nn.TensorEntry).data)).toEqual([0.5, -3]);
    expect(Array.from((sd.i as hf.nn.TensorEntry).data)).toEqual([-7]);
  });
});
