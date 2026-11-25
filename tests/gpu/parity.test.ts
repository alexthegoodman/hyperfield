import { afterAll, beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";

/**
 * Every op runs on the CPU reference backend and on WebGPU with identical inputs; outputs and
 * gradients must agree. The CPU backend is in turn gradchecked in tests/unit.
 */

let gpu: hf.WebGpuBackend;

beforeAll(async () => {
  gpu = (await hf.init({ backend: "webgpu" })) as hf.WebGpuBackend;
  console.log(`[hyperfield] adapter: ${gpu.adapterInfo?.vendor} ${gpu.adapterInfo?.architecture} ${gpu.adapterInfo?.description}`);
});

afterAll(() => {
  expect(gpu.lastError).toBeNull();
});

function closeTo(actual: Float32Array, expected: Float32Array, tol: number, label: string): void {
  expect(actual.length, label).toBe(expected.length);
  let worst = 0;
  let at = -1;
  for (let i = 0; i < expected.length; i++) {
    const err = Math.abs(actual[i] - expected[i]) / Math.max(1, Math.abs(expected[i]));
    if (!(err <= worst)) {
      worst = err;
      at = i;
    }
  }
  if (!(worst <= tol)) throw new Error(`${label}: index ${at} gpu=${actual[at]} cpu=${expected[at]} rel err ${worst.toExponential(2)} > ${tol}`);
}

interface RunResult {
  out: Float32Array;
  grads: Float32Array[];
}

async function runOn(backend: string, f: (...xs: hf.Tensor[]) => hf.Tensor, inputs: { data: Float32Array; shape: number[] }[], withGrad: boolean): Promise<RunResult> {
  hf.useBackend(backend);
  return hf.scope(async () => {
    const xs = inputs.map((i) => hf.tensor(i.data, i.shape, { requiresGrad: withGrad }));
    const out = f(...xs);
    if (withGrad) {
      const rng = new hf.Rng(99);
      const w = hf.tensor(Float32Array.from({ length: out.size }, () => rng.normal()), out.shape);
      out.mul(w).sum().backward();
    }
    const grads = withGrad ? await Promise.all(xs.map((x) => (x.grad ? x.grad.data() : Promise.resolve(new Float32Array())))) : [];
    return { out: await out.data(), grads };
  });
}

interface ParityOptions {
  positive?: boolean;
  grad?: boolean;
  tol?: number;
  seed?: number;
  /** Integer-valued inputs in [0, n) (labels). */
  ints?: number;
}

async function parity(f: (...xs: hf.Tensor[]) => hf.Tensor, shapes: number[][], { positive = false, grad = true, tol = 1e-4, seed = 1, ints }: ParityOptions = {}): Promise<void> {
  const rng = new hf.Rng(seed);
  const inputs = shapes.map((shape) => {
    const n = shape.reduce((a, b) => a * b, 1);
    const data = Float32Array.from({ length: n }, () => (ints ? rng.int(ints) : positive ? 0.5 + rng.next() : rng.normal()));
    return { data, shape };
  });
  const cpu = await runOn("cpu", f, inputs, grad);
  const wgpu = await runOn("webgpu", f, inputs, grad);
  closeTo(wgpu.out, cpu.out, tol, "forward");
  wgpu.grads.forEach((g, i) => closeTo(g, cpu.grads[i], tol, `grad ${i}`));
}

describe("elementwise parity", () => {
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
    ["pow -2", (x) => x.pow(-2), true],
    ["pow 1.5", (x) => x.pow(1.5), true],
  ];
  for (const [name, f, positive] of unary) {
    it(name, () => parity(f, [[33, 17]], { positive }));
  }

  it("tanh and sigmoid saturate without NaN", () =>
    parity((x) => x.mul(50).tanh().add(x.mul(-80).sigmoid()), [[1000]]));

  it("broadcasting binary ops", async () => {
    await parity((a, b) => a.add(b), [[7, 300], [300]]);
    await parity((a, b) => a.sub(b), [[7, 1, 5], [1, 9, 5]]);
    await parity((a, b) => a.mul(b), [[2, 3, 4, 5], [3, 1, 5]]);
    await parity((a, b) => a.div(b), [[64, 3], [64, 1]], { positive: true });
    await parity((a, b) => a.maximum(b), [[10, 10], [10]]);
    await parity((a, b) => a.minimum(b), [[10, 10], [10, 1]]);
  });

  it("scalar ops and comparisons", async () => {
    await parity((a) => a.mul(2.5).add(-1).div(3).sub(0.25), [[513]]);
    await parity((a, b) => a.gt(b).add(a.ge(0)).add(a.lt(b)).add(a.eq(a)), [[40], [40]], { grad: false });
  });
});

describe("reduction parity", () => {
  it("small reductions (thread per output)", async () => {
    await parity((x) => x.sum(1), [[5, 7, 3]]);
    await parity((x) => x.mean([0, 2]), [[5, 7, 3]]);
    await parity((x) => x.max(-1), [[50, 10]]);
    await parity((x) => x.argmax(-1), [[50, 10]], { grad: false });
    await parity((x) => x.argmax(0), [[13, 6]], { grad: false });
  });

  it("long reductions (workgroup per output)", async () => {
    await parity((x) => x.sum(), [[100_003]], { tol: 1e-3 });
    await parity((x) => x.sum(0), [[4096, 3]], { tol: 1e-3 });
    await parity((x) => x.max(-1), [[3, 5000]]);
    await parity((x) => x.argmax(-1), [[3, 5000]], { grad: false });
  });
});

describe("shape op parity", () => {
  it("permute, transpose, expand, oneHot", async () => {
    await parity((x) => x.permute([3, 1, 0, 2]), [[2, 3, 4, 5]]);
    await parity((x) => x.T, [[37, 19]]);
    await parity((x) => x.expand([6, 4, 5]), [[4, 1]]);
    await parity((x) => x.oneHot(10), [[64]], { grad: false, ints: 10 });
  });

  it("indexSelect (gather) with repeats and out-of-range ids", async () => {
    // Built inside each run so the index lives on that run's backend.
    const ids = () => hf.tensor([3, 0, 3, -1, 7, 2]);
    await parity((x) => x.indexSelect(0, ids()), [[8, 33]]);
    await parity((x) => x.indexSelect(1, ids()), [[4, 8, 5]]);
    await parity((x) => x.indexSelect(-1, ids()), [[3, 8]]);
    await parity((x) => hf.nn.F.embedding(hf.tensor([[1, 4], [4, 9]]), x), [[10, 16]]);
  });

  it("indexSelect backward with heavy row contention (atomic scatter-add)", async () => {
    const ids = () => hf.tensor(Float32Array.from({ length: 4096 }, (_, i) => (i * 7) % 5));
    await parity((x) => x.indexSelect(0, ids()), [[6, 3]], { tol: 1e-3 });
  });

  it("causalConv1d and an Engram layer (hc 2, cached second chunk)", async () => {
    await parity((x, w, h) => hf.nn.F.causalConv1d(x, w, { dilation: 3, history: h }), [[2, 11, 5], [5, 1, 4], [2, 9, 5]]);
    const ids = [4, 9, 1, 4, 9, 1, 7, 0, 3, 3, 8, 2, 4, 9, 6, 6, 1, 0];
    await parity(
      (x) => {
        hf.manualSeed(3);
        const e = new hf.nn.Engram({ layerId: 1, hiddenSize: 8, hcMult: 2, embedPerNgram: 8, headsPerNgram: 2, tableSizes: [37, 41], vocabSize: 10, convInit: "uniform" });
        using cache = new hf.nn.KVCache();
        e.call({ hidden: x.indexSelect(1, hf.arange(0, 5)), ids: [...ids.slice(0, 5), ...ids.slice(9, 14)], cache });
        return e.call({ hidden: x.indexSelect(1, hf.arange(5, 9)), ids: [...ids.slice(5, 9), ...ids.slice(14, 18)], cache });
      },
      [[2, 9, 2, 8]],
    );
  });

  it("cat (concat)", async () => {
    await parity((a, b) => hf.cat([a, b], 1), [[3, 5, 7], [3, 300, 7]]);
    await parity((a, b, c) => hf.cat([a, b, c], -1), [[4, 2], [4, 1], [4, 33]]);
  });

  it("causal attention", async () => {
    await parity((q, k, v) => hf.nn.F.scaledDotProductAttention(q, k, v, { isCausal: true }), [[2, 3, 17, 8], [2, 3, 17, 8], [2, 3, 17, 8]]);
  });
});

describe("matmul parity", () => {
  it("odd sizes, vectors, batches", async () => {
    await parity((a, b) => a.matmul(b), [[37, 53], [53, 29]]);
    await parity((a, b) => a.matmul(b), [[1, 1], [1, 1]]);
    await parity((a, b) => a.matmul(b), [[64, 784], [784, 128]], { tol: 1e-3 });
    await parity((a, b) => a.matmul(b), [[19], [19, 7]]);
    await parity((a, b) => a.matmul(b), [[3, 17, 9], [9, 20]]);
    await parity((a, b) => a.matmul(b), [[4, 1, 8, 6], [3, 6, 5]]);
    await parity((x, w, b) => hf.linear(x, w, b), [[33, 100], [10, 100], [10]]);
  });
});

describe("losses parity", () => {
  it("cross entropy, mse, bce", async () => {
    const labels = new hf.Rng(5);
    const lab = Float32Array.from({ length: 32 }, () => labels.int(10));
    await parity((x) => hf.nn.F.crossEntropy(x, hf.tensor(lab)), [[32, 10]]);
    await parity((x) => hf.nn.F.logSoftmax(x), [[32, 10]]);
    await parity((x, t) => hf.nn.F.mseLoss(x, t), [[16, 3], [16, 3]]);
    await parity((x) => hf.nn.F.binaryCrossEntropy(x.sigmoid(), hf.tensor(lab.map((v) => v % 2)).reshape([32, 1])), [[32, 1]]);
  });
});

describe("webgpu engine", () => {
  it("handles more elements than one dispatch dimension allows", async () => {
    hf.useBackend("webgpu");
    const n = 65535 * 256 + 1000;
    const v = await hf.scope(async () => {
      const t = hf.full([n], 1.5).add(hf.full([n], 2));
      return [await t.sum().item(), (await t.data())[n - 1]];
    });
    expect(v[1]).toBe(3.5);
    expect(v[0] / n).toBeCloseTo(3.5, 3);
  });

  it("reusing pooled buffers never corrupts values", async () => {
    hf.useBackend("webgpu");
    const before = gpu.stats().liveStorages;
    for (let round = 0; round < 3; round++) {
      const got = await hf.scope(async () => {
        let acc = hf.zeros([1000]);
        for (let i = 1; i <= 300; i++) {
          // Each step allocates and frees; uploads interleave with queued dispatches.
          acc = acc.add(hf.tensor(new Float32Array(1000).fill(i)));
        }
        return (await acc.data())[999];
      });
      expect(got).toBe((300 * 301) / 2);
    }
    expect(gpu.stats().liveStorages).toBe(before);
  });

  it("training matches the CPU step for step", async () => {
    const losses: Record<string, number[]> = {};
    for (const backend of ["cpu", "webgpu"]) {
      hf.useBackend(backend);
      hf.manualSeed(3);
      const x = hf.randn([64, 20]);
      const y = hf.tensor(Float32Array.from({ length: 64 }, (_, i) => i % 4));
      const model = new hf.nn.Sequential(new hf.nn.Linear(20, 32), new hf.nn.ReLU(), new hf.nn.Linear(32, 4));
      const opt = new hf.optim.Adam(model.parameters(), { lr: 1e-2 });
      losses[backend] = [];
      for (let i = 0; i < 25; i++) {
        const l = await hf.scope(async () => {
          opt.zeroGrad();
          const loss = hf.nn.F.crossEntropy(model.call(x), y);
          loss.backward();
          opt.step();
          return loss.item();
        });
        losses[backend].push(l);
      }
      opt.zeroGrad();
      opt.dispose();
      model.dispose();
      x.dispose();
      y.dispose();
    }
    closeTo(Float32Array.from(losses.webgpu), Float32Array.from(losses.cpu), 1e-3, "loss curve");
    expect(losses.webgpu[24]).toBeLessThan(losses.webgpu[0] * 0.5);
  });
});

describe("quantized parity", () => {
  const data = (n: number, seed: number) => {
    const rng = new hf.Rng(seed);
    return Float32Array.from({ length: n }, () => rng.normal());
  };

  it("packed words round-trip bit for bit", async () => {
    const words = Uint32Array.from([0, 1, 0xffffffff, 0x7fc00001, 0xff800000, 0x80000000, 0x12345678]);
    const s = gpu.uploadU32(words);
    expect(Array.from(new Uint32Array((await gpu.read(s)).buffer))).toEqual(Array.from(words));
    gpu.release(s);
  });

  for (const bits of [8, 4] as const) {
    it(`qlinear int${bits} (incl. ragged tiles, the input grad, and a 1-row batch)`, async () => {
      // 37 x 72 is not a multiple of the 16-wide tile in either dim.
      const q = hf.quant.quantize(data(37 * 72, 1), [37, 72], { bits, groupSize: 8 });
      for (const shape of [[3, 5, 72], [1, 72]]) {
        const w: Record<string, hf.quant.QTensor> = {};
        await parity((x) => {
          const be = hf.getBackend().name;
          w[be] ??= hf.quant.QTensor.from(q);
          return hf.quant.qlinear(x, w[be]);
        }, [shape]);
        Object.values(w).forEach((t) => t.dispose());
      }
    });

    it(`qembedding int${bits} matches the CPU and the host dequantization`, async () => {
      const q = hf.quant.quantize(data(50 * 16, 2), [50, 16], { bits });
      const ids = [0, 49, 50, -1, 7, 7, 23];
      const run = async (backend: string) => {
        hf.useBackend(backend);
        using w = hf.quant.QTensor.from(q);
        return hf.scope(() => hf.quant.qembedding(hf.tensor(ids, [7]), w).data());
      };
      const want = await run("cpu");
      expect(Array.from(await run("webgpu"))).toEqual(Array.from(want));
      const d = hf.quant.dequantize(q);
      expect(Array.from(want.subarray(16, 32))).toEqual(Array.from(d.subarray(49 * 16, 50 * 16)));
    });
  }
});
