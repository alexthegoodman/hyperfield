import { afterAll, beforeAll, expect, it } from "vitest";
import * as hf from "../../src/index.ts";

/**
 * Timings for the README: an Engram layer at a Yumon-sized config (width 256, orders 2-3,
 * 8 heads each, 40,960 rows per head: 10.5M table parameters), and the embedding backward
 * before (one-hot matmul) and after (scatter-add).
 */

let gpu: hf.WebGpuBackend;

beforeAll(async () => {
  gpu = (await hf.init({ backend: "webgpu" })) as hf.WebGpuBackend;
  console.log(`[hyperfield] adapter: ${gpu.adapterInfo?.vendor} ${gpu.adapterInfo?.architecture} ${gpu.adapterInfo?.description}`);
});

afterAll(() => {
  expect(gpu.lastError).toBeNull();
});

async function time(label: string, runs: number, f: () => Promise<void>): Promise<number> {
  await f(); // warm-up: pipelines compile
  const ms: number[] = [];
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    await f();
    ms.push(performance.now() - t0);
  }
  ms.sort((a, b) => a - b);
  const median = ms[Math.floor(ms.length / 2)];
  console.log(`[engram-bench] ${label}: median ${median.toFixed(1)} ms (min ${ms[0].toFixed(1)}, max ${ms[ms.length - 1].toFixed(1)}, ${runs} runs)`);
  return median;
}

it("embedding backward: one-hot matmul vs scatter-add", async () => {
  const rows = 40_960;
  const n = 2048;
  const dim = 16;
  const rng = new hf.Rng(1);
  const ids = Float32Array.from({ length: n }, () => rng.int(rows));
  const table = hf.randn([rows, dim]);
  const g = hf.randn([n, dim]);
  const idx = hf.tensor(ids, [n]);
  const oneHot = await time(`one-hot [${rows} x ${n}] @ g`, 5, () =>
    hf.scope(async () => {
      await idx.oneHot(rows).T.matmul(g).sum().item();
    }),
  );
  const scatter = await time(`scatterAdd ${n} rows into ${rows}`, 5, () =>
    hf.scope(async () => {
      const t = table.detach().requiresGrad_();
      t.indexSelect(0, idx).mul(g).sum().backward();
      await t.grad!.sum().item();
    }),
  );
  expect(scatter).toBeLessThan(oneHot);
});

it("Engram layer at a Yumon-sized config: forward and a training step", async () => {
  hf.manualSeed(0);
  const [b, s, width] = [8, 256, 256];
  const e = new hf.nn.Engram({ layerId: 1, hiddenSize: width, embedPerNgram: 128, headsPerNgram: 8, tableSizes: [40_960, 40_960], vocabSize: 8192, convInit: "uniform" });
  const params = e.parameters();
  console.log(`[engram-bench] params ${e.numParameters().toLocaleString()} (table ${e.multi_head_embedding.embedding.weight.size.toLocaleString()})`);
  const opt = new hf.optim.Adam(params, { lr: 1e-3 });
  const rng = new hf.Rng(2);
  const ids = Int32Array.from({ length: b * s }, () => rng.int(8192));
  const x = hf.randn([b, s, width]);
  const t0 = performance.now();
  for (let i = 0; i < 20; i++) e.rows(ids, b, s);
  console.log(`[engram-bench] host hashing ${b}x${s} tokens: ${((performance.now() - t0) / 20).toFixed(2)} ms`);
  await time(`forward [${b}, ${s}, ${width}]`, 5, () =>
    hf.scope(async () => {
      await hf.noGrad(() => e.call({ hidden: x, ids })).sum().item();
    }),
  );
  let loss = 0;
  await time("forward + backward + Adam", 5, () =>
    hf.scope(async () => {
      opt.zeroGrad();
      const l = e.call({ hidden: x, ids }).square().mean();
      l.backward();
      opt.step();
      loss = await l.item();
    }),
  );
  expect(Number.isFinite(loss)).toBe(true);
});
