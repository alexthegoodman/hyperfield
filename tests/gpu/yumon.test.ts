import { beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { type Yumon, argmax, generate, loadYumon } from "../../examples/yumon/model.ts";

/** The Yumon decoder on WebGPU against PyTorch. Skips without public/models/yumon-pytorch-cp1. */
const BASE = "/models/yumon-pytorch-cp1/";
/** scripts/yumon_reference.py GREEDY_TOKENS. */
const GREEDY_TOKENS = 40;

interface Reference {
  logits: { tokens: number[]; logits: number[][] }[];
  greedy: { prompt: string; promptIds: number[]; ids: number[]; text: string }[];
}

const ref: Reference | null = await fetch(BASE + "reference.json").then((r) => (r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : null)).catch(() => null);

describe.skipIf(!ref)("yumon decoder (WebGPU) vs PyTorch", () => {
  let gpu: hf.WebGpuBackend;
  let yumon: Yumon;

  beforeAll(async () => {
    gpu = (await hf.init({ backend: "webgpu" })) as hf.WebGpuBackend;
    const t0 = performance.now();
    yumon = await loadYumon(BASE);
    await hf.sync();
    console.log(`[yumon/webgpu] ${gpu.adapterInfo?.vendor} ${gpu.adapterInfo?.architecture} ${gpu.adapterInfo?.description}; loaded in ${(performance.now() - t0).toFixed(0)} ms`);
  }, 120_000);

  it("matches PyTorch logits", async () => {
    for (const [n, c] of ref!.logits.entries()) {
      const logits = await hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(c.tokens), [1, c.tokens.length]))).data());
      const flat = c.logits.flat();
      let err = 0;
      for (let i = 0; i < flat.length; i++) err = Math.max(err, Math.abs(logits[i] - flat[i]));
      const v = c.logits[0].length;
      const agree = c.logits.filter((row, i) => argmax(logits.subarray(i * v, (i + 1) * v)) === argmax(Float32Array.from(row))).length;
      console.log(`[yumon/webgpu] case ${n}: max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens.length}`);
      expect(err).toBeLessThan(1e-3);
      expect(agree).toBe(c.tokens.length);
    }
    expect(gpu.lastError).toBeNull();
  });

  it("greedy decoding reproduces PyTorch's text", async () => {
    for (const g of ref!.greedy) {
      const out = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0 });
      const t = out.stepTimes.slice(1);
      console.log(`[yumon/webgpu] "${g.prompt}" -> "${out.text}" (${out.ids.length} tokens, ${((t.reduce((a, b) => a + b, 0) / t.length) * 1000).toFixed(1)} ms/token after the first)`);
      expect(out.ids).toEqual(g.ids);
    }
    expect(gpu.lastError).toBeNull();
  });
});
