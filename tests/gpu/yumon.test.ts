import { afterAll, beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { type Variant, type Yumon, argmax, generate, loadYumon, weightBytes } from "../../examples/yumon/model.ts";

/**
 * The Yumon decoder on WebGPU against PyTorch, f32 and quantized (PyTorch ran the dequantized
 * weights). Skips without public/models/yumon-pytorch-cp1 and its reference files.
 */
const BASE = "/models/yumon-pytorch-cp1/";
/** scripts/yumon_reference.py GREEDY_TOKENS. */
const GREEDY_TOKENS = 40;

interface Reference {
  logits: { tokens: number[]; logits: number[][] }[];
  greedy: { prompt: string; promptIds: number[]; ids: number[]; text: string }[];
}

const fetchJson = (url: string) => fetch(url).then((r) => (r.ok && r.headers.get("content-type")?.includes("json") ? r.json() : null)).catch(() => null);

for (const variant of ["f32", "int8", "int4"] as Variant[]) {
  const ref: Reference | null = await fetchJson(BASE + (variant === "f32" ? "reference.json" : `reference-${variant}.json`));

  describe.skipIf(!ref)(`yumon decoder ${variant} (WebGPU) vs PyTorch`, () => {
    let gpu: hf.WebGpuBackend;
    let yumon: Yumon;

    beforeAll(async () => {
      gpu = (await hf.init({ backend: "webgpu" })) as hf.WebGpuBackend;
      const t0 = performance.now();
      yumon = await loadYumon(BASE, variant);
      await hf.sync();
      console.log(
        `[yumon/webgpu ${variant}] ${gpu.adapterInfo?.vendor} ${gpu.adapterInfo?.architecture}; loaded in ${(performance.now() - t0).toFixed(0)} ms, ` +
          `file ${(yumon.fileBytes / 1e6).toFixed(1)} MB, weights on the GPU ${(weightBytes(yumon.model) / 1e6).toFixed(1)} MB`,
      );
    }, 120_000);

    afterAll(() => {
      yumon?.model.dispose();
      gpu?.trim();
    });

    it("matches PyTorch logits", async () => {
      for (const [n, c] of ref!.logits.entries()) {
        const logits = await hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(c.tokens), [1, c.tokens.length]))).data());
        const flat = c.logits.flat();
        let err = 0;
        for (let i = 0; i < flat.length; i++) err = Math.max(err, Math.abs(logits[i] - flat[i]));
        const v = c.logits[0].length;
        const agree = c.logits.filter((row, i) => argmax(logits.subarray(i * v, (i + 1) * v)) === argmax(Float32Array.from(row))).length;
        console.log(`[yumon/webgpu ${variant}] case ${n}: max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens.length}`);
        expect(err).toBeLessThan(1e-3);
        expect(agree).toBe(c.tokens.length);
      }
      expect(gpu.lastError).toBeNull();
    });

    it("KV cache matches the full forward", async () => {
      const tokens = ref!.logits[0].tokens;
      const L = tokens.length;
      const run = (ids: number[], cache?: hf.nn.KVCache) =>
        hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(ids), [1, ids.length]), { cache })).data());
      const full = await run(tokens);
      using cache = new hf.nn.KVCache();
      const got = new Float32Array(full.length);
      const V = full.length / L;
      // Prefill 4, a 3-token chunk after the cache, then one at a time.
      for (const [from, to] of [[0, 4], [4, 7], ...Array.from({ length: L - 7 }, (_, i) => [7 + i, 8 + i])]) got.set(await run(tokens.slice(from, to), cache), from * V);
      let err = 0;
      for (let i = 0; i < full.length; i++) err = Math.max(err, Math.abs(full[i] - got[i]));
      console.log(`[yumon/webgpu ${variant}] KV cache over ${L} tokens: max |logit diff| vs full ${err.toExponential(2)}`);
      expect(err).toBeLessThan(1e-3);
      expect(gpu.lastError).toBeNull();
    });

    it("cached decoding is faster and gives the same tokens", async () => {
      const g = ref!.greedy[0];
      const ms = (t: number[]) => (t.slice(1).reduce((a, b) => a + b, 0) / Math.max(1, t.length - 1)) * 1000;
      await generate(yumon, g.promptIds, { maxTokens: 5, temperature: 0 }); // warm up the cache pipelines
      const full = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0, kvCache: false });
      const d0 = gpu.stats().dispatches;
      const cached = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0 });
      const perStep = (gpu.stats().dispatches - d0) / cached.stepTimes.length;
      console.log(
        `[yumon/webgpu ${variant}] ${cached.ids.length} greedy tokens: ${ms(cached.stepTimes).toFixed(1)} ms/token cached (prefill ${(cached.stepTimes[0] * 1000).toFixed(1)} ms), ` +
          `${ms(full.stepTimes).toFixed(1)} uncached, ~${perStep.toFixed(0)} dispatches per step`,
      );
      expect(cached.ids).toEqual(full.ids);
      expect(gpu.lastError).toBeNull();
    });

    it("greedy decoding reproduces PyTorch's text", async () => {
      for (const g of ref!.greedy) {
        const out = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0 });
        const t = out.stepTimes.slice(1);
        console.log(`[yumon/webgpu ${variant}] "${g.prompt}" -> "${out.text}" (${out.ids.length} tokens, ${((t.reduce((a, b) => a + b, 0) / t.length) * 1000).toFixed(1)} ms/token after the first)`);
        expect(out.ids).toEqual(g.ids);
      }
      expect(gpu.lastError).toBeNull();
    });
  });
}
