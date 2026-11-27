import { beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { type Yumon, type YumonConfig, argmax, fromStateDict, generate, loopSteps, promptIds } from "../../examples/yumon/model.ts";

/**
 * The Yumon port on a Burn-trained checkpoint (Engram + looped core) against Burn itself.
 * Needs public/models/yumon-loop1 from yumon-pet:
 *   cargo run --release --bin export_dec_safetensors -- checkpoints/runpod/loop1 ../hyperfield/public/models/yumon-loop1
 */
const fs: { existsSync(p: URL): boolean; readFileSync(p: URL): Uint8Array; readFileSync(p: URL, enc: "utf8"): string } = await import("node:" + "fs");
const file = (name: string) => new URL(`../../public/models/yumon-loop1/${name}`, import.meta.url);
const have = fs.existsSync(file("reference.json")) && fs.existsSync(file("model.safetensors"));

interface Case {
  prompt: string;
  promptIds: number[];
  greedy: number[];
  greedyText: string;
  tokens?: number[];
  logits?: number[][];
}

it("lists looped block applications like looped.rs steps", () => {
  const s = loopSteps({ core: [2, 5], passes: 2, inject: "add_norm" }, 8);
  expect(s.map((x) => x.layer)).toEqual([0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
  expect(s.slice(6, 10).map((x) => x.slot)).toEqual([8, 9, 10, 11]);
  expect(s.map((x) => x.slot).sort((a, b) => a - b)).toEqual(Array.from({ length: 12 }, (_, i) => i));
});

describe.skipIf(!have)("yumon loop1 (CPU) vs Burn", () => {
  let cases: Case[];
  let yumon: Yumon;

  beforeAll(async () => {
    await hf.init({ backend: "cpu" });
    cases = JSON.parse(fs.readFileSync(file("reference.json"), "utf8")).cases;
    const config = JSON.parse(fs.readFileSync(file("config.json"), "utf8")).model as YumonConfig;
    const tokenizer = hf.text.Tokenizer.fromJSON(fs.readFileSync(file("tokenizer.json"), "utf8"));
    const weights = hf.io.loadSafetensors(fs.readFileSync(file("model.safetensors")));
    yumon = { config, tokenizer, variant: "f32", fileBytes: 0, model: fromStateDict(config, weights) };
    console.log(`[loop1] ${yumon.model.numParameters()} params, ${yumon.model.steps.length} block applications`);
  }, 120_000);

  it("builds the prompts the exporter used", () => {
    for (const c of cases) expect(promptIds(yumon.tokenizer, c.prompt)).toEqual(c.promptIds);
  });

  it("matches Burn logits", () => {
    for (const c of cases.filter((c) => c.logits)) {
      const t0 = performance.now();
      const logits = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(c.tokens!).dataSync()));
      const ms = performance.now() - t0;
      const flat = c.logits!.flat();
      let err = 0;
      for (let i = 0; i < flat.length; i++) err = Math.max(err, Math.abs(logits[i] - flat[i]));
      const v = c.logits![0].length;
      const agree = c.logits!.filter((row, i) => argmax(logits.subarray(i * v, (i + 1) * v)) === argmax(Float32Array.from(row))).length;
      console.log(`[loop1] ${c.tokens!.length} tokens in ${ms.toFixed(0)} ms, max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens!.length}`);
      expect(err).toBeLessThan(1e-3);
      expect(agree).toBe(c.tokens!.length);
    }
  }, 120_000);

  it("gives the same logits through the KV cache (every pass slot, Engram ids and conv carry)", () => {
    const tokens = cases[0].tokens!;
    const L = tokens.length;
    const full = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(tokens).dataSync()));
    using cache = new hf.nn.KVCache();
    const v = yumon.config.vocab_size;
    let worst = 0;
    // Uneven chunks: a prompt, then single tokens, then a short run.
    for (const [from, to] of [[0, 7], [7, 8], [8, 9], [9, 12], [12, L]]) {
      const part = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(tokens.slice(from, to), { cache }).dataSync()));
      for (let i = 0; i < part.length; i++) worst = Math.max(worst, Math.abs(part[i] - full[from * v + i]));
    }
    console.log(`[loop1] cached vs full: max diff ${worst.toExponential(2)}`);
    expect(cache.length).toBe(L);
    expect(worst).toBeLessThan(1e-4);
  }, 120_000);

  it("writes Burn's greedy replies", async () => {
    for (const c of cases) {
      const g = await generate(yumon, c.promptIds, { temperature: 0, maxTokens: c.greedy.length + (c.greedy.length < 40 ? 1 : 0) });
      console.log(`[loop1] ${c.prompt} -> ${g.text}`);
      expect(g.ids).toEqual(c.greedy);
    }
  }, 300_000);
});
