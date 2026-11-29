import { beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { type Yumon, type YumonConfig, argmax, fromStateDict, generate, rawPromptIds } from "../../examples/yumon/model.ts";

/**
 * The Yumon port on yumon-gherkin-proc-512-maxfly (relu2 MLPs, torus N-Grammer, Engram SOM heads
 * at two layers, looped core) against Burn. Needs public/models/yumon-gherkin-proc-512-maxfly:
 *   cargo run --release --bin export_dec_safetensors -- checkpoints/yumon-gherkin-proc-512-maxfly/<run> ../hyperfield/public/models/yumon-gherkin-proc-512-maxfly
 */
const fs: { existsSync(p: URL): boolean; readFileSync(p: URL): Uint8Array; readFileSync(p: URL, enc: "utf8"): string } = await import("node:" + "fs");
const file = (name: string) => new URL(`../../public/models/yumon-gherkin-proc-512-maxfly/${name}`, import.meta.url);
const have = fs.existsSync(file("reference.json")) && fs.existsSync(file("model.safetensors"));

interface Case {
  prompt: string;
  promptIds: number[];
  greedy: number[];
  greedyText: string;
  tokens?: number[];
  logits?: number[][];
}

describe.skipIf(!have)("yumon gherkin 512 maxfly (CPU) vs Burn", () => {
  let cases: Case[];
  let raw: Case[];
  let yumon: Yumon;

  beforeAll(async () => {
    await hf.init({ backend: "cpu" });
    const ref = JSON.parse(fs.readFileSync(file("reference.json"), "utf8"));
    cases = ref.cases;
    raw = ref.rawCases;
    const config = JSON.parse(fs.readFileSync(file("config.json"), "utf8")).model as YumonConfig;
    const tokenizer = hf.text.Tokenizer.fromJSON(fs.readFileSync(file("tokenizer.json"), "utf8"));
    const weights = hf.io.loadSafetensors(fs.readFileSync(file("model.safetensors")));
    yumon = { config, tokenizer, variant: "f32", fileBytes: 0, model: fromStateDict(config, weights) };
    console.log(`[gherkin-512] ${yumon.model.numParameters()} params, ${yumon.model.steps.length} block applications`);
  }, 120_000);

  it("matches Burn logits", () => {
    for (const c of cases.filter((c) => c.logits)) {
      const logits = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(c.tokens!).dataSync()));
      const flat = c.logits!.flat();
      let err = 0;
      for (let i = 0; i < flat.length; i++) err = Math.max(err, Math.abs(logits[i] - flat[i]));
      const v = c.logits![0].length;
      const agree = c.logits!.filter((row, i) => argmax(logits.subarray(i * v, (i + 1) * v)) === argmax(Float32Array.from(row))).length;
      console.log(`[gherkin-512] ${c.tokens!.length} tokens, max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens!.length}`);
      expect(err).toBeLessThan(1e-3);
      expect(agree).toBe(c.tokens!.length);
    }
  }, 120_000);

  it("gives the same logits through the KV cache (SOM code history, Engram ids and conv carry)", () => {
    const tokens = cases[0].tokens!;
    const L = tokens.length;
    const full = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(tokens).dataSync()));
    using cache = new hf.nn.KVCache();
    const v = yumon.config.vocab_size;
    let worst = 0;
    // Single tokens first (shorter than the SOM history), then uneven chunks.
    for (const [from, to] of [[0, 1], [1, 2], [2, 7], [7, 8], [8, 11], [11, L]]) {
      const part = hf.scope(() => hf.noGrad(() => yumon.model.logitsFor(tokens.slice(from, to), { cache }).dataSync()));
      for (let i = 0; i < part.length; i++) worst = Math.max(worst, Math.abs(part[i] - full[from * v + i]));
    }
    console.log(`[gherkin-512] cached vs full: max diff ${worst.toExponential(2)}`);
    expect(cache.length).toBe(L);
    expect(worst).toBeLessThan(1e-4);
  }, 120_000);

  it("writes Burn's greedy Gherkin continuations", async () => {
    for (const c of raw.slice(0, 3)) {
      expect(rawPromptIds(yumon.tokenizer, c.prompt)).toEqual(c.promptIds);
      const g = await generate(yumon, c.promptIds, { temperature: 0, maxTokens: c.greedy.length + (c.greedy.length < 40 ? 1 : 0) });
      console.log(`[gherkin-512] ${JSON.stringify(g.text.slice(0, 80))}`);
      expect(g.ids).toEqual(c.greedy);
    }
  }, 300_000);
});
