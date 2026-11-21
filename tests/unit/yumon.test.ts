import { beforeAll, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { BOS, type Yumon, type YumonConfig, argmax, chatPromptIds, cleanReply, decodeText, fromStateDict, generate, promptIds, replyReserve, weightsFile } from "../../examples/yumon/model.ts";

/**
 * The Yumon decoder port against PyTorch (scripts/yumon_reference.py). Needs the checkpoint
 * in public/models/yumon-pytorch-cp1 (npm run link:yumon, then the reference script).
 */
// node:fs without @types/node (the project typechecks against the DOM only).
const fs: { existsSync(p: URL): boolean; readFileSync(p: URL): Uint8Array; readFileSync(p: URL, enc: "utf8"): string } = await import("node:" + "fs");
const file = (name: string) => new URL(`../../public/models/yumon-pytorch-cp1/${name}`, import.meta.url);
/** scripts/yumon_reference.py GREEDY_TOKENS. */
const GREEDY_TOKENS = 40;
const have = fs.existsSync(file("reference.json")) && fs.existsSync(file("model.pt"));

interface Reference {
  tokenizer: { text: string; ids: number[]; decoded: string }[];
  logits: { tokens: number[]; logits: number[][]; stages: Record<string, number[][]> }[];
  greedy: { prompt: string; promptIds: number[]; ids: number[]; text: string }[];
}

function maxErr(a: ArrayLike<number>, b: number[][]): number {
  const flat = b.flat();
  expect(a.length).toBe(flat.length);
  let worst = 0;
  for (let i = 0; i < flat.length; i++) worst = Math.max(worst, Math.abs(a[i] - flat[i]));
  return worst;
}

describe.skipIf(!have)("yumon decoder (CPU) vs PyTorch", () => {
  let ref: Reference;
  let yumon: Yumon;

  beforeAll(async () => {
    await hf.init({ backend: "cpu" });
    ref = JSON.parse(fs.readFileSync(file("reference.json"), "utf8"));
    const t0 = performance.now();
    const config = JSON.parse(fs.readFileSync(file("config.json"), "utf8")).model as YumonConfig;
    const tokenizer = hf.text.Tokenizer.fromJSON(fs.readFileSync(file("tokenizer.json"), "utf8"));
    const weights = hf.io.loadTorch(fs.readFileSync(file("model.pt")));
    const t1 = performance.now();
    yumon = { config, tokenizer, variant: "f32", fileBytes: 0, model: fromStateDict(config, weights) };
    console.log(`[yumon] read model.pt in ${(t1 - t0).toFixed(0)} ms, built + loaded in ${(performance.now() - t1).toFixed(0)} ms, ${yumon.model.numParameters()} params`);
  }, 120_000);

  it("tokenizes like tokenizers", () => {
    for (const c of ref.tokenizer) {
      expect(yumon.tokenizer.encode(c.text, { addSpecialTokens: false }), c.text).toEqual(c.ids);
      expect(yumon.tokenizer.decode(c.ids, { skipSpecialTokens: false })).toBe(c.decoded);
    }
    expect(promptIds(yumon.tokenizer, ref.greedy[0].prompt)).toEqual(ref.greedy[0].promptIds);
  });

  it("matches PyTorch logits and hidden states", async () => {
    for (const [n, c] of ref.logits.entries()) {
      const stages: Record<string, number> = {};
      const t0 = performance.now();
      const logits = hf.scope(() =>
        hf.noGrad(() => {
          const out = yumon.model.logits(hf.tensor(Float32Array.from(c.tokens), [1, c.tokens.length]), {
            onStage: (name, h) => (stages[name] = maxErr(h.dataSync(), c.stages[name])),
          });
          return out.dataSync();
        }),
      );
      const ms = performance.now() - t0;
      const err = maxErr(logits, c.logits);
      const agree = c.logits.filter((row, i) => argmax(logits.subarray(i * row.length, (i + 1) * row.length)) === argmax(Float32Array.from(row))).length;
      console.log(`[yumon] case ${n}: ${c.tokens.length} tokens in ${ms.toFixed(0)} ms, max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens.length}`);
      console.log(`[yumon]   stage errors ${Object.entries(stages).map(([k, v]) => `${k}=${v.toExponential(1)}`).join(" ")}`);
      expect(err).toBeLessThan(1e-4);
      expect(agree).toBe(c.tokens.length);
    }
  }, 120_000);

  it("KV cache: chunked and stepwise logits match the full forward", () => {
    const tokens = ref.logits[ref.logits.length - 1].tokens;
    const L = tokens.length;
    const V = yumon.config.vocab_size;
    const full = hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(tokens), [1, L])).dataSync()));
    // Prefill 5, then 1, then a 3-token chunk (offset mask), then one at a time.
    const cuts = [5, 6, 9, ...Array.from({ length: L - 9 }, (_, i) => 10 + i)].filter((c) => c <= L);
    using cache = new hf.nn.KVCache();
    const got = new Float32Array(L * V);
    let from = 0;
    for (const to of cuts) {
      const part = hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(tokens.slice(from, to)), [1, to - from]), { cache }).dataSync()));
      got.set(part, from * V);
      from = to;
      expect(cache.length).toBe(to);
    }
    let err = 0;
    for (let i = 0; i < full.length; i++) err = Math.max(err, Math.abs(full[i] - got[i]));
    console.log(`[yumon] KV cache over ${L} tokens (${cuts.length} calls): max |logit diff| vs full ${err.toExponential(2)}`);
    expect(err).toBeLessThan(1e-4);
    expect(() => hf.noGrad(() => yumon.model.logits(hf.tensor(new Float32Array(yumon.config.max_seq_len), [1, yumon.config.max_seq_len]), { cache }))).toThrow(/exceed the context/);
  });

  it("cached and uncached greedy decoding agree", async () => {
    const g = ref.greedy[0];
    const ms = (t: number[]) => ((t.slice(1).reduce((a, b) => a + b, 0) / Math.max(1, t.length - 1)) * 1000).toFixed(0);
    const cached = await generate(yumon, g.promptIds, { maxTokens: 20, temperature: 0 });
    const full = await generate(yumon, g.promptIds, { maxTokens: 20, temperature: 0, kvCache: false });
    console.log(`[yumon] 20 greedy tokens: ${ms(cached.stepTimes)} ms/token cached, ${ms(full.stepTimes)} uncached`);
    expect(cached.ids).toEqual(full.ids);
  }, 300_000);

  it("greedy decoding reproduces PyTorch's text", async () => {
    const g = ref.greedy[0];
    const out = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0 });
    console.log(`[yumon] "${g.prompt}" -> "${out.text}" (${out.stepTimes.length} steps, ${(out.stepTimes.reduce((a, b) => a + b, 0) / out.stepTimes.length * 1000).toFixed(0)} ms/token)`);
    expect(out.ids).toEqual(g.ids);
    expect(out.text).toBe(g.text);
  }, 300_000);
});

interface QuantReference {
  logits: { tokens: number[]; logits: number[][] }[];
  greedy: { prompt: string; promptIds: number[]; ids: number[]; text: string }[];
}

for (const variant of ["int8", "int4"] as const) {
  const haveQ = have && fs.existsSync(file(`reference-${variant}.json`)) && fs.existsSync(file(weightsFile(variant)));
  // PyTorch ran the same dequantized weights, so the kernels must match it as closely as f32 does.
  describe.skipIf(!haveQ)(`yumon decoder ${variant} (CPU) vs PyTorch on the dequantized weights`, () => {
    let ref: QuantReference;
    let yumon: Yumon;

    beforeAll(async () => {
      await hf.init({ backend: "cpu" });
      ref = JSON.parse(fs.readFileSync(file(`reference-${variant}.json`), "utf8"));
      const config = JSON.parse(fs.readFileSync(file("config.json"), "utf8")).model as YumonConfig;
      const tokenizer = hf.text.Tokenizer.fromJSON(fs.readFileSync(file("tokenizer.json"), "utf8"));
      const bytes = fs.readFileSync(file(weightsFile(variant)));
      yumon = { config, tokenizer, variant, fileBytes: bytes.length, model: fromStateDict(config, hf.io.loadSafetensors(bytes)) };
      expect(yumon.model.blocks[0].q).toBeInstanceOf(hf.nn.QLinear);
      expect(yumon.model.embedding).toBeInstanceOf(hf.nn.QEmbedding);
    }, 120_000);

    it("matches PyTorch logits", () => {
      for (const [n, c] of ref.logits.entries()) {
        const logits = hf.scope(() => hf.noGrad(() => yumon.model.logits(hf.tensor(Float32Array.from(c.tokens), [1, c.tokens.length])).dataSync()));
        const err = maxErr(logits, c.logits);
        const agree = c.logits.filter((row, i) => argmax(logits.subarray(i * row.length, (i + 1) * row.length)) === argmax(Float32Array.from(row))).length;
        console.log(`[yumon ${variant}] case ${n}: max |logit err| ${err.toExponential(2)}, argmax agrees ${agree}/${c.tokens.length}`);
        expect(err).toBeLessThan(1e-4);
        expect(agree).toBe(c.tokens.length);
      }
    }, 120_000);

    it("greedy decoding reproduces PyTorch's text", async () => {
      const g = ref.greedy[0];
      const out = await generate(yumon, g.promptIds, { maxTokens: GREEDY_TOKENS, temperature: 0 });
      console.log(`[yumon ${variant}] "${g.prompt}" -> "${out.text}"`);
      expect(out.ids).toEqual(g.ids);
    }, 300_000);
  });
}

describe("yumon chat reply cleanup (yumon_portal.rs parse_chat_response_loose)", () => {
  it("cuts the reply where the next turn starts", () => {
    expect(cleanReply("hello there.\nHuman: and you?\nYumon: me")).toBe("hello there.");
    expect(cleanReply("hi!\nperson: ok")).toBe("hi!");
    expect(cleanReply("sure.\nhuman: what?")).toBe("sure."); // the tokenizer lowercases
  });
  it("drops a leading label, stray markers and outer quotes", () => {
    expect(cleanReply('reply: "i am fine"')).toBe("i am fine");
    expect(cleanReply("Yumon: “hello”")).toBe("hello");
    expect(cleanReply("sure thing\nCHOSEN: x")).toBe("sure thing");
  });
  it("keeps text that is only quotes rather than emptying it", () => {
    expect(cleanReply('""')).toBe('""');
    expect(cleanReply("  ")).toBe("");
  });
});

const haveTok = fs.existsSync(file("tokenizer.json"));
describe.skipIf(!haveTok)("yumon chat prompt (yumon_portal.rs chat_prompt)", () => {
  const CONTEXT = 256;
  let tok: hf.text.Tokenizer;
  beforeAll(() => {
    tok = hf.text.Tokenizer.fromJSON(fs.readFileSync(file("tokenizer.json"), "utf8"));
  });
  const text = (ids: number[]) => decodeText(tok, ids);

  it("with no memories is the single-turn prompt", () => {
    expect(chatPromptIds(tok, "How do plants grow?", [], CONTEXT).ids).toEqual(promptIds(tok, "How do plants grow?"));
  });

  it("lays earlier turns out oldest first, before the message", () => {
    const memories = [
      { human: "hi", yumon: "hello!" },
      { human: "how are you?", yumon: "good." },
    ];
    const chat = chatPromptIds(tok, "bye", memories, CONTEXT);
    expect(chat.memories).toBe(2);
    expect(chat.ids[0]).toBe(BOS);
    expect(text(chat.ids)).toBe("human: hi\nyumon: hello!\nhuman: how are you?\nyumon: good.\nhuman: bye\nyumon: ");
  });

  it("keeps the newest turns that fit and leaves room for the reply", () => {
    const old = { human: "an old memory with many words. ".repeat(40), yumon: "ok" };
    const memories = [old, { human: "recent", yumon: "yes" }];
    const chat = chatPromptIds(tok, "now", memories, CONTEXT);
    expect(chat.memories).toBe(1);
    expect(text(chat.ids)).toBe("human: recent\nyumon: yes\nhuman: now\nyumon: ");
    expect(chat.ids.length).toBeLessThanOrEqual(CONTEXT - replyReserve(CONTEXT));
  });

  it("shortens a message that cannot fit, and refuses one that is empty", () => {
    const long = Array.from({ length: 400 }, (_, i) => `word${i}`).join(" ");
    const chat = chatPromptIds(tok, long, [], CONTEXT);
    expect(long.startsWith(chat.message)).toBe(true);
    expect(chat.message.length).toBeLessThan(long.length);
    expect(chat.ids.length).toBeLessThanOrEqual(CONTEXT - replyReserve(CONTEXT));
    expect(() => chatPromptIds(tok, "   ", [], CONTEXT)).toThrow(/cannot fit/);
  });
});
