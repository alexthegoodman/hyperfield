import { existsSync, readFileSync } from "node:fs";
import { expect } from "@playwright/test";
import { createBdd } from "playwright-bdd";

// Steps for checkpoints exported from Burn (yumon-pet export_dec_safetensors): loop1 and its
// fine-tunes. The model directory comes from the page's ?model= (e.g. /models/yumon-loop1/).
const { Given, Then } = createBdd();
/** export_dec_safetensors GREEDY_TOKENS. */
const GREEDY_TOKENS = 40;

const modelDir = (url: string) => `public${new URL(url).searchParams.get("model")!.replace(/\/$/, "")}`;
const readJsonIn = <T>(dir: string, name: string): T => {
  const path = `${dir}/${name}`;
  if (!existsSync(path)) throw new Error(`${path} is missing - run yumon-pet export_dec_safetensors into ${dir}`);
  return JSON.parse(readFileSync(path, "utf8")) as T;
};
const readJson = <T>(page: { url(): string }, name: string): T => readJsonIn<T>(modelDir(page.url()), name);
const tag = (page: { url(): string }) => modelDir(page.url()).split("/").pop()!;

interface RawCase {
  prompt: string;
  promptIds: number[];
  greedy: number[];
  greedyText: string;
}

/** Opens compare.html in raw mode on the reference's rawCases prompts (multi-line, so not in the feature text). */
Given("the Yumon comparison page is open in raw mode with {string}", async ({ page }, query: string) => {
  const q = new URLSearchParams(query);
  const dir = `public${q.get("model")!.replace(/\/$/, "")}`;
  const ref = readJsonIn<{ rawCases?: RawCase[] }>(dir, "reference.json");
  if (!ref.rawCases?.length) throw new Error(`${dir}/reference.json has no rawCases - the run's eval_stage is not a raw-continuation stage`);
  q.set("raw", "1");
  for (const c of ref.rawCases) q.append("prompt", c.prompt);
  page.on("console", (msg) => {
    if (msg.type() === "error") console.log(`[browser error] ${msg.text()}`);
  });
  page.on("pageerror", (e) => console.log(`[page error] ${e.message}`));
  await page.goto(`/examples/yumon/compare.html?${q}`);
});

Then("the f32 raw continuations match Burn's", async ({ page }) => {
  const cases = readJson<{ rawCases: RawCase[] }>(page, "reference.json").rawCases;
  const replies = await page.evaluate(() => window.compare.replies);
  for (const c of cases) {
    const r = replies.find((x) => x.variant === "f32" && x.mode === "greedy" && x.prompt === c.prompt);
    expect(r, `no f32 greedy reply for ${c.prompt}`).toBeTruthy();
    expect(r!.promptIds, `prompt ids of ${c.prompt}`).toEqual(c.promptIds);
    expectPrefix(r!.ids, c.greedy, c.prompt);
  }
  for (const v of ["int8", "int4"]) {
    const agree = cases.map((c) => {
      const ids = replies.find((x) => x.variant === v && x.mode === "greedy" && x.prompt === c.prompt)!.ids;
      let n = 0;
      while (n < c.greedy.length && ids[n] === c.greedy[n]) n++;
      return `${n}/${c.greedy.length}`;
    });
    console.log(`[${tag(page)} raw] ${v} greedy tokens equal to Burn f32 before the first difference: ${agree.join(", ")}`);
  }
});

/** The reference stops at GREEDY_TOKENS; a longer run must start with it. */
function expectPrefix(ids: number[], ref: number[], label: string): void {
  if (ref.length < GREEDY_TOKENS) expect(ids, label).toEqual(ref);
  else expect(ids.slice(0, GREEDY_TOKENS), label).toEqual(ref);
}

Then("the f32 greedy replies match Burn's", async ({ page }) => {
  const cases = readJson<{ cases: { prompt: string; greedy: number[] }[] }>(page, "reference.json").cases;
  const replies = await page.evaluate(() => window.compare.replies);
  for (const c of cases) {
    const r = replies.find((x) => x.variant === "f32" && x.mode === "greedy" && x.prompt === c.prompt);
    expect(r, `no f32 greedy reply for ${c.prompt}`).toBeTruthy();
    expectPrefix(r!.ids, c.greedy, c.prompt);
  }
});

Then("the f32 held-out loss matches Burn's", async ({ page }) => {
  const burn = readJson<{ results: { burn: { loss: number; top1: number; tokens: number } } }>(page, "eval.json").results.burn;
  const f32 = await page.evaluate(() => window.compare.eval!.f32!);
  console.log(`[${tag(page)} eval] hyperfield f32 loss ${f32.loss.toFixed(5)} top-1 ${f32.top1.toFixed(4)} | burn loss ${burn.loss.toFixed(5)} top-1 ${burn.top1.toFixed(4)}`);
  expect(f32.tokens).toBe(burn.tokens);
  expect(Math.abs(f32.loss - burn.loss)).toBeLessThan(1e-3);
  expect(Math.abs(f32.top1 - burn.top1)).toBeLessThan(2e-3);
});

Then("int8 adds less than {float} and int4 less than {float} to the held-out loss", async ({ page }, d8: number, d4: number) => {
  const e = await page.evaluate(() => window.compare.eval!);
  for (const [v, bound] of [["int8", d8], ["int4", d4]] as const) {
    const r = e[v]!;
    console.log(`[${tag(page)} eval] ${v}: loss ${r.loss.toFixed(5)} (+${(r.loss - e.f32!.loss).toFixed(5)}), top-1 ${r.top1.toFixed(4)}, KL ${r.klFromF32!.toFixed(5)}, argmax = f32 ${r.argmaxAgreesWithF32!.toFixed(4)}`);
    expect(r.loss - e.f32!.loss, v).toBeLessThan(bound);
  }
});

Then("every reply matches the comparison's int4 greedy reply", async ({ page }) => {
  const out = JSON.parse(readFileSync("tests/output/yumon-loop1-webgpu.json", "utf8")) as { replies: { prompt: string; mode: string; variant: string; text: string }[] };
  const turns = await page.evaluate(() => window.yumon.turns);
  for (const t of turns) {
    const ref = out.replies.find((r) => r.variant === "int4" && r.mode === "greedy" && r.prompt === t.prompt);
    expect(ref, `no int4 greedy reply recorded for ${t.prompt}`).toBeTruthy();
    // The chat page cleans the reply (cut at the next turn, labels, quotes); the raw text starts the same way.
    console.log(`[loop1 chat] ${t.prompt} -> ${t.reply}`);
    expect(ref!.text.toLowerCase(), t.prompt).toContain(t.reply.toLowerCase().slice(0, 20));
  }
});
