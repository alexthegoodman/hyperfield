import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { expect } from "@playwright/test";
import { createBdd } from "playwright-bdd";

const { Given, When, Then } = createBdd();
const OUT = "tests/output";
const DIR = "public/models/yumon-pytorch-cp1";
/** scripts/yumon_reference.py GREEDY_TOKENS. */
const GREEDY_TOKENS = 40;

interface Greedy {
  prompt: string;
  ids: number[];
  text: string;
}

const readJson = <T>(name: string): T => {
  const path = `${DIR}/${name}`;
  if (!existsSync(path)) throw new Error(`${path} is missing - run npm run quantize:yumon and scripts/yumon_reference.py --eval-cache`);
  return JSON.parse(readFileSync(path, "utf8")) as T;
};
const greedyRef = (variant: string) => readJson<{ greedy: Greedy[] }>(variant === "f32" ? "reference.json" : `reference-${variant}.json`).greedy;

/** The reference stops at GREEDY_TOKENS; a longer run must start with it. */
function expectGreedy(ids: number[], ref: Greedy, label: string): void {
  if (ref.ids.length < GREEDY_TOKENS) expect(ids, label).toEqual(ref.ids);
  else expect(ids.slice(0, GREEDY_TOKENS), label).toEqual(ref.ids);
}

Given("the Yumon comparison page is open with {string}", async ({ page }, query: string) => {
  readJson("eval.json");
  page.on("console", (msg) => {
    if (msg.type() === "error") console.log(`[browser error] ${msg.text()}`);
  });
  page.on("pageerror", (e) => console.log(`[page error] ${e.message}`));
  await page.goto(`/examples/yumon/compare.html?${new URLSearchParams(query)}`);
});

When("I start the comparison", async ({ page }) => {
  await expect(page.locator("#run")).toHaveText(/\(\d+\.\d MB\)$/);
  await page.locator("#run").click();
});

When("the comparison has finished", async ({ page }) => {
  // A full comparison takes minutes and the list reporter is silent until the end: log progress.
  let last = 0;
  await expect
    .poll(
      async () => {
        if (Date.now() - last > 20_000) {
          last = Date.now();
          console.log(`[compare] ${await page.locator("#status").textContent().catch(() => "?")}`);
        }
        return page.evaluate(() => window.compare?.done || !!window.compare?.error);
      },
      { timeout: 9 * 60_000, intervals: [1000] },
    )
    .toBe(true);
  expect(await page.evaluate(() => window.compare.error ?? null)).toBeNull();
});

Then("every variant's greedy replies match its PyTorch reference", async ({ page }) => {
  const replies = await page.evaluate(() => window.compare.replies);
  let checked = 0;
  for (const variant of ["f32", "int8", "int4"]) {
    for (const ref of greedyRef(variant)) {
      const r = replies.find((x) => x.variant === variant && x.mode === "greedy" && x.prompt === ref.prompt);
      if (!r) continue;
      expectGreedy(r.ids, ref, `${variant}: ${ref.prompt}`);
      checked++;
    }
  }
  expect(checked).toBe(9);
});

Then("the held-out scores match PyTorch's", async ({ page }) => {
  type Score = { loss: number; top1: number; tokens: number; klFromF32?: number; argmaxAgreesWithF32?: number };
  const want = readJson<{ results: Record<string, Score> }>("eval.json").results;
  const got = await page.evaluate(() => window.compare.eval!);
  for (const v of ["f32", "int8", "int4"]) {
    const [g, w] = [got[v as "f32"]!, want[v]];
    console.log(`[eval ${v}] hyperfield loss ${g.loss.toFixed(5)} top-1 ${g.top1.toFixed(4)} | pytorch loss ${w.loss.toFixed(5)} top-1 ${w.top1.toFixed(4)}`);
    expect(g.tokens).toBe(w.tokens);
    expect(Math.abs(g.loss - w.loss)).toBeLessThan(1e-3);
    expect(Math.abs(g.top1 - w.top1)).toBeLessThan(2e-3);
    if (v !== "f32") {
      expect(Math.abs(g.klFromF32! - w.klFromF32!)).toBeLessThan(1e-3);
      expect(Math.abs(g.argmaxAgreesWithF32! - w.argmaxAgreesWithF32!)).toBeLessThan(3e-3);
    }
  }
});

Then("every reply matches the PyTorch {string} greedy reference", async ({ page }, variant: string) => {
  expect(await page.evaluate(() => window.yumon.variant)).toBe(variant);
  const refs = greedyRef(variant);
  const turns = await page.evaluate(() => window.yumon.turns);
  for (const t of turns) {
    const g = refs.find((r) => r.prompt === t.prompt);
    expect(g, `no reference for ${t.prompt}`).toBeTruthy();
    expectGreedy(t.ids, g!, t.prompt);
  }
});

Then("I record the comparison as {string}", async ({ page }, name: string) => {
  const r = await page.evaluate(() => ({
    backend: window.compare.backend,
    adapter: document.getElementById("adapter")!.textContent,
    variants: window.compare.variants,
    eval: window.compare.eval,
    evalSamples: window.compare.evalSamples,
    replies: window.compare.replies.map(({ prompt, mode, variant, text, ids }) => ({ prompt, mode, variant, tokens: ids.length, text })),
  }));
  mkdirSync(OUT, { recursive: true });
  writeFileSync(`${OUT}/${name}.json`, JSON.stringify(r, null, 2));
  console.log(`[${name}]`, JSON.stringify({ variants: r.variants, eval: r.eval }));
});

Then("I save a screenshot of the comparison as {string}", async ({ page }, name: string) => {
  mkdirSync(OUT, { recursive: true });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.locator("#compare").screenshot({ path: `${OUT}/${name}.png` });
});
