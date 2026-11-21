import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { expect } from "@playwright/test";
import { createBdd } from "playwright-bdd";

const { Given, When, Then } = createBdd();
const OUT = "tests/output";
const REFERENCE = "public/models/yumon-pytorch-cp1/reference.json";

Given("the Yumon page is open with {string}", async ({ page }, query: string) => {
  if (!existsSync(REFERENCE)) throw new Error(`${REFERENCE} is missing - run npm run link:yumon and scripts/yumon_reference.py`);
  page.on("console", (msg) => {
    if (msg.type() === "error") console.log(`[browser error] ${msg.text()}`);
  });
  page.on("pageerror", (e) => console.log(`[page error] ${e.message}`));
  const q = new URLSearchParams(query.replaceAll("+", "%2B"));
  await page.goto(`/examples/yumon/?${q}`);
});

When("Yumon has answered {int} prompts", async ({ page }, n: number) => {
  await expect
    // An error ends the wait early; the next line reports it.
    .poll(async () => page.evaluate(() => (window.yumon?.error ? Infinity : (window.yumon?.turns.length ?? 0))), { timeout: 9 * 60_000, intervals: [500] })
    .toBeGreaterThanOrEqual(n);
  expect(await page.evaluate(() => window.yumon.error ?? null)).toBeNull();
});

Then("the page is running Yumon on the {string} backend", async ({ page }, backend: string) => {
  expect(await page.evaluate(() => window.yumon.backend)).toBe(backend);
});

Then("every reply matches the PyTorch greedy reference", async ({ page }) => {
  const ref = JSON.parse(readFileSync(REFERENCE, "utf8")) as { greedy: { prompt: string; ids: number[]; text: string }[] };
  const turns = await page.evaluate(() => window.yumon.turns);
  for (const t of turns) {
    const g = ref.greedy.find((r) => r.prompt === t.prompt);
    expect(g, `no reference for ${t.prompt}`).toBeTruthy();
    expect(t.ids).toEqual(g!.ids);
    expect(t.reply).toBe(g!.text);
  }
});

Then("every reply is non-empty text", async ({ page }) => {
  const turns = await page.evaluate(() => window.yumon.turns);
  for (const t of turns) expect(t.reply.trim().length, t.prompt).toBeGreaterThan(0);
});

Then("I record the Yumon result as {string}", async ({ page }, name: string) => {
  const r = await page.evaluate(() => ({
    backend: window.yumon.backend,
    adapter: document.getElementById("adapter")!.textContent,
    loadMs: window.yumon.loadMs,
    params: window.yumon.params,
    turns: window.yumon.turns.map(({ prompt, reply, ids, msPerToken }) => ({ prompt, reply, tokens: ids.length, msPerToken })),
  }));
  mkdirSync(OUT, { recursive: true });
  writeFileSync(`${OUT}/${name}.json`, JSON.stringify(r, null, 2));
  console.log(`[${name}]`, JSON.stringify(r));
});

Then("I save a screenshot of the Yumon chat as {string}", async ({ page }, name: string) => {
  mkdirSync(OUT, { recursive: true });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.locator("#yumon").screenshot({ path: `${OUT}/${name}.png` });
});
