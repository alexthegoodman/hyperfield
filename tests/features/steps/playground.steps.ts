import { mkdirSync, writeFileSync } from "node:fs";
import { expect } from "@playwright/test";
import { createBdd } from "playwright-bdd";

const { Given, When, Then } = createBdd();
// Outside Playwright's outputDir, which is wiped on every run.
const OUT = "tests/output";

Given("the playground is open with {string}", async ({ page }, query: string) => {
  page.on("console", (msg) => {
    if (msg.type() === "error") console.log(`[browser error] ${msg.text()}`);
  });
  page.on("pageerror", (e) => console.log(`[page error] ${e.message}`));
  await page.goto(`/?${query}`);
});

When("the {string} demo finishes", async ({ page }, demo: string) => {
  const status = page.locator(`#${demo}-status`);
  await expect(status).toHaveAttribute("data-status", /done|error/, { timeout: 9 * 60_000 });
  expect(await status.getAttribute("data-status"), await status.textContent() ?? "").toBe("done");
});

Then("the page is running on the {string} backend", async ({ page }, backend: string) => {
  expect(await page.evaluate(() => window.hyperfield.backend)).toBe(backend);
});

Then("the XOR predictions round to 0, 1, 1, 0", async ({ page }) => {
  const r = await page.evaluate(() => window.hyperfield.xor!);
  expect(r.predictions.map(Math.round)).toEqual([0, 1, 1, 0]);
  expect(r.finalLoss).toBeLessThan(0.05);
});

Then("the MNIST test accuracy is above {float}", async ({ page }, min: number) => {
  const r = await page.evaluate(() => window.hyperfield.mnist!);
  expect(r.testAccuracy).toBeGreaterThan(min);
});

Then("I record the MNIST result as {string}", async ({ page }, name: string) => {
  const r = await page.evaluate(() => ({ ...window.hyperfield.mnist!, adapter: document.getElementById("adapter")!.textContent }));
  mkdirSync(OUT, { recursive: true });
  writeFileSync(`${OUT}/${name}.json`, JSON.stringify(r, null, 2));
  console.log(`[${name}]`, JSON.stringify(r));
});

Then("I save a screenshot of the {string} section as {string}", async ({ page }, section: string, name: string) => {
  mkdirSync(OUT, { recursive: true });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await page.locator(`#${section}`).screenshot({ path: `${OUT}/${name}.png` });
});
