import * as hf from "../../src/index.ts";
import { type Variant, VARIANTS, type Yumon, fetchConfig, generate, loadYumon, promptIds, rawPromptIds, weightBytes, weightsFile } from "./model.ts";

// ?backend=webgpu&prompt=...&prompt=...&max=60&seed=7&temperature=0.9&eval=0&raw=1
// raw=1 feeds each prompt as a plain continuation ([BOS] text), for Gherkin / pseudo-code checkpoints.
// Nothing is fetched until the run button is clicked.
const params = new URLSearchParams(location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const modelUrl = params.get("model") ?? "/models/yumon-pytorch-cp1/";
const DEFAULT_PROMPTS = ["How do plants grow?", "What is the universe?", "Tell me about friendship.", "Should I start a business?", "Why is the sky blue?", "What should I do today?"];
const prompts = params.getAll("prompt").length ? params.getAll("prompt") : DEFAULT_PROMPTS;
const maxTokens = Number(params.get("max") ?? 60);
const seed = Number(params.get("seed") ?? 7);
const temperature = Number(params.get("temperature") ?? 0.9);
const runEval = params.get("eval") !== "0";
const raw = params.get("raw") === "1";
/** The f32 file name comes from config.json (model.pt, or model.safetensors for Burn exports). */
const configP = fetchConfig(modelUrl);
const fileOf = async (v: Variant) => weightsFile(v, (await configP).weights);

interface Reply {
  prompt: string;
  mode: "greedy" | "sampled";
  variant: Variant;
  promptIds: number[];
  ids: number[];
  text: string;
}

interface EvalResult {
  loss: number;
  ppl: number;
  top1: number;
  tokens: number;
  klFromF32?: number;
  argmaxAgreesWithF32?: number;
}

interface VariantInfo {
  file: string;
  fileBytes: number;
  weightBytes: number;
  loadMs: number;
  msPerToken?: number;
}

declare global {
  interface Window {
    compare: { backend?: string; variants: Partial<Record<Variant, VariantInfo>>; replies: Reply[]; eval?: Partial<Record<Variant, EvalResult>>; evalSamples?: number; done: boolean; error?: string };
  }
}
window.compare = { variants: {}, replies: [], done: false };

function setStatus(status: string, text: string): void {
  const el = $("status");
  el.dataset.status = status;
  el.textContent = text;
}

const mb = (b: number) => `${(b / 1e6).toFixed(1)} MB`;
const pct = (v?: number) => (v === undefined ? "-" : `${(v * 100).toFixed(1)}%`);

function renderSummary(): void {
  const body = $("summary").querySelector("tbody")!;
  body.replaceChildren();
  for (const v of VARIANTS) {
    const info = window.compare.variants[v];
    if (!info) continue;
    const e = window.compare.eval?.[v];
    const cells = [
      `${v} <span class="muted">${info.file}</span>`,
      mb(info.fileBytes),
      mb(info.weightBytes),
      `${(info.loadMs / 1000).toFixed(1)} s`,
      info.msPerToken === undefined ? "-" : info.msPerToken.toFixed(1),
      e ? e.loss.toFixed(4) : "-",
      e ? e.ppl.toFixed(2) : "-",
      pct(e?.top1),
      v === "f32" ? "-" : pct(e?.argmaxAgreesWithF32),
      v === "f32" || e?.klFromF32 === undefined ? "-" : e.klFromF32.toFixed(4),
    ];
    const tr = document.createElement("tr");
    tr.dataset.variant = v;
    tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
    body.append(tr);
  }
}

function promptCard(prompt: string): HTMLElement {
  const card = document.createElement("article");
  card.className = "compare-card";
  const h = document.createElement("h3");
  h.textContent = prompt;
  const grid = document.createElement("div");
  grid.className = "compare-grid";
  grid.innerHTML = `<span></span>${VARIANTS.map((v) => `<span class="col-head">${v}</span>`).join("")}`;
  for (const mode of ["greedy", "sampled"]) {
    const label = document.createElement("span");
    label.className = "row-head";
    label.textContent = mode === "greedy" ? "greedy" : `t=${temperature}, seed ${seed}`;
    grid.append(label);
    for (const v of VARIANTS) {
      const cell = document.createElement("span");
      cell.className = "reply";
      cell.dataset.key = `${mode}:${v}`;
      grid.append(cell);
    }
  }
  card.append(h, grid);
  $("replies").append(card);
  return card;
}

/** log-softmax of one row, in f64. */
function logSoftmax(row: Float32Array): Float64Array {
  let m = -Infinity;
  for (const v of row) m = Math.max(m, v);
  let z = 0;
  for (const v of row) z += Math.exp(v - m);
  const lz = m + Math.log(z);
  return Float64Array.from(row, (v) => v - lz);
}

function argmaxOf(a: ArrayLike<number>): number {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

/** Loss / top-1 per variant and KL / argmax agreement against f32, on eval.json's held-out samples. */
async function evaluate(models: Partial<Record<Variant, Yumon>>): Promise<void> {
  const res = await fetch(modelUrl + "eval.json");
  if (!res.ok || !res.headers.get("content-type")?.includes("json")) {
    $("eval-note").textContent = "No eval.json - run scripts/yumon_reference.py with --eval-cache (or yumon-pet export_dec_safetensors) for held-out loss.";
    return;
  }
  const { samples, heldOut, results } = (await res.json()) as {
    samples: { tokens: number[]; targets: number[] }[];
    heldOut: number;
    results?: { burn?: { loss: number } };
  };
  const acc: Partial<Record<Variant, { nll: number; count: number; top1: number; kl: number; agree: number }>> = {};
  const vs = VARIANTS.filter((v) => models[v]);
  for (const v of vs) acc[v] = { nll: 0, count: 0, top1: 0, kl: 0, agree: 0 };
  for (const [n, s] of samples.entries()) {
    setStatus("running", `held-out sample ${n + 1}/${samples.length}`);
    const L = s.tokens.length;
    // f32 log-probs at the supervised positions of this sample, for KL.
    const ref: Float64Array[] = [];
    for (const v of vs) {
      const logits = await hf.scope(() => hf.noGrad(() => models[v]!.model.logitsFor(s.tokens)).data());
      const V = logits.length / L;
      const a = acc[v]!;
      let k = 0;
      for (let p = 0; p < L; p++) {
        const t = s.targets[p];
        if (t === 0) continue;
        const lp = logSoftmax(logits.subarray(p * V, (p + 1) * V));
        a.nll -= lp[t];
        a.count++;
        const top = argmaxOf(lp);
        if (top === t) a.top1++;
        if (v === "f32") ref.push(lp);
        else if (ref.length) {
          const r = ref[k++];
          let kl = 0;
          for (let i = 0; i < V; i++) kl += Math.exp(r[i]) * (r[i] - lp[i]);
          a.kl += kl;
          if (argmaxOf(r) === top) a.agree++;
        }
      }
    }
  }
  const out: Partial<Record<Variant, EvalResult>> = {};
  for (const v of vs) {
    const a = acc[v]!;
    out[v] = { loss: a.nll / a.count, ppl: Math.exp(a.nll / a.count), top1: a.top1 / a.count, tokens: a.count };
    if (v !== "f32" && models.f32) Object.assign(out[v]!, { klFromF32: a.kl / a.count, argmaxAgreesWithF32: a.agree / a.count });
  }
  window.compare.eval = out;
  window.compare.evalSamples = samples.length;
  const burn = results?.burn ? ` Burn's own f32 loss on them: ${results.burn.loss.toFixed(4)}.` : "";
  $("eval-note").textContent = `Held-out: ${samples.length} of ${heldOut} samples the training run holds out (${out.f32?.tokens ?? out[vs[0]]?.tokens} supervised tokens), scored by Hyperfield.${burn}`;
  renderSummary();
}

async function main(): Promise<void> {
  const b = await hf.init({ backend: (params.get("backend") ?? "auto") as "auto" | "webgpu" | "cpu" });
  window.compare.backend = b.name;
  const info = b instanceof hf.WebGpuBackend ? b.adapterInfo : null;
  $("adapter").textContent = info ? `${b.name} · ${[info.vendor, info.architecture, info.description].filter(Boolean).join(" ")}` : b.name;

  const models: Partial<Record<Variant, Yumon>> = {};
  for (const v of VARIANTS) {
    const file = await fileOf(v);
    setStatus("loading", `loading ${file}...`);
    const t0 = performance.now();
    models[v] = await loadYumon(modelUrl, v);
    await hf.sync();
    window.compare.variants[v] = { file, fileBytes: models[v].fileBytes, weightBytes: weightBytes(models[v].model), loadMs: performance.now() - t0 };
    renderSummary();
  }
  if (b instanceof hf.WebGpuBackend) b.trim();

  const times: Partial<Record<Variant, number[]>> = {};
  for (const prompt of prompts) {
    const card = promptCard(prompt);
    for (const mode of ["greedy", "sampled"] as const) {
      for (const v of VARIANTS) {
        const m = models[v]!;
        setStatus("running", `${v} ${mode}: ${prompt}`);
        const cell = card.querySelector<HTMLElement>(`[data-key="${mode}:${v}"]`)!;
        const ids = raw ? rawPromptIds(m.tokenizer, prompt) : promptIds(m.tokenizer, prompt);
        const out = await generate(m, ids, {
          maxTokens,
          temperature: mode === "greedy" ? 0 : temperature,
          topK: 10,
          rng: new hf.Rng(seed), // same stream for every variant
          onToken: (_ids, text) => (cell.textContent = text),
        });
        cell.textContent = out.text || "(empty)";
        if (mode === "greedy") (times[v] ??= []).push(...out.stepTimes.slice(1));
        window.compare.replies.push({ prompt, mode, variant: v, promptIds: ids, ids: out.ids, text: out.text });
      }
    }
  }
  for (const v of VARIANTS) {
    const t = times[v] ?? [];
    window.compare.variants[v]!.msPerToken = (t.reduce((a, c) => a + c, 0) / Math.max(1, t.length)) * 1000;
  }
  renderSummary();
  if (runEval) await evaluate(models);
  window.compare.done = true;
  setStatus("done", "done");
}

const runBtn = $<HTMLButtonElement>("run");
setStatus("idle", "not loaded");
// Total size from HEAD requests (no bodies), so the button says what a click downloads.
void Promise.all(
  VARIANTS.map((v) =>
    fileOf(v)
      .then((f) => fetch(modelUrl + f, { method: "HEAD" }))
      .then((r) => (r.ok && !r.headers.get("content-type")?.includes("html") ? Number(r.headers.get("content-length")) : NaN))
      .catch(() => NaN),
  ),
).then((sizes) => {
  const total = sizes.reduce((a, b) => a + b, 0);
  if (total > 0) runBtn.textContent += ` (${mb(total)})`;
});
runBtn.addEventListener("click", () => {
  runBtn.disabled = true;
  main().catch((e) => {
    window.compare.error = String(e);
    setStatus("error", String(e));
    throw e;
  });
});
