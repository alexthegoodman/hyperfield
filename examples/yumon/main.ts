import * as hf from "../../src/index.ts";
import { type Variant, type Yumon, generate, loadYumon, promptIds, topK, weightBytes, weightsFile } from "./model.ts";

// Nothing is fetched until Load model is clicked. URL params drive the BDD tests:
// ?backend=webgpu&quant=int4&kv=0&model=/models/yumon-pytorch-cp1/&prompt=How%20do%20plants%20grow%3F&temperature=0&seed=1
// (prompts run once the first load finishes).
const params = new URLSearchParams(location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export interface Turn {
  prompt: string;
  reply: string;
  ids: number[];
  msPerToken: number;
  kvCache: boolean;
}

declare global {
  interface Window {
    yumon: { hf: typeof hf; backend?: string; variant?: Variant; loadMs?: number; params?: number; fileBytes?: number; weightBytes?: number; turns: Turn[]; error?: string };
  }
}
window.yumon = { hf, turns: [] };

const backendSel = $<HTMLSelectElement>("backend");
backendSel.value = params.get("backend") ?? "auto";
const variantSel = $<HTMLSelectElement>("variant");
variantSel.value = params.get("quant") ?? "int8";
$<HTMLInputElement>("kv-cache").checked = params.get("kv") !== "0";
for (const [param, id] of [["temperature", "temperature"], ["topk", "topk"], ["max", "max-tokens"]]) {
  const v = params.get(param);
  if (v !== null) $<HTMLInputElement>(id).value = v;
}
const modelUrl = params.get("model") ?? "/models/yumon-pytorch-cp1/";
let yumon: Yumon | null = null;
let rng = new hf.Rng(Number(params.get("seed") ?? Date.now() >>> 0));
/** What the loaded model was loaded with, to tell whether the selects changed since. */
let loadedKey = "";
const loadBtn = $<HTMLButtonElement>("load");
const selectedKey = () => `${backendSel.value}:${variantSel.value}`;

function setStatus(status: string, text: string): void {
  const el = $("yumon-status");
  el.dataset.status = status;
  el.textContent = text;
}

/** Label the button with the selected file's size (a HEAD request, no body is downloaded). */
async function describeSelection(): Promise<void> {
  const variant = variantSel.value as Variant;
  const key = selectedKey();
  loadBtn.textContent = yumon ? (key === loadedKey ? "Reload" : `Load ${variant}`) : "Load model";
  loadBtn.title = modelUrl + weightsFile(variant);
  try {
    const res = await fetch(modelUrl + weightsFile(variant), { method: "HEAD" });
    const n = Number(res.headers.get("content-length"));
    // A dev server answers a missing file with index.html, which is not a size worth showing.
    const html = res.headers.get("content-type")?.includes("html");
    if (res.ok && n && !html && selectedKey() === key) loadBtn.textContent += ` (${(n / 1e6).toFixed(1)} MB)`;
  } catch {
    // No size then; the load reports any real problem.
  }
}

async function load(): Promise<void> {
  const send = $<HTMLButtonElement>("send");
  send.disabled = true;
  loadBtn.disabled = true;
  yumon?.model.dispose();
  yumon = null;
  const b = await hf.init({ backend: backendSel.value as "auto" | "webgpu" | "cpu" });
  window.yumon.backend = b.name;
  const info = b instanceof hf.WebGpuBackend ? b.adapterInfo : null;
  $("adapter").textContent = info ? `${b.name} · ${[info.vendor, info.architecture, info.description].filter(Boolean).join(" ")}` : b.name;
  const variant = variantSel.value as Variant;
  setStatus("loading", `loading ${modelUrl}${weightsFile(variant)}...`);
  const t0 = performance.now();
  yumon = await loadYumon(modelUrl, variant);
  await hf.sync();
  if (b instanceof hf.WebGpuBackend) b.trim(); // drop the random-init buffers loadStateDict replaced
  const ms = performance.now() - t0;
  const c = yumon.config;
  window.yumon.loadMs = ms;
  window.yumon.params = yumon.model.numParameters();
  window.yumon.variant = variant;
  window.yumon.fileBytes = yumon.fileBytes;
  window.yumon.weightBytes = weightBytes(yumon.model);
  $("model-info").textContent =
    `${modelUrl}${weightsFile(variant)} · ${(yumon.fileBytes / 1e6).toFixed(1)} MB file, ${(window.yumon.weightBytes / 1e6).toFixed(1)} MB of weights on ${b.name} · ` +
    `${(yumon.model.numParameters() / 1e6).toFixed(1)}M params · ${c.n_layers} layers, ${c.embed_dim} wide, ${c.attn_heads} heads, ` +
    `vocab ${c.vocab_size}, context ${c.max_seq_len}` +
    `${c.ngram ? ` · N-Grammer ${c.ngram.num_clusters}x${c.ngram.heads}` : ""}${c.jl_ffn_dim ? ` · JL ffn ${c.jl_ffn_dim}` : ""}` +
    `${c.gated_attention && c.gated_attention !== "none" ? ` · ${c.gated_attention} gates` : ""}`;
  setStatus("ready", `loaded in ${(ms / 1000).toFixed(1)} s`);
  loadedKey = `${backendSel.value}:${variant}`;
  send.disabled = false;
  loadBtn.disabled = false;
  void describeSelection();
}

function addTurn(who: "human" | "yumon", text: string): HTMLLIElement {
  const li = document.createElement("li");
  li.className = who;
  const name = document.createElement("span");
  name.className = "who";
  name.textContent = who === "human" ? "Human" : "Yumon";
  const body = document.createElement("span");
  body.className = "text";
  body.textContent = text;
  li.append(name, body);
  $("transcript").append(li);
  return li;
}

async function showCandidates(m: Yumon, ids: number[], temperature: number): Promise<void> {
  const logits = await hf.scope(() => hf.noGrad(() => m.model.logits(hf.tensor(Float32Array.from(ids), [1, ids.length]), { lastOnly: true })).data());
  const list = $("candidates");
  list.replaceChildren();
  for (const { id, p } of topK(logits, 10, temperature > 0 ? temperature : 1)) {
    const li = document.createElement("li");
    const tok = document.createElement("span");
    tok.className = "tok";
    tok.textContent = JSON.stringify(m.tokenizer.decode([id], { skipSpecialTokens: false }));
    const bar = document.createElement("span");
    bar.className = "bar";
    bar.style.width = `${Math.max(1, p * 100)}%`;
    const pct = document.createElement("span");
    pct.className = "p";
    pct.textContent = `${(p * 100).toFixed(1)}%`;
    li.append(tok, bar, pct);
    list.append(li);
  }
}

async function ask(prompt: string): Promise<void> {
  const m = yumon;
  if (!m || !prompt.trim()) return;
  const send = $<HTMLButtonElement>("send");
  send.disabled = true;
  const temperature = Number($<HTMLInputElement>("temperature").value);
  const topk = Number($<HTMLInputElement>("topk").value);
  const maxTokens = Number($<HTMLInputElement>("max-tokens").value);
  const kvCache = $<HTMLInputElement>("kv-cache").checked;
  addTurn("human", prompt);
  const li = addTurn("yumon", "");
  const body = li.querySelector(".text")!;
  setStatus("running", "thinking...");
  try {
    const ids = promptIds(m.tokenizer, prompt);
    await showCandidates(m, ids, temperature);
    const out = await generate(m, ids, { maxTokens, temperature, topK: topk, rng, kvCache, onToken: (_ids, text) => (body.textContent = text) });
    body.textContent = out.text;
    // The first step runs the whole prompt (the prefill), so it is left out of the rate.
    const steps = out.stepTimes.length > 1 ? out.stepTimes.slice(1) : out.stepTimes;
    const msPerToken = (steps.reduce((a, b) => a + b, 0) / Math.max(1, steps.length)) * 1000;
    const meta = document.createElement("span");
    meta.className = "meta";
    meta.textContent = `${out.ids.length} tokens · ${msPerToken.toFixed(1)} ms/token${kvCache ? "" : " (no KV cache)"} · ${temperature > 0 ? `temperature ${temperature}, top-${topk}` : "greedy"}`;
    li.append(meta);
    window.yumon.turns.push({ prompt, reply: out.text, ids: out.ids, msPerToken, kvCache });
    setStatus("done", `${out.ids.length} tokens at ${msPerToken.toFixed(1)} ms/token`);
  } catch (e) {
    window.yumon.error = String(e);
    setStatus("error", String(e));
    throw e;
  } finally {
    send.disabled = false;
  }
}

function fail(e: unknown): void {
  window.yumon.error = String(e);
  setStatus("error", String(e));
  loadBtn.disabled = false;
}

let firstLoad = true;
loadBtn.addEventListener("click", async () => {
  try {
    await load();
  } catch (e) {
    fail(e);
    throw e;
  }
  if (!firstLoad) return;
  firstLoad = false;
  for (const p of params.getAll("prompt")) {
    // Each prompt restarts the seeded stream, so a sampled reply is reproducible on its own.
    if (params.has("seed")) rng = new hf.Rng(Number(params.get("seed")));
    await ask(p);
  }
});
backendSel.addEventListener("change", () => void describeSelection());
variantSel.addEventListener("change", () => void describeSelection());
$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = $<HTMLInputElement>("prompt");
  const text = input.value;
  input.value = "";
  void ask(text);
});

setStatus("idle", "not loaded");
void describeSelection();
