import * as hf from "../../src/index.ts";
import { type Memory, TURN_STOPS, type Variant, type Yumon, chatPromptIds, cleanReply, decodeText, fetchConfig, generate, loadYumon, topK, weightBytes, weightsFile } from "./model.ts";

// Nothing is fetched until Load model is clicked. URL params drive the BDD tests:
// ?backend=webgpu&quant=int4&kv=0&memory=0&model=/models/yumon-pytorch-cp1/&prompt=How%20do%20plants%20grow%3F&temperature=0&seed=1
// (prompts run once the first load finishes; memory=0 sends each prompt on its own).
const params = new URLSearchParams(location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export interface Turn {
  prompt: string;
  /** The reply as shown, after cleanReply. */
  reply: string;
  /** The decoded generation before cleanup. */
  raw: string;
  ids: number[];
  msPerToken: number;
  kvCache: boolean;
  /** Earlier exchanges that went into the prompt. */
  memories: number;
  /** The full prompt sent (decoded, without BOS). */
  promptText: string;
  error?: string;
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
$<HTMLInputElement>("memory").checked = params.get("memory") !== "0";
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
const clearBtn = $<HTMLButtonElement>("clear");
/** Complete exchanges of this conversation (failed turns are left out), oldest first. */
let memories: Memory[] = [];
let busy = false;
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
  try {
    const file = weightsFile(variant, (await fetchConfig(modelUrl)).weights);
    loadBtn.title = modelUrl + file;
    const res = await fetch(modelUrl + file, { method: "HEAD" });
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
  const file = weightsFile(variant, (await fetchConfig(modelUrl)).weights);
  setStatus("loading", `loading ${modelUrl}${file}...`);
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
    `${modelUrl}${file} · ${(yumon.fileBytes / 1e6).toFixed(1)} MB file, ${(window.yumon.weightBytes / 1e6).toFixed(1)} MB of weights on ${b.name} · ` +
    `${(yumon.model.numParameters() / 1e6).toFixed(1)}M params · ${c.n_layers} layers, ${c.embed_dim} wide, ${c.attn_heads} heads, ` +
    `vocab ${c.vocab_size}, context ${c.max_seq_len}` +
    `${c.ngram ? ` · N-Grammer ${c.ngram.num_clusters}x${c.ngram.heads}` : ""}${c.jl_ffn_dim ? ` · JL ffn ${c.jl_ffn_dim}` : ""}` +
    `${c.gated_attention && c.gated_attention !== "none" ? ` · ${c.gated_attention} gates` : ""}` +
    `${c.engram ? ` · Engram @${c.engram.layers.join(",")}` : ""}${c.loop ? ` · core ${c.loop.core.join("-")} x${c.loop.passes}` : ""}`;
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
  name.textContent = who === "human" ? "You" : "Yumon";
  const body = document.createElement("span");
  body.className = "text";
  body.textContent = text;
  li.append(name, body);
  $("transcript").append(li);
  return li;
}

async function showCandidates(m: Yumon, ids: number[], temperature: number): Promise<void> {
  const logits = await hf.scope(() => hf.noGrad(() => m.model.logitsFor(ids, { lastOnly: true })).data());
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

function addMeta(li: HTMLElement, text: string): void {
  const meta = document.createElement("span");
  meta.className = "meta";
  meta.textContent = text;
  li.append(meta);
}

function setBusy(on: boolean): void {
  busy = on;
  $<HTMLButtonElement>("send").disabled = on || !yumon;
  loadBtn.disabled = on;
  clearBtn.disabled = on;
}

async function ask(prompt: string): Promise<void> {
  const m = yumon;
  if (!m || busy || !prompt.trim()) return;
  setBusy(true);
  const temperature = Number($<HTMLInputElement>("temperature").value);
  const topk = Number($<HTMLInputElement>("topk").value);
  const maxTokens = Number($<HTMLInputElement>("max-tokens").value);
  const kvCache = $<HTMLInputElement>("kv-cache").checked;
  const remember = $<HTMLInputElement>("memory").checked;
  const human = addTurn("human", prompt.trim());
  const li = addTurn("yumon", "");
  const body = li.querySelector(".text")!;
  setStatus("running", "Yumon is thinking...");
  const turn: Turn = { prompt, reply: "", raw: "", ids: [], msPerToken: 0, kvCache, memories: 0, promptText: "" };
  try {
    const chat = chatPromptIds(m.tokenizer, prompt, remember ? memories : [], m.config.max_seq_len);
    turn.memories = chat.memories;
    turn.promptText = decodeText(m.tokenizer, chat.ids);
    if (chat.message !== prompt.trim()) {
      human.querySelector(".text")!.textContent = chat.message;
      addMeta(human, `shortened to fit the ${m.config.max_seq_len}-token context`);
    }
    await showCandidates(m, chat.ids, temperature);
    const out = await generate(m, chat.ids, {
      maxTokens,
      temperature,
      topK: topk,
      rng,
      kvCache,
      stop: TURN_STOPS,
      onToken: (_ids, text) => (body.textContent = cleanReply(text)),
    });
    turn.raw = out.text;
    turn.ids = out.ids;
    turn.reply = cleanReply(out.text);
    // The first step runs the whole prompt (the prefill), so it is left out of the rate.
    const steps = out.stepTimes.length > 1 ? out.stepTimes.slice(1) : out.stepTimes;
    turn.msPerToken = (steps.reduce((a, b) => a + b, 0) / Math.max(1, steps.length)) * 1000;
    if (!turn.reply) throw new Error("Yumon returned an empty reply");
    body.textContent = turn.reply;
    memories.push({ human: chat.message, yumon: turn.reply });
    addMeta(
      li,
      `${out.ids.length} tokens · ${turn.msPerToken.toFixed(1)} ms/token${kvCache ? "" : " (no KV cache)"} · ` +
        `${temperature > 0 ? `temperature ${temperature}, top-${topk}` : "greedy"} · ` +
        (remember ? `remembered ${chat.memories} of ${memories.length - 1} earlier turns` : "memory off"),
    );
    setStatus("done", `${out.ids.length} tokens at ${turn.msPerToken.toFixed(1)} ms/token`);
  } catch (e) {
    turn.error = e instanceof Error ? e.message : String(e);
    li.className = "error";
    li.querySelector(".who")!.textContent = "Error";
    body.textContent = `Could not reply: ${turn.error}`;
    setStatus("error", "Try sending your message again.");
  } finally {
    window.yumon.turns.push(turn);
    setBusy(false);
  }
}

function clearChat(): void {
  if (busy) return;
  memories = [];
  $("transcript").replaceChildren();
  $("candidates").replaceChildren();
  setStatus(yumon ? "ready" : "idle", yumon ? "Say hello to Yumon." : "not loaded");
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
clearBtn.addEventListener("click", clearChat);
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
