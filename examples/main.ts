import * as hf from "../src/index.ts";
import type { Heatmap, LineChart, NetworkView, ProgressBar } from "../src/viz/index.ts";
import "../src/viz/index.ts";
import { type MnistResult, type XorResult, trainMnist, trainXor } from "./demos.ts";

// URL params drive the BDD tests: ?backend=webgpu&autorun=xor,mnist&epochs=1&limit=10000
const params = new URLSearchParams(location.search);
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

declare global {
  interface Window {
    hyperfield: { hf: typeof hf; backend?: string; xor?: XorResult; mnist?: MnistResult; error?: string };
  }
}
window.hyperfield = { hf };

const backendSel = $<HTMLSelectElement>("backend");
backendSel.value = params.get("backend") ?? "auto";

async function selectBackend(): Promise<void> {
  const b = await hf.init({ backend: backendSel.value as "auto" | "webgpu" | "cpu" });
  window.hyperfield.backend = b.name;
  const info = b instanceof hf.WebGpuBackend ? b.adapterInfo : null;
  $("adapter").textContent = info ? `${b.name} · ${[info.vendor, info.architecture, info.description].filter(Boolean).join(" ")}` : b.name;
}

function setStatus(id: string, status: string, text: string): void {
  const el = $(id);
  el.dataset.status = status;
  el.textContent = text;
}

async function runXor(): Promise<void> {
  const btn = $<HTMLButtonElement>("xor-run");
  btn.disabled = true;
  setStatus("xor-status", "running", "training...");
  try {
    const r = await trainXor({ chart: $<LineChart>("xor-loss"), network: $<NetworkView>("xor-net"), boundary: $<Heatmap>("xor-boundary") });
    window.hyperfield.xor = r;
    setStatus("xor-status", "done", `loss ${r.finalLoss.toFixed(4)} · predictions ${r.predictions.map((p) => p.toFixed(2)).join(", ")} · ${r.steps} steps in ${(r.ms / 1000).toFixed(2)} s`);
  } catch (e) {
    window.hyperfield.error = String(e);
    setStatus("xor-status", "error", String(e));
    throw e;
  } finally {
    btn.disabled = false;
  }
}

async function runMnist(): Promise<void> {
  const btn = $<HTMLButtonElement>("mnist-run");
  btn.disabled = true;
  setStatus("mnist-status", "running", "loading data...");
  try {
    const epochs = Number(params.get("epochs") ?? $<HTMLInputElement>("mnist-epochs").value);
    const r = await trainMnist(
      {
        progress: $<ProgressBar>("mnist-progress"),
        loss: $<LineChart>("mnist-loss"),
        acc: $<LineChart>("mnist-acc"),
        weights: $<Heatmap>("mnist-weights"),
        network: $<NetworkView>("mnist-net"),
      },
      { epochs, limit: Number(params.get("limit") ?? 0) },
    );
    window.hyperfield.mnist = r;
    setStatus(
      "mnist-status",
      "done",
      `test accuracy ${(r.testAccuracy * 100).toFixed(2)}% · ${r.steps} steps · ${r.stepsPerSec.toFixed(1)} steps/s`,
    );
  } catch (e) {
    window.hyperfield.error = String(e);
    setStatus("mnist-status", "error", String(e));
    throw e;
  } finally {
    btn.disabled = false;
  }
}

backendSel.addEventListener("change", () => void selectBackend());
$("xor-run").addEventListener("click", () => void runXor());
$("mnist-run").addEventListener("click", () => void runMnist());

await selectBackend();
for (const demo of (params.get("autorun") ?? "").split(",").filter(Boolean)) {
  if (demo === "xor") await runXor();
  if (demo === "mnist") await runMnist();
}
