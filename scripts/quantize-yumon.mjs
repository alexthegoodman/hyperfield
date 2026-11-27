// Writes int8 and int4 copies of a linked Yumon checkpoint as safetensors, next to its f32
// weights: model-int8.safetensors and model-int4.safetensors. The f32 file is config.json's
// `model.weights` (Burn exports: model.safetensors), else model.pt. Imports the library's
// TypeScript directly (Node >= 23.6 strips the types).
// Usage: npm run quantize:yumon [-- <dir, default public/models/yumon-pytorch-cp1>]
import { readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadSafetensors, saveSafetensors } from "../src/io/safetensors.ts";
import { loadTorch } from "../src/io/torch.ts";
import { isQuantized, quantizeStateDict } from "../src/quant/core.ts";

const dir = process.argv[2] ?? join(import.meta.dirname, "..", "public", "models", "yumon-pytorch-cp1");
const weights = JSON.parse(readFileSync(join(dir, "config.json"), "utf8")).model.weights ?? "model.pt";
const src = join(dir, weights);
const bytes = readFileSync(src);
const state = weights.endsWith(".pt") ? loadTorch(bytes) : loadSafetensors(bytes);
const total = Object.values(state).reduce((n, e) => n + e.data.length, 0);
console.log(`${weights}: ${Object.keys(state).length} tensors, ${total.toLocaleString()} values, ${(statSync(src).size / 1e6).toFixed(1)} MB`);

for (const bits of [8, 4]) {
  const t0 = performance.now();
  const q = quantizeStateDict(state, { bits });
  const ms = performance.now() - t0;
  const file = saveSafetensors(q, { source: weights, quantization: `int${bits} symmetric, groups of 32 (16 for 16-wide rows), f16 scales` });
  const out = join(dir, `model-int${bits}.safetensors`);
  writeFileSync(out, file);
  const names = Object.entries(q).filter(([, e]) => isQuantized(e));
  const qValues = names.reduce((n, [, e]) => n + e.shape[0] * e.shape[1], 0);
  console.log(`int${bits}: ${names.length} weights (${((qValues / total) * 100).toFixed(1)}% of values) quantized in ${(ms / 1000).toFixed(1)} s -> ${out} (${(file.length / 1e6).toFixed(1)} MB)`);
}
