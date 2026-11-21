// Writes int8 and int4 copies of a linked Yumon checkpoint as safetensors, next to model.pt:
// model-int8.safetensors and model-int4.safetensors. Imports the library's TypeScript
// directly (Node >= 23.6 strips the types).
// Usage: npm run quantize:yumon [-- <dir, default public/models/yumon-pytorch-cp1>]
import { readFileSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { saveSafetensors } from "../src/io/safetensors.ts";
import { loadTorch } from "../src/io/torch.ts";
import { isQuantized, quantizeStateDict } from "../src/quant/core.ts";

const dir = process.argv[2] ?? join(import.meta.dirname, "..", "public", "models", "yumon-pytorch-cp1");
const src = join(dir, "model.pt");
const state = loadTorch(readFileSync(src));
const total = Object.values(state).reduce((n, e) => n + e.data.length, 0);
console.log(`model.pt: ${Object.keys(state).length} tensors, ${total.toLocaleString()} values, ${(statSync(src).size / 1e6).toFixed(1)} MB`);

for (const bits of [8, 4]) {
  const t0 = performance.now();
  const q = quantizeStateDict(state, { bits });
  const ms = performance.now() - t0;
  const file = saveSafetensors(q, { source: "model.pt", quantization: `int${bits} symmetric, groups of 32 (16 for 16-wide rows), f16 scales` });
  const out = join(dir, `model-int${bits}.safetensors`);
  writeFileSync(out, file);
  const names = Object.entries(q).filter(([, e]) => isQuantized(e));
  const qValues = names.reduce((n, [, e]) => n + e.shape[0] * e.shape[1], 0);
  console.log(`int${bits}: ${names.length} weights (${((qValues / total) * 100).toFixed(1)}% of values) quantized in ${(ms / 1000).toFixed(1)} s -> ${out} (${(file.length / 1e6).toFixed(1)} MB)`);
}
