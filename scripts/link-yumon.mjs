// Copies a Yumon PyTorch checkpoint (model.pt, config.json, tokenizer.json) into
// public/models/<name>/ so the dev server and tests can load it.
// Usage: npm run link:yumon [-- <checkpoint dir>]
import { copyFileSync, existsSync, mkdirSync, statSync } from "node:fs";
import { basename, join, resolve } from "node:path";

const root = join(import.meta.dirname, "..");
const src = resolve(process.argv[2] ?? join(root, "..", "yumon-pet", "checkpoints", "runpod", "yumon-pytorch-cp1"));
const out = join(root, "public", "models", basename(src));
mkdirSync(out, { recursive: true });

for (const file of ["model.pt", "config.json", "tokenizer.json"]) {
  const from = join(src, file);
  if (!existsSync(from)) {
    console.error(`missing ${from}`);
    process.exit(1);
  }
  const to = join(out, file);
  if (existsSync(to) && statSync(to).size === statSync(from).size && statSync(to).mtimeMs >= statSync(from).mtimeMs) {
    console.log(`have ${file}`);
    continue;
  }
  copyFileSync(from, to);
  console.log(`copied ${file} (${(statSync(to).size / 1e6).toFixed(1)} MB)`);
}
console.log(`-> ${out}`);
