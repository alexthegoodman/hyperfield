// tsc keeps the `.ts` import specifiers in emitted .d.ts files; point them at `.js` so
// consumers resolve them without `allowImportingTsExtensions`.
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const root = join(import.meta.dirname, "..", "dist", "types");
for (const entry of readdirSync(root, { recursive: true })) {
  const file = join(root, String(entry));
  if (!file.endsWith(".d.ts")) continue;
  const src = readFileSync(file, "utf8");
  const out = src.replace(/(from\s+["']\.{1,2}\/[^"']+)\.ts(["'])/g, "$1.js$2").replace(/(import\(["']\.{1,2}\/[^"']+)\.ts(["']\))/g, "$1.js$2");
  if (out !== src) writeFileSync(file, out);
}
