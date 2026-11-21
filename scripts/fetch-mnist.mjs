// Downloads the four MNIST IDX files (gzipped, ~11 MB) into public/data/mnist/.
// Usage: npm run fetch:mnist
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"];
const FILES = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"];
const out = join(import.meta.dirname, "..", "public", "data", "mnist");
mkdirSync(out, { recursive: true });

for (const file of FILES) {
  const dest = join(out, file);
  if (existsSync(dest)) {
    console.log(`have ${file}`);
    continue;
  }
  let done = false;
  for (const mirror of MIRRORS) {
    try {
      const res = await fetch(mirror + file);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const bytes = new Uint8Array(await res.arrayBuffer());
      writeFileSync(dest, bytes);
      console.log(`got ${file} (${(bytes.length / 1e6).toFixed(1)} MB) from ${mirror}`);
      done = true;
      break;
    } catch (e) {
      console.warn(`${mirror}${file}: ${e.message}`);
    }
  }
  if (!done) {
    console.error(`Could not download ${file}`);
    process.exit(1);
  }
}
