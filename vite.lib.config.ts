import { defineConfig } from "vite";

// Library build: `hyperfield` (core) and `hyperfield/viz` (widgets) as ES modules.
export default defineConfig({
  publicDir: false,
  build: {
    outDir: "dist",
    sourcemap: true,
    target: "es2023",
    lib: {
      entry: { index: "src/index.ts", viz: "src/viz/index.ts" },
      formats: ["es"],
    },
  },
});
