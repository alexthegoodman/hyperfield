# Hyperfield

A lightweight machine learning library for TypeScript: PyTorch-style API, WebGPU first,
training and inference, with progress bars, charts and network views built in. Part of
Hypercube (Hyperbook, a JS notebook for eLearning, comes later).

Status: milestone 1. MLPs train end to end on WebGPU and on a CPU reference backend, and the
two agree step for step. Not published to npm yet. MIT licensed.

```ts
import * as hf from "hyperfield";
import { type ProgressBar, progress } from "hyperfield/viz";

await hf.init(); // WebGPU if the browser has it, else CPU
const { nn, optim, data } = hf;

const train = await data.mnist({ baseUrl: "/data/mnist/" });
const model = new nn.Sequential(new nn.Linear(784, 128), new nn.ReLU(), new nn.Linear(128, 10));
const opt = new optim.Adam(model.parameters(), { lr: 1e-3 });
const loader = new data.DataLoader(train, { batchSize: 64, shuffle: true });
const bar = progress(loader, { element: document.querySelector<ProgressBar>("hf-progress")! });

for await (const { x, y } of bar) {
  // Everything created in the scope is freed when it ends; batches free themselves.
  bar.postfix.loss = await hf.scope(async () => {
    opt.zeroGrad();
    const loss = nn.F.crossEntropy(model.call(x), y);
    loss.backward();
    opt.step();
    return loss.item();
  });
}
```

Awaiting the loss every step makes the CPU wait for the GPU. The MNIST demo
(`examples/demos.ts`) queues each step's read and only awaits the previous one, so the next
step is always queued.

## Numbers

From `npm run test:bdd` (the MNIST scenarios in `tests/features/playground.feature`): 784-128-10
ReLU MLP, Adam 1e-3, batch 64, unnormalized pixels in [0, 1]. Windows 11, Chrome 157,
i5-12500, Intel UHD Graphics 770 (integrated).

| backend | epochs | train time | steps/s | test accuracy |
| --- | --- | --- | --- | --- |
| webgpu | 1 | 3.0 s | 313 | 94.41% |
| cpu | 1 | 47.7 s | 19.6 | 94.41% |
| webgpu | 3 | 9.3 s | 301 | 96.89% |

Both backends classify the same 9441 test digits correctly after one epoch, and their final
losses match to six significant figures. Bundle size: `dist/index.js` + its shared chunk is
about 50 kB minified (16 kB gzip), and `dist/viz.js` is 20 kB (7 kB gzip).

## Memory without `free()`

GPU memory is invisible to the garbage collector, so Hyperfield gives you three layers:

- `hf.scope(fn)` frees every tensor created inside `fn` except the ones it returns (also
  nested in arrays/objects). Async functions are fine; don't run two async scopes concurrently.
- `using t = hf.ones([3])` frees at block end (`Symbol.dispose`).
- A `FinalizationRegistry` releases anything that slips through, eventually.

Parameters, gradients and optimizer state are exempt from scopes (`hf.keep`). `DataLoader`
frees each batch when the loop advances. Using a disposed tensor throws with its name and shape.

## API reference

**Setup** `hf.init({ backend: "auto" | "webgpu" | "cpu" })`, `hf.useBackend(name)`,
`hf.getBackend().stats()`, `hf.sync()`, `hf.manualSeed(n)`.

**Creation** `tensor(nested | typedArray, shape?, { requiresGrad })`, `zeros`, `ones`, `full`,
`zerosLike`, `arange`, `randn`, `rand`, `uniform`, `new hf.Rng(seed)`.

**Tensor** (all differentiable unless noted)
- elementwise: `add sub mul div` (tensor or number, broadcasting), `neg exp log sqrt relu sigmoid
  tanh abs square reciprocal pow(n) maximum minimum`; `eq gt ge lt sign` (not differentiable)
- reductions: `sum(dim?, keepdim?)`, `mean`, `max`, `argmax(dim)` (not differentiable)
- shape: `reshape/view` (free), `flatten`, `squeeze`, `unsqueeze`, `permute`, `transpose`, `.T`,
  `expand`, `clone`, `detach`, `oneHot(classes)`
- linear algebra: `matmul` (PyTorch semantics, batched), `hf.linear(x, w, b)`
- autograd: `backward(grad?, { retainGraph })`, `.grad`, `requiresGrad_()`, `hf.noGrad(fn)`
- reading: `await data()`, `await item()`, `await array()`, `dataSync()` (CPU only)
- lifetime: `dispose()`, `[Symbol.dispose]`, `.disposed`, `assign_(src)`

**nn** `Module` (params found from fields, `call`, `onForward` hooks, `parameters`,
`namedParameters`, `stateDict`/`loadStateDict`, `train`/`eval`), `Parameter`, `Linear`, `ReLU`,
`Sigmoid`, `Tanh`, `Identity`, `Flatten`, `Sequential`.
`nn.F`: `relu sigmoid tanh softmax logSoftmax mseLoss crossEntropy` (labels or soft targets),
`binaryCrossEntropy`, `accuracy`, `linear`.

**optim** `SGD({ lr, momentum, weightDecay })`, `Adam({ lr, betas, eps, weightDecay, decoupled })`,
`zeroGrad()`, `step()`, `dispose()`.

**data** `TensorDataset({ x: { data, shape }, ... })` (`gather`, `slice`, `split`),
`DataLoader(ds, { batchSize, shuffle, seed, dropLast, autoDispose })`, `datasets`: `xor()`,
`mnist({ baseUrl, split })`, `parseIdx(bytes)`, `fetchBytes(url)` (gunzips if needed).

**Metrics** `new hf.Metrics()`: `log({ loss }, step?)`, `subscribe`, `get`, `last`,
`smoothed`, `toCSV`, `toJSON`.

**Widgets** (`hyperfield/viz`, plain Web Components, no framework)
- `<hf-line-chart>`: `.metrics`, `.series`, `smoothing`, `log-scale`, or `setData(...)`
- `<hf-progress>`: `update(value, postfix)`; `progress(iterable, { element })` wraps a loop
  like tqdm (prints to the console without an element)
- `<hf-network>`: `.model`, `await refresh(sample?)`, weights as edges, activations as nodes
- `<hf-heatmap>`: `setMatrix` / `await setTensor(t, { tile: [28, 28], colorMap })`
- `dashboard(container, { metrics, charts, model })` lays them out together

Theme the widgets with CSS custom properties: `--hf-fg`, `--hf-muted`, `--hf-grid`,
`--hf-accent`, `--hf-series-0..7`.

## Development

```sh
npm install
npm run fetch:mnist   # ~11 MB into public/data/mnist (gitignored)
npm run dev           # playground at http://localhost:5173
npm run build:lib     # dist/ (ES modules + .d.ts)
npm test              # CPU unit tests + finite-difference gradient checks (Node)
npm run test:gpu      # WebGPU vs CPU parity for every op, in headless Chrome
npm run test:bdd      # playground BDD: trains XOR + MNIST, screenshots to tests/output/
```

Layout: `src/tensor.ts` (tensor + autograd), `src/engine.ts` (scopes, grad mode),
`src/backend/` (CPU reference, WebGPU + WGSL kernels), `src/nn`, `src/optim.ts`, `src/data`,
`src/viz`, `examples/` (playground), `tests/unit`, `tests/gpu`, `tests/features`.

Backends implement a small kernel contract (`src/backend/types.ts`): unary, broadcast binary,
strided copy, reduce, batched matmul, one-hot, fill. Broadcasting, transposes and dim
collapsing happen in the tensor layer, so kernels stay shape-agnostic.

## Known limits

- f32 only. No Conv, Dropout, BatchNorm, embeddings or attention yet.
- One kernel launch per op, no fusion. An Adam step is 13 dispatches per parameter.
- Matmul is a plain 16x16 shared-memory tile.
- WebGPU runs in the browser only. Node gets the CPU backend.
