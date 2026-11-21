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
about 70 kB minified (22 kB gzip), and `dist/viz.js` is 20 kB (7 kB gzip).

## PyTorch checkpoints: the Yumon decoder

`examples/yumon/` runs the Yumon decoder (yumon-pet `python-train/dec_model.py`, 27.2M params:
8 layers, 256 wide, tied 512-wide factorized embeddings, frozen JL map before each SwiGLU
MLP, an N-Grammer layer, elementwise attention gates, interleaved RoPE) straight from the
`model.pt` that `train_dec.py` saves, with its Hugging Face `tokenizer.json`.

```ts
const weights = await hf.io.fetchTorch("/models/yumon-pytorch-cp1/model.pt"); // no Python
const tokenizer = await hf.text.Tokenizer.fromUrl("/models/yumon-pytorch-cp1/tokenizer.json");
const model = new YumonDec(config).eval();
model.loadStateDict(weights); // strict: names and shapes match the PyTorch state dict
```

Checked against PyTorch 2.14.1 (CPU, fp32) by `scripts/yumon_reference.py`:

| backend | max abs logit error | argmax agrees | greedy replies | ms/token (no KV cache) |
| --- | --- | --- | --- | --- |
| webgpu | 2.5e-5 | 48/48 positions | 3/3 identical (up to 40 tokens) | 21-28 |
| cpu | 1.3e-5 | 48/48 positions | identical | 240-390 |

Same machine as above (i5-12500, UHD 770, Chrome 157). The reference logits are rounded to 5
decimals, so errors near 1e-5 are at its resolution. Loading takes about 2 s (fetch, parse,
upload). Tokenizer output matches `tokenizers` 0.23.3 on the test strings (unicode, emoji,
added tokens).

```sh
npm run link:yumon        # copies model.pt, config.json, tokenizer.json into public/models/
# reference.json for the tests, from the PyTorch model (yumon-pet's venv has torch + tokenizers)
../yumon-pet/python-train/.venv/Scripts/python -I scripts/yumon_reference.py \
  --python-train ../yumon-pet/python-train --checkpoint public/models/yumon-pytorch-cp1
npm run dev               # chat at http://localhost:5173/examples/yumon/
```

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
- elementwise: `add sub mul div` (tensor or number, broadcasting), `neg exp log sqrt rsqrt relu
  sigmoid tanh abs square reciprocal pow(n) maximum minimum`; `eq gt ge lt sign` (not differentiable)
- reductions: `sum(dim?, keepdim?)`, `mean`, `max`, `argmax(dim)` (not differentiable)
- shape: `reshape/view` (free), `flatten`, `squeeze`, `unsqueeze`, `permute`, `transpose`, `.T`,
  `expand`, `clone`, `detach`, `oneHot(classes)`, `indexSelect(dim, index)` (gather; out-of-range
  indices give zeros)
- linear algebra: `matmul` (PyTorch semantics, batched), `hf.linear(x, w, b)`
- autograd: `backward(grad?, { retainGraph })`, `.grad`, `requiresGrad_()`, `hf.noGrad(fn)`
- reading: `await data()`, `await item()`, `await array()`, `dataSync()` (CPU only)
- lifetime: `dispose()`, `[Symbol.dispose]`, `.disposed`, `assign_(src)`

**nn** `Module` (params and buffers found from fields and arrays, `call`, `onForward` hooks,
`parameters`, `namedParameters`, `namedBuffers`, `stateDict`/`loadStateDict` (strict names and
shapes), `train`/`eval`), `Parameter`, `Buffer(t, { persistent })`, `Linear`, `Embedding`,
`RMSNorm(size, { eps })`, `ReLU`, `SiLU`, `Sigmoid`, `Tanh`, `Identity`, `Flatten`, `Sequential`.
`nn.F`: `relu sigmoid tanh silu softmax logSoftmax mseLoss crossEntropy` (labels or soft targets),
`binaryCrossEntropy`, `accuracy`, `linear`, `embedding`,
`scaledDotProductAttention(q, k, v, { isCausal, attnMask, scale })`.

**io** `loadTorch(bytes, { prefix })` -> state dict from a `torch.save` zip (nested dicts
flattened to dotted keys; f32/f16/bf16/f64/int dtypes converted to f32), `fetchTorch(url)`,
`readTorch(bytes)` (the raw object tree), `readZip`. A small pickle reader, nothing is executed;
unknown classes come back as `PickleObject`s.

**text** `Tokenizer.fromJSON(json)` / `fromUrl(url)`: Hugging Face `tokenizer.json`, BPE models
with ByteLevel/Whitespace pre-tokenizers, NFC/NFD/NFKC/NFKD/Lowercase/Strip normalizers, added
tokens, TemplateProcessing. `encode(text, { addSpecialTokens })`, `decode(ids, { skipSpecialTokens })`
(both default true, as in Python), `tokenOf(id)`, `tokenToId`, `vocabSize`.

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
`src/io` (torch checkpoints), `src/text` (tokenizers), `src/viz`, `examples/` (playground,
`examples/yumon`), `tests/unit`, `tests/gpu`, `tests/features`. The Yumon tests skip when
`public/models/yumon-pytorch-cp1` is missing.

Backends implement a small kernel contract (`src/backend/types.ts`): unary, broadcast binary,
strided copy, reduce, batched matmul, one-hot, gather, fill. Broadcasting, transposes and dim
collapsing happen in the tensor layer, so kernels stay shape-agnostic.

## Known limits

- f32 only. No Conv, Dropout or BatchNorm yet. Attention is plain ops (no flash attention).
- No KV cache: `examples/yumon` recomputes the whole prefix for every generated token.
- Modules initialize their weights before `loadStateDict` replaces them, which is wasted work
  when loading a checkpoint (Yumon: 1.7 s to build and load on the CPU backend).
- One kernel launch per op, no fusion. An Adam step is 13 dispatches per parameter.
- Matmul is a plain 16x16 shared-memory tile.
- WebGPU runs in the browser only. Node gets the CPU backend.
