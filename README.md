# Hyperfield

A lightweight machine learning library for TypeScript: PyTorch-style API, WebGPU first,
training and inference, with progress bars, charts and network views built in. Part of
Hypercube (Hyperbook, a JS notebook for eLearning, comes later).

Status: 0.2.0, on npm as `hyperfield`. MLPs train end to end on WebGPU and on a CPU reference
backend, and the two agree step for step; PyTorch checkpoints, int8 / int4 weights, a KV cache
and Engram layers on top. MIT licensed.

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
about 102 kB minified (31 kB gzip) as of 0.2.0, and `dist/viz.js` is 20 kB (7 kB gzip).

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

| backend | max abs logit error | argmax agrees | greedy replies | ms/token, KV cache | without |
| --- | --- | --- | --- | --- | --- |
| webgpu | 2.5e-5 | 48/48 positions | 3/3 identical (up to 40 tokens) | 16-19 | 21-28 |
| cpu | 1.3e-5 | 48/48 positions | identical | 21-32 | 240-390 |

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

The chat page downloads nothing until **Load model** is clicked (int8 by default, the button
shows the file size from a HEAD request); the compare page waits for its button too.

Chat follows Yumon Portal (`yumon-pet/src/bin/yumon_portal.rs`): earlier exchanges go into each
prompt as `Human: ..\nYumon: ..\n`, newest first until the 256-token context minus a 64-token
reply reserve is full (`chatPromptIds`); a message too long on its own is shortened. Replies stop
at the next `\nhuman:` and are cleaned like the Portal's `parse_chat_response_loose`
(`cleanReply`); failed or empty replies show as error bubbles and are not remembered. **Clear
chat** forgets the conversation; **remember the conversation** (or `?memory=0`) turns memory off,
which the PyTorch parity tests use. Memory lasts for the page session only.

### KV cache

`generate` prefills the prompt once and then runs only the newest token, attending over the
keys / values cached from earlier steps (`hf.nn.KVCache`, appended with `hf.cat`). The model
takes the cache as a forward option and offsets RoPE positions and the causal mask by its
length; the N-Grammer layer also carries the last position's cluster ids, since its bigrams
look one token back. Cached logits equal the full forward exactly (max diff 0 on both
backends, for single steps and for multi-token chunks after the cache), and greedy replies
are unchanged.

```ts
using cache = new hf.nn.KVCache();
let logits = model.logits(promptIds, { cache, lastOnly: true }); // prefill
logits = model.logits(nextId, { cache }); // [1, 1] -> one position of work
```

On the CPU backend this is the whole win (about 250 -> 22 ms/token). On WebGPU (UHD 770) a step
drops only from 21-22 to 14-16 ms: a cached step still issues ~524 kernel launches, and at about
30 us each the launches, not the math, are now the cost (a step and a 20-token prefill take the
same time). Fewer launches through kernel fusion is the next lever. The **KV cache** checkbox on
the chat page (or `?kv=0`) turns it off for comparison.

### int8 / int4

`npm run quantize:yumon` writes `model-int8.safetensors` and `model-int4.safetensors` next to
`model.pt`: weight-only, symmetric, one f16 scale per 32 values (16 for the 16-wide N-Grammer
rows), the largest value of each group mapped exactly to -128 / -8 (like llama.cpp's Q8_0 /
Q4_0). Every Linear and Embedding weight is quantized (99.3% of the values); norms, centroids
and the JL maps stay f32. The weights stay packed on the GPU and are dequantized inside the
matmul and embedding-gather kernels.

```ts
const q = hf.quant.quantizeStateDict(hf.io.loadTorch(bytes), { bits: 4 }); // on the host
model.loadStateDict(q); // Linear -> QLinear, Embedding -> QEmbedding
await hf.quant.quantize_(model, { bits: 8 }); // or convert a loaded model in place
```

`/examples/yumon/compare.html` loads all three and runs the same prompts, then scores the 110
samples `train_dec.py` holds out of its training cache (7141 supervised tokens). WebGPU, same
machine; ms/token is the greedy average over its six prompts with all three models loaded (KV
cache on; it moves by 1-2 ms between runs):

| weights | file | on the GPU | held-out loss | perplexity | top-1 | argmax = f32 | KL from f32 | ms/token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f32 | 109.4 MB | 109.3 MB | 2.8264 | 16.88 | 48.8% | - | - | 16.5 |
| int8 | 30.7 MB | 33.4 MB | 2.8261 | 16.88 | 48.8% | 99.3% | 0.0003 | 14.4 |
| int4 | 17.1 MB | 19.9 MB | 2.8390 | 17.10 | 48.5% | 92.5% | 0.0198 | 14.1 |

The reference script dequantizes the same files in PyTorch: the quantized kernels match it as
closely as f32 does (max logit error 2.6e-5 on WebGPU, 2.0e-5 on CPU, every greedy reply
identical), and the held-out scores above agree with PyTorch's to 5 decimals. Speed barely
moves because generation is bound by the per-op dispatches, not by weight reads. On the device the scales are f32, so it holds a bit more than the file.

Setup on top of the f32 steps (eval.json needs yumon-pet's training cache):

```sh
npm run quantize:yumon
../yumon-pet/python-train/.venv/Scripts/python -I scripts/yumon_reference.py \
  --python-train ../yumon-pet/python-train --checkpoint public/models/yumon-pytorch-cp1 \
  --eval-cache ../yumon-pet/training-cache/massive-2/pretrain/samples.bin
```

## Engram layers

`hf.nn.Engram` is DeepSeek's Engram module ([Cheng et al., 2026](https://arxiv.org/abs/2601.07372),
[deepseek-ai/Engram](https://github.com/deepseek-ai/Engram)): hashed 2..N-gram embeddings of the
surface tokens, a per-stream gate from the hidden state, and a short dilated causal conv.
Parameter names follow the demo's `engram_demo_v1.py` (`multi_head_embedding.embedding.weight`,
`key_projs.0.weight`, `short_conv.conv.weight`, ...), so its state dicts load unchanged.

```ts
const { lookup, size } = hf.text.compressVocab(tokenizer); // NFKC/lowercase/... merges
const engram = new hf.nn.Engram({
  layerId: 1, layerIds: [1, 15], hiddenSize: 1024, hcMult: 4, // hcMult 1 = plain [b, s, d] residual
  maxNgram: 3, headsPerNgram: 8, embedPerNgram: 512, tableSizes: [size * 5, size * 5],
  vocabSize: size, lookup, padId: lookup[padTokenId],
});
h = engram.call({ hidden: h, ids }).add(h); // ids: raw token ids [b, s] on the host
```

Hashing runs on the host (`nn.NgramHash`, exact int64 via BigInt, about 1 ms for 8 x 256 tokens):
the row ids depend only on the tokens, which is what lets the paper prefetch tables from host
memory. The demo draws its multipliers with numpy's generator; Hyperfield's own `Rng` gives
different ones, so pass `multipliers` to match a trained model. The conv starts at zero
(`convInit: "zeros"`, as the paper; the demo keeps PyTorch's Conv1d init, `"uniform"`). With a
`KVCache` the layer carries its last `maxNgram - 1` token ids and conv inputs between steps.

Checked against PyTorch 2.14.1 on the demo's classes (`scripts/engram_reference.py`, fixture in
`tests/fixtures/`; two layers, 2 hyper-connection streams): hash ids identical, max output error
4.8e-7, max gradient error 2.6e-6 (CPU backend). `compressVocab` matches the demo's
CompressedTokenizer id for id: DeepSeek-V3's tokenizer goes from 128,815 to 98,627 ids (23.44%;
the paper reports 23.43%), Yumon's 8,192 to 7,268 (11.3%, it is already lowercased).

WebGPU, UHD 770, Chrome 157 (`tests/gpu/engram.test.ts`), one layer at width 256 with orders 2-3,
8 heads each, 40,960 rows per head (10.6M parameters, 10.5M of them table), batch 8 x 256:

| | median |
| --- | --- |
| forward | 24-27 ms |
| forward + backward + Adam | 120-124 ms |
| embedding backward, 2,048 rows into 40,960: one-hot matmul (0.1.0) | 439-481 ms |
| the same with scatter-add (0.2.0) | 4.0-4.9 ms |

The scatter-add uses a compare-exchange loop on the f32 bits (WGSL has no float atomics), so
on WebGPU a row that many lookups hit sums in a varying order.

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
  indices give zeros; the backward pass is a scatter-add)
- joining: `hf.cat(tensors, dim)`
- linear algebra: `matmul` (PyTorch semantics, batched), `hf.linear(x, w, b)`
- autograd: `backward(grad?, { retainGraph })`, `.grad`, `requiresGrad_()`, `hf.noGrad(fn)`
- reading: `await data()`, `await item()`, `await array()`, `dataSync()` (CPU only)
- lifetime: `dispose()`, `[Symbol.dispose]`, `.disposed`, `assign_(src)`

**nn** `Module` (params and buffers found from fields and arrays, `call`, `onForward` hooks,
`parameters`, `namedParameters`, `namedBuffers`, `namedQuantized`, `stateDict`/`loadStateDict`
(strict names and shapes; quantized entries swap Linear/Embedding for QLinear/QEmbedding),
`train`/`eval`), `Parameter`, `Buffer(t, { persistent })`, `Linear`, `Embedding`,
`RMSNorm(size, { eps })`, `ReLU`, `SiLU`, `Sigmoid`, `Tanh`, `Identity`, `Flatten`, `Sequential`,
`QLinear`, `QEmbedding`, `KVCache` (`append(layer, k, v)` -> full k / v, `length`, `get`/`set`
for other per-layer state, `getHost`/`setHost` for plain values, `dispose()`; inference only),
`Engram` (`call({ hidden, ids, cache })`, `rows`, `gates`), `NgramHash` (`hash`, `primes`,
`multipliers`), `MultiHeadEmbedding`, `ShortConv`, `CausalConv1d`.
`nn.F`: `relu sigmoid tanh silu softmax logSoftmax mseLoss crossEntropy` (labels or soft targets),
`binaryCrossEntropy`, `accuracy`, `linear` and `embedding` (f32 or quantized weights),
`scaledDotProductAttention(q, k, v, { isCausal, attnMask, scale })`,
`causalConv1d(x, weight, { dilation, history })` (depthwise; x [b, s, c], weight [c, 1, k]).

**quant** `quantize(data, [rows, cols], { bits: 8 | 4, groupSize })` / `dequantize(q)` on the
host, `QTensor.from(q)` (`dequantize()`, `data()`, `byteSize`, `dispose()`), `qlinear(x, w, b)`
(differentiable in x), `qembedding(ids, w)`, `quantizeStateDict(sd, { bits, groupSize, include })`,
`quantize_(model, opts)`, `fitsFormat`, `quantizedBytes`.

**io** `loadTorch(bytes, { prefix })` -> state dict from a `torch.save` zip (nested dicts
flattened to dotted keys; f32/f16/bf16/f64/int dtypes converted to f32), `fetchTorch(url)`,
`readTorch(bytes)` (the raw object tree), `readZip`. A small pickle reader, nothing is executed;
unknown classes come back as `PickleObject`s. `loadSafetensors(bytes)` / `fetchSafetensors(url)`
(any numeric dtype to f32, quantized weights listed in the `hyperfield.quant` metadata),
`saveSafetensors(sd, metadata)`, `readSafetensors`. Quantized weights are plain tensors in the
file: `I8` [rows, cols] or `U8` [rows, cols / 2] (int4, low nibble first) plus `<name>.scales` (`F16`).

**text** `Tokenizer.fromJSON(json)` / `fromUrl(url)`: Hugging Face `tokenizer.json`, BPE models
with ByteLevel/Whitespace/Split pre-tokenizers, NFC/NFD/NFKC/NFKD/Lowercase/Strip normalizers, added
tokens, TemplateProcessing. `encode(text, { addSpecialTokens })`, `decode(ids, { skipSpecialTokens })`
(both default true, as in Python), `tokenOf(id)`, `tokenToId`, `vocabSize`.
`compressVocab(tok)` -> `{ lookup, size, keys }` and `engramNormalize(text)`: Engram's tokenizer
compression (the demo's normalizer).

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
npm run test:bdd      # BDD: playground (XOR, MNIST) and Yumon pages, screenshots to tests/output/
npm run quantize:yumon # int8 / int4 safetensors of the linked Yumon checkpoint
```

Layout: `src/tensor.ts` (tensor + autograd), `src/engine.ts` (scopes, grad mode),
`src/backend/` (CPU reference, WebGPU + WGSL kernels), `src/nn`, `src/optim.ts`, `src/data`,
`src/io` (torch + safetensors checkpoints), `src/quant`, `src/text` (tokenizers), `src/viz`, `examples/` (playground,
`examples/yumon`), `tests/unit`, `tests/gpu`, `tests/features`. The Yumon tests skip when
`public/models/yumon-pytorch-cp1` is missing.

Backends implement a small kernel contract (`src/backend/types.ts`): unary, broadcast binary,
strided copy, reduce, batched matmul, one-hot, gather, scatter-add, concat, fill, and the quantized gather and matmul. Broadcasting, transposes and dim
collapsing happen in the tensor layer, so kernels stay shape-agnostic.

## Known limits

- f32 activations only; weights can be int8 / int4 (weight-only, round-to-nearest, no
  calibration, not trainable). No general Conv (only the depthwise causal one), Dropout or BatchNorm yet. Attention is plain ops.
- Modules initialize their weights before `loadStateDict` replaces them, which is wasted work
  when loading a checkpoint (Yumon: 1.7 s to build and load on the CPU backend).
- One kernel launch per op, no fusion. An Adam step is 13 dispatches per parameter; a cached
  Yumon decode step is ~524, which is what bounds its speed on WebGPU.
- The KV cache grows by concatenation (a copy of the cache per layer per step) rather than
  writing into a preallocated buffer; cheap at a 256-token context.
- Matmul is a plain 16x16 shared-memory tile.
- WebGPU runs in the browser only. Node gets the CPU backend.
