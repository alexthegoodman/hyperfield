import * as hf from "../src/index.ts";
import type { Heatmap, LineChart, NetworkView, ProgressBar } from "../src/viz/index.ts";
import { progress } from "../src/viz/index.ts";

const { nn, optim, data } = hf;
const { F } = nn;

export interface XorResult {
  finalLoss: number;
  predictions: number[];
  steps: number;
  ms: number;
}

/** XOR with a 2-8-1 tanh MLP. Draws the loss, the network and the decision surface as it learns. */
export async function trainXor(ui: { chart: LineChart; network: NetworkView; boundary: Heatmap }, steps = 400): Promise<XorResult> {
  hf.manualSeed(1);
  const metrics = new hf.Metrics();
  ui.chart.metrics = metrics;
  ui.chart.series = ["loss"];

  const model = new nn.Sequential(new nn.Linear(2, 8), new nn.Tanh(), new nn.Linear(8, 1), new nn.Sigmoid());
  ui.network.model = model;
  const opt = new optim.Adam(model.parameters(), { lr: 0.05 });
  const [batch] = [...new data.DataLoader(data.xor(), { batchSize: 4, autoDispose: false })];

  // A grid over [-0.25, 1.25]^2 for the decision surface.
  const G = 48;
  const grid = hf.tensor(
    Float32Array.from({ length: G * G * 2 }, (_, i) => -0.25 + (1.5 * (i % 2 === 0 ? Math.floor(i / 2) % G : Math.floor(i / 2 / G))) / (G - 1)),
    [G * G, 2],
  );
  const drawSurface = async () => {
    const probs = await hf.scope(() => hf.noGrad(() => model.call(grid)).data());
    // Flip rows so y grows upward.
    const flipped = new Float32Array(G * G);
    for (let y = 0; y < G; y++) flipped.set(probs.subarray((G - 1 - y) * G, (G - y) * G), y * G);
    ui.boundary.setMatrix(flipped, G, G, { colorMap: "sequential" });
  };

  // Node fill in the network view shows the activations for the input (1, 0).
  using probe = hf.tensor([1, 0]);
  const t0 = performance.now();
  let finalLoss = NaN;
  for (let step = 0; step < steps; step++) {
    finalLoss = await hf.scope(async () => {
      opt.zeroGrad();
      const loss = F.binaryCrossEntropy(model.call(batch.x), batch.y);
      loss.backward();
      opt.step();
      return loss.item();
    });
    metrics.log({ loss: finalLoss }, step);
    if (step % 40 === 0 || step === steps - 1) {
      await ui.network.refresh(probe);
      await drawSurface();
      await new Promise((r) => requestAnimationFrame(r));
    }
  }
  const ms = performance.now() - t0;
  const predictions = Array.from(await hf.scope(() => hf.noGrad(() => model.call(batch.x)).data()));
  await ui.network.refresh(probe);
  ui.chart.drawNow();
  grid.dispose();
  for (const t of Object.values(batch)) t.dispose();
  opt.dispose();
  // The model stays alive: the network view keeps a reference for redraws.
  return { finalLoss, predictions, steps, ms };
}

export interface MnistResult {
  epochs: number;
  trainSamples: number;
  steps: number;
  testAccuracy: number;
  finalLoss: number;
  trainMs: number;
  stepsPerSec: number;
}

export interface MnistUi {
  progress: ProgressBar;
  loss: LineChart;
  acc: LineChart;
  weights: Heatmap;
  network: NetworkView;
}

/** 784-128-10 ReLU MLP, Adam, batch 64. */
export async function trainMnist(ui: MnistUi, { epochs = 1, limit = 0, baseUrl = "/data/mnist/" } = {}): Promise<MnistResult> {
  hf.manualSeed(0);
  let train = await data.mnist({ baseUrl, split: "train" });
  const test = await data.mnist({ baseUrl, split: "test" });
  if (limit) train = train.slice(0, limit);

  const model = new nn.Sequential(new nn.Linear(784, 128), new nn.ReLU(), new nn.Linear(128, 10));
  const opt = new optim.Adam(model.parameters(), { lr: 1e-3 });
  const loader = new data.DataLoader(train, { batchSize: 64, shuffle: true, seed: 0 });
  const metrics = new hf.Metrics();
  ui.loss.metrics = metrics;
  ui.loss.series = ["loss"];
  ui.acc.metrics = metrics;
  ui.acc.series = ["train acc", "test acc"];
  ui.network.model = model;
  const first = model.at(0) as hf.nn.Linear;

  const evaluate = async () => {
    let correct = 0;
    for (const b of new data.DataLoader(test, { batchSize: 1000 })) {
      correct += await hf.scope(() => hf.noGrad(() => F.accuracy(model.call(b.x), b.y).mul(b.y.size)).item());
    }
    return correct / test.length;
  };

  let step = 0;
  let finalLoss = NaN;
  let trainMs = 0;
  for (let epoch = 0; epoch < epochs; epoch++) {
    const bar = progress(loader, { element: ui.progress, label: `epoch ${epoch + 1}/${epochs}` });
    const t0 = performance.now();
    // Reads lag one step behind so the GPU always has the next step queued.
    let pending: Promise<void> = Promise.resolve();
    for await (const batch of bar) {
      const s = step++;
      const [lossRead, accRead] = hf.scope(() => {
        opt.zeroGrad();
        const logits = model.call(batch.x);
        const loss = F.crossEntropy(logits, batch.y);
        loss.backward();
        opt.step();
        // Reads are queued now, so the tensors can be freed when the scope ends.
        return [loss.item(), s % 10 === 0 ? F.accuracy(logits, batch.y).item() : null] as const;
      });
      await pending;
      pending = Promise.all([lossRead, accRead]).then(([l, a]) => {
        finalLoss = l;
        metrics.log({ loss: l }, s);
        if (a !== null) metrics.log({ "train acc": a }, s);
        bar.postfix.loss = l;
      });
      if (s % 150 === 0) void ui.weights.setTensor(first.weight, { tile: [28, 28], maxTiles: 64 });
    }
    await pending;
    trainMs += performance.now() - t0;
    const acc = await evaluate();
    metrics.log({ "test acc": acc }, step);
    bar.postfix["test acc"] = acc;
    ui.progress.update(loader.length, bar.postfix);
  }
  await ui.weights.setTensor(first.weight, { tile: [28, 28], maxTiles: 64 });
  const sample = hf.tensor(test.gather([0]).x.data, [1, 784]);
  await ui.network.refresh(sample);
  sample.dispose();
  ui.loss.drawNow();
  ui.acc.drawNow();
  opt.dispose();
  const testAccuracy = metrics.last("test acc") ?? NaN;
  return { epochs, trainSamples: train.length, steps: step, testAccuracy, finalLoss, trainMs, stepsPerSec: (step / trainMs) * 1000 };
}
