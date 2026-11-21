// The README quick start, kept here so `npm run typecheck` covers it.
import * as hf from "../src/index.ts";
import { type ProgressBar, progress } from "../src/viz/index.ts";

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
