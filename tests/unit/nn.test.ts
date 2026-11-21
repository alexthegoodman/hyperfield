import { beforeEach, describe, expect, it } from "vitest";
import * as hf from "../../src/index.ts";
import { close, vals } from "./helpers.ts";

const { nn, optim, data } = hf;

beforeEach(async () => {
  await hf.init({ backend: "cpu" });
  hf.manualSeed(0);
});

describe("modules", () => {
  it("discovers parameters from fields and arrays", () => {
    class Net extends nn.Module {
      body = new nn.Sequential(new nn.Linear(4, 3), new nn.ReLU(), new nn.Linear(3, 2, { bias: false }));
      scale = new nn.Parameter(hf.ones([1]));
      forward(x: hf.Tensor) {
        return this.body.call(x).mul(this.scale);
      }
    }
    const net = new Net();
    expect(net.namedParameters().map(([n]) => n)).toEqual(["scale", "body.layers.0.weight", "body.layers.0.bias", "body.layers.2.weight"]);
    expect(net.numParameters()).toBe(1 + 12 + 3 + 6);
    expect(net.call(hf.randn([5, 4])).shape).toEqual([5, 2]);
    expect(net.toString()).toContain("Linear(in=4, out=3, bias=true)");
  });

  it("state dicts round-trip", async () => {
    const a = new nn.Linear(3, 2);
    const b = new nn.Linear(3, 2);
    b.loadStateDict(await a.stateDict());
    expect(vals(b.weight)).toEqual(vals(a.weight));
    expect(() => b.loadStateDict({})).toThrow(/missing/);
  });

  it("forward hooks see activations", () => {
    const relu = new nn.ReLU();
    const model = new nn.Sequential(new nn.Linear(2, 3), relu);
    let seen: number[] = [];
    const off = relu.onForward((_m, _x, y) => (seen = [...y.shape]));
    model.call(hf.randn([4, 2]));
    expect(seen).toEqual([4, 3]);
    off();
  });

  it("Linear init stays within PyTorch bounds", () => {
    const l = new nn.Linear(16, 4);
    expect(vals(l.weight).every((v) => Math.abs(v) <= 0.25)).toBe(true);
  });
});

describe("optimizers", () => {
  it("SGD with momentum matches the update rule", () => {
    const p = new nn.Parameter(hf.tensor([1, 2]));
    const opt = new optim.SGD([p], { lr: 0.1, momentum: 0.9 });
    for (let i = 0; i < 2; i++) {
      opt.zeroGrad();
      p.square().sum().backward(); // grad = 2p
      opt.step();
    }
    // step1: v=2p0=[2,4], p=[0.8,1.6]; step2: v=0.9*[2,4]+[1.6,3.2]=[3.4,6.8], p=[0.46,0.92]
    close(vals(p), [0.46, 0.92]);
  });

  it("Adam's first step moves each weight by about lr", () => {
    const p = new nn.Parameter(hf.tensor([1, -3, 0.5]));
    const opt = new optim.Adam([p], { lr: 0.01 });
    p.square().sum().backward();
    opt.step();
    close(vals(p), [0.99, -2.99, 0.49], 1e-5);
  });
});

describe("data", () => {
  it("batches, shuffles reproducibly and drops the tail", () => {
    const ds = new data.TensorDataset({
      x: data.hostArray(Array.from({ length: 20 }, (_, i) => i), [10, 2]),
      y: data.hostArray(Array.from({ length: 10 }, (_, i) => i), [10]),
    });
    const plain = [...new data.DataLoader(ds, { batchSize: 4, autoDispose: false })];
    expect(plain.length).toBe(3);
    expect(plain[2].x.shape).toEqual([2, 2]);
    expect(vals(plain[0].y)).toEqual([0, 1, 2, 3]);
    expect(new data.DataLoader(ds, { batchSize: 4, dropLast: true }).length).toBe(2);

    const order = (seed: number) => [...new data.DataLoader(ds, { batchSize: 10, shuffle: true, seed, autoDispose: false })].flatMap((b) => vals(b.y));
    expect(order(3)).toEqual(order(3));
    expect(order(3)).not.toEqual(order(4));
    const b = [...new data.DataLoader(ds, { batchSize: 10, shuffle: true, seed: 3, autoDispose: false })][0];
    const ys = vals(b.y);
    expect(vals(b.x)).toEqual(ys.flatMap((y) => [2 * y, 2 * y + 1]));
  });

  it("auto-disposes each batch when the loop advances or exits", () => {
    const ds = new data.TensorDataset({ x: data.hostArray(new Float32Array(12), [6, 2]) });
    const before = hf.getBackend().stats().liveStorages;
    const seen: hf.Tensor[] = [];
    for (const b of new data.DataLoader(ds, { batchSize: 2 })) {
      expect(b.x.disposed).toBe(false);
      seen.push(b.x);
      if (seen.length === 2) {
        expect(seen[0].disposed).toBe(true);
        break;
      }
    }
    expect(seen[1].disposed).toBe(true);
    expect(hf.getBackend().stats().liveStorages).toBe(before);
  });

  it("parses IDX files", () => {
    const bytes = new Uint8Array([0, 0, 0x08, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 1, 2, 3, 4, 255]);
    const arr = data.parseIdx(bytes, 1 / 255);
    expect(arr.shape).toEqual([2, 3]);
    close(arr.data, [0, 1 / 255, 2 / 255, 3 / 255, 4 / 255, 1]);
  });
});

describe("metrics", () => {
  it("logs, notifies and smooths", () => {
    const m = new hf.Metrics();
    const seen: string[] = [];
    m.subscribe((name, p) => seen.push(`${name}@${p.step}`));
    m.log({ loss: 1, acc: 0.5 });
    m.log({ loss: 0.5 });
    expect(seen).toEqual(["loss@0", "acc@0", "loss@1"]);
    expect(m.last("loss")).toBe(0.5);
    close(m.smoothed("loss", 0.5), [1, (0.25 + 0.25) / 0.75]);
    expect(m.toCSV().split("\n").length).toBe(4);
  });
});

describe("training", () => {
  it("an MLP learns XOR", async () => {
    const ds = data.xor();
    const model = new nn.Sequential(new nn.Linear(2, 8), new nn.Tanh(), new nn.Linear(8, 1), new nn.Sigmoid());
    const opt = new optim.Adam(model.parameters(), { lr: 0.05 });
    const [batch] = [...new data.DataLoader(ds, { batchSize: 4, autoDispose: false })];
    let loss = 1;
    for (let i = 0; i < 300; i++) {
      loss = hf.scope(() => {
        opt.zeroGrad();
        const l = nn.F.binaryCrossEntropy(model.call(batch.x), batch.y);
        l.backward();
        opt.step();
        return l.dataSync()[0];
      });
    }
    expect(loss).toBeLessThan(0.05);
    const pred = hf.noGrad(() => vals(model.call(batch.x)));
    expect(pred.map((p) => Math.round(p))).toEqual([0, 1, 1, 0]);
  });
});
