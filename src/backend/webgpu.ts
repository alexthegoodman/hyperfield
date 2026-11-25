import { numel } from "../shape.ts";
import type { Backend, BackendStats, BinaryOp, MatmulDims, QuantFormat, ReduceOp, Storage, UnaryOp } from "./types.ts";
import {
  CONCAT,
  FILL,
  GATHER,
  SCATTER_ADD,
  MATMUL,
  ONE_HOT,
  STRIDED_COPY,
  TILE,
  WG,
  binaryKernel,
  qgatherKernel,
  qmatmulKernel,
  reduceKernel,
  reduceWgKernel,
  unaryKernel,
} from "./webgpu-kernels.ts";

class GpuStorage implements Storage {
  readonly buffer: GPUBuffer;
  readonly size: number;
  constructor(buffer: GPUBuffer, size: number) {
    this.buffer = buffer;
    this.size = size;
  }
}

function buf(s: Storage): GPUBuffer {
  return (s as GpuStorage).buffer;
}

const MAX_GROUPS = 65535;
/** Submit after this many queued dispatches so the GPU starts working on long graphs. */
const FLUSH_EVERY = 128;
/** Reductions at least this long use one workgroup per output. */
const WG_REDUCE_MIN = 256;

function bucketBytes(bytes: number): number {
  return Math.max(256, 2 ** Math.ceil(Math.log2(Math.max(bytes, 1))));
}

export interface WebGpuInitOptions {
  powerPreference?: GPUPowerPreference;
  /** Use an existing device instead of requesting one. */
  device?: GPUDevice;
}

/**
 * WebGPU backend. Work is recorded into one open compute pass and submitted in batches (or
 * when something is read back). Buffers are pooled by power-of-two size; a freed buffer only
 * returns to the pool after the commands that may still reference it are submitted, so a
 * later `writeBuffer` can never race an earlier dispatch.
 */
export class WebGpuBackend implements Backend {
  readonly name = "webgpu";
  private pool = new Map<number, GPUBuffer[]>();
  private pendingFree: GPUBuffer[] = [];
  private encoder: GPUCommandEncoder | null = null;
  private pass: GPUComputePassEncoder | null = null;
  private queued = 0;
  private pipelines = new Map<string, GPUComputePipeline>();
  private live = 0;
  private liveBytes = 0;
  private pooledBytes = 0;
  private dispatches = 0;
  /** Most recent uncaptured WebGPU error, for tests and diagnostics. */
  lastError: GPUError | null = null;

  readonly device: GPUDevice;
  readonly adapterInfo: GPUAdapterInfo | null;

  private constructor(device: GPUDevice, adapterInfo: GPUAdapterInfo | null) {
    this.device = device;
    this.adapterInfo = adapterInfo;
    device.addEventListener("uncapturederror", (e) => {
      this.lastError = (e as GPUUncapturedErrorEvent).error;
      console.error("[hyperfield/webgpu]", this.lastError.message);
    });
  }

  static isSupported(): boolean {
    return typeof navigator !== "undefined" && "gpu" in navigator;
  }

  static async create(opts: WebGpuInitOptions = {}): Promise<WebGpuBackend> {
    if (opts.device) return new WebGpuBackend(opts.device, null);
    if (!WebGpuBackend.isSupported()) throw new Error("WebGPU is not available in this environment");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: opts.powerPreference ?? "high-performance" });
    if (!adapter) throw new Error("No WebGPU adapter found");
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    return new WebGpuBackend(device, adapter.info ?? null);
  }

  // ---- memory ------------------------------------------------------------------------

  private acquire(bytes: number): GPUBuffer {
    const size = bucketBytes(bytes);
    const free = this.pool.get(size);
    const hit = free?.pop();
    if (hit) {
      this.pooledBytes -= size;
      return hit;
    }
    return this.device.createBuffer({
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
  }

  private recycle(b: GPUBuffer): void {
    if (this.encoder) {
      this.pendingFree.push(b);
      return;
    }
    const list = this.pool.get(b.size) ?? [];
    list.push(b);
    this.pool.set(b.size, list);
    this.pooledBytes += b.size;
  }

  private newStorage(n: number): GpuStorage {
    this.live++;
    this.liveBytes += n * 4;
    return new GpuStorage(this.acquire(n * 4), n);
  }

  upload(data: Float32Array): Storage {
    const s = this.newStorage(data.length);
    if (data.length) this.device.queue.writeBuffer(s.buffer, 0, data.buffer, data.byteOffset, data.byteLength);
    return s;
  }

  uploadU32(data: Uint32Array): Storage {
    const s = this.newStorage(data.length);
    if (data.length) this.device.queue.writeBuffer(s.buffer, 0, data.buffer, data.byteOffset, data.byteLength);
    return s;
  }

  release(s: Storage): void {
    this.live--;
    this.liveBytes -= s.size * 4;
    this.recycle(buf(s));
  }

  /** Drop pooled buffers (e.g. after a big training run). */
  trim(): void {
    this.flush();
    for (const list of this.pool.values()) for (const b of list) b.destroy();
    this.pool.clear();
    this.pooledBytes = 0;
  }

  async read(s: Storage): Promise<Float32Array> {
    this.flush();
    const bytes = s.size * 4;
    const out = new Float32Array(s.size);
    if (!bytes) return out;
    const staging = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buf(s), 0, staging, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    out.set(new Float32Array(staging.getMappedRange()));
    staging.unmap();
    staging.destroy();
    return out;
  }

  // ---- dispatch ----------------------------------------------------------------------

  private pipeline(key: string, code: () => string): GPUComputePipeline {
    let p = this.pipelines.get(key);
    if (!p) {
      const module = this.device.createShaderModule({ code: code(), label: key });
      p = this.device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" }, label: key });
      this.pipelines.set(key, p);
    }
    return p;
  }

  private info(values: number[]): GPUBuffer {
    const data = new Uint32Array(values);
    const b = this.acquire(data.byteLength);
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  /**
   * Bindings: 0 = info, 1 = a, 2 = out, 3 = b, 4 = c (only those the kernel declares).
   * `groups` is the 1D workgroup count, split over x/y to stay under the per-dim limit.
   */
  private dispatch(
    pipeline: GPUComputePipeline,
    info: number[],
    inputs: { a?: Storage; b?: Storage; c?: Storage },
    out: GpuStorage,
    groups: number | [number, number, number],
  ): GpuStorage {
    const infoBuf = this.info(info);
    const entries: GPUBindGroupEntry[] = [
      { binding: 0, resource: { buffer: infoBuf } },
      { binding: 2, resource: { buffer: out.buffer } },
    ];
    if (inputs.a) entries.push({ binding: 1, resource: { buffer: buf(inputs.a) } });
    if (inputs.b) entries.push({ binding: 3, resource: { buffer: buf(inputs.b) } });
    if (inputs.c) entries.push({ binding: 4, resource: { buffer: buf(inputs.c) } });
    const bindGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    if (!this.encoder) {
      this.encoder = this.device.createCommandEncoder();
      this.pass = this.encoder.beginComputePass();
    }
    const pass = this.pass!;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    if (Array.isArray(groups)) {
      pass.dispatchWorkgroups(...groups);
    } else {
      const x = Math.min(groups, MAX_GROUPS);
      pass.dispatchWorkgroups(x, Math.ceil(groups / x));
    }
    this.recycle(infoBuf);
    this.dispatches++;
    if (++this.queued >= FLUSH_EVERY) this.flush();
    return out;
  }

  private elementwise(key: string, code: () => string, n: number, info: number[], inputs: { a?: Storage; b?: Storage; c?: Storage }): Storage {
    const out = this.newStorage(n);
    if (n === 0) return out;
    return this.dispatch(this.pipeline(key, code), info, inputs, out, Math.ceil(n / WG));
  }

  fill(size: number, value: number): Storage {
    return this.elementwise("fill", () => FILL, size, [size, f32Bits(value)], {});
  }

  unary(op: UnaryOp, a: Storage, n: number, param = 0): Storage {
    return this.elementwise(`unary:${op}`, () => unaryKernel(op), n, [n, f32Bits(param)], { a });
  }

  binary(op: BinaryOp, a: Storage, b: Storage | number, shape: number[], aStrides: number[], bStrides: number[]): Storage {
    const n = numel(shape);
    const scalar = typeof b === "number";
    const info = [n, shape.length, ...shape, ...aStrides, ...bStrides, scalar ? f32Bits(b) : 0];
    return this.elementwise(`binary:${op}:${scalar}`, () => binaryKernel(op, scalar), n, info, scalar ? { a } : { a, b });
  }

  stridedCopy(a: Storage, shape: number[], strides: number[]): Storage {
    const n = numel(shape);
    return this.elementwise("strided", () => STRIDED_COPY, n, [n, shape.length, ...shape, ...strides], { a });
  }

  oneHot(labels: Storage, n: number, classes: number): Storage {
    return this.elementwise("onehot", () => ONE_HOT, n * classes, [n * classes, classes], { a: labels });
  }

  gather(a: Storage, index: Storage, outer: number, dim: number, inner: number, n: number): Storage {
    const total = outer * n * inner;
    return this.elementwise("gather", () => GATHER, total, [total, dim, inner, n], { a, b: index });
  }

  scatterAdd(g: Storage, index: Storage, outer: number, dim: number, inner: number, n: number): Storage {
    const out = this.fill(outer * dim * inner, 0) as GpuStorage;
    const total = outer * n * inner;
    if (!total) return out;
    return this.dispatch(this.pipeline("scatteradd", () => SCATTER_ADD), [total, dim, inner, n], { a: g, b: index }, out, Math.ceil(total / WG));
  }

  concat(a: Storage, b: Storage, outer: number, aInner: number, bInner: number): Storage {
    const total = outer * (aInner + bInner);
    return this.elementwise("concat", () => CONCAT, total, [total, aInner, bInner], { a, b });
  }

  qgather(q: Storage, scales: Storage, index: Storage, rows: number, cols: number, n: number, fmt: QuantFormat): Storage {
    const total = n * cols;
    const info = [total, rows, cols, fmt.groupSize];
    return this.elementwise(`qgather:${fmt.bits}`, () => qgatherKernel(fmt.bits), total, info, { a: q, b: index, c: scales });
  }

  qmatmul(x: Storage, q: Storage, scales: Storage, m: number, k: number, n: number, fmt: QuantFormat): Storage {
    const out = this.newStorage(m * n);
    if (!out.size) return out;
    const groups: [number, number, number] = [Math.ceil(n / TILE), Math.ceil(m / TILE), 1];
    return this.dispatch(this.pipeline(`qmatmul:${fmt.bits}`, () => qmatmulKernel(fmt.bits)), [m, k, n, fmt.groupSize], { a: x, b: q, c: scales }, out, groups);
  }

  reduce(op: ReduceOp, a: Storage, kept: number[], keptStrides: number[], red: number[], redStrides: number[]): Storage {
    const nOut = numel(kept);
    const nRed = numel(red);
    const info = [nOut, nRed, kept.length, red.length, ...kept, ...keptStrides, ...red, ...redStrides];
    const out = this.newStorage(nOut);
    if (nOut === 0) return out;
    if (nRed >= WG_REDUCE_MIN) {
      return this.dispatch(this.pipeline(`reducewg:${op}`, () => reduceWgKernel(op)), info, { a }, out, nOut);
    }
    return this.dispatch(this.pipeline(`reduce:${op}`, () => reduceKernel(op)), info, { a }, out, Math.ceil(nOut / WG));
  }

  matmul(a: Storage, b: Storage, d: MatmulDims): Storage {
    const out = this.newStorage(d.batch * d.m * d.n);
    if (!out.size) return out;
    if (d.batch > MAX_GROUPS) throw new Error(`matmul batch ${d.batch} exceeds ${MAX_GROUPS}`);
    const info = [d.batch, d.m, d.k, d.n, ...d.aStrides, ...d.bStrides];
    const groups: [number, number, number] = [Math.ceil(d.n / TILE), Math.ceil(d.m / TILE), d.batch];
    return this.dispatch(this.pipeline("matmul", () => MATMUL), info, { a, b }, out, groups);
  }

  flush(): void {
    if (!this.encoder) return;
    this.pass!.end();
    this.device.queue.submit([this.encoder.finish()]);
    this.encoder = null;
    this.pass = null;
    this.queued = 0;
    const freed = this.pendingFree;
    this.pendingFree = [];
    for (const b of freed) this.recycle(b);
  }

  /** Resolves when every submitted command has finished on the GPU. */
  async sync(): Promise<void> {
    this.flush();
    await this.device.queue.onSubmittedWorkDone();
  }

  stats(): BackendStats {
    return { liveStorages: this.live, liveBytes: this.liveBytes, pooledBytes: this.pooledBytes, dispatches: this.dispatches };
  }
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);
function f32Bits(v: number): number {
  f32Scratch[0] = v;
  return u32Scratch[0];
}
