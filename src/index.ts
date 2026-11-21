import { WebGpuBackend, type WebGpuInitOptions } from "./backend/webgpu.ts";
import { getBackend, registerBackend, useBackend } from "./engine.ts";
import type { Backend } from "./backend/types.ts";

export { Tensor, tensor, full, zeros, ones, zerosLike, arange, linear, cat } from "./tensor.ts";
export type { NestedArray, TensorOptions } from "./tensor.ts";
export { scope, keep, noGrad, isGradEnabled, getBackend, useBackend } from "./engine.ts";
export { Rng, manualSeed, randn, rand, uniform } from "./random.ts";
export type { RandomOptions } from "./random.ts";
export type { Shape } from "./shape.ts";
export type { Backend, BackendStats, QuantFormat, Storage } from "./backend/types.ts";
export { CpuBackend } from "./backend/cpu.ts";
export { WebGpuBackend } from "./backend/webgpu.ts";
export * as nn from "./nn/index.ts";
export * as optim from "./optim.ts";
export * as data from "./data/index.ts";
export * as io from "./io/index.ts";
export * as text from "./text/index.ts";
export * as quant from "./quant/index.ts";
export { Metrics } from "./metrics.ts";
export type { MetricPoint, MetricsListener } from "./metrics.ts";

export interface InitOptions extends WebGpuInitOptions {
  /**
   * "webgpu" (default when available), "cpu", or "auto" (WebGPU if the browser has it,
   * else CPU).
   */
  backend?: "webgpu" | "cpu" | "auto";
}

/** Pick the backend new tensors are created on. Safe to call more than once. */
export async function init({ backend = "auto", ...gpu }: InitOptions = {}): Promise<Backend> {
  if (backend === "cpu" || (backend === "auto" && !WebGpuBackend.isSupported())) return useBackend("cpu");
  registerBackend(await WebGpuBackend.create(gpu));
  return useBackend("webgpu");
}

/** Wait for queued GPU work (no-op on CPU). Handy before timing something. */
export async function sync(): Promise<void> {
  const b = getBackend();
  b.flush();
  if (b instanceof WebGpuBackend) await b.sync();
}
