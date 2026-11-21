import { fetchBytes } from "../data/datasets.ts";
import type { StateDict, TensorEntry } from "../nn/module.ts";
import { type LoadSafetensorsOptions, loadSafetensors } from "./safetensors.ts";
import { type LoadTorchOptions, loadTorch } from "./torch.ts";

export { loadTorch, readTorch, PickleObject } from "./torch.ts";
export type { LoadTorchOptions, TorchDtype, TorchTensor } from "./torch.ts";
export { readZip } from "./zip.ts";
export { readSafetensors, loadSafetensors, saveSafetensors, toFloat32, QUANT_METADATA } from "./safetensors.ts";
export type { LoadSafetensorsOptions, Safetensors, SafetensorsDtype, SafetensorsTensor } from "./safetensors.ts";
export { f16ToF32, f32ToF16, bf16ToF32, f16Round } from "./dtype.ts";

/** Fetch a `torch.save` file and read its tensors (see `loadTorch`). */
export async function fetchTorch(url: string, opts?: LoadTorchOptions): Promise<Record<string, TensorEntry>> {
  return loadTorch(await fetchBytes(url), opts);
}

/** Fetch a safetensors file and read its tensors (see `loadSafetensors`). */
export async function fetchSafetensors(url: string, opts?: LoadSafetensorsOptions): Promise<StateDict> {
  return loadSafetensors(await fetchBytes(url), opts);
}
