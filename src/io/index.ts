import { fetchBytes } from "../data/datasets.ts";
import type { StateDict } from "../nn/module.ts";
import { type LoadTorchOptions, loadTorch } from "./torch.ts";

export { loadTorch, readTorch, PickleObject } from "./torch.ts";
export type { LoadTorchOptions, TorchDtype, TorchTensor } from "./torch.ts";
export { readZip } from "./zip.ts";

/** Fetch a `torch.save` file and read its tensors (see `loadTorch`). */
export async function fetchTorch(url: string, opts?: LoadTorchOptions): Promise<StateDict> {
  return loadTorch(await fetchBytes(url), opts);
}
