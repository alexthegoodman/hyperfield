import { Embedding, Linear } from "../nn/layers.ts";
import type { Module } from "../nn/module.ts";
import { type QuantizeStateDictOptions, fitsFormat, quantizeStateDict } from "./core.ts";

export {
  QTensor,
  dequantize,
  defaultGroupSize,
  fitsFormat,
  isQuantized,
  qembedding,
  qlinear,
  quantize,
  quantizeStateDict,
  quantizedBytes,
} from "./core.ts";
export type { QuantFormat, QuantizeOptions, QuantizeStateDictOptions, QuantizedData } from "./core.ts";

/** Names of the weights of every Linear and Embedding under `m`. */
function quantizableWeights(m: Module<any, any>, prefix = "", out = new Set<string>()): Set<string> {
  if (m instanceof Linear || m instanceof Embedding) out.add(`${prefix}weight`);
  for (const [name, child] of m.namedChildren()) quantizableWeights(child, `${prefix}${name}.`, out);
  return out;
}

/**
 * Quantize a loaded model in place: every Linear and Embedding whose weight fits the format
 * (and passes `include`) becomes a QLinear / QEmbedding. Reads the weights back from the
 * backend, so prefer `quantizeStateDict` on the checkpoint before loading when you can.
 */
export async function quantize_<M extends Module<any, any>>(model: M, opts: QuantizeStateDictOptions = {}): Promise<M> {
  const targets = quantizableWeights(model);
  const include = (name: string, shape: readonly number[]) => targets.has(name) && fitsFormat(shape, opts) && (opts.include?.(name, shape) ?? true);
  model.loadStateDict(quantizeStateDict(await model.stateDict(), { ...opts, include }));
  return model;
}
