import { noGrad } from "../engine.ts";
import type { Tensor } from "../tensor.ts";

export { linear } from "../tensor.ts";

export type Reduction = "mean" | "sum" | "none";

function reduce(t: Tensor, reduction: Reduction): Tensor {
  return reduction === "mean" ? t.mean() : reduction === "sum" ? t.sum() : t;
}

export const relu = (x: Tensor) => x.relu();
export const sigmoid = (x: Tensor) => x.sigmoid();
export const tanh = (x: Tensor) => x.tanh();

/** Numerically stable log(softmax(x)) along `dim`. */
export function logSoftmax(x: Tensor, dim = -1): Tensor {
  const shifted = x.sub(x.max(dim, true).detach());
  return shifted.sub(shifted.exp().sum(dim, true).log());
}

export function softmax(x: Tensor, dim = -1): Tensor {
  const e = x.sub(x.max(dim, true).detach()).exp();
  return e.div(e.sum(dim, true));
}

export function mseLoss(pred: Tensor, target: Tensor, reduction: Reduction = "mean"): Tensor {
  return reduce(pred.sub(target).square(), reduction);
}

/**
 * Cross entropy from raw logits [N, C]. `target` is either integer class labels [N] or class
 * probabilities [N, C] (soft targets).
 */
export function crossEntropy(logits: Tensor, target: Tensor, reduction: Reduction = "mean"): Tensor {
  const classes = logits.shape[logits.rank - 1];
  const lp = logSoftmax(logits, -1);
  const probs = target.rank === logits.rank ? target : target.oneHot(classes);
  // The one-hot tensor is still referenced by the graph, so it is left to the enclosing scope.
  return reduce(lp.mul(probs).sum(-1).neg(), reduction);
}

/** Binary cross entropy on probabilities in (0, 1). Inputs are clamped to avoid log(0). */
export function binaryCrossEntropy(probs: Tensor, target: Tensor, reduction: Reduction = "mean"): Tensor {
  const eps = 1e-7;
  const p = probs.maximum(eps).minimum(1 - eps);
  const loss = target.mul(p.log()).add(target.neg().add(1).mul(p.neg().add(1).log())).neg();
  return reduce(loss, reduction);
}

/** Fraction of rows whose argmax matches the integer labels. Returns a scalar tensor. */
export function accuracy(logits: Tensor, labels: Tensor): Tensor {
  return noGrad(() => logits.argmax(-1).eq(labels.reshape([-1])).mean());
}
