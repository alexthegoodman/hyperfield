import { noGrad } from "../engine.ts";
import { QTensor, qembedding, qlinear } from "../quant/core.ts";
import { type Tensor, linear as linearF32, tensor } from "../tensor.ts";

export type Reduction = "mean" | "sum" | "none";

function reduce(t: Tensor, reduction: Reduction): Tensor {
  return reduction === "mean" ? t.mean() : reduction === "sum" ? t.sum() : t;
}

export const relu = (x: Tensor) => x.relu();
export const sigmoid = (x: Tensor) => x.sigmoid();
export const tanh = (x: Tensor) => x.tanh();
export const silu = (x: Tensor) => x.mul(x.sigmoid());

/** y = x @ weightᵀ + bias, weight [out, in] (f32 or quantized). */
export function linear(x: Tensor, weight: Tensor | QTensor, bias?: Tensor | null): Tensor {
  return weight instanceof QTensor ? qlinear(x, weight, bias) : linearF32(x, weight, bias);
}

/** Rows of `weight` [num, dim] (f32 or quantized) for integer ids of any shape -> [...ids.shape, dim]. */
export function embedding(ids: Tensor, weight: Tensor | QTensor): Tensor {
  if (weight instanceof QTensor) return qembedding(ids, weight);
  const flat = ids.rank === 1 ? ids : ids.reshape([-1]);
  const rows = weight.indexSelect(0, flat);
  return ids.rank === 1 ? rows : rows.reshape([...ids.shape, weight.shape[1]]);
}

/**
 * Masked-out score. Finite so exp() underflows to exactly 0 on every backend (WGSL leaves
 * math on infinities undefined); a fully masked row comes out uniform instead of NaN.
 */
const MASKED = -1e30;

export interface AttentionOptions {
  /** Hide keys after each query (top-left aligned, as PyTorch). */
  isCausal?: boolean;
  /** Additive mask broadcastable to [..., L, S]. */
  attnMask?: Tensor;
  /** Default 1 / sqrt(E). */
  scale?: number;
}

/**
 * softmax(q kᵀ * scale + mask) v for q [..., L, E], k [..., S, E], v [..., S, Ev], like
 * `F.scaled_dot_product_attention` (no dropout). Plain ops, so it is differentiable.
 */
export function scaledDotProductAttention(q: Tensor, k: Tensor, v: Tensor, { isCausal = false, attnMask, scale }: AttentionOptions = {}): Tensor {
  const L = q.shape[q.rank - 2];
  const S = k.shape[k.rank - 2];
  const s = scale ?? 1 / Math.sqrt(q.shape[q.rank - 1]);
  let scores = q.mul(s).matmul(k.transpose(-2, -1));
  if (isCausal) {
    const mask = new Float32Array(L * S);
    for (let i = 0; i < L; i++) mask.fill(MASKED, i * S + i + 1, (i + 1) * S);
    scores = scores.add(tensor(mask, [L, S], { backend: q.backend }));
  }
  if (attnMask) scores = scores.add(attnMask);
  return softmax(scores, -1).matmul(v);
}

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
