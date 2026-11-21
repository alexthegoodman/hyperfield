import { QTensor, qembedding, qlinear } from "../quant/core.ts";
import type { Tensor } from "../tensor.ts";
import { Module, type Parameter } from "./module.ts";

/** `Linear` with a quantized weight (inference; the bias stays f32). */
export class QLinear extends Module {
  readonly inFeatures: number;
  readonly outFeatures: number;
  readonly weight: QTensor;
  readonly bias: Parameter | null;

  constructor(weight: QTensor, bias: Parameter | null = null) {
    super();
    [this.outFeatures, this.inFeatures] = weight.shape;
    this.weight = weight;
    this.bias = bias;
  }

  forward(x: Tensor): Tensor {
    return qlinear(x, this.weight, this.bias);
  }

  protected extraRepr(): string {
    return `in=${this.inFeatures}, out=${this.outFeatures}, bias=${this.bias !== null}, int${this.weight.bits}, group=${this.weight.groupSize}`;
  }
}

/** `Embedding` with a quantized table. */
export class QEmbedding extends Module {
  readonly numEmbeddings: number;
  readonly embeddingDim: number;
  readonly weight: QTensor;

  constructor(weight: QTensor) {
    super();
    [this.numEmbeddings, this.embeddingDim] = weight.shape;
    this.weight = weight;
  }

  forward(ids: Tensor): Tensor {
    return qembedding(ids, this.weight);
  }

  protected extraRepr(): string {
    return `${this.numEmbeddings}, ${this.embeddingDim}, int${this.weight.bits}, group=${this.weight.groupSize}`;
  }
}
