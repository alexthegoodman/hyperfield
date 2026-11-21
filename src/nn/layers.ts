import type { QTensor } from "../quant/core.ts";
import { randn, uniform } from "../random.ts";
import { fmtShape, shapeEq } from "../shape.ts";
import { type Tensor, linear, ones } from "../tensor.ts";
import { embedding, silu } from "./functional.ts";
import { Module, Parameter, type Quantizable } from "./module.ts";
import { QEmbedding, QLinear } from "./quantized.ts";

function checkQuantized(weight: QTensor, like: Tensor): void {
  if (!shapeEq(weight.shape, like.shape)) throw new Error(`toQuantized: weight ${fmtShape(weight.shape)} != ${fmtShape(like.shape)}`);
}

export interface LinearOptions {
  bias?: boolean;
}

/** y = x Wᵀ + b. Weight is [out, in]; init matches PyTorch (U(-1/sqrt(in), 1/sqrt(in))). */
export class Linear extends Module implements Quantizable {
  readonly inFeatures: number;
  readonly outFeatures: number;
  readonly weight: Parameter;
  readonly bias: Parameter | null;

  constructor(inFeatures: number, outFeatures: number, { bias = true }: LinearOptions = {}) {
    super();
    this.inFeatures = inFeatures;
    this.outFeatures = outFeatures;
    const bound = 1 / Math.sqrt(inFeatures);
    using w = uniform([outFeatures, inFeatures], -bound, bound);
    this.weight = new Parameter(w);
    this.weight.name = "weight";
    if (bias) {
      using b = uniform([outFeatures], -bound, bound);
      this.bias = new Parameter(b);
      this.bias.name = "bias";
    } else {
      this.bias = null;
    }
  }

  forward(x: Tensor): Tensor {
    return linear(x, this.weight, this.bias);
  }

  /** A QLinear with `weight` and this layer's bias. Frees this layer's f32 weight. */
  toQuantized(weight: QTensor): QLinear {
    checkQuantized(weight, this.weight);
    this.weight.dispose();
    return new QLinear(weight, this.bias);
  }

  protected extraRepr(): string {
    return `in=${this.inFeatures}, out=${this.outFeatures}, bias=${this.bias !== null}`;
  }
}

/** Lookup table: integer ids [...] (as floats) -> rows [..., dim]. Weight is N(0, 1), as in PyTorch. */
export class Embedding extends Module implements Quantizable {
  readonly numEmbeddings: number;
  readonly embeddingDim: number;
  readonly weight: Parameter;

  constructor(numEmbeddings: number, embeddingDim: number) {
    super();
    this.numEmbeddings = numEmbeddings;
    this.embeddingDim = embeddingDim;
    using w = randn([numEmbeddings, embeddingDim]);
    this.weight = new Parameter(w);
    this.weight.name = "weight";
  }

  forward(ids: Tensor): Tensor {
    return embedding(ids, this.weight);
  }

  /** A QEmbedding with `weight`. Frees this layer's f32 table. */
  toQuantized(weight: QTensor): QEmbedding {
    checkQuantized(weight, this.weight);
    this.weight.dispose();
    return new QEmbedding(weight);
  }

  protected extraRepr(): string {
    return `${this.numEmbeddings}, ${this.embeddingDim}`;
  }
}

export interface RMSNormOptions {
  /** Added to the mean square. Default: f32 machine epsilon, as PyTorch. */
  eps?: number;
}

/** x / sqrt(mean(x², last dim) + eps) * weight. */
export class RMSNorm extends Module {
  readonly size: number;
  readonly eps: number;
  readonly weight: Parameter;

  constructor(size: number, { eps = 2 ** -23 }: RMSNormOptions = {}) {
    super();
    this.size = size;
    this.eps = eps;
    using w = ones([size]);
    this.weight = new Parameter(w);
    this.weight.name = "weight";
  }

  forward(x: Tensor): Tensor {
    return x.mul(x.square().mean(-1, true).add(this.eps).rsqrt()).mul(this.weight);
  }

  protected extraRepr(): string {
    return `${this.size}, eps=${this.eps}`;
  }
}

export class ReLU extends Module {
  forward(x: Tensor): Tensor {
    return x.relu();
  }
}

export class Sigmoid extends Module {
  forward(x: Tensor): Tensor {
    return x.sigmoid();
  }
}

/** x * sigmoid(x), a.k.a. swish. */
export class SiLU extends Module {
  forward(x: Tensor): Tensor {
    return silu(x);
  }
}

export class Tanh extends Module {
  forward(x: Tensor): Tensor {
    return x.tanh();
  }
}

export class Identity extends Module {
  forward(x: Tensor): Tensor {
    return x;
  }
}

/** Flattens dims startDim..endDim (default: everything but the batch dim). */
export class Flatten extends Module {
  readonly startDim: number;
  readonly endDim: number;
  constructor(startDim = 1, endDim = -1) {
    super();
    this.startDim = startDim;
    this.endDim = endDim;
  }
  forward(x: Tensor): Tensor {
    return x.flatten(this.startDim, this.endDim);
  }
}

/** Runs its layers in order. */
export class Sequential extends Module {
  readonly layers: Module<any, any>[];

  constructor(...layers: Module<any, any>[]) {
    super();
    this.layers = layers;
  }

  forward(x: Tensor): Tensor {
    let y: unknown = x;
    for (const layer of this.layers) y = layer.call(y);
    return y as Tensor;
  }

  at(i: number): Module<any, any> {
    return this.layers[i < 0 ? this.layers.length + i : i];
  }
}
