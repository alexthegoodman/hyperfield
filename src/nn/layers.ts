import { uniform } from "../random.ts";
import { type Tensor, linear } from "../tensor.ts";
import { Module, Parameter } from "./module.ts";

export interface LinearOptions {
  bias?: boolean;
}

/** y = x Wᵀ + b. Weight is [out, in]; init matches PyTorch (U(-1/sqrt(in), 1/sqrt(in))). */
export class Linear extends Module {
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

  protected extraRepr(): string {
    return `in=${this.inFeatures}, out=${this.outFeatures}, bias=${this.bias !== null}`;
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
