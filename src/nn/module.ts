import { keep, noGrad } from "../engine.ts";
import { QTensor, type QuantizedData, isQuantized } from "../quant/core.ts";
import { fmtShape, shapeEq } from "../shape.ts";
import { Tensor, tensor } from "../tensor.ts";

/** A trainable tensor. Lives until its module is disposed - scopes never clean it up. */
export class Parameter extends Tensor {
  readonly isParameter = true;
  constructor(data: Tensor) {
    super(data._retainRef(), data.shape, true);
    keep(this);
  }
}

/**
 * Non-trainable state saved with the module (running stats, fixed projections, lookup
 * tables), like PyTorch's `register_buffer`. Kept out of `parameters()`, so optimizers skip
 * it; `persistent: false` also keeps it out of state dicts.
 */
export class Buffer extends Tensor {
  readonly isBuffer = true;
  readonly persistent: boolean;
  constructor(data: Tensor, { persistent = true } = {}) {
    super(data._retainRef(), data.shape, false);
    this.persistent = persistent;
    keep(this);
  }
}

export type ForwardHook<In, Out> = (module: Module<In, Out>, input: In, output: Out) => void;

export interface TensorEntry {
  shape: number[];
  data: Float32Array;
}

/** Name -> f32 values, or quantized weights (`hf.quant`). */
export type StateDict = Record<string, TensorEntry | QuantizedData>;

/** A module that can trade its f32 weight for a quantized one (Linear, Embedding). */
export interface Quantizable {
  toQuantized(weight: QTensor): Module<any, any>;
}

function isQuantizable(m: Module<any, any>): m is Module<any, any> & Quantizable {
  return typeof (m as Partial<Quantizable>).toQuantized === "function";
}

/**
 * Base class for layers and models. Parameters and child modules are discovered from the
 * instance's own fields (including arrays of them), so there is nothing to register.
 */
export abstract class Module<In = Tensor, Out = Tensor> implements Disposable {
  training = true;
  private hooks: ForwardHook<In, Out>[] = [];

  abstract forward(input: In): Out;

  /** Run `forward` and notify forward hooks. Containers call children through this. */
  call(input: In): Out {
    const out = this.forward(input);
    for (const h of this.hooks) h(this, input, out);
    return out;
  }

  /** Observe every forward pass (activations for visualizations, logging). Returns an unsubscribe. */
  onForward(hook: ForwardHook<In, Out>): () => void {
    this.hooks.push(hook);
    return () => {
      this.hooks = this.hooks.filter((h) => h !== hook);
    };
  }

  get typeName(): string {
    return this.constructor.name;
  }

  namedChildren(): [string, Module<any, any>][] {
    const out: [string, Module<any, any>][] = [];
    for (const [key, value] of Object.entries(this)) {
      if (value instanceof Module) out.push([key, value]);
      else if (Array.isArray(value)) value.forEach((v, i) => v instanceof Module && out.push([`${key}.${i}`, v]));
    }
    return out;
  }

  children(): Module<any, any>[] {
    return this.namedChildren().map(([, m]) => m);
  }

  namedParameters(prefix = ""): [string, Parameter][] {
    const out: [string, Parameter][] = [];
    for (const [key, value] of Object.entries(this)) {
      if (value instanceof Parameter) out.push([prefix + key, value]);
    }
    for (const [name, child] of this.namedChildren()) out.push(...child.namedParameters(`${prefix}${name}.`));
    return out;
  }

  namedBuffers(prefix = ""): [string, Buffer][] {
    const out: [string, Buffer][] = [];
    for (const [key, value] of Object.entries(this)) {
      if (value instanceof Buffer) out.push([prefix + key, value]);
    }
    for (const [name, child] of this.namedChildren()) out.push(...child.namedBuffers(`${prefix}${name}.`));
    return out;
  }

  /** Quantized weights (`QTensor` fields), e.g. of `QLinear` and `QEmbedding`. */
  namedQuantized(prefix = ""): [string, QTensor][] {
    const out: [string, QTensor][] = [];
    for (const [key, value] of Object.entries(this)) {
      if (value instanceof QTensor) out.push([prefix + key, value]);
    }
    for (const [name, child] of this.namedChildren()) out.push(...child.namedQuantized(`${prefix}${name}.`));
    return out;
  }

  /** Parameters, persistent buffers and quantized weights - everything a state dict holds. */
  namedState(): [string, Tensor | QTensor][] {
    return [...this.namedParameters(), ...this.namedBuffers().filter(([, b]) => b.persistent), ...this.namedQuantized()];
  }

  parameters(): Parameter[] {
    return this.namedParameters().map(([, p]) => p);
  }

  /** Trainable plus quantized weights. */
  numParameters(): number {
    return [...this.parameters(), ...this.namedQuantized().map(([, q]) => q)].reduce((n, p) => n + p.size, 0);
  }

  train(mode = true): this {
    this.training = mode;
    for (const c of this.children()) c.train(mode);
    return this;
  }

  eval(): this {
    return this.train(false);
  }

  async stateDict(): Promise<StateDict> {
    const out: StateDict = {};
    for (const [name, p] of this.namedState()) out[name] = p instanceof QTensor ? await p.data() : { shape: [...p.shape], data: await p.data() };
    return out;
  }

  /**
   * Copy a state dict in. Names and shapes must match (`strict`). A quantized entry for a
   * Linear or Embedding weight replaces that layer with its quantized version.
   */
  loadStateDict(state: StateDict, { strict = true } = {}): void {
    const slots = new Map(this.namedState());
    if (strict) {
      const missing = [...slots.keys()].filter((k) => !(k in state));
      const extra = Object.keys(state).filter((k) => !slots.has(k));
      if (missing.length || extra.length) {
        throw new Error(`loadStateDict: missing [${missing.join(", ")}], unexpected [${extra.join(", ")}]`);
      }
    }
    noGrad(() => {
      for (const [name, entry] of Object.entries(state)) {
        const slot = slots.get(name);
        if (!slot) continue;
        if (!shapeEq(entry.shape, slot.shape)) throw new Error(`loadStateDict: ${name} is ${fmtShape(entry.shape)}, expected ${fmtShape(slot.shape)}`);
        if (isQuantized(entry)) {
          this.loadQuantized(name, entry, slot);
          continue;
        }
        if (slot instanceof QTensor) throw new Error(`loadStateDict: ${name} is quantized in the model but f32 in the state dict`);
        if (entry.data.length !== slot.size) throw new Error(`loadStateDict: ${name} has ${entry.data.length} values, expected ${slot.size}`);
        const t = tensor(entry.data, slot.shape, { backend: slot.backend });
        slot.assign_(t);
        t.dispose();
      }
    });
  }

  private loadQuantized(name: string, entry: QuantizedData, slot: Tensor | QTensor): void {
    const path = name.split(".");
    const key = path.pop()!;
    // Walk to the owning module, remembering its parent and field ("key" or "key.i").
    let parent: Module<any, any> | null = null;
    let owner: Module<any, any> = this;
    let field = "";
    for (let i = 0; i < path.length; i++) {
      const kids = new Map(owner.namedChildren());
      field = kids.has(path[i]) ? path[i] : `${path[i]}.${path[++i]}`;
      const child = kids.get(field);
      if (!child) throw new Error(`loadStateDict: no module at ${name}`);
      parent = owner;
      owner = child;
    }
    const q = QTensor.from(entry, { backend: slot.backend });
    q.name = key;
    if (slot instanceof QTensor) {
      (owner as unknown as Record<string, unknown>)[key] = q;
      slot.dispose();
      return;
    }
    if (key !== "weight" || !isQuantizable(owner) || !parent) {
      q.dispose();
      throw new Error(`loadStateDict: ${name} is quantized, but ${owner.typeName} cannot hold a quantized weight`);
    }
    const next = owner.toQuantized(q);
    const [f, idx] = field.split(".");
    const holder = parent as unknown as Record<string, unknown>;
    if (idx === undefined) holder[f] = next;
    else (holder[f] as unknown[])[Number(idx)] = next;
  }

  /** Free every parameter (and its grad), buffer and quantized weight. */
  dispose(): void {
    for (const p of this.parameters()) p.dispose();
    for (const [, b] of this.namedBuffers()) b.dispose();
    for (const [, q] of this.namedQuantized()) q.dispose();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }

  /** One line per module, PyTorch-style. */
  toString(indent = ""): string {
    const kids = this.namedChildren();
    const head = `${this.typeName}(${this.extraRepr()})`;
    if (!kids.length) return head;
    const body = kids.map(([n, m]) => `${indent}  (${n}): ${m.toString(indent + "  ")}`).join("\n");
    return `${this.typeName}(\n${body}\n${indent})`;
  }

  protected extraRepr(): string {
    return "";
  }
}
