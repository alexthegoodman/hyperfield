import { keep, noGrad } from "../engine.ts";
import { fmtShape } from "../shape.ts";
import { Tensor, tensor } from "../tensor.ts";

/** A trainable tensor. Lives until its module is disposed - scopes never clean it up. */
export class Parameter extends Tensor {
  readonly isParameter = true;
  constructor(data: Tensor) {
    super(data._retainRef(), data.shape, true);
    keep(this);
  }
}

export type ForwardHook<In, Out> = (module: Module<In, Out>, input: In, output: Out) => void;

export type StateDict = Record<string, { shape: number[]; data: Float32Array }>;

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

  parameters(): Parameter[] {
    return this.namedParameters().map(([, p]) => p);
  }

  numParameters(): number {
    return this.parameters().reduce((n, p) => n + p.size, 0);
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
    for (const [name, p] of this.namedParameters()) out[name] = { shape: [...p.shape], data: await p.data() };
    return out;
  }

  loadStateDict(state: StateDict, { strict = true } = {}): void {
    const params = new Map(this.namedParameters());
    if (strict) {
      const missing = [...params.keys()].filter((k) => !(k in state));
      const extra = Object.keys(state).filter((k) => !params.has(k));
      if (missing.length || extra.length) {
        throw new Error(`loadStateDict: missing [${missing.join(", ")}], unexpected [${extra.join(", ")}]`);
      }
    }
    noGrad(() => {
      for (const [name, entry] of Object.entries(state)) {
        const p = params.get(name);
        if (!p) continue;
        const t = tensor(entry.data, entry.shape, { backend: p.backend });
        if (t.size !== p.size) throw new Error(`loadStateDict: ${name} is ${fmtShape(entry.shape)}, expected ${fmtShape(p.shape)}`);
        p.assign_(t);
        t.dispose();
      }
    });
  }

  /** Free every parameter (and its grad). */
  dispose(): void {
    for (const p of this.parameters()) p.dispose();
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
