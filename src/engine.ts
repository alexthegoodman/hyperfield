import { CpuBackend } from "./backend/cpu.ts";
import type { Backend, Storage } from "./backend/types.ts";
import type { Tensor } from "./tensor.ts";

/** Refcounted storage, shared by views (reshape) and by `assign_`. */
export class StorageRef {
  readonly backend: Backend;
  readonly storage: Storage;
  private refs = 1;
  constructor(backend: Backend, storage: Storage) {
    this.backend = backend;
    this.storage = storage;
  }
  retain(): this {
    this.refs++;
    return this;
  }
  release(): void {
    if (--this.refs === 0) this.backend.release(this.storage);
  }
}

let current: Backend = new CpuBackend();
const backends = new Map<string, Backend>([["cpu", current]]);

export function getBackend(): Backend {
  return current;
}

export function registerBackend(b: Backend): void {
  backends.set(b.name, b);
}

/** Make `name` (already registered) the backend new tensors are created on. */
export function useBackend(name: string): Backend {
  const b = backends.get(name);
  if (!b) throw new Error(`Backend "${name}" is not registered. Call hf.init({ backend: "${name}" }) first.`);
  current = b;
  return b;
}

// ---- grad mode -------------------------------------------------------------------------

let gradEnabled = true;

export function isGradEnabled(): boolean {
  return gradEnabled;
}

/** Run `fn` without recording the autograd graph (like `torch.no_grad()`). */
export function noGrad<T>(fn: () => T): T {
  const prev = gradEnabled;
  gradEnabled = false;
  try {
    return fn();
  } finally {
    gradEnabled = prev;
  }
}

// ---- scopes ------------------------------------------------------------------------------

/**
 * Safety net: if a tensor is garbage collected without being disposed, its storage is still
 * released. GC does not see GPU memory pressure, so scopes / `using` are the primary tool.
 */
export const finalizer = new FinalizationRegistry<StorageRef>((ref) => ref.release());

const scopes: Set<Tensor>[] = [];

export function track(t: Tensor): void {
  scopes[scopes.length - 1]?.add(t);
}

/** Exempt `t` from the enclosing scope's cleanup. Parameters, grads and optimizer state use this. */
export function keep<T extends Tensor>(t: T): T {
  for (const s of scopes) s.delete(t);
  return t;
}

function collectTensors(value: unknown, out: Set<Tensor>, depth = 0): void {
  if (value == null || typeof value !== "object" || depth > 3) return;
  if ((value as { isTensor?: boolean }).isTensor === true) {
    out.add(value as Tensor);
    return;
  }
  const items = Array.isArray(value) ? value : Object.values(value);
  for (const v of items) collectTensors(v, out, depth + 1);
}

function endScope(set: Set<Tensor>, result: unknown): void {
  const escaped = new Set<Tensor>();
  collectTensors(result, escaped);
  const parent = scopes[scopes.length - 1];
  for (const t of set) {
    if (escaped.has(t)) parent?.add(t);
    else t.dispose();
  }
}

/**
 * Run `fn` and dispose every tensor it created, except tensors it returns (directly or inside
 * an array/object) and tensors marked with `keep`. Async functions are supported - the scope
 * stays open until the promise settles, so avoid running two async scopes concurrently.
 */
export function scope<T>(fn: () => Promise<T>): Promise<T>;
export function scope<T>(fn: () => T): T;
export function scope<T>(fn: () => T | Promise<T>): T | Promise<T> {
  const set = new Set<Tensor>();
  scopes.push(set);
  const pop = () => {
    const i = scopes.lastIndexOf(set);
    if (i >= 0) scopes.splice(i, 1);
  };
  let result: T | Promise<T>;
  try {
    result = fn();
  } catch (e) {
    pop();
    endScope(set, undefined);
    throw e;
  }
  if (result instanceof Promise) {
    return result.then(
      (v) => {
        pop();
        endScope(set, v);
        return v;
      },
      (e) => {
        pop();
        endScope(set, undefined);
        throw e;
      },
    );
  }
  pop();
  endScope(set, result);
  return result;
}
