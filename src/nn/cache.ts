import { keep } from "../engine.ts";
import { type Tensor, cat } from "../tensor.ts";

/**
 * Keys and values from earlier forward passes, so autoregressive decoding only runs the new
 * tokens. Each layer appends its k / v ([..., seq, dim]) along the sequence dim and attends
 * over the result. Cached tensors are exempt from scopes; call `dispose()` when done.
 * Inference only - nothing here is differentiable across steps.
 */
export class KVCache implements Disposable {
  private readonly kv = new Map<string | number, [Tensor, Tensor]>();
  private readonly extra = new Map<string, Tensor>();
  private readonly host = new Map<string, unknown>();

  /** Cached positions (read before a forward pass; layers grow it as they append). */
  get length(): number {
    const first = this.kv.values().next().value;
    return first ? first[0].shape[first[0].rank - 2] : 0;
  }

  /** Append `k` / `v` for `layer`; returns the full cached k / v. */
  append(layer: string | number, k: Tensor, v: Tensor): [Tensor, Tensor] {
    const prev = this.kv.get(layer);
    const next: [Tensor, Tensor] = prev ? [cat([prev[0], k], -2), cat([prev[1], v], -2)] : [k, v];
    keep(next[0]);
    keep(next[1]);
    this.kv.set(layer, next);
    if (prev) for (const t of prev) if (!next.includes(t)) t.dispose();
    return next;
  }

  /** Any other per-layer state a model carries between steps. */
  get(key: string): Tensor | undefined {
    return this.extra.get(key);
  }

  set(key: string, t: Tensor): void {
    const prev = this.extra.get(key);
    this.extra.set(key, keep(t));
    if (prev && prev !== t) prev.dispose();
  }

  /** Host-side state (plain values, e.g. the last token ids an Engram layer hashes over). */
  getHost<T>(key: string): T | undefined {
    return this.host.get(key) as T | undefined;
  }

  setHost(key: string, value: unknown): void {
    this.host.set(key, value);
  }

  dispose(): void {
    this.host.clear();
    for (const [k, v] of this.kv.values()) {
      k.dispose();
      v.dispose();
    }
    for (const t of this.extra.values()) t.dispose();
    this.kv.clear();
    this.extra.clear();
  }

  [Symbol.dispose](): void {
    this.dispose();
  }
}
