import { expect } from "vitest";
import * as hf from "../../src/index.ts";

export function close(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-5): void {
  expect(actual.length).toBe(expected.length);
  for (let i = 0; i < expected.length; i++) {
    const a = actual[i];
    const e = expected[i];
    const err = Math.abs(a - e) / Math.max(1, Math.abs(e));
    if (!(err <= tol)) throw new Error(`index ${i}: got ${a}, expected ${e} (rel err ${err.toExponential(2)} > ${tol})`);
  }
}

export function vals(t: hf.Tensor): number[] {
  return Array.from(t.dataSync());
}

/**
 * Central-difference gradient check on the CPU backend. `f` maps inputs to any tensor; the
 * check runs on sum(f(inputs) * w) with fixed random weights so every output element matters.
 */
export function gradcheck(f: (...xs: hf.Tensor[]) => hf.Tensor, shapes: number[][], { eps = 1e-2, tol = 2e-2, seed = 1, positive = false } = {}): void {
  hf.scope(() => {
    const rng = new hf.Rng(seed);
    const inputs = shapes.map((s) => {
      const n = s.reduce((a, b) => a * b, 1);
      const data = Float32Array.from({ length: n }, () => (positive ? 0.5 + rng.next() : rng.normal()));
      return hf.tensor(data, s, { requiresGrad: true });
    });
    const out0 = f(...inputs);
    const w = hf.tensor(Float32Array.from({ length: out0.size }, () => rng.normal()), out0.shape);
    const objective = (xs: hf.Tensor[]) => f(...xs).mul(w).sum();
    objective(inputs).backward();
    inputs.forEach((inp, k) => {
      const analytic = inp.grad!.dataSync();
      const base = inp.dataSync();
      const numeric = new Float32Array(base.length);
      for (let i = 0; i < base.length; i++) {
        const eval1 = (delta: number) =>
          hf.noGrad(() => {
            const d = new Float32Array(base);
            d[i] += delta;
            const xs = inputs.map((t, j) => (j === k ? hf.tensor(d, t.shape) : t));
            return objective(xs).dataSync()[0];
          });
        numeric[i] = (eval1(eps) - eval1(-eps)) / (2 * eps);
      }
      try {
        close(analytic, numeric, tol);
      } catch (e) {
        throw new Error(`input ${k}: ${(e as Error).message}`);
      }
    });
  });
}
