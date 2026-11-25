import type { BinaryOp, ReduceOp, UnaryOp } from "./types.ts";

/**
 * WGSL sources. Every kernel takes an `info: array<u32>` storage buffer with sizes, shapes
 * and strides (floats are bitcast), so one pipeline serves every shape.
 */

export const WG = 256;
export const TILE = 16;

const LINEAR_ID = /* wgsl */ `
fn linearId(gid: vec3u, nwg: vec3u) -> u32 { return gid.x + gid.y * nwg.x * ${WG}u; }
`;

// WGSL rejects -inf in constant expressions (even via bitcast), so max starts from the lowest
// finite f32. Only differs from the CPU's -Infinity start for rows that are all -inf.
const NEG_INF = "bitcast<f32>(0xff7fffffu)";

const UNARY_EXPR: Record<UnaryOp, string> = {
  neg: "-x",
  exp: "exp(x)",
  log: "log(x)",
  sqrt: "sqrt(x)",
  relu: "max(x, 0.0)",
  step: "select(0.0, 1.0, x > 0.0)",
  sigmoid: "1.0 / (1.0 + exp(-x))",
  // Clamp keeps the exp-based tanh implementations some drivers use from overflowing to NaN.
  tanh: "tanh(clamp(x, -15.0, 15.0))",
  abs: "abs(x)",
  sign: "sign(x)",
  square: "x * x",
  recip: "1.0 / x",
  pow: "powf(x, p)",
};

const POWF = /* wgsl */ `
fn powf(x: f32, p: f32) -> f32 {
  if (p == 0.0) { return 1.0; }
  if (p == round(p)) {
    let r = pow(abs(x), p);
    if (x < 0.0 && (i32(p) % 2) != 0) { return -r; }
    return r;
  }
  return pow(x, p);
}
`;

export function unaryKernel(op: UnaryOp): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
${op === "pow" ? POWF : ""}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let x = a[i];
  let p = bitcast<f32>(info[1]);
  out[i] = ${UNARY_EXPR[op]};
}`;
}

const BINARY_EXPR: Record<BinaryOp, string> = {
  add: "x + y",
  sub: "x - y",
  mul: "x * y",
  div: "x / y",
  max: "select(y, x, x > y)",
  min: "select(y, x, x < y)",
  eq: "select(0.0, 1.0, x == y)",
  gt: "select(0.0, 1.0, x > y)",
  ge: "select(0.0, 1.0, x >= y)",
  lt: "select(0.0, 1.0, x < y)",
};

/** info: [n, rank, shape[rank], aStrides[rank], bStrides[rank], scalarBits] */
export function binaryKernel(op: BinaryOp, scalar: boolean): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
${scalar ? "" : "@group(0) @binding(3) var<storage, read> b: array<f32>;"}
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let rank = info[1];
  var rem = i;
  var ao = 0u;
  var bo = 0u;
  for (var d = i32(rank) - 1; d >= 0; d--) {
    let ud = u32(d);
    let s = info[2u + ud];
    let c = rem % s;
    rem = rem / s;
    ao += c * info[2u + rank + ud];
    bo += c * info[2u + 2u * rank + ud];
  }
  let x = a[ao];
  let y = ${scalar ? "bitcast<f32>(info[2u + 3u * rank])" : "b[bo]"};
  out[i] = ${BINARY_EXPR[op]};
}`;
}

/** info: [n, rank, shape[rank], strides[rank]] */
export const STRIDED_COPY = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let rank = info[1];
  var rem = i;
  var ao = 0u;
  for (var d = i32(rank) - 1; d >= 0; d--) {
    let ud = u32(d);
    let s = info[2u + ud];
    let c = rem % s;
    rem = rem / s;
    ao += c * info[2u + rank + ud];
  }
  out[i] = a[ao];
}`;

/** info: [n, valueBits] */
export const FILL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  out[i] = bitcast<f32>(info[1]);
}`;

/** info: [n * classes, classes] */
export const ONE_HOT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let c = info[1];
  out[i] = select(0.0, 1.0, i32(round(a[i / c])) == i32(i % c));
}`;

/** info: [total, dim, inner, n]; a[outer, dim, inner], b = index[n]. */
export const GATHER = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let dim = info[1]; let inner = info[2]; let n = info[3];
  let j = i % inner;
  let row = i / inner;
  let o = row / n;
  let r = i32(round(b[row % n]));
  if (r < 0 || u32(r) >= dim) { out[i] = 0.0; return; }
  out[i] = a[(o * dim + u32(r)) * inner + j];
}`;

// info: [total, dim, inner, n]; one thread per gradient element. WGSL has no float atomics,
// so the add is a compare-exchange loop on the bits. out must be zero-filled first.
export const SCATTER_ADD = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<atomic<u32>>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let dim = info[1]; let inner = info[2]; let n = info[3];
  let j = i % inner;
  let row = i / inner;
  let o = row / n;
  let r = i32(round(b[row % n]));
  if (r < 0 || u32(r) >= dim) { return; }
  let k = (o * dim + u32(r)) * inner + j;
  let v = a[i];
  var old = atomicLoad(&out[k]);
  loop {
    let res = atomicCompareExchangeWeak(&out[k], old, bitcast<u32>(bitcast<f32>(old) + v));
    if (res.exchanged) { break; }
    old = res.old_value;
  }
}`;

// info: [total, aInner, bInner]
export const CONCAT = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let aI = info[1]; let bI = info[2];
  let o = i / (aI + bI);
  let j = i % (aI + bI);
  if (j < aI) { out[i] = a[o * aI + j]; } else { out[i] = b[o * bI + j - aI]; }
}`;

// info: [nOut, nRed, kRank, rRank, kShape, kStrides, rShape, rStrides]
const REDUCE_OFFSETS = /* wgsl */ `
fn keptOffset(o: u32) -> u32 {
  let k = info[2];
  var rem = o;
  var off = 0u;
  for (var d = i32(k) - 1; d >= 0; d--) {
    let s = info[4u + u32(d)];
    let c = rem % s;
    rem = rem / s;
    off += c * info[4u + k + u32(d)];
  }
  return off;
}
fn redOffset(r: u32) -> u32 {
  let k = info[2];
  let base = 4u + 2u * k;
  let rr = info[3];
  var rem = r;
  var off = 0u;
  for (var d = i32(rr) - 1; d >= 0; d--) {
    let s = info[base + u32(d)];
    let c = rem % s;
    rem = rem / s;
    off += c * info[base + rr + u32(d)];
  }
  return off;
}
`;

/** One thread per output - best when the reduced extent is small. */
export function reduceKernel(op: ReduceOp): string {
  const init = op === "sum" ? "0.0" : NEG_INF;
  const step =
    op === "sum"
      ? "acc += v;"
      : `if (v > acc) { acc = v; best = r; }`;
  const result = op === "argmax" ? "f32(best)" : "acc";
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
${REDUCE_OFFSETS}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let o = linearId(gid, nwg);
  if (o >= info[0]) { return; }
  let base = keptOffset(o);
  var acc = ${init};
  var best = 0u;
  for (var r = 0u; r < info[1]; r++) {
    let v = a[base + redOffset(r)];
    ${step}
  }
  out[o] = ${result};
}`;
}

/** One workgroup per output with a shared-memory tree - for long reductions. */
export function reduceWgKernel(op: ReduceOp): string {
  const init = op === "sum" ? "0.0" : NEG_INF;
  const local =
    op === "sum" ? "acc += v;" : "if (v > acc) { acc = v; best = r; }";
  // Ties pick the lower index so argmax matches the CPU's first-occurrence rule.
  const merge =
    op === "sum"
      ? "sv[l] += sv[l + s];"
      : `let ov = sv[l + s]; let oi = si[l + s];
         if (ov > sv[l] || (ov == sv[l] && oi < si[l])) { sv[l] = ov; si[l] = oi; }`;
  const result = op === "argmax" ? "f32(si[0])" : "sv[0]";
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> sv: array<f32, ${WG}>;
var<workgroup> si: array<u32, ${WG}>;
${REDUCE_OFFSETS}
@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) l: u32, @builtin(num_workgroups) nwg: vec3u) {
  let o = wid.x + wid.y * nwg.x;
  let valid = o < info[0];
  var acc = ${init};
  var best = 0xffffffffu;
  if (valid) {
    let base = keptOffset(o);
    for (var r = l; r < info[1]; r += ${WG}u) {
      let v = a[base + redOffset(r)];
      ${local}
    }
  }
  sv[l] = acc;
  si[l] = best;
  workgroupBarrier();
  for (var s = ${WG / 2}u; s > 0u; s = s >> 1u) {
    if (l < s) {
      ${merge}
    }
    workgroupBarrier();
  }
  if (valid && l == 0u) { out[o] = ${result}; }
}`;
}

/** info: [batch, m, k, n, aB, aM, aK, bB, bK, bN]. Classic shared-memory tiling. */
export const MATMUL = /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> As: array<f32, ${TILE * TILE}>;
var<workgroup> Bs: array<f32, ${TILE * TILE}>;
@compute @workgroup_size(${TILE}, ${TILE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let M = info[1]; let K = info[2]; let N = info[3];
  let aB = info[4]; let aM = info[5]; let aK = info[6];
  let bB = info[7]; let bK = info[8]; let bN = info[9];
  let t = wid.z;
  let row = wid.y * ${TILE}u + lid.y;
  let col = wid.x * ${TILE}u + lid.x;
  let aBase = t * aB;
  let bBase = t * bB;
  var acc = 0.0;
  for (var k0 = 0u; k0 < K; k0 += ${TILE}u) {
    let ak = k0 + lid.x;
    var av = 0.0;
    if (row < M && ak < K) { av = a[aBase + row * aM + ak * aK]; }
    As[lid.y * ${TILE}u + lid.x] = av;
    let bk = k0 + lid.y;
    var bv = 0.0;
    if (bk < K && col < N) { bv = b[bBase + bk * bK + col * bN]; }
    Bs[lid.y * ${TILE}u + lid.x] = bv;
    workgroupBarrier();
    for (var k = 0u; k < ${TILE}u; k++) {
      acc += As[lid.y * ${TILE}u + k] * Bs[k * ${TILE}u + lid.x];
    }
    workgroupBarrier();
  }
  if (row < M && col < N) { out[(t * M + row) * N + col] = acc; }
}`;

/** Element `e` (row-major) of a quantized matrix: `q` packed words, `s` scales, `group` from info. */
function dequantFn(bits: number): string {
  const per = 32 / bits;
  return /* wgsl */ `
fn dq(e: u32, group: u32) -> f32 {
  // extractBits on i32 sign-extends the lane.
  let v = extractBits(bitcast<i32>(q[e / ${per}u]), (e % ${per}u) * ${bits}u, ${bits}u);
  return f32(v) * s[e / group];
}`;
}

/** info: [total, rows, cols, groupSize]; q packed [rows, cols], b = index[n], s scales. */
export function qgatherKernel(bits: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
@group(0) @binding(4) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
${LINEAR_ID}
${dequantFn(bits)}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = linearId(gid, nwg);
  if (i >= info[0]) { return; }
  let rows = info[1]; let cols = info[2];
  let r = i32(round(b[i / cols]));
  if (r < 0 || u32(r) >= rows) { out[i] = 0.0; return; }
  out[i] = dq(u32(r) * cols + i % cols, info[3]);
}`;
}

/**
 * info: [m, k, n, groupSize]; out[m, n] = x[m, k] @ W[n, k]ᵀ with W quantized. Same tiling as
 * MATMUL; each thread loads W along k (contiguous in memory) and stores it transposed.
 */
export function qmatmulKernel(bits: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> info: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> q: array<u32>;
@group(0) @binding(4) var<storage, read> s: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> As: array<f32, ${TILE * TILE}>;
var<workgroup> Bs: array<f32, ${TILE * TILE}>;
${dequantFn(bits)}
@compute @workgroup_size(${TILE}, ${TILE})
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let M = info[0]; let K = info[1]; let N = info[2]; let group = info[3];
  let row = wid.y * ${TILE}u + lid.y;
  let col = wid.x * ${TILE}u + lid.x;
  let wRow = wid.x * ${TILE}u + lid.y;
  var acc = 0.0;
  for (var k0 = 0u; k0 < K; k0 += ${TILE}u) {
    let kk = k0 + lid.x;
    var av = 0.0;
    if (row < M && kk < K) { av = x[row * K + kk]; }
    As[lid.y * ${TILE}u + lid.x] = av;
    var bv = 0.0;
    if (wRow < N && kk < K) { bv = dq(wRow * K + kk, group); }
    Bs[lid.x * ${TILE}u + lid.y] = bv;
    workgroupBarrier();
    for (var k = 0u; k < ${TILE}u; k++) {
      acc += As[lid.y * ${TILE}u + k] * Bs[k * ${TILE}u + lid.x];
    }
    workgroupBarrier();
  }
  if (row < M && col < N) { out[row * N + col] = acc; }
}`;
}
