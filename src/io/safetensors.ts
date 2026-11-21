import type { StateDict, TensorEntry } from "../nn/module.ts";
import { type QuantizedData, isQuantized } from "../quant/core.ts";
import { bf16ToF32, f16ToF32, f32ToF16 } from "./dtype.ts";

/**
 * safetensors (https://github.com/huggingface/safetensors): an 8-byte little-endian header
 * length, a JSON header of { name: { dtype, shape, data_offsets } } plus optional string
 * metadata, then the raw little-endian tensor bytes.
 *
 * Quantized weights are stored as two plain tensors so other tools can read them: the
 * integers (`I8` [rows, cols] for int8, `U8` [rows, cols / 2] for int4, low nibble first)
 * and `<name>.scales` (`F16` [rows, groups]), listed in the `hyperfield.quant` metadata.
 * The integer bytes are exactly the packed u32 words the kernels read.
 */

export type SafetensorsDtype = "F64" | "F32" | "F16" | "BF16" | "I64" | "I32" | "I16" | "I8" | "U64" | "U32" | "U16" | "U8" | "BOOL";

export interface SafetensorsTensor {
  dtype: SafetensorsDtype;
  shape: number[];
  /** Raw bytes (a view into the file). */
  bytes: Uint8Array;
}

export interface Safetensors {
  tensors: Record<string, SafetensorsTensor>;
  metadata: Record<string, string>;
}

/** Metadata key listing the quantized entries: JSON { name: { bits, groupSize } }. */
export const QUANT_METADATA = "hyperfield.quant";

const ITEM_BYTES: Record<SafetensorsDtype, number> = { F64: 8, F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, I16: 2, I8: 1, U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1 };

function asBytes(bytes: ArrayBuffer | Uint8Array): Uint8Array {
  return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
}

export function readSafetensors(input: ArrayBuffer | Uint8Array): Safetensors {
  const bytes = asBytes(input);
  if (bytes.length < 8) throw new Error("safetensors: file too short");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const headerLen = Number(view.getBigUint64(0, true));
  if (8 + headerLen > bytes.length) throw new Error("safetensors: header runs past the end of the file");
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen))) as Record<string, unknown>;
  const data = bytes.subarray(8 + headerLen);
  const tensors: Record<string, SafetensorsTensor> = {};
  let metadata: Record<string, string> = {};
  for (const [name, v] of Object.entries(header)) {
    if (name === "__metadata__") {
      metadata = (v ?? {}) as Record<string, string>;
      continue;
    }
    const { dtype, shape, data_offsets: [begin, end] } = v as { dtype: SafetensorsDtype; shape: number[]; data_offsets: [number, number] };
    if (!(dtype in ITEM_BYTES)) throw new Error(`safetensors: ${name} has unsupported dtype ${dtype}`);
    const n = shape.reduce((a, b) => a * b, 1);
    if (end - begin !== n * ITEM_BYTES[dtype] || end > data.length) throw new Error(`safetensors: ${name} offsets do not match ${dtype}[${shape}]`);
    tensors[name] = { dtype, shape, bytes: data.subarray(begin, end) };
  }
  return { tensors, metadata };
}

/** Any numeric dtype as f32 (64-bit ints lose precision past 2^24, as everywhere else). */
export function toFloat32({ dtype, bytes }: SafetensorsTensor): Float32Array {
  if (dtype === "F32") {
    // Zero copy when the view is aligned.
    return bytes.byteOffset % 4 === 0 ? new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4) : new Float32Array(bytes.slice().buffer);
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const k = ITEM_BYTES[dtype];
  const out = new Float32Array(bytes.length / k);
  const read: Record<Exclude<SafetensorsDtype, "F32">, (at: number) => number> = {
    F64: (at) => v.getFloat64(at, true),
    F16: (at) => f16ToF32(v.getUint16(at, true)),
    BF16: (at) => bf16ToF32(v.getUint16(at, true)),
    I64: (at) => Number(v.getBigInt64(at, true)),
    U64: (at) => Number(v.getBigUint64(at, true)),
    I32: (at) => v.getInt32(at, true),
    U32: (at) => v.getUint32(at, true),
    I16: (at) => v.getInt16(at, true),
    U16: (at) => v.getUint16(at, true),
    I8: (at) => v.getInt8(at),
    U8: (at) => v.getUint8(at),
    BOOL: (at) => v.getUint8(at),
  };
  const f = read[dtype];
  for (let i = 0; i < out.length; i++) out[i] = f(i * k);
  return out;
}

export interface LoadSafetensorsOptions {
  /** Only keep entries under this prefix (and strip it), e.g. "model.". */
  prefix?: string;
}

/** A safetensors file as a state dict: f32 entries, plus quantized ones from `hyperfield.quant`. */
export function loadSafetensors(input: ArrayBuffer | Uint8Array, { prefix = "" }: LoadSafetensorsOptions = {}): StateDict {
  const { tensors, metadata } = readSafetensors(input);
  const quant = JSON.parse(metadata[QUANT_METADATA] ?? "{}") as Record<string, { bits: 4 | 8; groupSize: number }>;
  const scaleNames = new Set(Object.keys(quant).map((n) => `${n}.scales`));
  const out: StateDict = {};
  for (const [name, t] of Object.entries(tensors)) {
    if (scaleNames.has(name) || !name.startsWith(prefix)) continue;
    const key = name.slice(prefix.length);
    const q = quant[name];
    if (!q) {
      out[key] = { shape: t.shape, data: toFloat32(t) };
      continue;
    }
    const s = tensors[`${name}.scales`];
    const expected = q.bits === 8 ? "I8" : "U8";
    if (!s || s.dtype !== "F16" || t.dtype !== expected || t.shape.length !== 2) throw new Error(`safetensors: ${name} is not a valid int${q.bits} weight`);
    const cols = q.bits === 8 ? t.shape[1] : t.shape[1] * 2;
    const words = t.bytes.byteOffset % 4 === 0 ? new Uint32Array(t.bytes.buffer, t.bytes.byteOffset, t.bytes.length / 4) : new Uint32Array(t.bytes.slice().buffer);
    out[key] = { shape: [t.shape[0], cols], bits: q.bits, groupSize: q.groupSize, packed: words, scales: toFloat32(s) } satisfies QuantizedData;
  }
  return out;
}

/** Write a state dict (f32 and quantized entries) as a safetensors file. */
export function saveSafetensors(state: StateDict, metadata: Record<string, string> = {}): Uint8Array {
  const parts: { name: string; dtype: SafetensorsDtype; shape: number[]; bytes: Uint8Array }[] = [];
  const quant: Record<string, { bits: number; groupSize: number }> = {};
  for (const [name, e] of Object.entries(state)) {
    if (isQuantized(e)) {
      quant[name] = { bits: e.bits, groupSize: e.groupSize };
      const [rows, cols] = e.shape;
      const packed = new Uint8Array(e.packed.buffer, e.packed.byteOffset, e.packed.byteLength);
      parts.push({ name, dtype: e.bits === 8 ? "I8" : "U8", shape: e.bits === 8 ? [rows, cols] : [rows, cols / 2], bytes: packed });
      const half = new Uint16Array(e.scales.length);
      for (let i = 0; i < half.length; i++) half[i] = f32ToF16(e.scales[i]);
      parts.push({ name: `${name}.scales`, dtype: "F16", shape: [rows, cols / e.groupSize], bytes: new Uint8Array(half.buffer) });
    } else {
      const d = (e as TensorEntry).data;
      parts.push({ name, dtype: "F32", shape: [...e.shape], bytes: new Uint8Array(d.buffer, d.byteOffset, d.byteLength) });
    }
  }
  const meta = { ...metadata, ...(Object.keys(quant).length ? { [QUANT_METADATA]: JSON.stringify(quant) } : {}) };
  const header: Record<string, unknown> = Object.keys(meta).length ? { __metadata__: meta } : {};
  // f16 scales last, so every other tensor starts 4-byte aligned and loads without a copy.
  parts.sort((a, b) => Number(a.dtype === "F16") - Number(b.dtype === "F16"));
  let offset = 0;
  for (const p of parts) {
    header[p.name] = { dtype: p.dtype, shape: p.shape, data_offsets: [offset, offset + p.bytes.length] };
    offset += p.bytes.length;
  }
  const raw = new TextEncoder().encode(JSON.stringify(header));
  const head = new Uint8Array(Math.ceil(raw.length / 8) * 8).fill(0x20); // space-padded: data stays 8-byte aligned
  head.set(raw);
  const out = new Uint8Array(8 + head.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(head.length), true);
  out.set(head, 8);
  let at = 8 + head.length;
  for (const p of parts) {
    out.set(p.bytes, at);
    at += p.bytes.length;
  }
  return out;
}
