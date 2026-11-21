import type { StateDict } from "../nn/module.ts";
import { readZip } from "./zip.ts";

/**
 * Reads PyTorch checkpoints written by `torch.save` (the zip format, torch >= 1.6) without
 * Python: a small pickle VM rebuilds the object tree and tensors become views of their
 * storage files. Only plain data and tensors are understood - any other class comes back as
 * a `PickleObject` placeholder, and nothing in the file is ever executed.
 */

export interface TorchTensor {
  readonly dtype: TorchDtype;
  readonly shape: number[];
  /** Values converted to f32 (a zero-copy view when the storage is aligned little-endian f32). */
  readonly data: Float32Array;
}

export type TorchDtype = "float32" | "float64" | "float16" | "bfloat16" | "int64" | "int32" | "int16" | "int8" | "uint8" | "bool";

/** A class instance or call the reader does not know, kept for inspection. */
export class PickleObject {
  readonly name: string;
  readonly args: unknown[];
  state: unknown = undefined;
  constructor(name: string, args: unknown[]) {
    this.name = name;
    this.args = args;
  }
}

const STORAGE_DTYPES: Record<string, TorchDtype> = {
  FloatStorage: "float32",
  DoubleStorage: "float64",
  HalfStorage: "float16",
  BFloat16Storage: "bfloat16",
  LongStorage: "int64",
  IntStorage: "int32",
  ShortStorage: "int16",
  CharStorage: "int8",
  ByteStorage: "uint8",
  BoolStorage: "bool",
};

const DTYPE_NAMES: Record<string, TorchDtype> = {
  float32: "float32", float: "float32", float64: "float64", double: "float64", float16: "float16", half: "float16",
  bfloat16: "bfloat16", int64: "int64", long: "int64", int32: "int32", int: "int32", int16: "int16", short: "int16",
  int8: "int8", uint8: "uint8", bool: "bool",
};

const ITEM_BYTES: Record<TorchDtype, number> = {
  float32: 4, float64: 8, float16: 2, bfloat16: 2, int64: 8, int32: 4, int16: 2, int8: 1, uint8: 1, bool: 1,
};

class Global {
  readonly name: string;
  constructor(name: string) {
    this.name = name;
  }
}

interface StorageRefDesc {
  key: string;
  dtype: TorchDtype;
}

export interface LoadTorchOptions {
  /** Keep only entries under this dotted prefix and strip it, e.g. "model." for a training checkpoint. */
  prefix?: string;
}

/**
 * Tensors of a `torch.save` file as a flat state dict. Nested dicts are flattened with dotted
 * keys, so `torch.save({"model": sd, "step": 3})` gives "model.embedding.weight", ...
 */
export function loadTorch(bytes: ArrayBuffer | Uint8Array, { prefix = "" }: LoadTorchOptions = {}): StateDict {
  const out: StateDict = {};
  const walk = (v: unknown, path: string) => {
    if (isTorchTensor(v)) {
      if (path.startsWith(prefix)) out[path.slice(prefix.length)] = { shape: v.shape, data: v.data };
    } else if (v instanceof Map) {
      for (const [k, x] of v) walk(x, path ? `${path}.${String(k)}` : String(k));
    } else if (Array.isArray(v)) {
      v.forEach((x, i) => walk(x, path ? `${path}.${i}` : String(i)));
    }
  };
  walk(readTorch(bytes), "");
  return out;
}

/** The unpickled object tree: dicts are `Map`s, tuples and lists arrays, tensors `TorchTensor`s. */
export function readTorch(bytes: ArrayBuffer | Uint8Array): unknown {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const zip = readZip(u8);
  const pklName = [...zip.keys()].find((n) => n === "data.pkl" || n.endsWith("/data.pkl"));
  if (!pklName) {
    if (u8[0] === 0x80) throw new Error("readTorch: legacy (pre-1.6, non-zip) torch.save files are not supported");
    throw new Error("readTorch: no data.pkl in the archive - not a torch.save file?");
  }
  const root = pklName.slice(0, -"data.pkl".length);
  const order = zip.get(`${root}byteorder`);
  if (order && new TextDecoder().decode(order).trim() !== "little") throw new Error("readTorch: big-endian checkpoints are not supported");
  const storages = new Map<string, Uint8Array>();
  const storage = (desc: StorageRefDesc): Uint8Array => {
    let s = storages.get(desc.key);
    if (!s) {
      const file = zip.get(`${root}data/${desc.key}`);
      if (!file) throw new Error(`readTorch: missing storage ${root}data/${desc.key}`);
      s = file;
      storages.set(desc.key, s);
    }
    return s;
  };
  return unpickle(zip.get(pklName)!, storage);
}

function isTorchTensor(v: unknown): v is TorchTensor {
  return v instanceof TensorValue;
}

class TensorValue implements TorchTensor {
  readonly dtype: TorchDtype;
  readonly shape: number[];
  readonly data: Float32Array;
  constructor(dtype: TorchDtype, shape: number[], data: Float32Array) {
    this.dtype = dtype;
    this.shape = shape;
    this.data = data;
  }
}

function rebuildTensor(bytes: Uint8Array, dtype: TorchDtype, offset: number, shape: number[], strides: number[]): TensorValue {
  const n = shape.reduce((a, b) => a * b, 1);
  let contiguous = true;
  for (let d = shape.length - 1, s = 1; d >= 0; d--) {
    if (shape[d] !== 1 && strides[d] !== s) contiguous = false;
    s *= shape[d];
  }
  const item = ITEM_BYTES[dtype];
  if (dtype === "float32" && contiguous && (bytes.byteOffset + offset * 4) % 4 === 0) {
    return new TensorValue(dtype, shape, new Float32Array(bytes.buffer, bytes.byteOffset + offset * 4, n));
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const read = (i: number): number => {
    const at = i * item;
    switch (dtype) {
      case "float32": return view.getFloat32(at, true);
      case "float64": return view.getFloat64(at, true);
      case "float16": return f16(view.getUint16(at, true));
      case "bfloat16": return bf16(view.getUint16(at, true));
      case "int64": return Number(view.getBigInt64(at, true));
      case "int32": return view.getInt32(at, true);
      case "int16": return view.getInt16(at, true);
      case "int8": return view.getInt8(at);
      default: return view.getUint8(at);
    }
  };
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let rem = i;
    let el = offset;
    for (let d = shape.length - 1; d >= 0; d--) {
      const c = rem % shape[d];
      rem = (rem - c) / shape[d];
      el += c * strides[d];
    }
    out[i] = read(el);
  }
  return new TensorValue(dtype, shape, out);
}

const f32Box = new Float32Array(1);
const u32Box = new Uint32Array(f32Box.buffer);

function bf16(bits: number): number {
  u32Box[0] = bits << 16;
  return f32Box[0];
}

function f16(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * 2 ** (exp - 15) * (1 + frac / 1024);
}

// ---- pickle ------------------------------------------------------------------------------

const MARK = Symbol("mark");

/** Protocol 2-5 subset used by torch.save. */
function unpickle(buf: Uint8Array, storage: (d: StorageRefDesc) => Uint8Array): unknown {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const text = new TextDecoder();
  const stack: unknown[] = [];
  const memo = new Map<number, unknown>();
  let pos = 0;
  const u8 = () => buf[pos++];
  const u16 = () => ((pos += 2), view.getUint16(pos - 2, true));
  const u32 = () => ((pos += 4), view.getUint32(pos - 4, true));
  const i32 = () => ((pos += 4), view.getInt32(pos - 4, true));
  const u64 = () => {
    const v = Number(view.getBigUint64(pos, true));
    pos += 8;
    return v;
  };
  const bytes = (n: number) => ((pos += n), buf.subarray(pos - n, pos));
  const line = () => {
    const end = buf.indexOf(0x0a, pos);
    const s = text.decode(buf.subarray(pos, end));
    pos = end + 1;
    return s;
  };
  const popMark = (): unknown[] => {
    let i = stack.length - 1;
    while (i >= 0 && stack[i] !== MARK) i--;
    if (i < 0) throw new Error("unpickle: MARK not found");
    const items = stack.splice(i + 1);
    stack.pop();
    return items;
  };
  const top = () => stack[stack.length - 1];
  const setItems = (target: unknown, items: unknown[]) => {
    if (target instanceof Map) for (let i = 0; i < items.length; i += 2) target.set(items[i], items[i + 1]);
  };

  while (pos < buf.length) {
    const op = u8();
    switch (op) {
      case 0x80: pos++; break; // PROTO
      case 0x95: pos += 8; break; // FRAME
      case 0x2e: return stack.pop(); // STOP
      case 0x28: stack.push(MARK); break; // MARK
      case 0x29: stack.push([]); break; // EMPTY_TUPLE
      case 0x5d: stack.push([]); break; // EMPTY_LIST
      case 0x7d: stack.push(new Map()); break; // EMPTY_DICT
      case 0x74: stack.push(popMark()); break; // TUPLE
      case 0x6c: stack.push(popMark()); break; // LIST
      case 0x64: { const m = new Map(); setItems(m, popMark()); stack.push(m); break; } // DICT
      case 0x85: stack.push([stack.pop()]); break; // TUPLE1
      case 0x86: { const b = stack.pop(); const a = stack.pop(); stack.push([a, b]); break; } // TUPLE2
      case 0x87: { const c = stack.pop(); const b = stack.pop(); const a = stack.pop(); stack.push([a, b, c]); break; } // TUPLE3
      case 0x61: { const v = stack.pop(); (top() as unknown[]).push(v); break; } // APPEND
      case 0x65: { const items = popMark(); (top() as unknown[]).push(...items); break; } // APPENDS
      case 0x73: { const v = stack.pop(); const k = stack.pop(); setItems(top(), [k, v]); break; } // SETITEM
      case 0x75: { const items = popMark(); setItems(top(), items); break; } // SETITEMS
      case 0x4e: stack.push(null); break; // NONE
      case 0x88: stack.push(true); break; // NEWTRUE
      case 0x89: stack.push(false); break; // NEWFALSE
      case 0x4b: stack.push(u8()); break; // BININT1
      case 0x4d: stack.push(u16()); break; // BININT2
      case 0x4a: stack.push(i32()); break; // BININT
      case 0x8a: { // LONG1
        const n = u8();
        let v = 0n;
        for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(buf[pos + i]);
        if (n && buf[pos + n - 1] & 0x80) v -= 1n << BigInt(8 * n);
        pos += n;
        stack.push(Number(v));
        break;
      }
      case 0x47: stack.push(((pos += 8), view.getFloat64(pos - 8, false))); break; // BINFLOAT
      case 0x58: stack.push(text.decode(bytes(u32()))); break; // BINUNICODE
      case 0x8c: stack.push(text.decode(bytes(u8()))); break; // SHORT_BINUNICODE
      case 0x8d: stack.push(text.decode(bytes(u64()))); break; // BINUNICODE8
      case 0x55: stack.push(text.decode(bytes(u8()))); break; // SHORT_BINSTRING
      case 0x54: stack.push(text.decode(bytes(u32()))); break; // BINSTRING
      case 0x43: stack.push(bytes(u8()).slice()); break; // SHORT_BINBYTES
      case 0x42: stack.push(bytes(u32()).slice()); break; // BINBYTES
      case 0x8e: stack.push(bytes(u64()).slice()); break; // BINBYTES8
      case 0x71: memo.set(u8(), top()); break; // BINPUT
      case 0x72: memo.set(u32(), top()); break; // LONG_BINPUT
      case 0x94: memo.set(memo.size, top()); break; // MEMOIZE
      case 0x68: stack.push(memo.get(u8())); break; // BINGET
      case 0x6a: stack.push(memo.get(u32())); break; // LONG_BINGET
      case 0x63: { const mod = line(); stack.push(new Global(`${mod}.${line()}`)); break; } // GLOBAL
      case 0x93: { const name = stack.pop(); const mod = stack.pop(); stack.push(new Global(`${mod}.${name}`)); break; } // STACK_GLOBAL
      case 0x51: { // BINPERSID
        const pid = stack.pop() as unknown[];
        // ("storage", storage_type, key, location, numel)
        if (!Array.isArray(pid) || pid[0] !== "storage") throw new Error(`unpickle: unknown persistent id ${String(pid?.[0])}`);
        const dtype = pid[1] instanceof Global ? dtypeOf(pid[1].name) : undefined;
        if (!dtype) throw new Error(`unpickle: unknown storage type ${pid[1] instanceof Global ? pid[1].name : String(pid[1])}`);
        stack.push({ key: String(pid[2]), dtype } satisfies StorageRefDesc);
        break;
      }
      case 0x52: { // REDUCE
        const args = stack.pop() as unknown[];
        const fn = stack.pop();
        stack.push(call(fn, args, storage));
        break;
      }
      case 0x81: { // NEWOBJ
        const args = stack.pop() as unknown[];
        const cls = stack.pop();
        stack.push(call(cls, args, storage));
        break;
      }
      case 0x62: { // BUILD
        const state = stack.pop();
        const obj = top();
        if (obj instanceof PickleObject) obj.state = state;
        break;
      }
      default:
        throw new Error(`unpickle: unsupported opcode 0x${op.toString(16)} at byte ${pos - 1}`);
    }
  }
  throw new Error("unpickle: missing STOP");
}

function call(fn: unknown, args: unknown[], storage: (d: StorageRefDesc) => Uint8Array): unknown {
  if (!(fn instanceof Global)) return new PickleObject("<call>", args);
  const name = fn.name;
  switch (name) {
    case "collections.OrderedDict":
    case "builtins.dict":
      return new Map(Array.isArray(args[0]) ? (args[0] as [unknown, unknown][]) : []);
    case "torch._utils._rebuild_tensor_v2":
    case "torch._utils._rebuild_tensor": {
      const [desc, offset, shape, strides] = args as [StorageRefDesc, number, number[], number[]];
      return rebuildTensor(storage(desc), desc.dtype, offset, [...shape], [...strides]);
    }
    case "torch._utils._rebuild_parameter":
    case "torch._utils._rebuild_parameter_with_state":
      return args[0];
  }
  return new PickleObject(name, args);
}

/** dtype of a storage class global ("torch.FloatStorage") or dtype global ("torch.float32"). */
function dtypeOf(name: string): TorchDtype | undefined {
  const bare = name.replace(/^torch\./, "");
  return STORAGE_DTYPES[bare] ?? DTYPE_NAMES[bare];
}
