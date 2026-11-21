import { type HostArray, TensorDataset } from "./dataset.ts";

/** The four XOR points, x [4, 2] and y [4, 1] (also usable as class labels). */
export function xor(): TensorDataset<"x" | "y"> {
  return new TensorDataset({
    x: { data: Float32Array.from([0, 0, 0, 1, 1, 0, 1, 1]), shape: [4, 2] },
    y: { data: Float32Array.from([0, 1, 1, 0]), shape: [4, 1] },
  });
}

/**
 * Fetch bytes and gunzip them if they are gzip data (DecompressionStream, no dependencies).
 * Sniffs the magic bytes rather than trusting the extension, since some servers send `.gz`
 * files with `Content-Encoding: gzip` and the browser has already decompressed them.
 */
export async function fetchBytes(url: string, init?: RequestInit): Promise<Uint8Array> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`Fetching ${url} failed: ${res.status} ${res.statusText}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  // Magic, deflate method, reserved flag bits clear: a safetensors header length rarely looks like that.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b || bytes[2] !== 8 || bytes[3] & 0xe0) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

const IDX_TYPES: Record<number, { bytes: number; read: (v: DataView, o: number) => number }> = {
  0x08: { bytes: 1, read: (v, o) => v.getUint8(o) },
  0x09: { bytes: 1, read: (v, o) => v.getInt8(o) },
  0x0b: { bytes: 2, read: (v, o) => v.getInt16(o) },
  0x0c: { bytes: 4, read: (v, o) => v.getInt32(o) },
  0x0d: { bytes: 4, read: (v, o) => v.getFloat32(o) },
  0x0e: { bytes: 8, read: (v, o) => v.getFloat64(o) },
};

/** Parse the IDX format used by MNIST and friends. Values are converted to f32. */
export function parseIdx(bytes: Uint8Array, scale = 1): HostArray {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint16(0) !== 0) throw new Error("Not an IDX file (bad magic)");
  const type = IDX_TYPES[view.getUint8(2)];
  if (!type) throw new Error(`Unsupported IDX element type 0x${view.getUint8(2).toString(16)}`);
  const rank = view.getUint8(3);
  const shape = Array.from({ length: rank }, (_, i) => view.getUint32(4 + i * 4));
  const offset = 4 + rank * 4;
  const n = shape.reduce((a, b) => a * b, 1);
  if (offset + n * type.bytes > bytes.byteLength) throw new Error("IDX file is truncated");
  const data = new Float32Array(n);
  if (type.bytes === 1 && view.getUint8(2) === 0x08) {
    for (let i = 0; i < n; i++) data[i] = bytes[offset + i] * scale;
  } else {
    for (let i = 0; i < n; i++) data[i] = type.read(view, offset + i * type.bytes) * scale;
  }
  return { data, shape };
}

export interface MnistOptions {
  /** Folder holding the four standard `*-idx?-ubyte(.gz)` files. */
  baseUrl: string;
  split?: "train" | "test";
  /** File names end in `.gz` (the standard distribution). Default true. */
  gzip?: boolean;
  /** Keep images as [N, 1, 28, 28] instead of flattening to [N, 784]. */
  imageShape?: boolean;
}

/** MNIST as `{ x: [N, 784] in [0, 1], y: [N] labels }`. You host the files (see scripts/fetch-mnist.mjs). */
export async function mnist({ baseUrl, split = "train", gzip = true, imageShape = false }: MnistOptions): Promise<TensorDataset<"x" | "y">> {
  const prefix = split === "train" ? "train" : "t10k";
  const ext = gzip ? ".gz" : "";
  const base = baseUrl.endsWith("/") ? baseUrl : baseUrl + "/";
  const [img, lbl] = await Promise.all([
    fetchBytes(`${base}${prefix}-images-idx3-ubyte${ext}`),
    fetchBytes(`${base}${prefix}-labels-idx1-ubyte${ext}`),
  ]);
  const x = parseIdx(img, 1 / 255);
  const y = parseIdx(lbl);
  const n = x.shape[0];
  x.shape = imageShape ? [n, 1, x.shape[1], x.shape[2]] : [n, x.shape[1] * x.shape[2]];
  return new TensorDataset({ x, y });
}
