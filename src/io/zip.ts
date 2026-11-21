/**
 * Minimal zip reader for uncompressed ("stored") archives, which is what `torch.save` writes.
 * Entries are views into the input, not copies. Zip64 is handled; compressed entries throw.
 */
export function readZip(buf: Uint8Array): Map<string, Uint8Array> {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const text = new TextDecoder();
  // End of central directory: 22 bytes plus a comment of up to 64 KiB.
  let eocd = -1;
  for (let i = buf.length - 22; i >= Math.max(0, buf.length - 22 - 0xffff); i--) {
    if (view.getUint32(i, true) === 0x06054b50) {
      eocd = i;
      break;
    }
  }
  if (eocd < 0) throw new Error("readZip: not a zip archive (no end of central directory)");
  let count = view.getUint16(eocd + 10, true);
  let cdOffset = view.getUint32(eocd + 16, true);
  if (count === 0xffff || cdOffset === 0xffffffff) {
    const loc = eocd - 20;
    if (loc < 0 || view.getUint32(loc, true) !== 0x07064b50) throw new Error("readZip: zip64 locator missing");
    const z64 = Number(view.getBigUint64(loc + 8, true));
    if (view.getUint32(z64, true) !== 0x06064b50) throw new Error("readZip: bad zip64 end of central directory");
    count = Number(view.getBigUint64(z64 + 32, true));
    cdOffset = Number(view.getBigUint64(z64 + 48, true));
  }

  const out = new Map<string, Uint8Array>();
  let p = cdOffset;
  for (let e = 0; e < count; e++) {
    if (view.getUint32(p, true) !== 0x02014b50) throw new Error(`readZip: bad central directory entry ${e}`);
    const method = view.getUint16(p + 10, true);
    let size = view.getUint32(p + 24, true);
    let compressed = view.getUint32(p + 20, true);
    const nameLen = view.getUint16(p + 28, true);
    const extraLen = view.getUint16(p + 30, true);
    const commentLen = view.getUint16(p + 32, true);
    let local = view.getUint32(p + 42, true);
    const name = text.decode(buf.subarray(p + 46, p + 46 + nameLen));
    // Zip64 extra field: the 0xffffffff fields follow in order (size, compressed, offset).
    for (let x = p + 46 + nameLen; x < p + 46 + nameLen + extraLen; ) {
      const id = view.getUint16(x, true);
      const len = view.getUint16(x + 2, true);
      if (id === 0x0001) {
        let f = x + 4;
        if (size === 0xffffffff) (size = Number(view.getBigUint64(f, true))), (f += 8);
        if (compressed === 0xffffffff) (compressed = Number(view.getBigUint64(f, true))), (f += 8);
        if (local === 0xffffffff) local = Number(view.getBigUint64(f, true));
      }
      x += 4 + len;
    }
    if (method !== 0) throw new Error(`readZip: ${name} is compressed (method ${method}); only stored entries are supported`);
    if (view.getUint32(local, true) !== 0x04034b50) throw new Error(`readZip: bad local header for ${name}`);
    const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
    out.set(name, buf.subarray(start, start + size));
    p += 46 + nameLen + extraLen + commentLen;
  }
  return out;
}
