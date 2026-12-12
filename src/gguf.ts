import type { Type } from "./graph.ts";

export interface Tensor {
  /** Rows first. */
  shape: number[];
  type: Type;
  /** Ready for the GPU: floats, or packed weights followed by one scale and offset for every 32. */
  data: Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>;
}
export interface Model {
  meta: Map<string, unknown>;
  tensors: Map<string, Tensor>;
}

const SCALARS: Record<number, [size: number, read: (v: DataView, at: number) => unknown]> = {
  0: [1, (v, a) => v.getUint8(a)],
  1: [1, (v, a) => v.getInt8(a)],
  2: [2, (v, a) => v.getUint16(a, true)],
  3: [2, (v, a) => v.getInt16(a, true)],
  4: [4, (v, a) => v.getUint32(a, true)],
  5: [4, (v, a) => v.getInt32(a, true)],
  6: [4, (v, a) => v.getFloat32(a, true)],
  7: [1, (v, a) => v.getUint8(a) !== 0],
  10: [8, (v, a) => Number(v.getBigUint64(a, true))],
  11: [8, (v, a) => Number(v.getBigInt64(a, true))],
  12: [8, (v, a) => v.getFloat64(a, true)],
};
const [FLOAT, Q4_0, Q4_1, Q8_0] = [0, 2, 3, 8];

/** Read a GGUF file, the format used by llama.cpp. */
export function readGguf(file: ArrayBuffer): Model {
  const view = new DataView(file);
  const text = new TextDecoder();
  let at = 0;
  const scalar = (type: number) => {
    const [size, read] = SCALARS[type] ?? [];
    if (!size || !read) throw new Error(`unknown value type ${type}`);
    at += size;
    return read(view, at - size);
  };
  const long = () => scalar(10) as number;
  const string = () => {
    const size = long();
    at += size;
    return text.decode(new Uint8Array(file, at - size, size));
  };
  const value = (type: number): unknown => {
    if (type === 8) return string();
    if (type !== 9) return scalar(type);
    const [inner, size] = [scalar(4) as number, long()];
    return Array.from({ length: size }, () => value(inner));
  };

  if (file.byteLength < 24 || view.getUint32(0, true) !== 0x46554747) throw new Error("not a GGUF file");
  at = 8;
  const [tensorCount, metaCount] = [long(), long()];
  const meta = new Map<string, unknown>();
  for (let i = 0; i < metaCount; i++) meta.set(string(), value(scalar(4) as number));
  const found = Array.from({ length: tensorCount }, () => {
    const name = string();
    const shape = Array.from({ length: scalar(4) as number }, long).reverse();
    return { name, shape, type: scalar(4) as number, offset: long() };
  });
  const align = (meta.get("general.alignment") as number) ?? 32;
  const start = Math.ceil(at / align) * align;
  return {
    meta,
    tensors: new Map(found.map(({ name, shape, type, offset }) => [name, unpack(file, start + offset, shape, type, name)])),
  };
}

function unpack(file: ArrayBuffer, at: number, shape: number[], type: number, name: string): Tensor {
  const size = shape.reduce((a, b) => a * b, 1);
  if (type === FLOAT) return { shape, type: "f32", data: new Float32Array(file.slice(at, at + size * 4)) };
  if (type !== Q4_0 && type !== Q4_1 && type !== Q8_0) throw new Error(`${name} is stored as type ${type}, which isn't supported`);

  const view = new DataView(file);
  const blocks = size / 32;
  const perBlock = type === Q8_0 ? 8 : 4; // words of weights
  const head = type === Q4_1 ? 4 : 2; // bytes of scale and offset
  const data = new Uint32Array(blocks * (perBlock + 1));
  for (let b = 0; b < blocks; b++, at += head + perBlock * 4) {
    const scale = view.getUint16(at, true);
    // Q4_0 counts from -8, which is an offset of -8 scales: three more on the exponent, sign flipped.
    const offset = type === Q4_1 ? view.getUint16(at + 2, true) : type === Q4_0 ? minusEight(scale) : 0;
    data[blocks * perBlock + b] = scale | (offset << 16);
    if (type === Q8_0) for (let w = 0; w < 8; w++) data[b * 8 + w] = view.getUint32(at + 2 + w * 4, true);
    else
      // Each byte holds weight j in its low half and weight j + 16 in its high half.
      for (let j = 0; j < 16; j++) {
        const byte = view.getUint8(at + head + j);
        data[b * 4 + (j >> 3)]! |= (byte & 15) << (4 * (j & 7));
        data[b * 4 + 2 + (j >> 3)]! |= (byte >> 4) << (4 * (j & 7));
      }
  }
  return { shape, type: type === Q8_0 ? "q8" : "q4", data };
}

/** -8 times a half-size float, as a half-size float. */
function minusEight(half: number): number {
  const exponent = (half >> 10) & 31;
  if (exponent === 0 || exponent > 27) return toHalf(-8 * fromHalf(half));
  return (half + (3 << 10)) ^ 0x8000;
}

export function fromHalf(h: number): number {
  const [exponent, part] = [(h >> 10) & 31, (h & 1023) / 1024];
  const size = exponent === 0 ? part * 2 ** -14 : exponent === 31 ? (part ? NaN : Infinity) : (1 + part) * 2 ** (exponent - 15);
  return h & 0x8000 ? -size : size;
}

function toHalf(value: number): number {
  const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
  const size = Math.abs(value);
  if (size >= 65520) throw new Error("a scale is too big for a half-size float");
  if (size < 2 ** -14) return sign | Math.round(size * 2 ** 24);
  const exponent = Math.floor(Math.log2(size));
  return sign | (((exponent + 15) << 10) + Math.round((size / 2 ** exponent - 1) * 1024));
}

/** The plain numbers in a tensor. */
export function floats({ type, data, shape }: Tensor): Float32Array {
  if (data instanceof Float32Array) return data;
  const size = shape.reduce((a, b) => a * b, 1);
  const perWord = type === "q4" ? 8 : 4;
  return Float32Array.from({ length: size }, (_, i) => {
    const word = data[Math.floor(i / perWord)]!;
    const pair = data[size / perWord + Math.floor(i / 32)]!;
    const whole = type === "q4" ? (word >>> (4 * (i % 8))) & 15 : (word << (24 - 8 * (i % 4))) >> 24;
    return whole * fromHalf(pair & 0xffff) + fromHalf(pair >>> 16);
  });
}
