import type { Model, Tensor } from "../src/gguf.ts";
import type { Type } from "../src/graph.ts";

export function randomiser(seed: number): () => number {
  let s = seed;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    return ((s ^ (s >>> 15)) >>> 0) / 2 ** 32;
  };
}

/** A two-layer Llama with random weights, in every format. It knows nothing, but it runs. */
export function tinyModel(seed = 1): Model {
  const random = randomiser(seed);
  const [dim, heads, keyHeads, hidden, vocab] = [64, 4, 2, 96, 160];
  const keyDim = (dim / heads) * keyHeads;
  const tensors = new Map<string, Tensor>();
  const put = (name: string, shape: number[], type: Type) => {
    const size = shape.reduce((a, b) => a * b, 1);
    if (type === "f32") {
      const data = Float32Array.from({ length: size }, () => (shape.length === 1 ? 0.5 + random() : (random() - 0.5) / 4));
      tensors.set(`${name}.weight`, { shape, type, data });
      return;
    }
    const perWord = type === "q4" ? 8 : 4;
    const data = new Uint32Array(size / perWord + size / 32);
    // 0xff is never used for 8-bit weights of -128, which this format leaves out.
    for (let i = 0; i < size / perWord; i++) data[i] = ((random() * 2 ** 32) >>> 0) & (type === "q4" ? 0xffffffff : 0x7f7f7f7f);
    // Scales of 2^-5 or 2^-9 as half-size floats, with an offset for 4-bit weights.
    data.fill(type === "q4" ? 0x2800 | (0xb400 << 16) : 0x1800, size / perWord);
    tensors.set(`${name}.weight`, { shape, type, data });
  };
  put("token_embd", [vocab, dim], "q8");
  for (let l = 0; l < 2; l++) {
    const type = l ? "q4" : "f32";
    put(`blk.${l}.attn_q`, [dim, dim], type);
    put(`blk.${l}.attn_k`, [keyDim, dim], type);
    put(`blk.${l}.attn_v`, [keyDim, dim], type);
    put(`blk.${l}.attn_output`, [dim, dim], type);
    put(`blk.${l}.ffn_gate`, [hidden, dim], type);
    put(`blk.${l}.ffn_up`, [hidden, dim], type);
    put(`blk.${l}.ffn_down`, [dim, hidden], type);
    put(`blk.${l}.attn_norm`, [dim], "f32");
    put(`blk.${l}.ffn_norm`, [dim], "f32");
  }
  put("output_norm", [dim], "f32");
  const meta = new Map<string, unknown>(
    Object.entries({
      "general.architecture": "llama",
      "llama.embedding_length": dim,
      "llama.attention.head_count": heads,
      "llama.attention.head_count_kv": keyHeads,
      "llama.block_count": 2,
      "llama.context_length": 64,
      "llama.attention.layer_norm_rms_epsilon": 1e-5,
    }),
  );
  return { meta, tensors };
}
