import type { Model } from "./gguf.ts";
import { Graph, Live, type Node } from "./graph.ts";
import { Ix } from "./ix.ts";
import { pos, token } from "./kernel.ts";

export interface Llama {
  graph: Graph;
  /** A score for every token that could come next. */
  out: Node;
  /** Names and sizes of the buffers that carry memory from one token to the next. */
  state: Map<string, number>;
  context: number;
}

/** The whole Llama architecture, one token at a time, written with the five building blocks. */
export function llama({ meta, tensors }: Model, longest = 512): Llama {
  if (meta.get("general.architecture") !== "llama") throw new Error("only Llama-style models are supported");
  const setting = (name: string) => meta.get(`llama.${name}`) as number | undefined;
  const dim = setting("embedding_length")!;
  const heads = setting("attention.head_count")!;
  const keyHeads = setting("attention.head_count_kv") ?? heads;
  const layers = setting("block_count")!;
  const tiny = setting("attention.layer_norm_rms_epsilon")!;
  const base = setting("rope.freq_base") ?? 10_000;
  const context = Math.min(longest, setting("context_length")!);
  const size = dim / heads;
  const live = new Live(context);

  const g = new Graph();
  const state = new Map<string, number>();
  const weights = (name: string) => {
    const t = tensors.get(`${name}.weight`);
    if (!t) throw new Error(`the model has no ${name}`);
    return g.leaf(`${name}.weight`, t.shape, t.type);
  };
  const remember = (name: string, shape: number[]) => {
    state.set(name, shape.reduce((a, b) => a * b, 1));
    return g.leaf(name, shape, "f32", true);
  };

  const normalise = (x: Node, name: string) => {
    const mean = g.scale(g.reduce("add", g.map("mul", x, x)), 1 / dim);
    const by = g.map("rsqrt", g.map("add", mean, g.const(tiny, [])));
    return g.map("mul", g.map("mul", x, g.spread(by, dim)), weights(name));
  };

  /** Turn each pair of numbers by an angle that depends on the position in the text. */
  const rotate = (x: Node, count: number) => {
    const shape = [count, size / 2, 2];
    const pairs = g.view(x, shape, ([h, d, p]) => [h!.mul(size).add(d!.mul(2)).add(p!)]);
    const swapped = g.view(pairs, shape, ([h, d, p]) => [h!, d!, Ix.of(1).add(p!.mul(-1))]);
    const speed = g.map("exp", g.scale(g.index(shape, ([, d]) => d!), (-2 * Math.log(base)) / size));
    const angle = g.map("mul", g.index(shape, () => pos), speed);
    // The first of each pair subtracts and the second adds: -1 and 1 from p = 0 and 1.
    const sign = g.map("sub", g.scale(g.index(shape, ([, , p]) => p!), 2), g.const(1, shape));
    const turned = g.map("mul", g.map("mul", swapped, g.map("sin", angle)), sign);
    const sum = g.map("add", g.map("mul", pairs, g.map("cos", angle)), turned);
    return g.view(sum, [count, size], ([h, d]) => [h!, d!.div(2), d!.mod(2)]);
  };

  const layer = (h: Node, l: number): Node => {
    const at = `blk.${l}`;
    const x = normalise(h, `${at}.attn_norm`);
    const q = rotate(g.matvec(weights(`${at}.attn_q`), x), heads);
    const k = rotate(g.matvec(weights(`${at}.attn_k`), x), keyHeads);
    const v = g.view(g.matvec(weights(`${at}.attn_v`), x), [keyHeads, size], ([a, d]) => [a!.mul(size).add(d!)]);
    const keys = g.write(remember(`keys.${l}`, [keyHeads, context, size]), k, ([a, d]) => [a!, pos, d!]);
    const values = g.write(remember(`values.${l}`, [keyHeads, size, context]), v, ([a, d]) => [a!, d!, pos]);

    const share = heads / keyHeads; // several query heads can use one key head
    const seen = [heads, live, size];
    const match = g.map("mul", g.view(q, seen, ([a, , d]) => [a!, d!]), g.view(keys, seen, ([a, s, d]) => [a!.div(share), s!, d!]));
    const attention = g.softmax(g.scale(g.reduce("add", match), 1 / Math.sqrt(size)));
    const each = [heads, size, live];
    const mixed = g.reduce(
      "add",
      g.map("mul", g.view(attention, each, ([a, , s]) => [a!, s!]), g.view(values, each, ([a, d, s]) => [a!.div(share), d!, s!])),
    );
    const flat = g.view(mixed, [dim], ([i]) => [i!.div(size), i!.mod(size)]);
    const middle = g.map("add", h, g.matvec(weights(`${at}.attn_output`), flat));

    const y = normalise(middle, `${at}.ffn_norm`);
    const gate = g.map("silu", g.matvec(weights(`${at}.ffn_gate`), y));
    const wide = g.map("mul", gate, g.matvec(weights(`${at}.ffn_up`), y));
    return g.map("add", middle, g.matvec(weights(`${at}.ffn_down`), wide));
  };

  let h: Node = g.view(weights("token_embd"), [dim], ([d]) => [token, d!]);
  for (let l = 0; l < layers; l++) h = g.in("layer", () => layer(h, l));
  const last = normalise(h, "output_norm");
  const out = g.matvec(weights(tensors.has("output.weight") ? "output" : "token_embd"), last);
  return { graph: g, out, state, context };
}
