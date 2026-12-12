import { type Fn, Live, type Leaf, most, type Node } from "./graph.ts";
import { type Env, Ix } from "./ix.ts";
import { bufferOf, flatten } from "./kernel.ts";

const FNS: Record<Fn, (a: number, b: number) => number> = {
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  div: (a, b) => a / b,
  exp: Math.exp,
  sin: Math.sin,
  cos: Math.cos,
  rsqrt: (a) => 1 / Math.sqrt(a),
  silu: (a) => a / (1 + Math.exp(-a)),
};

/**
 * The meaning of a graph, one number at a time on the CPU. Far too slow to use, and simple enough
 * to trust, so the generated kernels are tested against it.
 */
export function interpret(out: Node, leaves: Map<string, Float32Array>, env: Env): Float32Array {
  const done = new Map<Node, Float32Array>();
  const run = (n: Node): Float32Array => {
    const known = done.get(n);
    if (known) return known;
    const value = compute(n);
    done.set(n, value);
    return value;
  };
  const compute = (n: Node): Float32Array => {
    if (n.op === "leaf") {
      if (n.after) run(n.after);
      return leaves.get(n.name)!;
    }
    const result = new Float32Array(n.shape.reduce<number>((s, d) => s * most(d), 1));
    if (n.op === "const") return result.fill(n.value);
    const args = n.op === "map" ? n.args.map(run) : n.op === "index" ? [] : [run(n.arg)];
    if (n.op === "map") return result.map((_, i) => FNS[n.fn](args[0]![i]!, args[1]?.[i] ?? 0));
    if (n.op === "reduce") {
      const dim = n.arg.shape.at(-1)!;
      const used = dim instanceof Live ? env.live! : dim;
      return result.map((_, i) => {
        let total = n.fn === "add" ? 0 : -1e30;
        for (let k = 0; k < used; k++) {
          const x = args[0]![i * most(dim) + k]!;
          total = n.fn === "add" ? total + x : Math.max(total, x);
        }
        return total;
      });
    }
    const vars = n.shape.map((d, a) => Ix.var(`i${a}`, most(d)));
    if (n.op === "index") {
      const at = n.at(vars);
      return result.map((_, i) => at.eval(place(n, i, env)));
    }
    const from = n.op === "view" ? flatten(n.arg.shape, n.at(vars)) : flatten(n.into.shape, n.at(vars));
    if (n.op === "view") return result.map((_, i) => args[0]![from.eval(place(n, i, env))]!);
    const target = leaves.get(bufferOf(n.into as Leaf))!;
    args[0]!.forEach((x, i) => (target[from.eval(place(n, i, env))] = x));
    return result;
  };
  return run(out);
}

function place(n: Node, i: number, env: Env): Env {
  const at: Env = { ...env };
  for (let a = n.shape.length - 1; a >= 0; a--) {
    at[`i${a}`] = i % most(n.shape[a]!);
    i = Math.floor(i / most(n.shape[a]!));
  }
  return at;
}
