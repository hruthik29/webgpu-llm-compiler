import { type Graph, inputs, most, type Node } from "./graph.ts";
import { bufferOf, generate, type Kernel, type Style } from "./kernel.ts";

/** Roles that get their own buffer. Every other node is fused into whatever uses it. */
export type Stored = ReadonlySet<string>;

/** Nodes that are work, so can either be fused or stored. */
export const choices = (g: Graph, out: Node): Node[] =>
  reachable(out).filter((n) => (n.op === "map" || n.op === "reduce") && n !== out && g.nodes.includes(n));

/**
 * No fusing: one kernel for every operation. Multiplying and then summing counts as one operation,
 * as it does everywhere, or a matrix multiply would first write out every product.
 */
export function unfused(g: Graph, out: Node): Stored {
  const stored = new Set(choices(g, out).map((n) => n.role));
  for (const n of reachable(out)) if (n.op === "reduce" && n.arg.op === "map" && n.arg.fn === "mul") stored.delete(n.arg.role);
  return stored;
}

/**
 * The usual rule of thumb: store every fold, and anything that is used twice. Fuse the rest. Fusing
 * a fold could mean doing all its work again for each number that needs it.
 */
export function byRule(g: Graph, out: Node): Stored {
  const uses = new Map<Node, number>();
  for (const n of reachable(out))
    for (let i of inputs(n)) {
      while (i.op === "view") i = i.arg;
      if (n.op !== "view") uses.set(i, (uses.get(i) ?? 0) + 1);
    }
  return new Set(choices(g, out).filter((n) => n.op === "reduce" || uses.get(n)! > 1).map((n) => n.role));
}

export const isStored = (stored: Stored, out: Node) => (n: Node): boolean =>
  n === out || ((n.op === "map" || n.op === "reduce") && stored.has(n.role));

/** The kernels to run, in an order where everything is ready before it is needed. */
export function schedule(out: Node, stored: Stored): Node[] {
  const keep = isStored(stored, out);
  return reachable(out).filter((n) => n.op === "write" || keep(n));
}

function reachable(out: Node): Node[] {
  const seen = new Set<Node>();
  const order: Node[] = [];
  const visit = (n: Node) => {
    if (seen.has(n)) return;
    seen.add(n);
    inputs(n).forEach(visit);
    order.push(n);
  };
  visit(out);
  return order;
}

export function compile(out: Node, stored: Stored, style: (root: Node) => Style): Kernel[] {
  const keep = isStored(stored, out);
  return schedule(out, stored).map((root) => generate(root, keep, style(root)));
}

export const bytes = (n: Node): number => 4 * n.shape.reduce<number>((s, d) => s * most(d), 1);

export interface Memory {
  /** Which shared buffer each result goes in. */
  slot: Map<string, number>;
  sizes: number[];
  /** Bytes if every result had its own buffer. */
  apart: number;
}

/** Let results share memory when they are never needed at the same time. Largest first. */
export function allocate(kernels: Kernel[]): Memory {
  const life = new Map<string, { size: number; from: number; to: number }>();
  kernels.forEach(({ root, reads }, step) => {
    if (root.op !== "write") life.set(bufferOf(root), { size: Math.max(16, bytes(root)), from: step, to: step });
    for (const r of reads) {
      const l = life.get(bufferOf(r));
      if (l) l.to = step;
    }
  });
  const last = life.get(bufferOf(kernels.at(-1)!.root));
  if (last) last.to = Infinity; // the answer is read afterwards

  const slots: { size: number; used: { from: number; to: number }[] }[] = [];
  const slot = new Map<string, number>();
  for (const [name, l] of [...life].sort((a, b) => b[1].size - a[1].size)) {
    let at = slots.findIndex((s) => s.used.every((u) => u.to < l.from || l.to < u.from));
    if (at < 0) at = slots.push({ size: l.size, used: [] }) - 1;
    slots[at]!.used.push(l);
    slot.set(name, at);
  }
  return { slot, sizes: slots.map((s) => s.size), apart: [...life.values()].reduce((s, l) => s + l.size, 0) };
}
