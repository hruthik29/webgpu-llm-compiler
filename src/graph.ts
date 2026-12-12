import { Ix } from "./ix.ts";

/** A size that is known only when the model runs: how many tokens there are so far. */
export class Live {
  readonly max: number;
  constructor(max: number) {
    this.max = max;
  }
}
export type Dim = number | Live;
export const most = (d: Dim): number => (typeof d === "number" ? d : d.max);

export type Type = "f32" | "q4" | "q8";
export type Fn = "add" | "sub" | "mul" | "div" | "exp" | "sin" | "cos" | "rsqrt" | "silu";
export type Fold = "add" | "max";

interface Base {
  id: number;
  shape: Dim[];
  /** The same decision is made for every node that shares a role, such as one per layer. */
  role: string;
}
/** Data that lives in a buffer. `after` is the write that must happen before it is read. */
export interface Leaf extends Base { op: "leaf"; name: string; type: Type; state: boolean; after?: Write }
export interface Index extends Base { op: "index"; at: (i: Ix[]) => Ix }
export interface Const extends Base { op: "const"; value: number }
export interface Apply extends Base { op: "map"; fn: Fn; args: Node[] }
/** Folds the last axis away. */
export interface Reduce extends Base { op: "reduce"; fn: Fold; arg: Node }
/** The same numbers seen at other positions: reshapes, transposes, slices and repeats. */
export interface View extends Base { op: "view"; arg: Node; at: (i: Ix[]) => Ix[] }
/** Stores a value into part of a state buffer. */
export interface Write extends Base { op: "write"; into: Leaf; arg: Node; at: (i: Ix[]) => Ix[] }
export type Node = Leaf | Index | Const | Apply | Reduce | View | Write;

type Fields<T extends Node> = Omit<T, "id" | "role" | "op">;

/** Five building blocks, from which everything else is made. */
export class Graph {
  readonly nodes: Node[] = [];
  private section = "";
  private count = 0;

  /** Nodes made inside sections with the same name get matching roles. */
  in<T>(section: string, build: () => T): T {
    const [outer, count] = [this.section, this.count];
    [this.section, this.count] = [section, 0];
    const out = build();
    [this.section, this.count] = [outer, count];
    return out;
  }

  private put<T extends Node>(op: T["op"], fields: Fields<T>): T {
    const node = { op, id: this.nodes.length, role: `${this.section}.${this.count++}`, ...fields } as unknown as T;
    this.nodes.push(node);
    return node;
  }

  leaf(name: string, shape: number[], type: Type = "f32", state = false): Leaf {
    return this.put<Leaf>("leaf", { name, shape, type, state });
  }
  index(shape: Dim[], at: Index["at"]): Index {
    return this.put<Index>("index", { shape, at });
  }
  const(value: number, shape: Dim[]): Const {
    return this.put<Const>("const", { shape, value });
  }
  map(fn: Fn, ...args: Node[]): Apply {
    const shape = args[0]!.shape;
    for (const a of args)
      if (a.shape.length !== shape.length || a.shape.some((d, i) => most(d) !== most(shape[i]!)))
        throw new Error(`${fn}: shapes differ: [${args.map((x) => x.shape.map(most)).join("] [")}]`);
    return this.put<Apply>("map", { fn, args, shape });
  }
  reduce(fn: Fold, arg: Node): Reduce {
    return this.put<Reduce>("reduce", { fn, arg, shape: arg.shape.slice(0, -1) });
  }
  view(arg: Node, shape: Dim[], at: View["at"]): View {
    return this.put<View>("view", { arg, shape, at });
  }
  write(into: Leaf, arg: Node, at: Write["at"]): Leaf {
    const after = this.put<Write>("write", { into, arg, at, shape: arg.shape });
    return this.put<Leaf>("leaf", { name: into.name, shape: into.shape, type: into.type, state: true, after });
  }

  // Everything below is made of the blocks above.

  scale(a: Node, by: number): Node {
    return this.map("mul", a, this.const(by, a.shape));
  }
  /** Repeat along a new last axis. */
  spread(a: Node, size: Dim): Node {
    return this.view(a, [...a.shape, size], (i) => i.slice(0, -1));
  }
  /** Matrix [rows, cols] times vector [cols]. */
  matvec(m: Node, v: Node): Node {
    return this.reduce("add", this.map("mul", m, this.view(v, m.shape, ([, c]) => [c!])));
  }
  softmax(a: Node): Node {
    const last = a.shape.at(-1)!;
    const e = this.map("exp", this.map("sub", a, this.spread(this.reduce("max", a), last)));
    return this.map("div", e, this.spread(this.reduce("add", e), last));
  }
}

export const inputs = (n: Node): Node[] =>
  n.op === "map" ? n.args : n.op === "leaf" ? (n.after ? [n.after] : []) : "arg" in n ? [n.arg] : [];
