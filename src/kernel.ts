import { type Fn, type Fold, Live, type Leaf, most, type Node, type Reduce, type Type } from "./graph.ts";
import { Ix } from "./ix.ts";

/** One way of writing a kernel. All of them compute the same numbers. */
export interface Style {
  /** Invocations in a workgroup. */
  group: number;
  /** Work on 4 numbers at a time: "in" the loop being folded, or across the "out"put. */
  lanes: "none" | "in" | "out";
  /** Copies of the loop body in each step. */
  unroll: number;
  /** Share each fold between all invocations of a workgroup. */
  split: boolean;
}

export const PLAIN: Style = { group: 64, lanes: "none", unroll: 1, split: false };

export interface Kernel {
  root: Node;
  style: Style;
  code: string;
  /** What to bind, in order. The last one is written to. */
  reads: Node[];
  /** Workgroups to run, for a given number of live tokens. */
  groups: (live: number) => number;
}

/** This style can't express this kernel. */
export class Unfit extends Error {}

const FNS: Record<Fn, (...a: string[]) => string> = {
  add: (a, b) => `${a} + ${b}`,
  sub: (a, b) => `${a} - ${b}`,
  mul: (a, b) => `${a} * ${b}`,
  div: (a, b) => `${a} / ${b}`,
  exp: (a) => `exp(${a})`,
  sin: (a) => `sin(${a})`,
  cos: (a) => `cos(${a})`,
  rsqrt: (a) => `inverseSqrt(${a})`,
  silu: (a) => `${a} / (1.0 + exp(-${a}))`,
};
const START: Record<Fold, string> = { add: "0.0", max: "-1e30" };

/** A block of code. Its variables can be used by every block inside it. */
interface Scope {
  vars: Set<string>;
  lines: string[];
  names: Map<string, Value>;
  indent: string;
}
interface Value {
  code: string;
  wide: boolean; // four numbers
}

export const GLOBALS = { token: 1 << 20, pos: 1 << 20 };
export const token = Ix.var("token", GLOBALS.token);
export const pos = Ix.var("pos", GLOBALS.pos);

/**
 * Write the code that computes `root`. Anything in `stored` is read from its buffer, and everything
 * else is computed on the spot, which is what fusing means.
 */
export function generate(root: Node, stored: (n: Node) => boolean, style: Style): Kernel {
  // Which buffers are read four at a time is known only at the end, so go through it twice.
  const first = new Writer(root, stored, style, new Set());
  first.write();
  return new Writer(root, stored, style, first.wideReads).write();
}

class Writer {
  readonly wideReads = new Set<string>();
  private readonly reads: Node[] = [];
  private readonly scopes: Scope[] = [];
  private counter = 0;
  private splitting = false;
  private shared = false;
  private wideParts = false;

  private readonly root: Node;
  private readonly stored: (n: Node) => boolean;
  private readonly style: Style;
  private readonly wide: Set<string>;

  constructor(root: Node, stored: (n: Node) => boolean, style: Style, wide: Set<string>) {
    this.root = root;
    this.stored = stored;
    this.style = style;
    this.wide = wide;
  }

  write(): Kernel {
    const { root, style } = this;
    const value = root.op === "write" ? root.arg : root;
    const out = style.lanes === "out";
    const last = root.shape.at(-1);
    if (out && (last === undefined || most(last) % 4)) throw new Unfit("the output isn't a multiple of 4");
    if (style.split && !topReduce(value, this.stored)) throw new Unfit("there is no single fold to share");

    const top: Scope = { vars: new Set(["token", "pos"]), lines: [], names: new Map(), indent: "  " };
    this.scopes.push(top);

    // Turn the invocation number into a position in the output.
    const size = (d: number | Live, lanes = 1) =>
      typeof d === "number" ? `${d / lanes}u` : lanes === 1 ? "live" : "((live + 3u) / 4u)";
    const at: Ix[] = [];
    let rest = "g";
    for (let a = root.shape.length - 1; a >= 0; a--) {
      const dim = root.shape[a]!;
      const lanes = out && a === root.shape.length - 1 ? 4 : 1;
      const name = `i${a}`;
      top.vars.add(name);
      top.lines.push(a === 0 ? `let i0 = ${rest};` : `let ${name} = ${rest} % ${size(dim, lanes)};`);
      rest = `(${rest} / ${size(dim, lanes)})`;
      const i = Ix.var(name, most(dim) / lanes);
      at.unshift(lanes === 4 ? i.mul(4).add(Ix.var("lane", 4)) : i);
    }
    if (out) top.vars.add("lane");

    const [target, where] = root.op === "write" ? [root.into, root.at(at)] : [root, at];
    const flat = flatten(target.shape, where);
    const { code, wide } = this.emit(value, at);
    if (out) {
      if (flat.stride("lane") !== 1 || flat.fix("lane", 0).mod(4).constant !== 0)
        throw new Unfit("the output isn't side by side");
      top.lines.push(`to[${flat.fix("lane", 0).div(4)}] = ${wide ? code : `vec4f(${code})`};`);
    } else top.lines.push(`to[${flat}] = ${code};`);

    const binding = (n: Node, i: number) => {
      const kind = typeOf(n) !== "f32" ? "u32" : this.wide.has(this.name(n)) ? "vec4f" : "f32";
      return `@group(0) @binding(${i + 1}) var<storage, read> b${i}: array<${kind}>;`;
    };
    const total = root.shape.map((d, a) => size(d, out && a === root.shape.length - 1 ? 4 : 1)).join(" * ") || "1u";
    const fold = style.split ? topReduce(value, this.stored)! : null;
    const text = [
      "struct Step { token: u32, pos: u32, live: u32 }",
      "@group(0) @binding(0) var<uniform> step: Step;",
      ...this.reads.map(binding),
      `@group(0) @binding(${this.reads.length + 1}) var<storage, read_write> to: array<${out ? "vec4f" : "f32"}>;`,
      ...(fold ? [`var<workgroup> parts: array<${this.wideParts ? "vec4f" : "f32"}, ${style.group}>;`] : []),
      "",
      `@compute @workgroup_size(${style.group})`,
      fold
        ? "fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) me: u32) {"
        : "fn main(@builtin(global_invocation_id) id: vec3u) {",
      `  let g = ${fold ? "group.x" : "id.x"};`,
      "  let token = step.token;",
      "  let pos = step.pos;",
      "  let live = step.live;",
      `  if (g >= ${total}) { return; }`,
      ...top.lines.map((l) => `  ${l}`),
      "}",
      "",
    ].join("\n");
    const count = (live: number) =>
      root.shape.reduce<number>((n, d, a) => {
        const lanes = out && a === root.shape.length - 1 ? 4 : 1;
        return n * Math.ceil((typeof d === "number" ? d : live) / lanes);
      }, 1);
    return { root, style, code: text, reads: this.reads, groups: (live) => (fold ? count(live) : Math.ceil(count(live) / style.group)) };
  }

  private name(n: Node): string {
    let i = this.reads.findIndex((r) => bufferOf(r) === bufferOf(n));
    if (i < 0) i = this.reads.push(n) - 1;
    return `b${i}`;
  }

  /** Name a value, in the outermost block that knows every variable it needs. */
  private keep(code: string, wide: boolean, vars: Iterable<string>): Value {
    const needs = [...vars];
    let depth = this.scopes.length - 1;
    while (depth > 0 && !needs.some((v) => this.scopes[depth]!.vars.has(v))) depth--;
    for (let d = depth; d >= 0; d--) {
      const known = this.scopes[d]!.names.get(code);
      if (known) return known;
    }
    const scope = this.scopes[depth]!;
    const value = { code: `v${this.counter++}`, wide };
    scope.vars.add(value.code);
    scope.lines.push(`let ${value.code} = ${code};`);
    scope.names.set(code, value);
    return value;
  }

  private emit(n: Node, at: Ix[]): Value {
    if (n.op === "leaf" || (n !== this.root && this.stored(n))) return this.load(n, flatten(n.shape, at));
    switch (n.op) {
      case "view":
        return this.emit(n.arg, n.at(at));
      case "const":
        return { code: literal(n.value), wide: false };
      case "index": {
        const i = n.at(at);
        return this.lanes(i, (x) => `f32(${x})`);
      }
      case "map": {
        const args = n.args.map((a) => this.emit(a, at));
        return this.keep(FNS[n.fn](...args.map((a) => a.code)), args.some((a) => a.wide), args.map((a) => a.code));
      }
      case "reduce":
        return this.fold(n, at);
      case "write":
        throw new Error("a write can't be used as a value");
    }
  }

  /** Do something once, or once for each lane. */
  private lanes(i: Ix, make: (i: Ix) => string): Value {
    const lane = [...i.vars()].find((v) => v.startsWith("lane"));
    if (!lane) return this.keep(make(i), false, i.vars());
    const each = [0, 1, 2, 3].map((k) => make(i.fix(lane, k)));
    return this.keep(`vec4f(${each.join(", ")})`, true, i.vars());
  }

  private load(n: Node, flat: Ix): Value {
    const b = this.name(n);
    const type = typeOf(n);
    const lane = [...flat.vars()].find((v) => v.startsWith("lane"));
    const start = lane ? flat.fix(lane, 0) : flat;
    const together = lane && flat.stride(lane) === 1 && start.mod(4).constant === 0;
    if (type === "f32") {
      if (together) {
        this.wideReads.add(b);
        return this.keep(`${b}[${start.div(4)}]`, true, start.vars());
      }
      return this.lanes(flat, (i) => (this.wide.has(b) ? `${b}[${i.div(4)}][${i.mod(4)}]` : `${b}[${i}]`));
    }

    // Weights are packed 32 to a block: the block's scale and offset are two half-size floats.
    const weights = n.shape.reduce<number>((s, d) => s * most(d), 1);
    const perWord = type === "q4" ? 8 : 4;
    const unpack = (i: Ix, wide: boolean) => {
      const word = this.keep(`${b}[${i.div(perWord)}]`, false, i.vars()).code;
      const block = this.keep(`unpack2x16float(${b}[${i.div(32).add(weights / perWord)}])`, false, i.vars()).code;
      const inWord = i.mod(perWord).mul(4);
      const whole =
        type === "q8"
          ? wide ? `unpack4x8snorm(${word}) * 127.0` : `unpack4x8snorm(${word})[${i.mod(4)}] * 127.0`
          : wide
            ? `vec4f((vec4u(${word}) >> (vec4u(0, 4, 8, 12) + ${inWord})) & vec4u(15))`
            : `f32((${word} >> ${inWord}) & 15u)`;
      return this.keep(`${whole} * ${block}.x + ${block}.y`, wide, [...i.vars(), word, block]);
    };
    if (together) return unpack(start, true);
    if (!lane) return unpack(flat, false);
    const each = [0, 1, 2, 3].map((k) => unpack(flat.fix(lane, k), false).code);
    return this.keep(`vec4f(${each.join(", ")})`, true, each);
  }

  private fold(n: Reduce, at: Ix[]): Value {
    const key = `fold ${n.id} at ${at.join()}`;
    for (const { names } of this.scopes) if (names.has(key)) return names.get(key)!;
    const value = this.loop(n, at);
    this.scopes.at(-1)!.names.set(key, value);
    return value;
  }

  private loop(n: Reduce, at: Ix[]): Value {
    const { style } = this;
    const dim = n.arg.shape.at(-1)!;
    const id = this.counter++;
    const [step, lane, sum] = [`k${id}`, `lane${id}`, `sum${id}`];
    const busy = at.some((i) => [...i.vars()].some((v) => v.startsWith("lane")));
    const lanes = style.lanes === "in" && !busy && most(dim) % 4 === 0 ? 4 : 1;
    const unroll = most(dim) % (lanes * style.unroll) === 0 ? style.unroll : 1;
    const stride = lanes * unroll;
    const split = style.split && !this.splitting && n === topReduce(this.root.op === "write" ? this.root.arg : this.root, this.stored);

    const outer = this.scopes.at(-1)!;
    const scope: Scope = { vars: new Set([step, lane]), lines: [], names: new Map(), indent: "" };
    this.scopes.push(scope);
    let wide = false;
    const was = this.splitting;
    this.splitting = true;
    for (let u = 0; u < unroll; u++) {
      const first = Ix.var(step, most(dim) / stride).mul(stride).add(u * lanes);
      const i = lanes === 4 ? first.add(Ix.var(lane, 4)) : first;
      let { code, wide: isWide } = this.emit(n.arg, [...at, i]);
      wide ||= isWide || lanes === 4;
      // Past the last live token there is only old data.
      if (dim instanceof Live && stride > 1)
        code = lanes === 4
          ? `select(vec4f(${START[n.fn]}), ${isWide ? code : `vec4f(${code})`}, vec4u(0, 1, 2, 3) + ${first} < vec4u(live))`
          : `select(${isWide ? `vec4f(${START[n.fn]})` : START[n.fn]}, ${code}, ${first} < live)`;
      const value = wide && !isWide ? `vec4f(${code})` : code;
      scope.lines.push(n.fn === "add" ? `${sum} += ${code};` : `${sum} = max(${sum}, ${value});`);
    }
    this.splitting = was;
    this.scopes.pop();

    const end = typeof dim === "number" ? `${dim / stride}u` : stride === 1 ? "live" : `(live + ${stride - 1}u) / ${stride}u`;
    const start = wide ? `vec4f(${START[n.fn]})` : START[n.fn];
    const [from, by] = split ? ["me", `${style.group}u`] : ["0u", "1u"];
    outer.lines.push(
      `var ${sum} = ${start};`,
      `for (var ${step} = ${from}; ${step} < ${end}; ${step} += ${by}) {`,
      ...scope.lines.map((l) => `  ${l}`),
      "}",
    );
    outer.vars.add(sum);
    if (split && this.shared) throw new Unfit("a fold can be shared only once");
    this.shared ||= split;
    if (split) this.wideParts = wide;
    if (split)
      outer.lines.push(
        `parts[me] = ${sum};`,
        "workgroupBarrier();",
        "if (me != 0u) { return; }",
        `for (var p = 1u; p < ${style.group}u; p++) { ${sum} = ${n.fn === "add" ? `${sum} + parts[p]` : `max(${sum}, parts[p])`}; }`,
      );
    if (lanes === 1) return { code: sum, wide };
    const all = n.fn === "add" ? `dot(${sum}, vec4f(1.0))` : `max(max(${sum}.x, ${sum}.y), max(${sum}.z, ${sum}.w))`;
    return this.keep(all, false, [sum]);
  }
}

/** The only fold that isn't inside another one, if it is worked out once for each output. */
function topReduce(n: Node, stored: (n: Node) => boolean): Reduce | null {
  const found = new Set<Reduce>();
  const look = (m: Node, root: boolean): void => {
    if (m.op === "leaf" || (!root && stored(m))) return;
    if (m.op === "reduce") found.add(m);
    else if (m.op === "map") m.args.forEach((a) => look(a, false));
    else if (m.op === "view") look(m.arg, false);
  };
  look(n, true);
  return found.size === 1 ? [...found][0]! : null;
}

export const typeOf = (n: Node): Type => (n.op === "leaf" ? n.type : "f32");

/** Two leaves with one name are the same buffer. */
export const bufferOf = (n: Node): string => (n.op === "leaf" ? n.name : n.op === "write" ? n.into.name : `#${n.id}`);

export function flatten(shape: Leaf["shape"], at: Ix[]): Ix {
  return at.reduce((sum, i, a) => sum.mul(most(shape[a]!)).add(i), Ix.of(0));
}

const literal = (v: number) => (Number.isInteger(v) ? `${v}.0` : `${Math.fround(v)}`);
