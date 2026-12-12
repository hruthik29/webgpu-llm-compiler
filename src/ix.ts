/**
 * Index arithmetic that simplifies itself. Knowing the range of every variable, it can prove that
 * (32*i + 4 + lane) / 32 is just i, which is what lets the compiler read several weights at once.
 */
export type Env = Record<string, number>;

type Atom =
  | { kind: "var"; name: string; size: number }
  | { kind: "div" | "mod"; of: Ix; by: number };

interface Term {
  atom: Atom;
  times: number;
}

export class Ix {
  readonly terms: ReadonlyMap<string, Term>;
  readonly plus: number;

  private constructor(terms: ReadonlyMap<string, Term>, plus: number) {
    this.terms = terms;
    this.plus = plus;
  }

  static of(value: number): Ix {
    return new Ix(new Map(), value);
  }

  /** A variable that runs from 0 up to, but not including, `size`. */
  static var(name: string, size: number): Ix {
    return size === 1 ? Ix.of(0) : Ix.atom({ kind: "var", name, size });
  }

  private static atom(atom: Atom): Ix {
    const key = atom.kind === "var" ? atom.name : `(${atom.of} ${atom.kind === "div" ? "/" : "%"} ${atom.by}u)`;
    return new Ix(new Map([[key, { atom, times: 1 }]]), 0);
  }

  add(other: Ix | number): Ix {
    if (typeof other === "number") return new Ix(this.terms, this.plus + other);
    const terms = new Map(this.terms);
    for (const [key, { atom, times }] of other.terms) {
      const total = (terms.get(key)?.times ?? 0) + times;
      if (total) terms.set(key, { atom, times: total });
      else terms.delete(key);
    }
    return new Ix(terms, this.plus + other.plus);
  }

  mul(by: number): Ix {
    if (by === 0) return Ix.of(0);
    return new Ix(new Map([...this.terms].map(([k, t]) => [k, { ...t, times: t.times * by }])), this.plus * by);
  }

  div(by: number): Ix {
    const [whole, rest] = this.split(by);
    return rest.within(by) ? whole : whole.add(Ix.atom({ kind: "div", of: rest, by }));
  }

  mod(by: number): Ix {
    const [, rest] = this.split(by);
    return rest.within(by) ? rest : Ix.atom({ kind: "mod", of: rest, by });
  }

  /** this = whole * by + rest, with everything that divides exactly moved into whole. */
  private split(by: number): [Ix, Ix] {
    const [whole, rest] = [new Map<string, Term>(), new Map<string, Term>()];
    for (const [key, t] of this.terms)
      if (t.times % by === 0) whole.set(key, { ...t, times: t.times / by });
      else rest.set(key, t);
    const plus = Math.floor(this.plus / by);
    const left = new Ix(rest, this.plus - plus * by);
    if (left.min < 0) throw new Error(`can't divide ${left}, it may be negative`);
    return [new Ix(whole, plus), left];
  }

  private within(size: number): boolean {
    return this.max < size;
  }

  get max(): number {
    return this.bound((t) => t > 0);
  }

  get min(): number {
    return this.bound((t) => t < 0);
  }

  private bound(counts: (times: number) => boolean): number {
    let total = this.plus;
    for (const { atom, times } of this.terms.values()) if (counts(times)) total += times * top(atom);
    return total;
  }

  get constant(): number | null {
    return this.terms.size ? null : this.plus;
  }

  /** How much this grows when the variable grows by one, or null if that isn't fixed. */
  stride(name: string): number | null {
    let found = 0;
    for (const { atom, times } of this.terms.values())
      if (atom.kind === "var") found += atom.name === name ? times : 0;
      else if (atom.of.uses(name)) return null;
    return found;
  }

  uses(name: string): boolean {
    return this.vars().has(name);
  }

  vars(into = new Set<string>()): Set<string> {
    for (const { atom } of this.terms.values())
      if (atom.kind === "var") into.add(atom.name);
      else atom.of.vars(into);
    return into;
  }

  /** The same index with one variable fixed. */
  fix(name: string, value: number): Ix {
    let out = Ix.of(this.plus);
    for (const { atom, times } of this.terms.values()) {
      let part = Ix.atom(atom);
      if (atom.kind === "var") part = atom.name === name ? Ix.of(value) : part;
      else part = atom.of.fix(name, value)[atom.kind](atom.by);
      out = out.add(part.mul(times));
    }
    return out;
  }

  eval(env: Env): number {
    let total = this.plus;
    for (const { atom, times } of this.terms.values()) {
      let value: number;
      if (atom.kind === "var") value = env[atom.name]!;
      else {
        const inner = atom.of.eval(env);
        value = atom.kind === "div" ? Math.floor(inner / atom.by) : inner % atom.by;
      }
      total += times * value;
    }
    return total;
  }

  /** As WGSL. Unsigned arithmetic wraps, so taking away is safe when the result isn't negative. */
  toString(): string {
    // Sorted, so that equal indexes always read the same.
    const parts = [...this.terms].map(([key, t]) => [key, t.times] as const);
    parts.sort(([a, m], [b, n]) => Number(n > 0) - Number(m > 0) || (a < b ? -1 : 1));
    let text = "";
    for (const [key, times] of parts) {
      const size = Math.abs(times);
      text += `${times < 0 ? " - " : text ? " + " : ""}${size === 1 ? key : `${size}u * ${key}`}`;
    }
    if (this.plus < 0) text += ` - ${-this.plus}u`;
    else if (this.plus || !text) text = `${this.plus}u${text && !text.startsWith(" -") ? " + " : ""}${text}`;
    const single = this.terms.size === 0 || text === parts[0]![0];
    return single ? text : `(${text})`;
  }
}

const top = (atom: Atom): number =>
  atom.kind === "var" ? atom.size - 1 : atom.kind === "mod" ? atom.by - 1 : Math.floor(atom.of.max / atom.by);
