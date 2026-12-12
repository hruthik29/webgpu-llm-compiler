import { type Graph, most, type Node } from "./graph.ts";
import { bufferOf, generate, type Kernel, PLAIN, type Style, Unfit } from "./kernel.ts";
import { byRule, bytes, choices, isStored, schedule, type Stored } from "./plan.ts";
import { type Buffers, Pipelines } from "./runner.ts";

/** Times one kernel on the real GPU, using its own clock when it has one. */
export class Stopwatch {
  private readonly pipelines: Pipelines;
  private readonly device: GPUDevice;
  private readonly buffers: Buffers;
  private readonly scratch = new Map<string, GPUBuffer>();
  private readonly step: GPUBuffer;
  private readonly live: number;
  private readonly clock: { set: GPUQuerySet; raw: GPUBuffer; read: GPUBuffer } | null;

  constructor(pipelines: Pipelines, buffers: Buffers, live: number) {
    this.pipelines = pipelines;
    this.device = pipelines.device;
    this.buffers = buffers;
    this.live = live;
    this.step = this.device.createBuffer({ size: 16, usage: 0x40 | 0x8 });
    this.device.queue.writeBuffer(this.step, 0, new Uint32Array([1, live - 1, live]));
    this.clock = this.device.features.has("timestamp-query")
      ? {
          set: this.device.createQuerySet({ type: "timestamp", count: 2 }),
          raw: this.device.createBuffer({ size: 16, usage: 0x200 | 0x4 }), // QUERY_RESOLVE | COPY_SRC
          read: this.device.createBuffer({ size: 16, usage: 0x1 | 0x8 }),
        }
      : null;
  }

  /** Milliseconds for one run: the best of three goes at running it many times over. */
  async time(kernel: Kernel): Promise<number> {
    const pipeline = await this.pipelines.get(kernel.code);
    const bound = [this.step, ...kernel.reads.map((r, i) => this.buffer(r, i)), this.space(bytes(kernel.root), "to")];
    // Writing to a state buffer is timed on scratch space of the same size.
    if (kernel.root.op === "write") bound[bound.length - 1] = this.space(bytes(kernel.root.into), "to");
    const group = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bound.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const groups = kernel.groups(this.live);
    let repeats = 4;
    let total = await this.go(pipeline, group, groups, repeats);
    // Clocks in browsers are coarse, so run it often enough to be sure.
    while (total < 2 && repeats < 4096) {
      repeats = Math.min(4096, Math.ceil(repeats * Math.min(16, Math.max(2, 3 / Math.max(total, 0.05)))));
      total = await this.go(pipeline, group, groups, repeats);
    }
    for (let i = 0; i < 2; i++) total = Math.min(total, await this.go(pipeline, group, groups, repeats));
    return total / repeats;
  }

  private buffer(n: Node, i: number): GPUBuffer {
    return this.buffers.get(bufferOf(n)) ?? this.space(bytes(n), String(i));
  }

  private space(size: number, use: string): GPUBuffer {
    const key = `${use} ${size}`;
    let buffer = this.scratch.get(key);
    if (!buffer) this.scratch.set(key, (buffer = this.device.createBuffer({ size: Math.max(16, size), usage: 0x80 })));
    return buffer;
  }

  private async go(pipeline: GPUComputePipeline, group: GPUBindGroup, groups: number, repeats: number): Promise<number> {
    const encoder = this.device.createCommandEncoder();
    const clock = this.clock;
    const pass = encoder.beginComputePass(
      clock ? { timestampWrites: { querySet: clock.set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {},
    );
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    for (let i = 0; i < repeats; i++) pass.dispatchWorkgroups(groups);
    pass.end();
    if (clock) {
      encoder.resolveQuerySet(clock.set, 0, 2, clock.raw, 0);
      encoder.copyBufferToBuffer(clock.raw, 0, clock.read, 0, 16);
    }
    const start = performance.now();
    this.device.queue.submit([encoder.finish()]);
    if (!clock) {
      await this.device.queue.onSubmittedWorkDone();
      return performance.now() - start;
    }
    await clock.read.mapAsync(0x1);
    const [from, to] = new BigUint64Array(clock.read.getMappedRange().slice(0));
    clock.read.unmap();
    return Math.max(0, Number(to! - from!) / 1e6);
  }

  destroy(): void {
    for (const b of [this.step, ...this.scratch.values()]) b.destroy();
    this.clock?.set.destroy();
    this.clock?.raw.destroy();
    this.clock?.read.destroy();
  }
}

export interface Progress {
  tried: number;
  /** Predicted milliseconds for one token. */
  best: number;
  note: string;
  /** Set when this try was kept. */
  kept: boolean;
}

export interface Found {
  kernels: Kernel[];
  stored: Stored;
  predicted: number;
  tried: number;
}

interface Timed {
  style: Style;
  ms: number;
}

const QUICK: Style[] = [
  { group: 64, lanes: "in", unroll: 4, split: false },
  { group: 64, lanes: "in", unroll: 1, split: true },
  { group: 64, lanes: "out", unroll: 1, split: false },
];

/**
 * Find the fastest program for this model on this GPU. First decide what to fuse, then how to write
 * each kernel. Layers are alike, so one measurement settles the same question for all of them.
 */
export class Search {
  private readonly graph: Graph;
  private readonly out: Node;
  private readonly watch: Stopwatch;
  private readonly most: number;
  private readonly tell: (p: Progress) => void;
  private readonly trial: (kernels: Kernel[]) => Promise<number>;
  /** Milliseconds to launch a kernel, whatever it does. This is what makes fusing pay. */
  private launch = 0;
  private readonly known = new Map<string, Timed>();
  private readonly polished = new Set<string>();
  private tried = 0;

  /** `trial` runs a whole program and returns its milliseconds for one token. */
  constructor(
    graph: Graph,
    out: Node,
    watch: Stopwatch,
    bindings: number,
    trial: (kernels: Kernel[]) => Promise<number>,
    tell: (p: Progress) => void = () => {},
  ) {
    this.graph = graph;
    this.out = out;
    this.watch = watch;
    this.most = bindings;
    this.trial = trial;
    this.tell = tell;
  }

  async run(): Promise<Found> {
    let stored = byRule(this.graph, this.out);
    const alone = await this.cost(stored);
    const first = this.build(stored);
    this.launch = Math.max(0, ((await this.trial(first)) - alone) / first.length);
    let best = this.total(stored);
    this.say("started from the rule of thumb", best, true);

    const roles = [...new Set(choices(this.graph, this.out).map((n) => n.role))];
    for (let changed = true; changed; ) {
      changed = false;
      for (const role of roles) {
        const other = new Set(stored);
        if (!other.delete(role)) other.add(role);
        if (this.work(other) > 1.5 * this.work(stored)) continue; // repeats far too much
        const cost = await this.cost(other, best);
        const better = cost < 0.995 * best; // smaller gains could be noise
        if (better) [stored, best, changed] = [other, cost, true];
        this.say(`${other.has(role) ? "stored" : "fused"} ${describe(this.graph, role)}`, best, better);
      }
    }

    for (const root of schedule(this.out, stored)) {
      await this.polish(root, stored);
      best = this.total(stored);
    }
    return { kernels: this.build(stored), stored, predicted: best, tried: this.tried };
  }

  private build(stored: Stored): Kernel[] {
    const keep = isStored(stored, this.out);
    return schedule(this.out, stored).map((root) => generate(root, keep, this.known.get(this.key(root, keep))!.style));
  }

  /** Kernels that differ only in which weights they read count as one. */
  private key(root: Node, keep: (n: Node) => boolean): string {
    const { code, reads } = generate(root, keep, PLAIN);
    return `${code}${reads.map((r) => r.shape.map(most)).join(";")}`;
  }

  private total(stored: Stored): number {
    const keep = isStored(stored, this.out);
    return schedule(this.out, stored).reduce((s, r) => s + this.launch + this.known.get(this.key(r, keep))!.ms, 0);
  }

  /** Milliseconds for one token with these choices, giving up once it is worse than `limit`. */
  private async cost(stored: Stored, limit = Infinity): Promise<number> {
    const keep = isStored(stored, this.out);
    const times = new Map<string, { root: Node; count: number }>();
    for (const root of schedule(this.out, stored)) {
      const key = this.key(root, keep);
      const seen = times.get(key);
      if (seen) seen.count++;
      else times.set(key, { root, count: 1 });
    }
    let total = 0;
    for (const [key, { count }] of times) total += count * (this.launch + (this.known.get(key)?.ms ?? 0));
    for (const [key, { root, count }] of times) {
      if (total >= limit) return Infinity;
      if (this.known.has(key)) continue;
      let best: Timed = { style: PLAIN, ms: Infinity };
      for (const style of QUICK) best = faster(best, await this.measure(root, keep, style));
      if (best.ms === Infinity) best = await this.measure(root, keep, PLAIN);
      this.known.set(key, best);
      total += count * best.ms;
    }
    return total;
  }

  private async measure(root: Node, keep: (n: Node) => boolean, style: Style): Promise<Timed> {
    try {
      const kernel = generate(root, keep, style);
      if (kernel.reads.length >= this.most || kernel.groups(LONGEST) > 65_535) return { style, ms: Infinity };
      this.tried++;
      return { style, ms: await this.watch.time(kernel) };
    } catch (e) {
      if (e instanceof Unfit) return { style, ms: Infinity };
      throw e;
    }
  }

  /** Change one thing about a kernel at a time for as long as it helps. */
  private async polish(root: Node, stored: Stored): Promise<void> {
    const keep = isStored(stored, this.out);
    const key = this.key(root, keep);
    if (this.polished.has(key)) return;
    this.polished.add(key);
    let best = this.known.get(key)!;
    const seen = new Set([JSON.stringify(best.style)]);
    for (let changed = true; changed; ) {
      changed = false;
      const { style } = best;
      const next: Style[] = [
        ...[16, 32, 64, 128, 256].map((group) => ({ ...style, group })),
        ...[1, 2, 4, 8].map((unroll) => ({ ...style, unroll })),
        ...(["none", "in", "out"] as const).map((lanes) => ({ ...style, lanes })),
        { ...style, split: !style.split },
      ];
      for (const s of next) {
        if (seen.has(JSON.stringify(s))) continue;
        seen.add(JSON.stringify(s));
        const timed = await this.measure(root, keep, s);
        const better = timed.ms < 0.98 * best.ms;
        if (better) [best, changed] = [timed, true];
        this.known.set(key, best);
        this.say(`tried ${s.group} at a time, ${s.lanes === "none" ? "one number" : "four numbers"} per step, unrolled ${s.unroll}×`, this.total(stored), better);
      }
    }
  }

  private say(note: string, best: number, kept: boolean): void {
    this.tell({ tried: this.tried, best, note, kept });
  }

  /** Roughly how many sums this needs, counting work that fusing would repeat. */
  private work(stored: Stored): number {
    const keep = isStored(stored, this.out);
    const each = (n: Node, root: boolean): number => {
      if (n.op === "leaf" || n.op === "const" || n.op === "index" || (!root && keep(n))) return 1;
      if (n.op === "map") return 1 + n.args.reduce((s, a) => s + each(a, false), 0);
      if (n.op === "reduce") return most(n.arg.shape.at(-1)!) * each(n.arg, false);
      return each(n.arg, false);
    };
    return schedule(this.out, stored).reduce((s, n) => s + n.shape.reduce<number>((a, d) => a * most(d), 1) * each(n, true), 0);
  }
}

/** Enough live tokens for any model here. */
const LONGEST = 8192;

const faster = (a: Timed, b: Timed) => (b.ms < a.ms ? b : a);

function describe(graph: Graph, role: string): string {
  const n = graph.nodes.find((x) => x.role === role)!;
  const what = n.op === "map" ? n.fn : n.op === "reduce" ? (n.fn === "add" ? "sum" : "max") : n.op;
  return `${what} [${n.shape.map(most).join(" × ")}]`;
}
