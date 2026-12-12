import assert from "node:assert/strict";
import { before, test } from "node:test";
import { floats } from "../src/gguf.ts";
import { most } from "../src/graph.ts";
import { interpret } from "../src/interpret.ts";
import { generate, type Kernel, PLAIN, type Style, Unfit } from "../src/kernel.ts";
import { llama } from "../src/llama.ts";
import { allocate, byRule, choices, compile, isStored, schedule, type Stored, unfused } from "../src/plan.ts";
import { type Buffers, Pipelines, Program, upload } from "../src/runner.ts";
import { Search, Stopwatch } from "../src/search.ts";
import { openGpu } from "./gpu.ts";
import { randomiser, tinyModel } from "./tiny.ts";

const parsed = tinyModel();
const model = llama(parsed, 64);
const { graph, out } = model;
const text = [1, 9, 130, 77, 4, 4, 159];
let device: GPUDevice;
let pipelines: Pipelines;
let truth: Float32Array[];

before(async () => {
  device = await openGpu();
  pipelines = new Pipelines(device);
  const leaves = new Map([...parsed.tensors].map(([name, t]) => [name, floats(t)]));
  for (const [name, size] of model.state) leaves.set(name, new Float32Array(size));
  truth = text.map((token, pos) => interpret(out, leaves, { token, pos, live: pos + 1 }));
  const spread = Math.max(...truth.at(-1)!) - Math.min(...truth.at(-1)!);
  assert.ok(spread > 0.5, "the tiny model should have something to say");
});

function buffers(): Buffers {
  const all: Buffers = new Map([...parsed.tensors].map(([name, t]) => [name, upload(device, t.data)]));
  // Leftovers from an earlier text must not matter, so start with rubbish in the memory.
  for (const [name, size] of model.state) all.set(name, upload(device, new Float32Array(size).fill(1e3)));
  return all;
}

async function check(kernels: Kernel[], what: string): Promise<void> {
  const program = await Program.create(pipelines, kernels, buffers());
  for (const [pos, token] of text.entries()) {
    const got = await program.run({ token, pos });
    truth[pos]!.forEach((want, i) => {
      if (Math.abs(want - got[i]!) > 2e-3) assert.fail(`${what}: token ${pos}, score ${i} is ${got[i]}, not ${want}`);
    });
  }
  program.destroy();
}

/** Every kernel in this style if it can be, and how many could. */
function styled(stored: Stored, style: Style): [Kernel[], number] {
  let count = 0;
  const kernels = schedule(out, stored).map((root) => {
    try {
      const kernel = generate(root, isStored(stored, out), style);
      count++;
      return kernel;
    } catch (e) {
      if (!(e instanceof Unfit)) throw e;
      return generate(root, isStored(stored, out), PLAIN);
    }
  });
  return [kernels, count];
}

test("every style of code gives the right answers, fused or not", async () => {
  for (const stored of [unfused(graph, out), byRule(graph, out)])
    for (const lanes of ["none", "in", "out"] as const)
      for (const unroll of [1, 2, 8])
        for (const split of [false, true]) {
          const style = { group: 32, lanes, unroll, split };
          const [kernels, count] = styled(stored, style);
          assert.ok(count >= 20, `${JSON.stringify(style)} fits only ${count} kernels`);
          await check(kernels, JSON.stringify(style));
        }
});

test("any choice of what to fuse gives the right answers", async () => {
  const random = randomiser(5);
  const roles = [...new Set(choices(graph, out).map((n) => n.role))];
  for (let round = 0; round < 12; round++) {
    const stored = new Set(byRule(graph, out));
    for (const role of roles) if (random() < 0.15) if (!stored.delete(role)) stored.add(role);
    const kernels = styled(stored, { group: 64, lanes: "in", unroll: 2, split: false })[0];
    if (kernels.some((k) => k.reads.length >= device.limits.maxStorageBuffersPerShaderStage)) continue;
    await check(kernels, `round ${round}`);
  }
});

test("the search finds a program that gives the right answers", async () => {
  const watch = new Stopwatch(pipelines, buffers(), 32);
  let best = Infinity;
  const search = new Search(graph, out, watch, device.limits.maxStorageBuffersPerShaderStage, async () => 1, (p) => {
    assert.ok(p.best <= best + 1e-9, "the best so far never gets worse");
    best = p.best;
  });
  const found = await search.run();
  assert.ok(found.tried > 50);
  await check(found.kernels, "found");
});

test("results share memory only when they are never needed together", () => {
  const kernels = compile(out, unfused(graph, out), () => PLAIN);
  const { slot, sizes, apart } = allocate(kernels);
  assert.ok(sizes.reduce((a, b) => a + b) < apart / 3);
  const holds = new Map<number, number>();
  for (const { root, reads } of kernels) {
    for (const r of reads) if (slot.has(`#${r.id}`)) assert.equal(holds.get(slot.get(`#${r.id}`)!), r.id, "it was overwritten too soon");
    if (root.op !== "write") holds.set(slot.get(`#${root.id}`)!, root.id);
  }
});

test("writing on the GPU matches choosing tokens on the CPU", async () => {
  const program = await Program.create(pipelines, compile(out, byRule(graph, out), () => PLAIN), buffers());
  const want: number[] = [];
  let next = 0;
  for (let pos = 0; pos < text.length + 9; pos++) {
    const scores = await program.run({ token: text[pos] ?? next, pos });
    next = scores.indexOf(Math.max(...scores));
    if (pos >= text.length - 1) want.push(next);
  }
  const got = await program.write(text, 0, 10, { temperature: 0, cutoff: 1, seed: 0 });
  assert.deepEqual([...got], want);
});

test("random choices follow the model's probabilities, and respect the cutoff", async () => {
  const program = await Program.create(pipelines, compile(out, byRule(graph, out), () => PLAIN), buffers());
  const taste = { temperature: 0.5, cutoff: 5 };
  const scores = await program.run({ token: 7, pos: 0 });
  const top = Math.max(...scores);
  const weight = [...scores].map((s) => (s >= top - taste.temperature * Math.log(taste.cutoff) ? Math.exp((s - top) / taste.temperature) : 0));
  const total = weight.reduce((a, b) => a + b);
  const tries = 3000;
  const seen = new Array<number>(weight.length).fill(0);
  for (let seed = 0; seed < tries; seed++) seen[(await program.write([7], 0, 1, { ...taste, seed }))[0]!]!++;
  weight.forEach((w, i) => {
    const want = (w / total) * tries;
    if (!w) assert.equal(seen[i], 0, `token ${i} is past the cutoff`);
    else assert.ok(Math.abs(seen[i]! - want) < 5 * Math.sqrt(want) + 1, `token ${i}: ${seen[i]} times, not ${want.toFixed(0)}`);
  });
});

test("layers share their code", () => {
  const codes = compile(out, byRule(graph, out), () => PLAIN).filter((k) => k.root.role.startsWith("layer"));
  // One layer's weights are floats and the other's are packed, so only kernels without weights match.
  assert.ok(new Set(codes.map((k) => k.code)).size < codes.length * 0.8);
  assert.equal(most(out.shape[0]!), 160);
});
