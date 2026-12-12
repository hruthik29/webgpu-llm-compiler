import type { Leaf, Node } from "./graph.ts";
import { bufferOf, type Kernel } from "./kernel.ts";
import { allocate, bytes, type Memory } from "./plan.ts";

export interface Step {
  token: number;
  pos: number;
}

/** Weights and state on the GPU, by name. They are shared by every version of a program. */
export type Buffers = Map<string, GPUBuffer>;

const STORAGE = 0x80 | 0x8 | 0x4; // STORAGE | COPY_DST | COPY_SRC

export function upload(device: GPUDevice, data: ArrayBufferView<ArrayBuffer>): GPUBuffer {
  const buffer = device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage: STORAGE });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

/** Builds each piece of code once, however many kernels share it. */
export class Pipelines {
  private readonly made = new Map<string, Promise<GPUComputePipeline>>();
  readonly device: GPUDevice;

  constructor(device: GPUDevice) {
    this.device = device;
  }

  get(code: string): Promise<GPUComputePipeline> {
    let pipeline = this.made.get(code);
    if (!pipeline) {
      const module = this.device.createShaderModule({ code });
      pipeline = this.device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
      this.made.set(code, pipeline);
    }
    return pipeline;
  }
}

export interface Taste {
  /** 0 always takes the likeliest token. Higher is more varied. */
  temperature: number;
  /** Never take a token this many times less likely than the best one. */
  cutoff: number;
  seed: number;
}

/**
 * Choose the next token on the GPU, so it never waits for the CPU. Adding Gumbel noise to each
 * score and taking the highest is the same as drawing a token by its probability.
 */
const choose = (tokens: number) => `struct Taste { temperature: f32, floor: f32, seed: u32 }
struct Step { token: u32, pos: u32, live: u32 }
@group(0) @binding(0) var<uniform> taste: Taste;
@group(0) @binding(1) var<uniform> step: Step;
@group(0) @binding(2) var<storage, read> scores: array<f32>;
@group(0) @binding(3) var<storage, read_write> picked: u32;
var<workgroup> best: array<vec2f, 128>;

fn random(seed: vec3u) -> f32 { // pcg3d, by Jarzynski and Olano
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16);
  v.x += v.y * v.z;
  return (f32(v.x >> 9u) + 0.5) / 8388608.0;
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) me: u32) {
  var top = -1e30;
  for (var i = me; i < ${tokens}u; i += 128u) { top = max(top, scores[i]); }
  best[me].x = top;
  workgroupBarrier();
  for (var i = 0u; i < 128u; i++) { top = max(top, best[i].x); }
  workgroupBarrier();
  var mine = vec2f(-1e30, 0.0);
  for (var i = me; i < ${tokens}u; i += 128u) {
    var score = scores[i];
    if (score < top - taste.floor) { continue; }
    if (taste.temperature > 0.0) {
      score = score / taste.temperature - log(-log(random(vec3u(i, step.pos, taste.seed))));
    }
    if (score > mine.x) { mine = vec2f(score, f32(i)); }
  }
  best[me] = mine;
  workgroupBarrier();
  if (me != 0u) { return; }
  for (var i = 1u; i < 128u; i++) { if (best[i].x > mine.x) { mine = best[i]; } }
  picked = u32(mine.y);
}
`;

/** A compiled program, ready to run. */
export class Program {
  readonly memory: Memory;
  readonly kernels: Kernel[];
  private readonly device: GPUDevice;
  private readonly step: GPUBuffer;
  private readonly slots: GPUBuffer[];
  private readonly steps: { pipeline: GPUComputePipeline; group: GPUBindGroup; kernel: Kernel }[] = [];
  private readonly answer: GPUBuffer;
  private readonly result: GPUBuffer;
  private readonly taste: GPUBuffer;
  private readonly picked: GPUBuffer;
  private choose!: GPUComputePipeline;
  private chooseGroup!: GPUBindGroup;

  private constructor(device: GPUDevice, kernels: Kernel[]) {
    this.device = device;
    this.kernels = kernels;
    this.memory = allocate(kernels);
    this.step = device.createBuffer({ size: 16, usage: 0x40 | 0x8 }); // UNIFORM | COPY_DST
    this.slots = this.memory.sizes.map((size) => device.createBuffer({ size, usage: STORAGE }));
    const out = kernels.at(-1)!.root;
    this.result = this.slots[this.memory.slot.get(bufferOf(out))!]!;
    this.taste = device.createBuffer({ size: 16, usage: 0x40 | 0x8 });
    this.picked = device.createBuffer({ size: 4, usage: STORAGE });
    this.answer = device.createBuffer({ size: Math.max(16, bytes(out)), usage: 0x1 | 0x8 }); // MAP_READ | COPY_DST
  }

  static async create(pipelines: Pipelines, kernels: Kernel[], buffers: Buffers): Promise<Program> {
    const program = new Program(pipelines.device, kernels);
    const ready = await Promise.all(kernels.map((k) => pipelines.get(k.code)));
    const find = (n: Node) => {
      const slot = program.memory.slot.get(bufferOf(n));
      const buffer = slot === undefined ? buffers.get(bufferOf(n)) : program.slots[slot];
      if (!buffer) throw new Error(`nothing is stored for ${(n as Leaf).name ?? n.id}`);
      return buffer;
    };
    kernels.forEach((kernel, i) => {
      const pipeline = ready[i]!;
      const bound = [program.step, ...kernel.reads.map(find), find(kernel.root)];
      const entries = bound.map((buffer, binding) => ({ binding, resource: { buffer } }));
      const group = pipelines.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
      program.steps.push({ pipeline, group, kernel });
    });
    program.choose = await pipelines.get(choose(bytes(kernels.at(-1)!.root) / 4));
    program.chooseGroup = pipelines.device.createBindGroup({
      layout: program.choose.getBindGroupLayout(0),
      entries: [program.taste, program.step, program.result, program.picked].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    return program;
  }

  private encode(pass: GPUComputePassEncoder, live: number): void {
    let current: GPUComputePipeline | null = null;
    for (const { pipeline, group, kernel } of this.steps) {
      if (pipeline !== current) pass.setPipeline(pipeline);
      current = pipeline;
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(kernel.groups(live));
    }
  }

  /** Run one token and return the score of every token that could come next. */
  async run({ token, pos }: Step): Promise<Float32Array> {
    this.device.queue.writeBuffer(this.step, 0, new Uint32Array([token, pos, pos + 1]));
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.encode(pass, pos + 1);
    pass.end();
    encoder.copyBufferToBuffer(this.result, 0, this.answer, 0, this.answer.size);
    this.device.queue.submit([encoder.finish()]);
    return new Float32Array(await read(this.answer));
  }

  /**
   * Continue a text, reading the result back only once. Tokens in `given` are fed in order, and
   * after the last of them each token follows from the one before. Returns the chosen tokens.
   */
  async write(given: number[], pos: number, count: number, taste: Taste): Promise<Uint32Array> {
    const { device } = this;
    const total = given.length + count - 1;
    const floor = taste.temperature > 0 ? taste.temperature * Math.log(taste.cutoff) : 0;
    const settings = new DataView(new ArrayBuffer(16));
    settings.setFloat32(0, taste.temperature, true);
    settings.setFloat32(4, Math.max(0, floor), true);
    settings.setUint32(8, taste.seed, true);
    device.queue.writeBuffer(this.taste, 0, settings.buffer);
    const steps = new Uint32Array(total * 3);
    for (let i = 0; i < total; i++) steps.set([given[i] ?? 0, pos + i, pos + i + 1], i * 3);
    const script = upload(device, steps);
    const history = device.createBuffer({ size: count * 4, usage: 0x1 | 0x8 });

    const encoder = device.createCommandEncoder();
    for (let i = 0; i < total; i++) {
      encoder.copyBufferToBuffer(script, i * 12, this.step, 0, 12);
      if (i >= given.length) encoder.copyBufferToBuffer(this.picked, 0, this.step, 0, 4);
      const pass = encoder.beginComputePass();
      this.encode(pass, pos + i + 1);
      const chosen = i - given.length + 1;
      if (chosen >= 0) {
        pass.setPipeline(this.choose);
        pass.setBindGroup(0, this.chooseGroup);
        pass.dispatchWorkgroups(1);
      }
      pass.end();
      if (chosen >= 0) encoder.copyBufferToBuffer(this.picked, 0, history, chosen * 4, 4);
    }
    device.queue.submit([encoder.finish()]);
    const out = new Uint32Array(await read(history));
    script.destroy();
    history.destroy();
    return out;
  }

  destroy(): void {
    for (const b of [this.step, this.answer, this.taste, this.picked, ...this.slots]) b.destroy();
  }
}

async function read(buffer: GPUBuffer): Promise<ArrayBuffer> {
  await buffer.mapAsync(0x1);
  const copy = buffer.getMappedRange().slice(0);
  buffer.unmap();
  return copy;
}
