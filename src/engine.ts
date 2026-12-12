import { readGguf } from "./gguf.ts";
import { generate, type Kernel, PLAIN, type Style } from "./kernel.ts";
import { type Llama, llama } from "./llama.ts";
import { byRule, compile, isStored, schedule, type Stored, unfused } from "./plan.ts";
import { type Buffers, Pipelines, Program, type Taste, upload } from "./runner.ts";
import { type Found, type Progress, Search, Stopwatch } from "./search.ts";
import { type Tokenizer, tokenizer } from "./tokens.ts";

export const GREEDY: Taste = { temperature: 0, cutoff: 1, seed: 0 };
const BATCH = 16; // tokens between trips back to the CPU

/** What a search found, small enough to keep for next time or try on another GPU. */
export interface Recipe {
  stored: string[];
  styles: Style[];
}

export const recipe = ({ stored, kernels }: Found): Recipe => ({ stored: [...stored], styles: kernels.map((k) => k.style) });

/** A model on a GPU, and the different ways to run it. */
export class Engine {
  readonly model: Llama;
  readonly words: Tokenizer;
  private readonly pipelines: Pipelines;
  private readonly buffers: Buffers = new Map();

  constructor(device: GPUDevice, file: ArrayBuffer, longest = 512) {
    const parsed = readGguf(file);
    this.model = llama(parsed, longest);
    this.words = tokenizer(parsed.meta);
    this.pipelines = new Pipelines(device);
    for (const [name, t] of parsed.tensors) this.buffers.set(name, upload(device, t.data));
    for (const [name, size] of this.model.state) this.buffers.set(name, upload(device, new Float32Array(size)));
  }

  /** One simple kernel for every operation. */
  plain(): Kernel[] {
    const { graph, out } = this.model;
    return compile(out, unfused(graph, out), () => PLAIN);
  }

  /** Fused by a rule of thumb, with the same simple code. */
  ruled(): Kernel[] {
    const { graph, out } = this.model;
    return compile(out, byRule(graph, out), () => PLAIN);
  }

  follow({ stored, styles }: Recipe): Kernel[] {
    const { out } = this.model;
    const set: Stored = new Set(stored);
    const roots = schedule(out, set);
    if (roots.length !== styles.length) throw new Error("this recipe is for another model");
    return roots.map((root, i) => generate(root, isStored(set, out), styles[i]!));
  }

  async search(tell?: (p: Progress) => void): Promise<Found> {
    const { graph, out, context } = this.model;
    const { device } = this.pipelines;
    const watch = new Stopwatch(this.pipelines, this.buffers, Math.min(64, context / 2));
    const trial = async (kernels: Kernel[]) => {
      const program = await this.load(kernels);
      const ms = await this.speed(program);
      program.destroy();
      return ms;
    };
    try {
      return await new Search(graph, out, watch, device.limits.maxStorageBuffersPerShaderStage, trial, tell).run();
    } finally {
      watch.destroy();
    }
  }

  load(kernels: Kernel[]): Promise<Program> {
    return Program.create(this.pipelines, kernels, this.buffers);
  }

  /** Milliseconds for a token over the first 96 tokens of a text, the best of a few goes. */
  async speed(program: Program, goes = 4): Promise<number> {
    let best = Infinity;
    await program.write([1], 0, BATCH, GREEDY); // the first run also sets things up
    for (let go = 0; go < goes; go++) {
      const start = performance.now();
      let next = 1;
      const tokens = Math.min(96, this.model.context);
      for (let pos = 0; pos < tokens; pos += BATCH) next = (await program.write([next], pos, BATCH, GREEDY)).at(-1)!;
      best = Math.min(best, (performance.now() - start) / tokens);
    }
    return best;
  }

  /** Write on from a prompt, a few words at a time, until the model stops or runs out of room. */
  async *write(program: Program, prompt: number[], taste: Taste): AsyncGenerator<number[]> {
    const { context } = this.model;
    let given = prompt.slice(-(context - BATCH));
    let pos = 0;
    while (pos + given.length + BATCH <= context) {
      const chosen = [...(await program.write(given, pos, BATCH, taste))];
      pos += given.length + BATCH - 1;
      const stop = chosen.findIndex((t) => this.words.stop.has(t));
      yield stop < 0 ? chosen : chosen.slice(0, stop);
      if (stop >= 0) return;
      given = [chosen.at(-1)!];
    }
  }
}
