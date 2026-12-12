// node bench/run.ts: every model on every GPU here, then each GPU's winner on the others.
// Writes results/gpus.json. Needs the two model files named in README.md in models/.
import { readFileSync, writeFileSync } from "node:fs";
import { Engine, type Recipe, recipe } from "../src/engine.ts";
import type { Kernel } from "../src/kernel.ts";
import { openGpu } from "../test/gpu.ts";

const round = (v: number, places = 3) => Number(v.toFixed(places));
const runs = [];
for (const model of ["stories15M", "smollm2"]) {
  const bytes = readFileSync(`models/${model}.gguf`);
  const file = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const sides: { engine: Engine; gpu: string; recipe: Recipe; row: Record<string, unknown> }[] = [];
  for (const preference of ["high-performance", "low-power"] as const) {
    const device = await openGpu(preference);
    const gpu = { nvidia: "NVIDIA GTX 1650 Ti", amd: "AMD Radeon (built in)" }[device.adapterInfo.vendor] ?? device.adapterInfo.vendor;
    if (sides.some((s) => s.gpu === gpu)) continue;
    const engine = new Engine(device, file);
    const [plain, ruled] = [engine.plain(), engine.ruled()];
    const ms = { plain: await speed(engine, plain), ruled: await speed(engine, ruled) };
    const trace: { tried: number; best: number }[] = [];
    const start = performance.now();
    const found = await engine.search(({ tried, best, kept }) => kept && trace.push({ tried, best: round(best) }));
    const seconds = (performance.now() - start) / 1000;
    const row = {
      model, gpu, ...ms, found: await speed(engine, found.kernels), other: 0,
      // The rule of thumb for fusing, but with well-written kernels: what searching adds on its own.
      started: trace[0]!.best, predicted: round(found.predicted),
      tried: found.tried, seconds: round(seconds, 0), kernels: [plain.length, ruled.length, found.kernels.length], trace,
    };
    trace.push({ tried: found.tried, best: round(found.predicted) });
    sides.push({ engine, gpu, recipe: recipe(found), row });
  }
  for (const [i, side] of sides.entries()) {
    const other = sides[(i + 1) % sides.length]!;
    if (other !== side) side.row.other = await speed(side.engine, side.engine.follow(other.recipe));
    const { trace: _, ...shown } = side.row;
    console.log(JSON.stringify(shown));
    runs.push(side.row);
  }
}
writeFileSync("results/gpus.json", `${JSON.stringify({ date: new Date().toISOString().slice(0, 10), runs })}\n`);
process.exit(0);

async function speed(engine: Engine, kernels: Kernel[]): Promise<number> {
  const program = await engine.load(kernels);
  const ms = await engine.speed(program);
  program.destroy();
  return round(ms);
}
