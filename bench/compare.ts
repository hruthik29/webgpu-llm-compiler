// node bench/compare.ts: do we write the same words as Ollama (llama.cpp) from the same file?
// First: ollama create ks-stories15M -f <a Modelfile with FROM ./models/stories15M.gguf>, and the same for smollm2.
import { readFileSync } from "node:fs";
import { Engine, GREEDY } from "../src/engine.ts";
import { openGpu } from "../test/gpu.ts";

const PROMPTS: Record<string, string[]> = {
  stories15M: ["Once upon a time", "Lily and Tom went to the park.", "The old dog was sad because", "One day, a big red car", "Mum said it was time for bed,"],
  smollm2: ["Why is the sky blue?", "Write one sentence about the sea.", "What is 2 + 2?", "Name three fruits.", "Who was Ada Lovelace?"].map(
    (q) => `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n${q}<|im_end|>\n<|im_start|>assistant\n`,
  ),
};
const device = await openGpu();
for (const [model, prompts] of Object.entries(PROMPTS)) {
  const bytes = readFileSync(`models/${model}.gguf`);
  const engine = new Engine(device, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
  const program = await engine.load(engine.ruled());
  for (const prompt of prompts) {
    const response = await fetch("http://localhost:11434/api/generate", {
      method: "POST",
      body: JSON.stringify({ model: `ks-${model}`, prompt, raw: true, stream: false, options: { temperature: 0, num_predict: 60, num_ctx: 512, repeat_penalty: 1 } }),
    });
    const theirs = (await response.json()) as { response: string; eval_count: number; eval_duration: number; prompt_eval_count: number };
    const tokens = [...(engine.words.begin === null ? [] : [engine.words.begin]), ...engine.words.encode(prompt)];
    const mine: number[] = [];
    for await (const more of engine.write(program, tokens, GREEDY)) if (mine.push(...more) >= 60) break;
    // Where the two part ways, how close was the choice? Rounding can only tip a near tie.
    const rest = engine.words.encode(prompt + theirs.response).slice(engine.words.encode(prompt).length);
    const at = mine.findIndex((t, i) => i < rest.length && t !== rest[i]);
    let verdict = "same text";
    if (at >= 0) {
      let scores = new Float32Array();
      for (const [pos, token] of [...tokens, ...mine.slice(0, at)].entries()) scores = new Float32Array(await program.run({ token, pos }));
      const chance = (t: number) => 1 / scores.reduce((s, x) => s + Math.exp(x - scores[t]!), 0);
      verdict = `parted at word piece ${at + 1}, where we gave ours ${percent(chance(mine[at]!))} and theirs ${percent(chance(rest[at]!))}`;
    }
    const speed = Math.round(theirs.eval_count / (theirs.eval_duration / 1e9));
    console.log(`${model}: prompt of ${tokens.length} and ${theirs.prompt_eval_count} tokens; ${verdict}; Ollama ran at ${speed} tokens a second`);
  }
}
process.exit(0);

function percent(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}
