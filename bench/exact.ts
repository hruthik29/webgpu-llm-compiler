// Scores after each prompt, for bench/exact.py to check against another implementation.
import { readFileSync, writeFileSync } from "node:fs";
import { Engine } from "../src/engine.ts";
import { openGpu } from "../test/gpu.ts";

const TEXT: Record<string, string> = {
  stories15M: "Once upon a time, there was a little girl named Lily. She loved to play outside and",
  smollm2: "<|im_start|>user\nName three fruits.<|im_end|>\n<|im_start|>assistant\nThree fruits are:\n\n1. A",
};
const device = await openGpu();
const out: Record<string, { tokens: number[]; scores: number[][] }> = {};
for (const [model, text] of Object.entries(TEXT)) {
  const bytes = readFileSync(`models/${model}.gguf`);
  const engine = new Engine(device, bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer);
  const program = await engine.load((await engine.search()).kernels);
  const tokens = [...(engine.words.begin === null ? [] : [engine.words.begin]), ...engine.words.encode(text)];
  const scores = [];
  for (const [pos, token] of tokens.entries()) scores.push([...(await program.run({ token, pos }))]);
  out[model] = { tokens, scores };
}
writeFileSync("models/scores.json", JSON.stringify(out));
process.exit(0);
