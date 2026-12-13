# webgpu-llm-compiler

[![ci](https://github.com/hruthik29/webgpu-llm-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/hruthik29/webgpu-llm-compiler/actions/workflows/ci.yml)

A compiler that turns a language model into GPU code, then searches for the fastest version on
*your* graphics card.

The fastest way to run a model depends on the chip. Rather than guess, this compiler writes hundreds
of versions of its own GPU code, times them on the real hardware and keeps the winner. It has no
runtime dependencies: the file reader, tokenizer, compiler and search are all here, in TypeScript
and WebGPU.

**[Compile a model in your browser](https://hruthik29.github.io/webgpu-llm-compiler/)** (Chrome or Edge on a
computer; about half a minute)

![The search finding a version several times faster](docs/screenshot.png)

That run is on the laptop's built-in AMD chip. Speeds vary a little from run to run.

## At a glance

| | |
|---|---|
| **Problem** | The same model needs different GPU code on different chips, and tuning that by hand takes experts |
| **Approach** | Write the GPU code from a graph of the model, time hundreds of versions, keep the fastest |
| **Built with** | TypeScript and WebGPU (WGSL), with no runtime dependencies |
| **Tested on** | Two models on two GPUs, checked against Hugging Face Transformers |

The page then writes with the version it found, next to the plain one, so you can feel the difference:

<img src="docs/writing.png" width="680" alt="The compiled model writing a story at 599 tokens a second">

You can read the code it wrote for any step. Here the winner reads weights four at a time and uses a smaller workgroup:

<img src="docs/code.png" width="680" alt="GPU code before and after the search, side by side">

## Results

Tokens a second on one laptop with two GPUs, choosing the likeliest token each time:

| Model | GPU | One kernel per operation | Fused by a rule of thumb | **Found by search** | Speedup |
|---|---|---|---|---|---|
| TinyStories 15M | NVIDIA GTX 1650 Ti | 117 | 147 | **836** | 7.1× |
| TinyStories 15M | AMD Radeon (built in) | 181 | 178 | **598** | 3.3× |
| SmolLM2 135M | NVIDIA GTX 1650 Ti | 22 | 26 | **130** | 6.0× |
| SmolLM2 135M | AMD Radeon (built in) | 22 | 22 | **102** | 4.7× |

**Where the speed comes from.** Much of it is better-written kernels, such as reading four weights
at once. With those but only the rule of thumb for fusing, the search starts at 1.8 ms a token on
the first row. It ends at 1.2 ms. So searching adds roughly 1.2 to 1.5 times on top of good code.

**Chips really do differ.** Running each chip's winner on the other chip loses 12% to 50%.

<img src="docs/chips.png" width="680" alt="Speed of each chip's winner on both chips">

**Against hand-tuned native code.** On the same NVIDIA chip and files, Ollama (llama.cpp with CUDA)
writes about 1.4 times as fast with the small model and 2.9 times with the larger one.

Everything is in [`results/`](results/).

## Is the fast version still right?

- Against [Hugging Face Transformers](https://github.com/huggingface/transformers) at full
  precision: 1.75 million scores over both models, largest difference 0.00005, and the same
  favourite token every time ([`results/exact.txt`](results/exact.txt)).
- On every push, each style of code is tested against a slow, simple
  [interpreter](src/interpret.ts) that defines what a graph means, fused and unfused.

## How it works

```
GGUF file → graph → fuse → write WGSL → time on the GPU ─┐
                      ↑                                  │
                      └────── keep it if faster ─────────┘
```

1. **[Graph](src/graph.ts).** All of Llama is built from five blocks: calculate, sum (or max),
   rearrange, look up and store. There is no "attention" or "softmax" for the compiler to know about.
2. **[Fusing](src/plan.ts).** Every result is either stored in a buffer or worked out again wherever
   it is needed. That one choice per result covers all fusing.
3. **[Code](src/kernel.ts).** It writes a kernel for any stored result. The
   [index arithmetic](src/ix.ts) knows the range of every variable, so it can prove that
   `(32i + 4 + lane) / 32` is `i`, read packed weights a word at a time, and move work out of loops.
4. **[Search](src/search.ts).** It flips one fusing choice at a time, then tunes each kernel's
   workgroup size, unrolling and use of vectors. It measures what launching a kernel costs on this
   GPU, which is what makes fusing pay. Identical layers share one measurement.
5. **[Memory](src/plan.ts).** Results share memory when they are never needed together.
6. **[Running](src/runner.ts).** The next token is also chosen on the GPU. Reading every answer back
   added 1 to 2 ms a token, as long as the small model takes to compute one.

## Use it

```ts
import { Engine, GREEDY } from "webgpu-llm-compiler";

const engine = new Engine(device, ggufFile); // a GPUDevice and an ArrayBuffer
const { kernels } = await engine.search();
const program = await engine.load(kernels);
for await (const tokens of engine.write(program, engine.words.encode("Hello"), GREEDY))
  console.log(engine.words.decode(tokens));
```

## Limits

- Llama-style models only, in GGUF files with 32-bit, Q4_0, Q4_1 or Q8_0 weights.
- It reads the prompt one token at a time, as slowly as it writes, and serves one person.
- The search changes one thing at a time, so it can settle on a version that isn't the best.
- It times kernels with 64 tokens of context. Much longer texts may favour other choices.
- Two GPUs in one laptop is a small sample. Other chips may gain more or less.

## Where things are

| Path | What it does |
|---|---|
| [`src/gguf.ts`](src/gguf.ts) | Reads model files, including packed weights |
| [`src/llama.ts`](src/llama.ts) | Builds the graph of a Llama model |
| [`src/graph.ts`](src/graph.ts) | The five building blocks |
| [`src/plan.ts`](src/plan.ts) | What to fuse, and which results share memory |
| [`src/kernel.ts`](src/kernel.ts) | Writes the WGSL |
| [`src/ix.ts`](src/ix.ts) | Index arithmetic and its proofs |
| [`src/search.ts`](src/search.ts) | Times versions and picks the winner |
| [`src/runner.ts`](src/runner.ts) | Runs the model on the GPU |
| [`src/interpret.ts`](src/interpret.ts) | The slow reference every kernel is checked against |
| [`bench/`](bench/) | Speed and accuracy measurements |
| [`site/`](site/) | The browser demo |

## Development

Needs Node.js 22 or later, and a GPU or a software Vulkan driver such as Mesa's.

```sh
npm ci
npm run check && npm test
```

To repeat the results, put [stories15M-q4_0.gguf](https://huggingface.co/ggml-org/models/tree/main/tinyllamas)
in `models/stories15M.gguf` and
[SmolLM2-135M-Instruct-Q4_0.gguf](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) in
`models/smollm2.gguf`. Then run `node bench/run.ts` for speed, and
`node bench/exact.ts && uv run bench/exact.py` for accuracy.

Models: [TinyStories 15M](https://huggingface.co/karpathy/tinyllamas) by Andrej Karpathy (MIT) and
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging Face (Apache 2.0).
