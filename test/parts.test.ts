import assert from "node:assert/strict";
import { test } from "node:test";
import { floats, fromHalf, readGguf } from "../src/gguf.ts";
import { Ix } from "../src/ix.ts";
import { tokenizer } from "../src/tokens.ts";
import { randomiser } from "./tiny.ts";

test("simplified indexes still mean the same thing", () => {
  const random = randomiser(3);
  const pick = (n: number) => Math.floor(random() * n);
  const sizes = { a: 5, b: 32, c: 7 };
  for (let round = 0; round < 3000; round++) {
    const env = { a: pick(sizes.a), b: pick(sizes.b), c: pick(sizes.c) };
    let ix = Ix.of(pick(9));
    let want = ix.plus;
    for (let i = 0; i < 6; i++) {
      const name = (["a", "b", "c"] as const)[pick(3)]!;
      const by = 1 + pick(40);
      const op = pick(4);
      if (op === 0) [ix, want] = [ix.add(Ix.var(name, sizes[name]).mul(by)), want + env[name] * by];
      if (op === 1) [ix, want] = [ix.mul(by % 5), want * (by % 5)];
      if (op === 2) [ix, want] = [ix.div(by), Math.floor(want / by)];
      if (op === 3) [ix, want] = [ix.mod(by), want % by];
      assert.equal(ix.eval(env), want, `${ix}`);
      assert.equal(ix.fix("b", env.b).eval({ ...env, b: -1 }), want);
      assert.ok(want >= ix.min && want <= ix.max, `${ix} is ${want}, outside ${ix.min} to ${ix.max}`);
    }
  }
});

test("it can prove what lies side by side", () => {
  const [row, i, lane] = [Ix.var("row", 10), Ix.var("i", 18), Ix.var("lane", 4)];
  const at = row.mul(576).add(i.mul(32)).add(4).add(lane);
  assert.equal(`${at.div(32)}`, "(i + 18u * row)");
  assert.equal(at.stride("lane"), 1);
  assert.equal(at.fix("lane", 0).mod(4).constant, 0);
  assert.equal(`${at.fix("lane", 0).mod(8)}`, "4u");
  assert.equal(at.div(8).stride("lane"), 0);
  assert.equal(i.add(lane).div(3).stride("lane"), null);
});

test("reads packed weights from a GGUF file", () => {
  // One block of each format: every scale is 0.5, and weights count up from the lowest.
  const q4 = [0x00, 0x38, ...Array.from({ length: 16 }, (_, j) => (j % 16) | ((15 - j) << 4))];
  const q41 = [0x00, 0x38, 0x00, 0xc0, ...q4.slice(2)];
  const q8 = [0x00, 0x38, ...Array.from({ length: 32 }, (_, j) => (j - 16) & 255)];
  const file: number[] = [];
  const u32 = (n: number) => file.push(n & 255, (n >> 8) & 255, (n >> 16) & 255, n >>> 24);
  const u64 = (n: number) => (u32(n), u32(0));
  const text = (s: string) => (u64(s.length), file.push(...new TextEncoder().encode(s)));
  file.push(...new TextEncoder().encode("GGUF"));
  u32(3);
  u64(3);
  u64(1);
  text("general.architecture");
  u32(8);
  text("llama");
  for (const [name, type, at] of [["a", 2, 0], ["b", 3, 32], ["c", 8, 64]] as const) {
    text(name);
    u32(1);
    u64(32);
    u32(type);
    u64(at);
  }
  for (const block of [q4, q41, q8]) {
    while (file.length % 32) file.push(0);
    file.push(...block);
  }
  const { meta, tensors } = readGguf(new Uint8Array(file).buffer);
  assert.equal(meta.get("general.architecture"), "llama");
  const whole = Array.from({ length: 32 }, (_, j) => (j < 16 ? j : 31 - j));
  assert.deepEqual([...floats(tensors.get("a")!)], whole.map((q) => (q - 8) / 2));
  assert.deepEqual([...floats(tensors.get("b")!)], whole.map((q) => q / 2 - 2));
  assert.deepEqual([...floats(tensors.get("c")!)], whole.map((_, j) => (j - 16) / 2));
  assert.throws(() => readGguf(new ArrayBuffer(64)), /not a GGUF/);
});

test("half-size floats", () => {
  for (const [bits, value] of [[0x3c00, 1], [0xc000, -2], [0x0001, 2 ** -24], [0x7bff, 65504], [0, 0]] as const) assert.equal(fromHalf(bits), value);
});

test("tokenizers join the best pairs first and give the text back", () => {
  const words = ["<unk>", "<s>", "</s>", ...Array.from({ length: 256 }, (_, b) => `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`), "▁", "a", "b", "ab", "▁a", "▁ab"];
  const scores = words.map((w) => ({ "▁a": -3, ab: -2, "▁ab": -5 })[w] ?? -99);
  const spm = tokenizer(new Map<string, unknown>([["tokenizer.ggml.model", "llama"], ["tokenizer.ggml.tokens", words], ["tokenizer.ggml.scores", scores], ["tokenizer.ggml.bos_token_id", 1], ["tokenizer.ggml.eos_token_id", 2]]));
  const id = (w: string) => words.indexOf(w);
  assert.deepEqual(spm.encode("ab a"), [id("▁ab"), id("▁a")]);
  assert.equal(spm.decode([1, ...spm.encode("ab é a")]), "ab é a");

  const gpt = ["<|end|>", "a", "b", "Ġ", "Ġa", "ab", "1", "Ċ"];
  const bpe = tokenizer(new Map<string, unknown>([["tokenizer.ggml.model", "gpt2"], ["tokenizer.ggml.tokens", gpt], ["tokenizer.ggml.merges", ["Ġ a", "a b"]], ["tokenizer.ggml.eos_token_id", 0]]));
  assert.deepEqual(bpe.encode("ab ab11\n<|end|>").map((t) => gpt[t]), ["ab", "Ġa", "b", "1", "1", "Ċ", "<|end|>"]);
  assert.equal(bpe.decode(bpe.encode("ab ab11\n<|end|>")), "ab ab11\n");
});
