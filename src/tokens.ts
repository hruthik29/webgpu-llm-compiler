/** Turns text into the numbers a model reads, and back. Built from the model file itself. */
export interface Tokenizer {
  encode(text: string): number[];
  /** Text so far may end halfway through a letter, so always decode from the start. */
  decode(tokens: number[]): string;
  /** Tokens that end a reply. */
  stop: Set<number>;
  begin: number | null;
}

export function tokenizer(meta: Map<string, unknown>): Tokenizer {
  const words = meta.get("tokenizer.ggml.tokens") as string[];
  const ids = new Map(words.map((w, i) => [w, i]));
  const end = meta.get("tokenizer.ggml.eos_token_id") as number;
  const begin = meta.get("tokenizer.ggml.bos_token_id") as number;
  return meta.get("tokenizer.ggml.model") === "gpt2"
    ? bytePairs(words, ids, meta.get("tokenizer.ggml.merges") as string[], end)
    : pieces(words, ids, meta.get("tokenizer.ggml.scores") as number[], end, begin);
}

/** Keep joining the best pair of neighbours until none can be joined. */
function join(parts: string[], rank: (a: string, b: string) => number): string[] {
  for (;;) {
    let [best, at] = [Infinity, -1];
    for (let i = 0; i + 1 < parts.length; i++) {
      const r = rank(parts[i]!, parts[i + 1]!);
      if (r < best) [best, at] = [r, i];
    }
    if (at < 0) return parts;
    parts.splice(at, 2, parts[at]! + parts[at + 1]!);
  }
}

/** SentencePiece, as used by the first Llama models. */
function pieces(words: string[], ids: Map<string, number>, scores: number[], end: number, begin: number): Tokenizer {
  const byte = (b: number) => ids.get(`<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`) ?? 0;
  const bytes = new Map(Array.from({ length: 256 }, (_, b) => [byte(b), b]));
  return {
    begin,
    stop: new Set([begin, end]),
    encode: (text) =>
      !text
        ? []
        : join([...`▁${text.replaceAll(" ", "▁")}`], (a, b) => {
            const id = ids.get(a + b);
            return id === undefined ? Infinity : -scores[id]!;
          }).flatMap((p) => ids.get(p) ?? [...new TextEncoder().encode(p)].map(byte)),
    decode(tokens) {
      const out: number[] = [];
      const encoder = new TextEncoder();
      for (const t of tokens) {
        if (t < 3) continue; // unknown, begin and end
        const raw = bytes.get(t);
        if (raw !== undefined) out.push(raw);
        else out.push(...encoder.encode(words[t]!.replaceAll("▁", " ")));
      }
      return new TextDecoder().decode(new Uint8Array(out)).replace(/^ /, "");
    },
  };
}

const SPECIAL = /(<\|[a-z_]+\|>)/;

/** Byte pairs, as used by GPT-2 and the models after it. */
function bytePairs(words: string[], ids: Map<string, number>, merges: string[], end: number): Tokenizer {
  const ranks = new Map(merges.map((m, i) => [m, i]));
  // GPT-2 writes every byte as a visible character.
  const visible = [...range(33, 126), ...range(161, 172), ...range(174, 255)];
  const letters = new Map(visible.map((b) => [b, String.fromCharCode(b)]));
  let extra = 256;
  for (let b = 0; b < 256; b++) if (!letters.has(b)) letters.set(b, String.fromCharCode(extra++));
  const bytes = new Map([...letters].map(([b, c]) => [c, b]));
  // SmolLM splits off single digits before anything else.
  const split = /'(?:s|t|re|ve|m|ll|d)| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  return {
    begin: null,
    stop: new Set([end, ids.get("<|endoftext|>") ?? end]),
    encode: (text) =>
      text.split(SPECIAL).flatMap((part) => {
        const special = SPECIAL.test(part) ? ids.get(part) : undefined;
        if (special !== undefined) return [special];
        return (part.match(split) ?? []).flatMap((word) => {
          const start = [...new TextEncoder().encode(word)].map((b) => letters.get(b)!);
          return join(start, (a, b) => ranks.get(`${a} ${b}`) ?? Infinity).map((p) => ids.get(p) ?? 0);
        });
      }),
    decode: (tokens) =>
      new TextDecoder().decode(
        new Uint8Array(tokens.flatMap((t) => (SPECIAL.test(words[t]!) ? [] : [...words[t]!].map((c) => bytes.get(c) ?? 63)))),
      ),
  };
}

const range = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => from + i);
