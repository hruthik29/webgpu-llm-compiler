import { Engine, recipe } from "./engine/engine.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};
const HUB = "https://huggingface.co";
const MODELS = {
  stories15M: {
    name: "Tiny storyteller", mb: 19, url: `${HUB}/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf`,
    label: "Start a story", prompt: "Once upon a time, a small robot found a key", context: 128,
    tokens: (words, text) => [words.begin, ...words.encode(text)],
  },
  smollm2: {
    name: "SmolLM2 chat", mb: 92, url: `${HUB}/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_0.gguf`,
    label: "Ask something", prompt: "Why is the sky blue?", context: 512,
    tokens: (words, text) => words.encode(`<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n${text}<|im_end|>\n<|im_start|>assistant\n`),
  },
};
const rate = (ms) => Math.round(1000 / ms);
const times = (x) => `${x.toFixed(1)}×`;

const recorded = await (await fetch("gpus.json")).json();
let chosen = "stories15M";
let session = null; // { engine, kernels, programs }

function say(status, detail = "", done = null) {
  $("status").textContent = status;
  $("detail").textContent = detail;
  $("progress").hidden = done === null;
  if (done !== null) $("progress").value = done;
}

/** Tokens a second for each version. */
function bars({ plain, ruled, found }) {
  const rows = [["One kernel per operation", plain], ["Fused by a rule of thumb", ruled], ["Found by the search", found]].filter(([, ms]) => ms);
  const top = Math.max(...rows.map(([, ms]) => 1 / ms));
  $("bars").replaceChildren(...rows.map(([name, ms], i) => {
    const bar = el("i");
    bar.style.width = `${(100 / ms) / top}%`;
    return el("div", { className: `bar ${i === 2 ? "win" : ""}` }, el("span", { textContent: name }), bar, el("b", { textContent: `${rate(ms)} tok/s` }));
  }));
  $("headline").textContent = found ? `${times(plain / found)} faster, with the same answers` : "";
}

/** The best predicted time after each try. */
function chart(trace) {
  if (trace.length < 2) return $("chart").replaceChildren();
  const [W, H, L, B] = [760, 190, 52, 30];
  const last = trace.at(-1).tried;
  const top = trace[0].best * 1.04;
  const low = trace.at(-1).best * 0.9;
  const x = (t) => L + (t / last) * (W - L - 8);
  const y = (ms) => 8 + ((top - ms) / (top - low)) * (H - B - 8);
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text) n.textContent = text;
    svg.append(n);
  };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Predicted time for a token fell from ${trace[0].best.toFixed(2)} to ${trace.at(-1).best.toFixed(2)} milliseconds over ${last} tries`);
  for (const ms of [trace[0].best, trace.at(-1).best]) {
    add("line", { x1: L, x2: W - 8, y1: y(ms), y2: y(ms), stroke: "var(--line)" });
    add("text", { x: L - 8, y: y(ms) + 4, "text-anchor": "end" }, `${ms.toFixed(2)} ms`);
  }
  let path = `M${x(0)} ${y(trace[0].best)}`;
  for (const p of trace) path += `H${x(p.tried).toFixed(1)}V${y(p.best).toFixed(1)}`;
  add("path", { d: path, fill: "none", stroke: "var(--many)", "stroke-width": 2 });
  add("text", { x: L, y: H - 6 }, "Predicted time for one token");
  add("text", { x: W - 8, y: H - 6, "text-anchor": "end" }, `${last} versions tried`);
  $("chart").replaceChildren(svg);
}

function showRecorded() {
  const run = recorded.runs.find((r) => r.model === chosen);
  say(`Recorded on my laptop's ${run.gpu}`, "Press the button to run it on yours.");
  bars(run);
  chart(run.trace);
}

async function download({ url, mb }) {
  const cache = await caches.open("webgpu-llm-compiler").catch(() => null);
  const hit = await cache?.match(url).catch(() => null);
  if (hit) return hit.arrayBuffer();
  const response = await fetch(url);
  if (!response.ok) throw new Error(`the model couldn't be downloaded (${response.status})`);
  const size = Number(response.headers.get("content-length")) || mb * 1e6;
  const parts = [];
  let got = 0;
  const reader = response.body.getReader();
  for (let next = await reader.read(); !next.done; next = await reader.read()) {
    parts.push(next.value);
    got += next.value.length;
    say("Downloading the model", `${(got / 1e6).toFixed(0)} of ${(size / 1e6).toFixed(0)} MB`, Math.min(1, got / size));
  }
  const blob = new Blob(parts);
  await cache?.put(url, new Response(blob)).catch(() => {}); // no room is fine
  return blob.arrayBuffer();
}

let gpu = null;
async function openGpu() {
  if (gpu) return gpu;
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("this browser can't use the GPU. Try a current Chrome or Edge on a computer");
  const { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage } = adapter.limits;
  gpu = await adapter.requestDevice({
    requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [],
    requiredLimits: { maxStorageBufferBindingSize, maxBufferSize, maxStorageBuffersPerShaderStage },
  });
  gpu.lost.then(({ message }) => {
    gpu = session = null;
    $("writer").hidden = $("code").hidden = true;
    say("The GPU stopped responding", message);
  });
  return gpu;
}

const paint = () => new Promise((done) => setTimeout(done, 0));

async function start() {
  const model = MODELS[chosen];
  busy(true);
  $("writer").hidden = $("code").hidden = true;
  $("bars").replaceChildren();
  $("chart").replaceChildren();
  $("headline").textContent = "";
  try {
    say("Looking for a GPU");
    const device = await openGpu();
    say("Downloading the model", "", 0);
    const file = await download(model);
    say("Reading the model");
    await paint();
    session = null;
    const engine = new Engine(device, file, model.context);
    const ms = {};
    const programs = {};
    const kernels = { plain: engine.plain(), ruled: engine.ruled() };
    for (const [kind, name] of [["plain", "Timing one kernel per operation"], ["ruled", "Timing the rule of thumb"]]) {
      say(name, `${kernels[kind].length} kernels`);
      programs[kind] = await engine.load(kernels[kind]);
      ms[kind] = await engine.speed(programs[kind]);
      bars(ms);
    }
    const trace = [];
    const began = performance.now();
    const found = await engine.search((p) => {
      trace.push(p);
      say("Searching for something faster", `${p.tried} versions timed. ${p.kept ? "Kept" : "Dropped"}: ${p.note}`);
      if (p.kept) chart(trace);
    });
    const seconds = (performance.now() - began) / 1000;
    kernels.found = found.kernels;
    programs.found = await engine.load(found.kernels);
    ms.found = await engine.speed(programs.found);
    bars(ms);
    chart(trace);
    programs.ruled.destroy();
    session = { engine, model, kernels, programs };
    const { vendor, architecture } = device.adapterInfo ?? {};
    say(`Done on your ${[vendor, architecture].filter(Boolean).join(" ") || "GPU"}`, `${found.tried} versions timed in ${seconds.toFixed(0)} seconds. ${kernels.plain.length} kernels became ${found.kernels.length}.`);
    window.compiled = { ms, recipe: recipe(found), trace };
    showCode();
    $("promptLabel").textContent = model.label;
    $("prompt").value = model.prompt;
    $("text").textContent = $("rate").textContent = "";
    $("writer").hidden = $("code").hidden = false;
  } catch (e) {
    say("That didn't work", `${e.message}.`);
    if (!$("bars").children.length) {
      const run = recorded.runs.find((r) => r.model === chosen);
      bars(run);
      chart(run.trace);
      $("detail").textContent += ` Below is the recording from my laptop's ${run.gpu}.`;
    }
  }
  busy(false);
}

function busy(on) {
  for (const b of document.querySelectorAll("#models button, #start, #fast, #slow")) b.disabled = on;
}

async function write(kind) {
  const { engine, model, programs } = session;
  busy(true);
  const tokens = [];
  const prompt = model.tokens(engine.words, $("prompt").value.trim() || model.prompt);
  const taste = { temperature: 0.7, cutoff: 20, seed: Math.floor(Math.random() * 2 ** 31) };
  const opening = chosen === "stories15M" ? prompt : [];
  const began = performance.now();
  try {
    for await (const more of engine.write(programs[kind], prompt, taste)) {
      tokens.push(...more);
      $("text").textContent = engine.words.decode([...opening, ...tokens]);
      $("rate").textContent = `${Math.round(((tokens.length + prompt.length) / (performance.now() - began)) * 1000)} tokens a second`;
    }
  } catch (e) {
    $("text").textContent = `That didn't work: ${e.message}.`;
  }
  busy(false);
}

function showCode() {
  const { kernels } = session;
  // One example of each kind of kernel, the hardest-working first.
  const seen = new Set();
  const list = kernels.found.filter((k) => !seen.has(k.code) && seen.add(k.code));
  const simple = (k) => kernels.plain.find((p) => p.root === k.root)?.code ?? "";
  const size = (k) => k.root.shape.map((d) => d.max ?? d).join(" × ") || "1";
  $("pick").replaceChildren(...list.map((k, i) => el("option", { value: i, textContent: `${i + 1}. ${k.root.op === "write" ? "save " : ""}${size(k)} from ${k.reads.length} inputs` })));
  $("pick").onchange = () => {
    const k = list[$("pick").value];
    $("after").textContent = k.code;
    $("before").textContent = simple(k) || "Part of a bigger operation.";
  };
  // Start with a matrix multiply: it is where the time goes, and easy to compare.
  $("pick").value = Math.max(0, list.findIndex((k) => simple(k).includes("for (") && simple(k).includes("unpack")));
  $("pick").onchange();
}

for (const [id, m] of Object.entries(MODELS)) {
  const b = el("button", { type: "button", textContent: m.name });
  b.onclick = () => {
    chosen = id;
    for (const x of $("models").children) x.setAttribute("aria-pressed", x === b);
    $("size").textContent = `${m.mb} MB download, kept for next time`;
    $("writer").hidden = $("code").hidden = true;
    showRecorded();
  };
  $("models").append(b);
}
$("models").children[0].click();
$("start").onclick = start;
$("fast").onclick = () => write("found");
$("slow").onclick = () => write("plain");

$("swap").append(
  el("tr", {}, ...["Model", "Runs on", "Its own winner", "The other chip's winner", "Lost"].map((t) => el("th", { textContent: t }))),
  ...recorded.runs.map((r) => el("tr", {}, ...[MODELS[r.model].name, r.gpu, `${rate(r.found)} tok/s`, `${rate(r.other)} tok/s`, `${Math.round(100 * (1 - r.found / r.other))}%`].map((t) => el("td", { textContent: t })))));
