// The page runs the same compiled code as the tests and benchmarks.
import { cpSync } from "node:fs";

cpSync("dist", "site/engine", { recursive: true });
cpSync("results/gpus.json", "site/gpus.json");
