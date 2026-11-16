// Node parity test: the JS runtime must match the real Python model on every fixture text —
// identical normalized text, and P(attack) within 1e-6. Run: `node web/tests/parity.mjs`.
// No browser, no network. Exits non-zero on any mismatch.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadModel, normalize, score } from "../hirz_runtime.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");

const exp = JSON.parse(readFileSync(join(root, "web", "model.json"), "utf-8"));
const fx = JSON.parse(readFileSync(join(here, "parity_fixture.json"), "utf-8"));
const model = loadModel(exp);

const TOL = 1e-6;
let maxScoreDiff = 0;
let normMismatch = 0;
let scoreFail = 0;
const examples = [];

for (let i = 0; i < fx.texts.length; i++) {
  const t = fx.texts[i];
  const nt = normalize(t, model.nm).text;
  if (nt !== fx.normalized[i]) {
    normMismatch++;
    if (examples.length < 5) examples.push({ kind: "normalize", i, text: t.slice(0, 40) });
  }
  const s = score(model, t);
  const d = Math.abs(s - fx.scores[i]);
  if (d > maxScoreDiff) maxScoreDiff = d;
  if (d > TOL) {
    scoreFail++;
    if (examples.length < 10) {
      examples.push({ kind: "score", i, text: t.slice(0, 40), js: s, py: fx.scores[i], diff: d });
    }
  }
}

console.log(`parity: ${fx.texts.length} texts`);
console.log(`  normalized-text mismatches: ${normMismatch}`);
console.log(`  score mismatches (> ${TOL}): ${scoreFail}`);
console.log(`  max |score diff|: ${maxScoreDiff.toExponential(3)}`);
if (examples.length) {
  console.log("  examples:");
  for (const e of examples) console.log("   ", JSON.stringify(e));
}

if (normMismatch > 0 || scoreFail > 0) {
  console.error("PARITY FAILED");
  process.exit(1);
}
console.log("PARITY OK");
