// Node parity test: the JS Arena layers (frozen baselines L1/L2, rhetoric, dialect) must match
// the Python outputs on every fixture row. Run: `node web/tests/layers_parity.mjs`. Offline.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { loadModel } from "../hirz_runtime.mjs";
import {
  compileBaselines, scanEn, scanAr, buildLayers, rhetoricDetect, dialectRead,
} from "../hirz_layers.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..");

const model = loadModel(JSON.parse(readFileSync(join(root, "web", "model.json"), "utf-8")));
const bl = compileBaselines(JSON.parse(readFileSync(join(root, "web", "baselines.json"), "utf-8")));
const layers = buildLayers(JSON.parse(readFileSync(join(root, "web", "layers.json"), "utf-8")), model.nm);
const fx = JSON.parse(readFileSync(join(here, "layers_fixture.json"), "utf-8"));

const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
let fails = 0;
const examples = [];
function fail(kind, i, t, got, want) {
  fails++;
  if (examples.length < 8) examples.push({ kind, i, text: t.slice(0, 40), got, want });
}

fx.rows.forEach((r, i) => {
  const e = scanEn(bl, r.text);
  if (e.flagged !== r.en.flagged || !eqArr(e.families, r.en.families))
    fail("L1", i, r.text, e, r.en);
  const a = scanAr(bl, r.text);
  if (a.flagged !== r.ar.flagged || !eqArr(a.families, r.ar.families))
    fail("L2", i, r.text, a, r.ar);
  const cats = rhetoricDetect(layers, model.nm, r.text).map((m) => m.category).sort();
  if (!eqArr(cats, r.rhetoric)) fail("rhetoric", i, r.text, cats, r.rhetoric);
  const reg = dialectRead(layers, model.nm, r.text).register;
  if (reg !== r.register) fail("dialect", i, r.text, reg, r.register);
});

console.log(`layers parity: ${fx.rows.length} rows, ${fails} mismatches`);
for (const e of examples) console.log("  ", JSON.stringify(e));
if (fails > 0) {
  console.error("LAYERS PARITY FAILED");
  process.exit(1);
}
console.log("LAYERS PARITY OK");
