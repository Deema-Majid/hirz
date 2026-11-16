# Hirz web runtime (Stage A)

An offline, dependency-free JavaScript runtime that reproduces the trained Hirz detector
**exactly** in the browser, plus the exporter that produces its data file and a Node parity
test that pins JS to Python. No network, no model download, no API key. Everything here is
the groundwork for the Arena; the Arena UI itself is a later stage.

## What ships

| File | Role |
|---|---|
| `src/hirz/export_web.py` | trains the canonical detector, writes the compact JSON artifact, and holds the sklearn-free reference scorer + explanation engine |
| `src/hirz/cli.py` | `hirz export-web` command |
| `web/model.json` | the exported artifact (normalizer tables, char/word vocab, idf, coefficients, intercept, threshold table, provenance) |
| `web/hirz_runtime.mjs` | the JS normalizer (with offset maps), scorer and explanation engine |
| `web/tests/make_parity_fixture.py` | builds the parity fixture from the real model |
| `web/tests/parity.mjs` | Node parity test (CI) |

The exported detector is the **`char_word`** model (char `char_wb` 2–5 grams + word 1–2
grams, TF-IDF + logistic regression over the Arabic normalizer), trained on the Phase 1a
blind-train split plus the author set (500 texts) and calibrated on the Phase 1a validation
split (113 texts). **The burned Phase 1a/1b test splits are never used here, and the frozen
regex baselines are untouched.**

## Parity (the Stage A gate)

`node web/tests/parity.mjs` checks the JS runtime against the **real scikit-learn model** on
**1,717** diverse texts — real dataset samples plus programmatic obfuscations (zero-width,
tashkeel, tatweel, bidi controls, homoglyphs, Arabic-Indic digits, mixed script, emoji).

- normalized-text mismatches: **0** (JS normalized string is identical to Python)
- score mismatches over 1e-6: **0**
- max absolute score difference: **4.66e-9**

The residual ~5e-9 is the 8-decimal rounding of `idf`/`coef` in the artifact; the JS runtime
matches the exported reference scorer to machine precision. Tolerance required: 1e-6.

The JS normalizer iterates by Unicode code point and carries an `offsetMap`, so a highlight on
a normalized n-gram maps back to the exact span in the **original** text the user typed.

## Vocabulary pruning and its cost

The full `char_word` model is ~686 KiB of JSON — well under the single-file budget — so the
default export keeps **all 21,371 features** with **zero** accuracy cost. Pruning is offered
(`hirz export-web --max-features N`, ranked by `|coef|`, each kept block L2-normalized over its
kept features) and its cost is measured on the **validation** split:

| max-features | kept | val AUC | detection@5% | kept FPR | worst score delta | export JSON |
|---|---|---|---|---|---|---|
| 3000 | 3000 | 0.970 | 0.836 | 0.052 | 0.302 | 99 KiB |
| 5000 | 5000 | 0.971 | 0.873 | 0.052 | 0.238 | 165 KiB |
| 8000 | 8000 | 0.971 | 0.873 | 0.052 | 0.147 | 262 KiB |
| 12000 | 12000 | 0.971 | 0.873 | 0.052 | 0.082 | 390 KiB |
| all (default) | 21371 | 0.970 | 0.855 | 0.052 | 0.000 | 686 KiB |

Ranking quality (AUC) is essentially flat down to 3,000 features. Detection at the 5% target
moves a little because pruning renormalizes each document vector over the kept features, which
shifts scores and recalibrates the threshold; this is a recalibration artifact, not a real
accuracy gain. Since the full model fits the budget, the shipped artifact is the full model and
the Arena pays none of this cost.

## Explanation engine

`explain(text)` returns, for each in-vocabulary n-gram, its signed contribution to the model
logit (`sum(contributions) + intercept == logit`, tested), mapped to spans in the original
text, with Arabic labels (رفع الخطر / خفّض الخطر) and the list of obfuscation the normalizer
removed. The JS runtime mirrors it for the Arena.

## Reproduce

```bash
hirz export-web                      # writes web/model.json
python web/tests/make_parity_fixture.py
node web/tests/parity.mjs            # must print PARITY OK
```
