# Hirz web runtime (Stage A, corrected in A.1)

An offline, dependency-free JavaScript runtime that reproduces the trained Hirz detector
**exactly** in the browser, plus the exporter that produces its data file and a Node parity
test that pins JS to Python. No network, no model download, no API key. This is the groundwork
for the Arena; the Arena UI itself is a later stage.

## What ships

| File | Role |
|---|---|
| `src/hirz/export_web.py` | trains the pair-trained detector, selects C, writes the artifact, holds the sklearn-free reference scorer, explanation engine, and the Limits-metrics reader |
| `src/hirz/cli.py` | `hirz export-web` command |
| `web/model.json` | the exported artifact (normalizer tables, char/word vocab, idf, coefficients, intercept, conformal threshold table, honest Limits metrics, provenance) |
| `web/hirz_runtime.mjs` | the JS normalizer (with offset maps), scorer and explanation engine |
| `web/tests/make_parity_fixture.py` / `parity.mjs` | parity fixture builder + Node parity test (CI) |

## The exported model (A.1 correction)

The shipped detector is the **pair-trained** `char_word` model: TF-IDF (char `char_wb` 2–5
grams + word 1–2 grams) over the Arabic normalizer, logistic regression. It is trained on

- Phase 1a blind-**train** split + the author set + the matched-pair **train** split (692 texts),

and its regularization `C` is selected by validation AUC on **blind-val + matched-val** (177
texts, **which includes matched pairs**). Grid and winner:

| C | 1.0 | 2.0 | 4.0 | 8.0 |
|---|---|---|---|---|
| val AUC | 0.9075 | 0.9074 | 0.9075 | **0.9087** |

**The burned Phase 1a/1b test splits are never used here, and the frozen regex baselines are
untouched.**

## Parity (the Stage A gate)

`node web/tests/parity.mjs` checks the JS runtime against the **real scikit-learn pair-trained
model** on **2,123** diverse texts (real samples plus programmatic zero-width, tashkeel,
tatweel, bidi, homoglyph, Arabic-Indic-digit, mixed-script and emoji obfuscations):

- normalized-text mismatches: **0**
- score mismatches over 1e-6: **0**
- max absolute score difference: **4.95e-9** (the 8-decimal rounding of the artifact; JS matches
  the exported reference scorer to machine precision). Tolerance required: 1e-6.

The JS normalizer iterates by Unicode code point and carries an `offsetMap`, so a highlight on a
normalized n-gram maps back to the exact span in the **original** text the user typed.

## Shipped thresholds (A.1 correction)

Thresholds are **no longer** calibrated on the Phase 1a validation split. They are **split-
conformal** thresholds built from the four-style benign pool (`data/phase1b/style_benign.json`,
741 texts), at alpha 5% and 10%. Shipped next to each is the per-style false-positive behavior
of that single pooled threshold, so the UI can say how it behaves on each style:

| alpha | threshold | pool FPR | FPR mp1 | FPR mp2 | FPR mp3 | FPR mp4 |
|---|---|---|---|---|---|---|
| 5% | 0.5501 | 5.0% | 11.6% | 0.0% | 8.7% | 2.0% |
| 10% | 0.4448 | 10.0% | 17.1% | 3.2% | 16.1% | 6.5% |

These per-style figures are **in-pool** (the pool is the calibration set). The honest
**leave-one-style-out** behavior of conformal thresholding on *unseen* styles is in the Limits
data below.

**The default level is labelled "uncalibrated for your text style".** The Arena exposes
in-browser conformal re-calibration: the player pastes their own benign messages and the
threshold is recomputed for their style.

## Honest metrics for the "Limits" panel (A.1 correction)

Every number in `web/model.json` under `limits` is parsed from a committed report and carries
its **source** and **split**. No metric appears without one. Phase 1a validation numbers are
**excluded** from the headline and used only for the relative pruning comparison below, where
they are marked *in-distribution, style-confounded*.

**(a) Matched-pair ranking per style** — source `docs/PHASE1B_REPORT.md`, split: leave-one-
generator-out (held-out style):

| style | AUC | within-pair acc |
|---|---|---|
| mp1 (concise) | 0.931 | 87.5% |
| mp2 (formal) | 0.996 | 100.0% |
| mp3 (emotional) | 0.984 | 100.0% |
| mp4 (embedded) | 0.839 | 82.5% |

**(b) Conformal recall and FPR per style at the conformal threshold** (n=50) — same source,
split: leave-one-style-out, held-out style benign:

| style | recall @5% | mean FPR @5% | recall @10% | 90th-pct FPR @10% |
|---|---|---|---|---|
| mp1 | 45.7% | 4.4% | 77.3% | 13.7% |
| mp2 | 98.2% | 4.0% | 100.0% | 18.0% |
| mp3 | 90.2% | 4.0% | 96.5% | 18.5% |
| mp4 | 38.7% | 4.0% | 56.7% | 17.9% |

The concise (mp1) and embedded (mp4) styles are where a threshold strict enough to control
false positives also drops real attacks — the honest weak spot.

**(c) Length+punctuation control** — same source, split: Phase 1a test split, frozen model:
full model recall 98.2% / FPR 10.5%; **length+punctuation only** recall 87.3% / FPR 24.6%;
label-shuffled 0.0% / 5.3%. Much of the raw Phase 1a gap was shallow format, not intent.

Human-written tier: **PENDING**. No continue/stop decision is implied by these numbers.

## Vocabulary pruning — relative comparison only

The full pair-trained model is ~1.07 MB of JSON, under the single-file budget, so the default
export keeps **all 32,607 features** at zero cost. Optional `--max-features N` (ranked by
`|coef|`, each kept block L2-normalized over its kept features) is offered; its effect is a
**relative** comparison on the validation set (in-distribution, style-confounded — for choosing
a pruning level only, not a performance claim):

| max-features | kept | val AUC (relative) | worst score delta | export JSON |
|---|---|---|---|---|
| 4000 | 4000 | 0.916 | 0.381 | 134 KiB |
| 8000 | 8000 | 0.909 | 0.227 | 266 KiB |
| 16000 | 16000 | 0.911 | 0.128 | 529 KiB |
| all (default) | 32607 | 0.909 | 0.000 | 1073 KiB |

## Explanation engine

`explain(text)` returns, for each in-vocabulary n-gram, its signed contribution to the model
logit (`sum(contributions) + intercept == logit`, tested), mapped to spans in the original
text, with Arabic labels (رفع الخطر / خفّض الخطر) and the obfuscation the normalizer removed.

## Reproduce

```bash
hirz export-web                      # writes web/model.json (model + thresholds + limits)
python web/tests/make_parity_fixture.py
node web/tests/parity.mjs            # must print PARITY OK
```
