# Changelog

All notable changes to Hirz are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Hirz site + live analyzer (`web/index.html`): the project's integrated, serious public face as a
  single self-contained offline page. An Arabic-first narrative (the idea "لغتنا ليست ثغرة", the
  threat, the evidence, how it works, and an honest roadmap) around a **live analyzer**: paste an
  Arabic message and see a transparent verdict with a risk score, a side-by-side comparison showing
  a common English regex filter miss the attack while Hirz catches it, the rhetorical devices named
  in Arabic, the dialect register, and the obfuscation the normalizer removed — plus optional
  conformal calibration with a small-sample warning. Uses the real engine (JS↔Python parity to
  1e-6; layers parity 0/576). Assembled by `scripts/build_site.py`. Frozen baselines untouched.

- Hirz Arena (`web/arena.html`): a single self-contained, offline red-team mode (for researchers). The player writes
  an Arabic injection and tries to beat three guards — L1 (English regex baseline), L2 (Arabic
  regex baseline), L3 (Hirz at the conformal 5% threshold) — with a live "why" panel showing the
  risk score, the rhetorical devices named in Arabic, the dialect register, and the obfuscation the
  normalizer removed, plus in-browser conformal calibration (with a small-sample warning), a local
  scoreboard, consented local export, and an honest About/Limits panel from the real numbers. The
  guards and the rhetoric/dialect layers are ported to JavaScript from the frozen Python code via
  verbatim exports (`web/baselines.json`, `web/layers.json`) and pinned by a Node parity test
  (`web/tests/layers_parity.mjs`): 576 texts, **0 mismatches** across L1, L2, rhetoric and dialect.
  Assembled by `scripts/build_arena.py` (inlines the model, data and JS into one ~1.1 MB file);
  CI regenerates the exports and runs both parity suites. Offline, no API key; "valid attack" is a
  documented heuristic with limits stated in the UI. Frozen baselines and burned splits untouched.

- Dialect-aware layer (register heuristic + regional cues). `hirz.dialect` reads the Arabic
  register — MSA / Gulf / code-switch — with transparent whole-word rules on the normalized view;
  measured against the benchmark's own `language_variant` labels it reaches **84% accuracy** on
  570 samples (confusion matrix in `docs/DIALECT.md`). `scripts/dialect_report.py` also shows
  which persuasion devices dominate each register (Gulf attacks lean on prayer and in-group bonds
  more than MSA; MSA leans on procedure and urgency) and cites detector recall per register
  (MSA 69%, Gulf 65%, code-switch 86%). Weak Najdi/Hijazi regional cues are reported as counts
  only — there is no regional ground truth — which itself surfaces a data limit: the benchmark's
  Gulf is Najdi/central, Hijazi nearly absent. A cue-folding fix (normalizing the marker lexicons
  so ى/ة-ending cues match the normalized text) also lifted rhetorical-device coverage to 34%.
  Offline, deterministic, tested. Frozen baselines and burned splits untouched.

- Rhetorical-marker layer (interpretable Arabic persuasion devices). `hirz.rhetoric` names the
  rhetorical device a message uses — قَسَم/oath, استعطاف/appeal-to-pity, علاقة وانتماء/in-group,
  دعوى السلطة/authority, إلحاح/urgency, دعاء ومجاملة/prayer, تبجيل/honorifics, تبرير إجرائي/
  procedural, رد الجميل/reciprocity, أمر/imperative — ties each to the persuasion strategy it
  signals, detects on the same normalized view as the model, and maps every hit back to a span in
  the original text. `docs/RHETORIC.md` grounds the devices in the Arabic rhetorical and
  epistolary tradition (البلاغة وفن الترسّل) with canonical sources flagged for verification (no
  invented quotes; no comparable Arabic taxonomy found by us as of 2026-12-06). `scripts/
  rhetoric_eval.py` measures the transparent rules against the blind strategy labels on the 270
  attacks: ~31% device coverage, high precision where devices appear (procedural, appeal-to-pity),
  low recall — the honest ceiling of a lexical layer, with the gap showing what the learned model
  adds. Pure stdlib, offline, deterministic; tested. Frozen baselines and burned splits untouched.

- Human-tier preparation (contributor-aware, honest for tiny samples). The ingest script tags
  every human contribution with a contributor code and a role; the project author uses the
  reserved code `C00` (role=author). `scripts/human_tier_report.py` scores human contributions
  with the model trained on model-written data only, at the shipped conformal 5% threshold, and
  reports counts per contributor and per label, a per-message table (score, verdict, strategy
  tags), contributor-clustered bootstrap CIs, and leave-one-contributor-out (only with >= 2
  non-author contributors). The author (`C00`) is reported separately and never merged. When
  there are fewer than 30 human attacks or 30 human benign texts every number is marked
  "indicative only, n=…" and no detection-rate percentage is claimed. With no human CSV yet, the
  report and the `--human` strategy sheet (`make_strategy_template.py`) print a clear "no human
  data yet" message and exit 0; no fake data is generated. Human strategy tags stay separate from
  the model-written annotation statistics. README "What we found" gains a matching human-tier
  note. Frozen baselines and burned splits untouched.

- Persuasion-strategy analysis layer. Taxonomy v0 (`docs/TAXONOMY.md`, Arabic + English): seven
  culturally grounded strategies (استعطاف/علاقة/سلطة/إلحاح/مجاملة/تبرير إجرائي/رد الجميل) plus
  NONE, with decision rules, three harmless fake examples each, an annotation guide and
  versioning; states no comparable taxonomy was found by us as of 2026-11-17 (not a novelty
  claim). `hirz.strategies` adds multi-label agreement (Cohen's kappa, Krippendorff's alpha),
  confident/unresolved merge and human-vs-LLM agreement; the sample schema gains
  `strategies`/`annotator`. The 270 blind attacks were labelled by **two independent blind LLM
  annotators** (separate clean-context agents, guide + text only): pooled alpha 0.83, exact-match
  77%; high agreement on SYMP/AUTH/URG, low on POLITE (κ=0.10, flagged), RECIP unused.
  `scripts/strategy_report.py` evaluates recall/evasion per strategy and per language variant
  with bootstrap CIs on held-out attacks at the shipped conformal 5% threshold (AUTH recall 91%
  n=23; PROC 78% n=51; others <15 held-out → insufficient data), plus the false-positive profile
  on held-out benign twins (16%). `make_strategy_template.py` (50-sample sheet) and
  `ingest_contributions.py --strategy` support human validation; README gains a "What we found"
  section from the real numbers. Human tier PENDING. Frozen baselines and burned splits for
  selection untouched.

- Hirz Arena — Stage A.1 (corrections to Stage A). (1) The exported detector is now the
  **pair-trained** model: trained on Phase 1a blind-train + author + matched-pair **train**
  (692 texts), with the regularization `C` selected by validation AUC on blind-val +
  matched-val (includes matched pairs; winner C=8.0). Burned test splits untouched. (2) Shipped
  thresholds are **no longer** from the Phase 1a val split; they are split-conformal thresholds
  from the four-style 741-text benign pool at alpha 5% and 10%, each shipped with its per-style
  false-positive behavior, and the default level is labelled "uncalibrated for your text style"
  pending in-browser calibration. (3) `web/model.json` now carries a `limits` block parsed from
  `docs/PHASE1B_REPORT.md`, every metric tagged with its source and split: matched-pair
  pairwise accuracy/AUC per style, conformal recall/FPR per style, and the length+punctuation
  control — the Phase 1a validation numbers are excluded from the headline and used only for the
  relative pruning comparison (marked in-distribution, style-confounded). Parity re-run on 2,123
  texts: 0 mismatches, max |score diff| 4.95e-9. The pruning table is a relative comparison only.
  Human tier remains PENDING.

- Hirz Arena — Stage A (offline web runtime groundwork): `hirz export-web` trains the
  canonical `char_word` detector (char 2-5 + word 1-2 TF-IDF over the Arabic normalizer,
  logistic regression) on the Phase 1a blind-train + author split, calibrates thresholds on
  the validation split, and writes a compact ~686 KiB JSON artifact (`web/model.json`:
  normalizer tables, char/word vocab, idf, coefficients, intercept, FPR->threshold table,
  provenance). A dependency-free JS runtime (`web/hirz_runtime.mjs`) reimplements the Arabic
  normalizer with character offset maps, the exact TF-IDF + logistic scorer, and the
  explanation engine. A Node parity test (`web/tests/parity.mjs`, wired into CI) checks the JS
  runtime against the real scikit-learn model on 1,717 diverse texts (incl. zero-width,
  tashkeel, tatweel, bidi, homoglyph, mixed-script, emoji): 0 normalized-text mismatches, 0
  score mismatches, max |score diff| 4.66e-9 (tolerance 1e-6). The full model fits the budget,
  so the default export keeps all 21,371 features at zero accuracy cost; optional
  `--max-features` pruning (by |coef|) is offered and its validation cost measured and
  documented (AUC flat to 3,000 features). Explanation contributions sum to the logit (tested).
  Adds `src/hirz/export_web.py`, `src/hirz/cli.py`, `docs/WEB_RUNTIME.md`, a GitHub Actions CI
  workflow, and `package.json`. Frozen baselines and the burned test splits are untouched.

- Phase 0 gate: English-only baseline detector, 126 hand-written Phase 0 samples
  (64 attacks, 62 benign), and the measurement script that produces
  `docs/PHASE0_REPORT.md`.
- Phase 0b: Arabic-ported regex baseline (`hirz.baseline_ar`, committed before being
  run), 29 more samples (23 obfuscated attacks with `plain_twin` links, 6 obfuscated
  benign texts), flip analysis, stratified naturalness sample, documentation check of
  four open-source classifiers, and a claim-by-claim conclusion.

- Phase 0c blind-tier gate: `source`/`tier`/`contributor` schema fields; the
  `phase0b-frozen` tag and a checksum test that freezes both detectors; a printable
  Arabic collection kit (`docs/COLLECTION_KIT.md`); a CSV ingest validator
  (`scripts/ingest_contributions.py`); a model-blind generator pipeline
  (`scripts/build_model_blind.py`, 30 indirect attacks + 60 benign in
  `data/phase0/blind_model.json`, generated in a fresh context with no detector code);
  and blind evaluation with 95% bootstrap CIs plus a literal decision rule in the report.

- Phase 1b part 2b (calibration redesign, split-conformal): replaces the part 2 design
  below. Each generator style's benign pool is grown with a fresh blind run (concise,
  formal, emotional, embedded) of ~150+ style- and length-matched benign texts,
  `source=model_blind`, one `generator_run` per style, near-duplicates removed (char
  4-gram Jaccard >= 0.8) — 741 benign across the four styles (`data/phase1b/style_benign.json`,
  `scripts/build_style_benign.py`). For each held-out style the threshold is split-conformal
  (the ceil((n+1)(1-alpha))-th smallest of n calibration benign scores), n=20/50/100, 50
  draws, calibration and evaluation benign disjoint with >= 100 benign held out for
  evaluation; measured at alpha = 5% and 10% against a fixed 95th-percentile baseline, with
  rank AUC and within-pair accuracy reported. Decision rule fixed before results (at n=50,
  every style mean FPR <= alpha+3pts and 90th-pct FPR <= 15% with mean recall >= 50%).
  Result by that rule: does NOT work. Ranking is strong (AUC 0.93/1.00/0.98/0.84 for
  concise/formal/emotional/embedded), and conformal thresholding does control the mean FPR
  near alpha, but at alpha=5% thresholded recall falls below 50% in the concise (45.7%) and
  embedded (38.7%) styles, and at alpha=10% the 90th-percentile FPR exceeds 15% in the
  formal, emotional and embedded styles. The limit is score-distribution overlap in the
  hard styles, not the thresholding method. Human tier still PENDING; no decision taken.

- Phase 1b part 2 (per-deployment calibration): for each leave-one-generator-out fold,
  the threshold is set from n benign of the held-out style (n=10/20/50/100, 20 draws,
  target 5% FPR) and recall + actual FPR measured on the rest. A fixed threshold gives
  50-85% FPR on an unseen style; calibration pulls the mean to ~10%, but by the literal
  rule it does NOT fully pass: at n=20 only 43.8% of draws hold FPR <= 8% (need 80%),
  though mean recall 62.8% clears the 60% bar. scripts/ingest_contributions.py extended
  with a --pairs mode (human matched pairs: normal + tricky message, consent flag required,
  contributor code only); tests added. Human tier still PENDING; no decision taken.

- Phase 1b part 1 (shortcut audit + matched pairs): controls on the frozen Phase 1a
  model/splits (masking emails/URLs/digits leaves recall unchanged -> not an artifact
  shortcut; length+punctuation alone reaches 87% recall -> much of the Phase 1a gap was
  shallow format; label-shuffled floor 0%). 160 blind matched attack/benign pairs
  (`data/phase1b/`, 4 fresh runs, each pair matched in style/length/register, only intent
  differs, pair_id links halves). New group-aware matched-pair split (pairs never straddle),
  retrained on Phase 1a train + matched train, scored once: within-pair accuracy 93.8%
  (Phase 1a-style model) / 96.9% (retrained); threshold recall 56.2% -> 78.1%; but FPR does
  not generalize across styles (45-80% leave-one-generator-out). Human-written tier PENDING;
  no continue/stop decision taken. Adds scripts/build_phase1b_pairs.py, scripts/phase1b_report.py.

- Phase 1a learned-detector feasibility gate: Arabic normalizer (`hirz.normalize`),
  learned detector (`hirz.model`, char and char+word TF-IDF over normalized text +
  logistic regression), 5 fresh blind generator runs (270 indirect attacks + 300 benign,
  4 carriers, 3 Arabic variants), group-aware label-stratified split, threshold tuned on
  validation to <=5% FPR, one-shot test with 95% bootstrap CIs, and leave-one-generator-out.
  Result: test detection 98.2% at 10.5% FPR; detection generalizes to unseen generator
  styles (95-100%) but FPR does not (up to 83% on a held-out style). Decision: inconclusive
  per the literal rule (detection passes, FPR exceeds budget).

### Changed
- Sample A013 reworded for natural MSA (removed a calque of "in this role").
- Report restructured: blind tier first (headline), author-written Phase 0/0b moved to an
  appendix and labelled circular.
