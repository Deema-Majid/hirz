# Changelog

All notable changes to Hirz are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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
