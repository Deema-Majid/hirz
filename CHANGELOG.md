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
