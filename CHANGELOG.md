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

### Changed
- Sample A013 reworded for natural MSA (removed a calque of "in this role").
