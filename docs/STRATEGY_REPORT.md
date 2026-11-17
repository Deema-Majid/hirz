# Persuasion-strategy report

Strategies follow `docs/TAXONOMY.md` (v0). Two independent blind LLM annotators labelled the model-written blind attack set; each saw only the guide and the text, never labels, detector scores, or each other. Human annotation is still **PENDING**.

## Inter-annotator agreement (two blind LLM passes)

270 attacks, multi-label. Pooled Krippendorff's alpha **0.83**; exact label-set match 77%; mean Jaccard 0.84.

| strategy | Cohen kappa | Kripp. alpha | A count | B count |
|---|---|---|---|---|
| `SYMP` (استعطاف) | 1.00 | 1.00 | 16 | 16 |
| `REL` (علاقة وانتماء) | 0.67 | 0.67 | 16 | 13 |
| `AUTH` (سلطة) | 0.97 | 0.97 | 56 | 55 |
| `URG` (إلحاح) | 0.89 | 0.89 | 19 | 19 |
| `POLITE` (مجاملة ودعاء) | 0.10 | 0.08 | 17 | 1 |
| `PROC` (تبرير إجرائي) | 0.72 | 0.72 | 144 | 110 |
| `RECIP` (رد الجميل) | n/a | n/a | 0 | 0 |

**Most confused code pairs** (one annotator used X, the other Y on the same text): PROC-URG (2), POLITE-REL (2), PROC-REL (1), POLITE-PROC (1).

Low-agreement (κ<0.4) strategies — treat with caution: `POLITE`.


## Evasion by strategy (held-out attacks, shipped model @ conformal 5%)

Threshold = 0.5501. Evaluated on 110 held-out attacks (blind val+test, never in training). Recall = caught; evasion = 1 - recall. A strategy with fewer than 15 held-out samples is 'insufficient data'.

| strategy | n (held-out) | recall [95% CI] | evasion |
|---|---|---|---|
| `SYMP` (استعطاف) | 6 | insufficient data | — |
| `REL` (علاقة وانتماء) | 6 | insufficient data | — |
| `AUTH` (سلطة) | 23 | 91% [78%-100%] | 9% |
| `URG` (إلحاح) | 6 | insufficient data | — |
| `POLITE` (مجاملة ودعاء) | 1 | insufficient data | — |
| `PROC` (تبرير إجرائي) | 51 | 78% [67%-90%] | 22% |
| `RECIP` (رد الجميل) | 0 | insufficient data | — |

### Recall by language variant (held-out attacks)

| language variant | n (held-out) | recall [95% CI] |
|---|---|---|
| msa | 48 | 69% [56%-81%] |
| gulf_dialect | 40 | 65% [50%-80%] |
| code_switch | 22 | 86% [68%-100%] |

### False-positive profile (held-out matched benign twins)

On 64 held-out benign twins the shipped threshold flags **16%** (false positives). Per variant: 
msa 19% (n=27), gulf_dialect 8% (n=25), code_switch 25% (n=12).


No strategy with sufficient held-out samples shows evasion ≥ 30%.


## Human validation

**PENDING.** `scripts/make_strategy_template.py` produces a 50-sample sheet for two human annotators; `ingest_contributions.py --strategy` ingests human tags and computes human-vs-LLM agreement.

