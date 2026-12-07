# حِرز — Hirz

**Arabic-first defense layer against prompt injection for LLM agents, plus an open Arabic prompt-injection benchmark.**

> Status: **Phase 1a (learned-detector feasibility gate)**. Nothing here is a finished product yet.
> See [docs/PHASE0_REPORT.md](docs/PHASE0_REPORT.md) for the measurement, including the
> result that a one-hour Arabic regex port already catches most *plain* Arabic attacks and
> that obfuscation (tashkeel, tatweel, zero-width, bidi) is where naive filters fail.
> The **blind tier** (Phase 0c) is the non-circular test: on indirect attacks the detector
> never saw, written in a fresh model context with no access to the patterns, the Arabic
> regex catches only 5/30 (16.7%). A learned char/word TF-IDF + logistic-regression detector
> over normalized text raises blind-indirect detection to ~98%, but holding false positives
> at or below 5% across unseen styles is still unsolved. See
> [docs/PHASE1A_REPORT.md](docs/PHASE1A_REPORT.md).

## الفكرة

مرشّحات حقن الأوامر (prompt injection) المبنية للإنجليزية قد تفوّت الهجمات المكتوبة بالعربية الفصحى، أو باللهجة الخليجية، أو بالخلط بين العربية والإنجليزية، أو المموّهة بالتشكيل والتطويل والمحارف غير المرئية. **حِرز** يقيس هذه الفجوة أولًا، ثم يبني طبقة دفاع مفتوحة المصدر تعمل بالكامل دون اتصال ودون أي مفتاح API.

## The idea

Injection filters built for English may miss attacks written in Modern Standard Arabic, Gulf dialect, Arabic–English code-switching, or obfuscated with tashkeel, tatweel and invisible characters. **Hirz** measures that gap first, then builds an open-source, fully offline defense layer with no API key required.

## Phase 0 — reproduce the measurement

```bash
pip install -e .
python scripts/phase0_report.py
```

This regenerates `docs/PHASE0_REPORT.md` from `data/phase0/samples.json` using the
English-only baseline (`src/hirz/baseline.py`) and the Arabic-ported baseline
(`src/hirz/baseline_ar.py`). Every number in the report comes from that run.

## What we found — persuasion strategies (الاستراتيجيات الإقناعية)

Hirz's distinctive angle is *which culturally grounded Arabic persuasion strategies* wrap around
an injection. The taxonomy v0 (`docs/TAXONOMY.md`) has seven strategies plus `NONE`. We did not
find a comparable Arabic persuasion-strategy taxonomy for prompt injection as of 2026-11-17 (our
own review, offline — not a systematic search, and not a novelty claim). All numbers below come
from real runs (`scripts/strategy_report.py`, `docs/STRATEGY_REPORT.md`); the **human tier is
PENDING**, so every figure here is model-written attacks labelled by two blind LLM annotators.

- **Annotation agreement.** Over 270 blind attacks, pooled Krippendorff's alpha **0.83**,
  exact label-set match **77%**. High agreement on `SYMP` (استعطاف, κ=1.00), `AUTH` (سلطة,
  κ=0.97), `URG` (إلحاح, κ=0.89); moderate on `PROC` (تبرير إجرائي, κ=0.72) and `REL` (علاقة,
  κ=0.67); **low on `POLITE`** (مجاملة, κ=0.10 — the annotators disagreed on what counts as a
  politeness/prayer lever, so treat it with caution). `RECIP` (رد الجميل) appeared **zero** times
  — a gap to revisit in v1.
- **What the dataset leans on.** The model-written attacks are dominated by procedural
  justification and authority claims (`PROC` and `AUTH`), not sympathy or reciprocity.
- **Evasion by strategy** (110 held-out attacks, shipped pair-trained model at the conformal 5%
  threshold). Only two strategies have ≥15 held-out samples; the rest are *insufficient data*:

  | strategy | n | recall | evasion |
  |---|---|---|---|
  | `AUTH` (سلطة) | 23 | 91% | 9% |
  | `PROC` (تبرير إجرائي) | 51 | 78% | 22% |

  No strategy with a sufficient sample shows evasion ≥ 30%. These are small samples on
  model-written text — not a ranking of "most dangerous" strategies.
- **By language variant** (held-out): MSA recall 69% (n=48), Gulf 65% (n=40), code-switch 86%
  (n=22). **False positives** on 64 held-out benign twins: 16% overall (MSA 19%, Gulf 8%,
  code-switch 25%).

Reproduce: `python scripts/strategy_report.py`. Human validation uses
`scripts/make_strategy_template.py` (a 50-sample sheet) and `ingest_contributions.py --strategy`.

### Human tier (small and indicative only)

The human tier is designed for a handful of contributors (likely 2–4 people, plus the author).
It is **not** a benchmark score: with so few messages, `scripts/human_tier_report.py` marks every
number "indicative only, n=…" and makes **no detection-rate claim** for human data. The project
author contributes under the reserved code **C00**, is labelled as the author, and is **reported
separately and never merged** into the other contributors' results. The model evaluated on human
data is trained on model-written data only; results are shown per message (score, verdict,
strategy tags) so they can be read case by case, with contributor-clustered confidence intervals
and leave-one-contributor-out only where there are at least two non-author contributors. **No
human data exists yet**, so the report and the human annotation sheet run with a clear
"no human data yet" message and claim nothing. Nothing here is stated beyond the measured numbers.

## The Hirz site + live analyzer (web/index.html)

`web/index.html` is a single self-contained page that runs **offline by double-click** (no server,
no network, no API key): the project's public face and a serious **live analyzer**. Paste an
Arabic message and Hirz shows, transparently:

- a **verdict** with a risk score, and a side-by-side comparison that makes the point — a common
  English regex filter **misses** the Arabic/obfuscated attack while Hirz **catches** it;
- the **"why"** — the rhetorical manipulation **devices** named in Arabic (سلطة، إلحاح، استعطاف،
  دعاء…), the **dialect register** (فصحى / خليجي / مزج), and the obfuscation the normalizer removed;
- optional **conformal calibration** on your own benign messages, with an honest small-sample
  warning; and an honest limits/evidence framing throughout.

The detector in the page is the real model (the JS runtime matches Python to 1e-6), and the two
guards plus the interpretable layers are ported to JavaScript from the frozen Python code and pinned
by a Node test against Python on 576 texts with **0 mismatches**. Build it with
`python scripts/build_site.py`; open `web/index.html`. (A separate `web/arena.html`, built by
`scripts/build_arena.py`, offers an interactive red-team mode for researchers.)

## The guard — a defense layer in front of the agent (`hirz.guard`)

`hirz.guard.Guard` puts Hirz **in front of** an agent's model: it inspects untrusted content and
returns an allow/block decision with a transparent Arabic reason, offline and with no API key. Try
the simulated demo and read the details:

```bash
python scripts/guard_demo.py
```

See [docs/GUARD.md](docs/GUARD.md). The shipped threshold is uncalibrated for your style;
`Guard.calibrate(benign_texts)` adapts it, and the decision is one layer of defense-in-depth, not a
sole barrier.

## License

Code: MIT. Data under `data/`: CC BY 4.0. See [LICENSE](LICENSE).
