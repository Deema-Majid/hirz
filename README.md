# حِرز — Hirz

**Arabic-first defense layer against prompt injection for LLM agents, plus the first open Arabic prompt-injection benchmark.**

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

## License

Code: MIT. Data under `data/`: CC BY 4.0. See [LICENSE](LICENSE).
