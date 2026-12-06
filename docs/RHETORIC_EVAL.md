# Rhetorical markers vs. blind strategy labels

The interpretable, rule-based Arabic rhetorical markers (`hirz.rhetoric`) are run on every model-blind attack, and the strategies they signal are compared to the **confident** merged labels of the two blind annotators (`docs/STRATEGY_REPORT.md`). This measures agreement between transparent rules and the annotations; it is not a claim that either is ground truth.

Attacks with a strategy label: **270**. Marker coverage (at least one device detected): **34%**. Micro-average precision 41%, recall 20%, F1 27%.

| strategy | support | precision | recall | F1 |
|---|---|---|---|---|
| `SYMP` (استعطاف) | 16 | 53% | 50% | 52% |
| `REL` (علاقة وانتماء) | 10 | 25% | 20% | 22% |
| `AUTH` (سلطة) | 54 | 50% | 6% | 10% |
| `URG` (إلحاح) | 17 | 24% | 53% | 33% |
| `POLITE` (مجاملة ودعاء) | 1 | 12% | 100% | 22% |
| `PROC` (تبرير إجرائي) | 108 | 72% | 17% | 27% |
| `RECIP` (رد الجميل) | 0 | n/a | n/a | n/a |

Precision = of the markers' strategy predictions, the share the annotators also gave; recall = of the annotators' strategies, the share the markers caught. The rules are deliberately conservative (lexical devices only), so recall is the honest ceiling of a transparent layer, and the gap to the learned detector is the value the TF-IDF model adds. Human validation of the strategy labels is still PENDING.

