"""Command-line entry point for Hirz.

Subcommands:

* ``export-web`` — train the canonical detector and write the compact JSON artifact that the
  offline JavaScript runtime (and the Arena) load. Optionally prune the vocabulary and print
  the measured accuracy cost on the validation split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hirz import export_web as ew


def _cmd_export_web(args: argparse.Namespace) -> int:
    export = ew.build(max_features=args.max_features)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(ew.export_json(export) + "\n", encoding="utf-8")
    size = len(ew.export_json(export).encode("utf-8"))
    meta = export["meta"]
    print(f"wrote {out} ({size / 1024:.0f} KiB)")
    print(f"  config={export['config']} "
          f"features kept={meta['kept_features']}/{meta['full_features']} pruned={meta['pruned']}")
    print(f"  train={meta['train_n']} val={meta['val_n']} (test split untouched)")
    thr_str = ", ".join(
        f"FPR {float(a) * 100:.0f}%->{t:.4f}" for a, t in export["thresholds"].items()
    )
    print("  thresholds (val-calibrated): " + thr_str)
    if args.max_features is not None:
        pc = ew.pruning_cost(args.max_features)
        print("  pruning cost on validation (full -> kept):")
        print(f"    AUC {pc.val_auc_full:.4f} -> {pc.val_auc_kept:.4f}")
        print(f"    detection@5% {pc.val_detect_full:.3f} -> {pc.val_detect_kept:.3f} "
              f"(kept FPR {pc.val_fpr_kept:.3f})")
        print(f"    worst per-text score change: {pc.max_score_delta:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hirz", description="Hirz Arabic prompt-injection toolkit."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("export-web", help="export the detector to a compact JSON artifact")
    pe.add_argument("--out", default="web/model.json", help="output path (default: web/model.json)")
    pe.add_argument("--max-features", type=int, default=None,
                    help="keep only the top-N features by |coef| (default: keep all)")
    pe.set_defaults(func=_cmd_export_web)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
