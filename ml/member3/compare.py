"""Side-by-side results: raw-only vs with smoothed data -> clearance_results/comparison.md / .csv"""
import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent / "clearance_results"
VARIANTS = {"Raw only": "raw_only", "With smoothed data": "with_smoothed"}


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def num(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def rows(m):
    d, c, rk, o = m["detection"], m["clearer"], m["ranker"]["cl_moments"], m["outcome"]["out"]
    pr = o["per_class_recall"]
    return [
        ("Coverage", "CL events with a kick-moment candidate", pct(m["coverage"])),
        ("Detection (moment + player)", "Precision", num(d["precision"])),
        ("Detection (moment + player)", "Recall (of 2,956)", num(d["recall"])),
        ("Detection (moment + player)", "F1", num(d["f1"])),
        ("Detection (moment + player)", "Max reachable recall", num(d["max_reachable_recall"])),
        ("Detection (moment + player)", "Precision at 50% recall", pct(d["precision_at_recall_50"])),
        ("Detection (moment + player)", "Precision at 80% recall", pct(d["precision_at_recall_80"])),
        ("Detection (moment + player)", "Accuracy (always-no baseline)",
         f"{pct(d['accuracy'])} ({pct(d['always_no_accuracy'])})"),
        ("Detection (moment only)", "Precision / Recall / F1",
         f"{num(d['moment_only']['precision'])} / {num(d['moment_only']['recall'])} / {num(d['moment_only']['f1'])}"),
        ("Detection (moment only)", "Precision at 50% / 80% recall",
         f"{pct(d['moment_only_precision_at_recall_50'])} / {pct(d['moment_only_precision_at_recall_80'])}"),
        ("Clearer", "Top-1 on all CL moments (nearest baseline)",
         f"{pct(rk['clearer_ranker_top1'])} ({pct(rk['nearest_top1'])})"),
        ("Clearer", "Top-2 on all CL moments (nearest baseline)",
         f"{pct(rk['clearer_ranker_top2'])} ({pct(rk['nearest_top2'])})"),
        ("Clearer", "Top-1 on detected CL moments", pct(c["top1_accuracy_on_detected"])),
        ("Outcome", "Accuracy (majority baseline)",
         f"{pct(o['accuracy'])} ({pct(o['majority_baseline_accuracy'])})"),
        ("Outcome", "Balanced accuracy", num(o["balanced_accuracy"])),
        ("Outcome", "Macro-F1", num(o["macro_f1"])),
        ("Outcome", "Recall P / O / B / S", " / ".join(pct(pr[k]) for k in "POBS")),
        ("Outcome", "Accuracy over all 2,956 (no candidate = wrong)", pct(o["accuracy_over_all_2956_uncovered_as_wrong"])),
        ("Outcome", "Accuracy on detected hits", pct(o["accuracy_on_detected_hits"])),
    ]


def to_md(df, index=True):
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ms = {k: json.load(open(RES / v / "metrics.json")) for k, v in VARIANTS.items()}
    tab = None
    for k, m in ms.items():
        df = pd.DataFrame(rows(m), columns=["Stage", "Metric", k])
        tab = df if tab is None else tab.merge(df, on=["Stage", "Metric"])
    errs = []
    for k, m in ms.items():
        tot = sum(m["false_alarms"].values())
        errs.append(pd.Series({w: f"{n} ({100 * n / tot:.0f}%)" for w, n in m["false_alarms"].items()}, name=k))
    fa = pd.concat(errs, axis=1).fillna("0")
    br = pd.concat([pd.Series(m["cl_events_breakdown"], name=k) for k, m in ms.items()], axis=1).fillna(0).astype(int)
    rb = pd.concat([pd.Series(m["recall_by_outcome"], name=k) for k, m in ms.items()], axis=1).map(pct)
    tab.to_csv(RES / "comparison.csv", index=False)
    md = ["# Clearance detection: raw only vs with smoothed data", "",
          "Out-of-fold, 5 match-grouped folds, against all 2,956 CL events. Kick moments come from the raw ball in "
          "both variants; both use the smoothed player positions. The second variant adds ballsSmoothed features. "
          "Note: ballsSmoothed is post-processed with the event annotations.", "",
          to_md(tab, index=False), "", "## What happened to the 2,956 clearances", "", to_md(br.rename_axis("Result")), "",
          "## False alarms: what they are in the event file", "", to_md(fa.rename_axis("False alarm is")), "",
          "## Recall by outcome", "", to_md(rb.rename_axis("Outcome"))]
    (RES / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
