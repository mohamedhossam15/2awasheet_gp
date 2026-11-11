"""with_smoothed (current) vs with_smoothed_v2 (improved clearer ranker) -> clearance_results/with_smoothed_v2/comparison_v2.md"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "clearance_results"
RUNS = {"Current with_smoothed": "with_smoothed", "Improved (v2 ranker)": "with_smoothed_v2"}


def true_team():
    parts = []
    for f in sorted((ROOT / "cache" / "features").glob("rows_*.parquet")):
        r = pd.read_parquet(f, columns=["gameId", "frame_idx", "team", "y_toucher", "moment_is_cl"])
        parts.append(r[(r.moment_is_cl == 1) & (r.y_toucher == 1)].drop_duplicates(["gameId", "frame_idx"]))
    return pd.concat(parts).set_index(["gameId", "frame_idx"]).team


def col(run, tt):
    m = json.load(open(RES / run / "metrics.json"))
    P = pd.read_csv(RES / run / "moment_predictions.csv.gz")
    cl = P[P.y_cl == 1]
    team = tt.reindex(pd.MultiIndex.from_frame(cl[["gameId", "frame_idx"]])).values
    d, rk, o = m["detection"], m["ranker"]["cl_moments"], m["outcome"]["out"]
    f = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    return {
        "Clearer top-1 (all CL moments)": f(rk["clearer_ranker_top1"]),
        "Clearer top-2 (all CL moments)": f(rk["clearer_ranker_top2"]),
        "Clearing-team accuracy": f((cl.k1_team.values == team).mean()),
        "Nearest-player baseline top-1 / top-2": f"{f(rk['nearest_top1'])} / {f(rk['nearest_top2'])}",
        "Detection, moment + player: precision": f"{d['precision']:.3f}",
        "Detection, moment + player: recall (of 2,956)": f"{d['recall']:.3f}",
        "Detection, moment + player: F1": f"{d['f1']:.3f}",
        "Detection, moment + player: max reachable recall": f"{d['max_reachable_recall']:.3f}",
        "Detection, moment only: precision": f"{d['moment_only']['precision']:.3f}",
        "Detection, moment only: recall": f"{d['moment_only']['recall']:.3f}",
        "Detection, moment only: F1": f"{d['moment_only']['f1']:.3f}",
        "Outcome accuracy (majority baseline 64.3%)": f(o["accuracy"]),
        "Outcome balanced accuracy / macro-F1": f"{o['balanced_accuracy']:.3f} / {o['macro_f1']:.3f}",
        "CL events hit / ranker wrong / below threshold / no candidate": " / ".join(
            str(m["cl_events_breakdown"].get(k, 0)) for k in
            ["hit", "ranker picked another player", "detector score below threshold", "no candidate (coverage)"]),
    }


def main():
    tt = true_team()
    tab = pd.DataFrame({k: col(v, tt) for k, v in RUNS.items()})
    ev = pd.read_csv(RES / "with_smoothed_v2" / "ranker_eval.csv")
    lines = ["# Clearer ranker v2: current with_smoothed vs improved", "",
             "Out-of-fold, 5 match-grouped folds (nested for the pipeline), against all 2,956 CL events.", "",
             "| Metric | " + " | ".join(tab.columns) + " |", "|---|" + "---|" * len(tab.columns)]
    lines += ["| " + i + " | " + " | ".join(r) + " |" for i, r in zip(tab.index, tab.values)]
    lines += ["", "## Ranker-only evaluation (clearance moments)", "",
              "| Variant | top-1 | top-2 | team | headers top-1 | feet top-1 | after challenge top-1 |", "|---|---|---|---|---|---|---|"]
    for r in ev.itertuples():
        lines.append(f"| {r.variant.strip()} | {r.all_top1:.3f} | {r.all_top2:.3f} | {r.all_team:.3f} | "
                     f"{r.headers_top1:.3f} | {r.feet_top1:.3f} | {r.after_challenge_top1:.3f} |")
    txt = "\n".join(lines)
    (RES / "with_smoothed_v2" / "comparison_v2.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
