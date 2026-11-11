"""Ranker-only evaluation on clearance moments, 5 match-grouped folds (same folds as model.py).

Reports clearer top-1 / top-2 and clearing-team accuracy, overall / headers / feet / after a challenge.
Output: clearance_results/with_smoothed_v2/ranker_eval.csv
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ranker_v2 as rv
from model import PT_F, PT_SRC, RANK_F, S_RANK_F, fold_of

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "cache" / "features"
OUT = ROOT / "clearance_results" / "with_smoothed_v2"
BASE = RANK_F + PT_F + S_RANK_F           # = current with_smoothed clearer ranker


def load():
    gids = sorted(int(f.stem.split("_")[1]) for f in FEAT.glob("moments_*.parquet"))
    Rs, Ms = [], []
    for g in gids:
        m = pd.read_parquet(FEAT / f"moments_{g}.parquet")
        m = m[m.y_cl == 1]
        r = pd.read_parquet(FEAT / f"rows_{g}.parquet")
        r = r[r.moment_is_cl == 1]
        mi = m.set_index("frame_idx").reindex(r.frame_idx)
        for c in PT_SRC:
            r["pt_" + c] = np.where(r.team.values == 1, mi[c + "_T1"].values, mi[c + "_T0"].values)
        Rs.append(r)
        Ms.append(m[rv.M_COLS + ["ev_row", "ev_player"]])
    R, M = pd.concat(Rs, ignore_index=True), pd.concat(Ms, ignore_index=True)
    ev = pd.read_csv(ROOT / "cache" / "events.csv")
    ch = set(ev.loc[ev.possessionEventType == "CH", "gameEventId"])
    M["body"] = ev.bodyType.reindex(M.ev_row).values
    M["after_ch"] = ev.gameEventId.reindex(M.ev_row).isin(ch).values
    return gids, R, M


def evaluate(R, M, s):
    d = R[["gameId", "frame_idx", "playerId", "team", "y_toucher"]].copy()
    d["s"] = s
    d = d.sort_values(["gameId", "frame_idx", "s"], ascending=[True, True, False])
    d["k"] = d.groupby(["gameId", "frame_idx"]).cumcount()
    top = d[d.k == 0].set_index(["gameId", "frame_idx"])
    t1 = top.y_toucher
    t2 = d[d.k <= 1].groupby(["gameId", "frame_idx"]).y_toucher.max()
    true_team = d[d.y_toucher == 1].drop_duplicates(["gameId", "frame_idx"]).set_index(["gameId", "frame_idx"]).team
    team_ok = top.team == true_team.reindex(top.index)
    mi = M.set_index(["gameId", "frame_idx"]).reindex(top.index)
    out = {}
    for name, mask in {"all": np.ones(len(mi), bool), "headers": mi.body.values == "HE",
                       "feet": mi.body.isin(["R", "L"]).values, "after_challenge": mi.after_ch.values.astype(bool)}.items():
        out[name] = (t1.values[mask].mean(), t2.reindex(top.index).values[mask].mean(), team_ok.values[mask].mean(),
                     int(mask.sum()))
    return out


def cv(R, M, folds, feats, mode):
    s = np.full(len(R), np.nan)
    for k in range(5):
        tr, te = R.fold.values != k, R.fold.values == k
        mtr, mte = M.fold.values != k, M.fold.values == k
        m = rv.ClearerRanker(feats, mode).fit(R[tr], M[mtr])
        s[te] = m.score(R[te].reset_index(drop=True), M[mte])
    return s


def main():
    t0 = time.time()
    gids, R, M = load()
    folds = fold_of(gids)
    R["fold"], M["fold"] = R.gameId.map(folds), M.gameId.map(folds)
    print(f"clearance moments {M.shape[0]}, candidate rows {len(R)}  ({time.time() - t0:.0f}s)", flush=True)
    allf = BASE + rv.ALL_V2
    runs = [("baseline (current)", BASE, "single"), ("+ all ideas 1-4", allf, "single"),
            ("+ all, split high/ground", allf, "split_high"), ("+ all, team-first hard", allf, "team_hard"),
            ("+ all, team-first soft", allf, "team_soft")]
    res = []

    def run(name, feats, mode):
        t = time.time()
        r = evaluate(R, M, cv(R, M, folds, feats, mode))
        row = {"variant": name, "mode": mode, "n_feats": len(feats)}
        for g, (a1, a2, at, n) in r.items():
            row.update({f"{g}_top1": a1, f"{g}_top2": a2, f"{g}_team": at, f"{g}_n": n})
        res.append(row)
        print(f"{name:38s} top1 {r['all'][0]:.3f} top2 {r['all'][1]:.3f} team {r['all'][2]:.3f} | "
              f"HE {r['headers'][0]:.3f} feet {r['feet'][0]:.3f} CH {r['after_challenge'][0]:.3f}  ({time.time() - t:.0f}s)",
              flush=True)

    for name, f, mode in runs:
        run(name, f, mode)
    print("\nadd one group to the baseline (single ranker):", flush=True)
    for gname, cols in rv.GROUPS.items():
        run(f"  baseline + {gname}", BASE + cols, "single")
    best = max(res[1:5], key=lambda r: (r["all_top1"], r["all_top2"]))
    print(f"\nbest mode with all ideas: {best['mode']}; drop one group:", flush=True)
    for gname, cols in rv.GROUPS.items():
        run(f"  {best['mode']} all - {gname}", [c for c in allf if c not in cols], best["mode"])
    pd.DataFrame(res).to_csv(OUT / "ranker_eval.csv", index=False)
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main()
