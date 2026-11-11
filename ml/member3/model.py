"""Steps 5-6: staged models + out-of-fold evaluation.

Stage 1a touch ranker    : rows = (kick moment, candidate player); trained on every moment matched to any
                            touch event (PA, CL, CR, SH, IT, ...), hard types (CL/CH/CR/SH) weighted x5;
                            label = this player made the touch. Tells the detector who probably kicked.
Stage 1b clearer ranker  : same rows, trained on clearance moments only ("if this is a clearance, who
                            cleared it?"). Its top-1 is the predicted clearer used for the hit.
Stage 2  moment detector  : rows = kick moments; label = moment matched to a CL event. Team-dependent features
                            are taken for the clearer ranker's top-1 team, plus both rankers' confidences.
Stage 3  outcome          : rows = true clearance moments; label = clearanceOutcomeType (rare values -> "other").

Evaluation: 5-fold GroupKFold by match (outer). Ranker outputs used as detector/outcome features are
nested out-of-fold (inner 4-fold inside each outer training set), so no test match leaks through them.
The detector threshold of each outer fold is chosen on inner out-of-fold scores of its training matches.
A hit = predicted-positive moment that is matched to a CL event AND whose top-1 player is the clearer.
Recall is always over all 2,956 CL events (no candidate = miss).

Variants:
    default      raw-only     : ball features from the raw `balls` only  -> clearance_results/raw_only
    --smoothed   with smoothed: + features from ballsSmoothed (s_ columns) -> clearance_results/with_smoothed
    Kick moments always come from the raw ball; both variants use the smoothed player positions.

Usage: python model.py [--smoothed] [--smoke]
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
FEAT = ROOT / "cache" / "features"
V2 = "--v2" in sys.argv                      # improved clearer ranker (implies --smoothed)
SMOOTHED = "--smoothed" in sys.argv or V2
RES = ROOT / "clearance_results" / ("with_smoothed_v2" if V2 else "with_smoothed" if SMOOTHED else "raw_only")
SMOKE = "--smoke" in sys.argv
SEED = 0

RANK_F = ["rank", "dist", "dv", "ball_z", "d-15", "d-9", "d-3", "d+0", "d+3", "d+9", "d+15", "d_prev1_mean",
          "d_prev1_min", "argmin_off", "near_share_prev1", "near_share_next05", "pl_speed", "approach",
          "cos_vel_ballout", "cos_away", "cos_vel_ballin", "pl_own_goal_dist", "pl_goal_side", "gap_to_min",
          "n_rows", "same_team_as_k0"]
BASE_F = ["period", "t_in_period", "dv", "ball_absy", "ball_z", "k0_dist", "spd_in", "spd_out02", "spd_out05",
          "spd_out1", "vz_out", "turn_cos", "travel_1", "travel_2", "zmax_1", "zmax_2", "miss_after3",
          "miss_before1", "out_3s", "out_t", "out_goalline", "dt_next", "dt_prev", "next_dist", "next_dv", "next_z",
          "prev_dist", "n_within3", "n_within5", "n_cands"]
TEAM_F = ["own_line_dist", "own_goal_dist", "own_goal_angle", "in_own_box", "fwd_05", "fwd_1", "fwd_2",
          "out_angle", "in_fwd", "opp_within2", "opp_within3", "opp_within5", "mate_within5", "opp_nearest",
          "opp_closing", "land30_mate", "land60_mate", "land60_mate_minus_opp5", "next_k0_mate", "prev_k0_mate",
          "out_own_goalline", "out_opp_goalline"]
# ball zone / context from each candidate player's team point of view (ranker features)
PT_SRC = ["own_line_dist", "in_own_box", "fwd_1", "in_fwd", "out_angle", "opp_within3", "mate_within5",
          "prev_k0_mate", "land60_mate"]
PT_F = ["pt_" + c for c in PT_SRC]
RANK_ALL = RANK_F + PT_F
HARD_W = {"CL": 5.0, "CH": 5.0, "CR": 5.0, "SH": 5.0}
KICK_F = ["rk_p1", "rk_p1_norm", "rk_margin", "k1_rank", "k1_dist", "k1_near_share_prev1", "k1_cos_away",
          "k1_pl_goal_side", "k1_pl_speed", "k1_approach", "k1_is_k0", "g_p1", "g_agree", "g_s_clpick"]
# smoothed-ball features (only in the --smoothed variant)
S_RANK_F = ["s_d-15", "s_d-9", "s_d-3", "s_d+0", "s_d+3", "s_d+9", "s_d+15", "s_d_min", "s_on_before", "s_on_at",
            "s_on_after", "s_on_any", "s_last_on", "s_first_on", "s_on_prev2s", "s_on_next2s"]
S_BASE_F = ["s_miss_win", "s_bnd_near", "s_bnd_n", "s_n_snapped", "s_next_snap_dt", "s_next_snap_dist",
            "s_prev_snap_dt", "s_any_cand_on", "s_min_cand_d0"]
S_TEAM_F = ["s_prev_snap_mate", "s_next_snap_mate"]
S_KICK_F = ["k1_s_d+0", "k1_s_d_min", "k1_s_on_any", "k1_s_on_before", "k1_s_on_after", "k1_s_last_on"]
if SMOOTHED:
    RANK_ALL = RANK_ALL + S_RANK_F
    BASE_F = BASE_F + S_BASE_F
    TEAM_F = TEAM_F + S_TEAM_F
    KICK_F = KICK_F + S_KICK_F
DET_F = BASE_F + TEAM_F + KICK_F
# clearer ranker v2 (eval_ranker_v2.py): team-first + speed features; landing / path / high / team ranks dropped
V2_GROUPS = ["speed"]
V2_MODE = "team_hard"
RANK_CL = RANK_ALL + ([c for g in V2_GROUPS for c in __import__("ranker_v2").GROUPS[g]] if V2 else [])
KEY = ["gameId", "frame_idx"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def hgb(kind):
    it = 60 if SMOKE else None
    if kind == "rank":
        return HistGradientBoostingClassifier(max_iter=it or 200, learning_rate=0.1, max_leaf_nodes=63,
                                              min_samples_leaf=50, random_state=SEED)
    if kind == "rank_cl":
        return HistGradientBoostingClassifier(max_iter=it or 200, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=20, l2_regularization=1.0, random_state=SEED)
    if kind == "det":
        return HistGradientBoostingClassifier(max_iter=it or 400, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)
    if kind == "out":
        return HistGradientBoostingClassifier(max_iter=it or 200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=15, l2_regularization=1.0, random_state=SEED)
    if kind == "out_bal":
        return HistGradientBoostingClassifier(max_iter=it or 200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=15, l2_regularization=1.0, random_state=SEED,
                                              class_weight="balanced")


# ------------------------------------------------------------------ data
def load_all():
    files = sorted(FEAT.glob("moments_*.parquet"))
    gids = [int(f.stem.split("_")[1]) for f in files]
    if SMOKE:
        gids = gids[:10]
    import ranker_v2 as rv
    need = (KEY + ["playerId", "team", "y_toucher", "moment_has_event", "moment_is_cl", "rank", "dist",
                   "near_share_prev1", "cos_away", "pl_goal_side", "pl_speed", "approach"]
            + [c for c in RANK_CL if not c.startswith("pt_")] + (list(rv.TEAM_AGG) if V2 else [])
            + ([c[3:] for c in S_KICK_F] if SMOOTHED else []))
    need = list(dict.fromkeys(need))
    Ms, Rs = [], []
    for g in gids:
        m = pd.read_parquet(FEAT / f"moments_{g}.parquet")
        r = pd.read_parquet(FEAT / f"rows_{g}.parquet", columns=need)
        mi = m.set_index("frame_idx").reindex(r.frame_idx)
        for c in PT_SRC:
            r["pt_" + c] = np.where(r.team.values == 1, mi[c + "_T1"].values, mi[c + "_T0"].values)
        r["ev_type"] = mi.ev_type.values
        for c in r.columns:
            if r[c].dtype == np.float64:
                r[c] = r[c].astype(np.float32)
        Ms.append(m)
        Rs.append(r)
    M = pd.concat(Ms, ignore_index=True)
    R = pd.concat(Rs, ignore_index=True)
    del Ms, Rs
    CL = pd.concat([pd.read_parquet(FEAT / f"cl_{g}.parquet") for g in gids], ignore_index=True)
    return gids, M, R, CL


def fold_of(gids, k=5):
    g = np.array(sorted(gids))
    f = np.zeros(len(g), int)
    for i, (_, te) in enumerate(GroupKFold(k).split(g, groups=g)):
        f[te] = i
    return dict(zip(g, f))


# ------------------------------------------------------------------ stage 1: ranker
def fit_ranker(R, M, gids, kind):
    if kind == "gen":
        tr = R[R.gameId.isin(gids) & (R.moment_has_event == 1)]
        w = tr.ev_type.map(HARD_W).fillna(1.0).values
        return hgb("rank").fit(tr[RANK_ALL].values, tr.y_toucher.values, sample_weight=w)
    tr = R[R.gameId.isin(gids) & (R.moment_is_cl == 1)]
    if V2:
        import ranker_v2 as rv
        return rv.ClearerRanker(RANK_CL, V2_MODE).fit(tr, M[M.gameId.isin(gids) & (M.y_cl == 1)])
    return hgb("rank_cl").fit(tr[RANK_CL].values, tr.y_toucher.values)


def ranker_score(model, R, M, mask, kind):
    if kind == "cl" and V2:
        g = R.loc[mask, "gameId"].unique()
        return model.score(R[mask], M[M.gameId.isin(g)])
    return model.predict_proba(R.loc[mask, RANK_ALL if kind == "gen" else RANK_CL].values)[:, 1]


def nested_ranker_scores(R, M, tr_g, te_g, kind):
    """Inner-OOF scores on training matches + outer scores on test matches."""
    s = np.full(len(R), np.nan)
    inner = fold_of(tr_g, 4)
    for j in range(4):
        a = [g for g in tr_g if inner[g] != j]
        b = R.gameId.isin([g for g in tr_g if inner[g] == j]).values
        s[b] = ranker_score(fit_ranker(R, M, a, kind), R, M, b, kind)
    te = R.gameId.isin(te_g).values
    s[te] = ranker_score(fit_ranker(R, M, tr_g, kind), R, M, te, kind)
    return s


def gen_summary(R, s_gen, cl_sum):
    """Touch-ranker features: its top-1 prob, team agreement with the clearer ranker, its score for the CL pick."""
    d = R[["gameId", "frame_idx", "playerId", "team"]].copy()
    d["s"] = s_gen
    top = d.sort_values("s", ascending=False).drop_duplicates(["gameId", "frame_idx"]).set_index(["gameId", "frame_idx"])
    out = pd.DataFrame({"g_player": top.playerId, "g_team": top.team, "g_p1": top.s})
    pick = d.set_index(["gameId", "frame_idx", "playerId"]).s
    pick = pick[~pick.index.duplicated()]
    out = out.reindex(cl_sum.index)
    out["g_agree"] = (out.g_team.values == cl_sum.k1_team.values).astype(float)
    key = pd.MultiIndex.from_arrays([cl_sum.index.get_level_values(0), cl_sum.index.get_level_values(1),
                                     cl_sum.k1_player.values])
    out["g_s_clpick"] = pick.reindex(key).values
    return out


def ranker_summary(R, score):
    """Per moment: top-1 / top-2 player by ranker score + kicker features of the top-1 row."""
    s_cols = [c[3:] for c in S_KICK_F] if SMOOTHED else []
    d = R[["gameId", "frame_idx", "playerId", "team", "rank", "dist", "near_share_prev1", "cos_away",
           "pl_goal_side", "pl_speed", "approach"] + s_cols].copy()
    d["s"] = score
    d = d.sort_values(["gameId", "frame_idx", "s"], ascending=[True, True, False])
    d["pos_in_m"] = d.groupby(["gameId", "frame_idx"]).cumcount()
    tot = d.groupby(["gameId", "frame_idx"]).s.transform("sum")
    d["s_norm"] = d.s / np.maximum(tot, 1e-9)
    top1 = d[d.pos_in_m == 0].set_index(["gameId", "frame_idx"])
    top2 = d[d.pos_in_m == 1].set_index(["gameId", "frame_idx"])
    out = pd.DataFrame({
        "k1_player": top1.playerId, "k1_team": top1.team, "rk_p1": top1.s, "rk_p1_norm": top1.s_norm,
        "k1_rank": top1["rank"], "k1_dist": top1.dist, "k1_near_share_prev1": top1.near_share_prev1,
        "k1_cos_away": top1.cos_away, "k1_pl_goal_side": top1.pl_goal_side, "k1_pl_speed": top1.pl_speed,
        "k1_approach": top1.approach, "k1_is_k0": (top1["rank"] == 0).astype(float)})
    for c in s_cols:
        out["k1_" + c] = top1[c]
    out["k2_player"] = top2.playerId.reindex(out.index)
    out["rk_margin"] = out.rk_p1 - top2.s.reindex(out.index).fillna(0)
    return out


def summaries(R, mask, s_cl, s_gen):
    cs = ranker_summary(R[mask], s_cl[mask])
    gs = gen_summary(R[mask], s_gen[mask], cs)
    return cs.join(gs)


def moment_matrix(M, rs):
    """Detector / outcome features: base + team features of the predicted kicker team + ranker features."""
    key = pd.MultiIndex.from_frame(M[["gameId", "frame_idx"]])
    rs = rs.reindex(key)
    X = pd.DataFrame(index=M.index)
    for c in BASE_F:
        X[c] = M[c].values
    team = rs.k1_team.values
    for c in TEAM_F:
        X[c] = np.where(team == 1, M[c + "_T1"].values, M[c + "_T0"].values)
    for c in KICK_F:
        X[c] = rs[c].values
    return X.astype(np.float32), rs


# ------------------------------------------------------------------ metrics helpers
def pr_points(score, hit, n_pos):
    o = np.argsort(-score, kind="stable")
    tp = np.cumsum(hit[o])
    k = np.arange(1, len(o) + 1)
    return score[o], tp / k, tp / n_pos


def best_threshold(score, hit, n_pos):
    s, p, r = pr_points(score, hit, n_pos)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i])


def precision_at_recall(score, hit, n_pos, target):
    s, p, r = pr_points(score, hit, n_pos)
    ok = r >= target
    return (float(p[ok].max()), float(s[ok][np.argmax(p[ok])])) if ok.any() else (None, None)


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    gids, M, R, CL = load_all()
    fold = fold_of(gids)
    M["fold"] = M.gameId.map(fold)
    R["fold"] = R.gameId.map(fold)
    CL["fold"] = CL.gameId.map(fold)
    n_cl = len(CL)
    log(f"matches {len(gids)}, moments {len(M)}, candidate rows {len(R)}, CL events {n_cl}, "
        f"CL with a matched moment {int(M.y_cl.sum())}")
    M["y_outcome"] = M.y_outcome.where(M.y_outcome.isin(["P", "O", "B", "S"]), "other")

    oof_cl = np.full(len(R), np.nan)
    oof_gen = np.full(len(R), np.nan)
    M["score"] = np.nan
    M["thr"] = np.nan
    det_cols = {}
    fold_info = []
    for k in range(5):
        tr_g = [g for g in gids if fold[g] != k]
        te_g = [g for g in gids if fold[g] == k]
        # ---- stage 1, nested: inner-OOF ranker scores on training matches, outer scores on test matches
        s_cl = nested_ranker_scores(R, M, tr_g, te_g, "cl")
        s_gen = nested_ranker_scores(R, M, tr_g, te_g, "gen")
        te = R.gameId.isin(te_g).values
        trm = R.gameId.isin(tr_g).values
        oof_cl[te] = s_cl[te]
        oof_gen[te] = s_gen[te]
        rs_tr = summaries(R, trm, s_cl, s_gen)
        rs_te = summaries(R, te, s_cl, s_gen)
        log(f"fold {k}: rankers done | {(time.time() - t0) / 60:.1f} min")
        # ---- stage 2: detector on moments
        Mtr, Mte = M[M.gameId.isin(tr_g)], M[M.gameId.isin(te_g)]
        Xtr, rtr = moment_matrix(Mtr, rs_tr)
        Xte, rte = moment_matrix(Mte, rs_te)
        hit_tr = ((Mtr.y_cl.values == 1) & (rtr.k1_player.values == Mtr.ev_player.values)).astype(int)
        # threshold from inner OOF detector scores on the training matches
        inner_s = np.full(len(Mtr), np.nan)
        inner = fold_of(tr_g, 4)   # same inner split as the rankers' inner OOF
        for j in range(4):
            a = Mtr.gameId.map(inner).values != j
            d = hgb("det").fit(Xtr.values[a], Mtr.y_cl.values[a])
            inner_s[~a] = d.predict_proba(Xtr.values[~a])[:, 1]
        n_cl_tr = int(CL.gameId.isin(tr_g).sum())
        thr, f1_in = best_threshold(inner_s, hit_tr, n_cl_tr)
        det = hgb("det").fit(Xtr.values, Mtr.y_cl.values)
        M.loc[Mte.index, "score"] = det.predict_proba(Xte.values)[:, 1]
        M.loc[Mte.index, "thr"] = thr
        for c in ["k1_player", "k2_player", "k1_team", "rk_p1", "rk_margin", "g_player", "g_team"]:
            det_cols.setdefault(c, pd.Series(index=M.index, dtype=float))
            det_cols[c].loc[Mte.index] = rte[c].values
        for c in TEAM_F + KICK_F + BASE_F:
            det_cols.setdefault("X_" + c, pd.Series(index=M.index, dtype=float))
            det_cols["X_" + c].loc[Mte.index] = Xte[c].values
        fold_info.append({"fold": k, "test_matches": len(te_g), "threshold": thr, "inner_f1": f1_in})
        log(f"fold {k}: threshold {thr:.3f} (inner F1 {f1_in:.3f}) | {(time.time() - t0) / 60:.1f} min")

    for c, s in det_cols.items():
        M[c] = s.values

    # ================================================================ evaluation
    met = {"n_matches": len(gids), "n_cl_events": n_cl, "n_moments": int(len(M)), "n_candidate_rows": int(len(R)),
           "cl_with_candidate": int(M.y_cl.sum()), "coverage": float(M.y_cl.sum() / n_cl), "folds": fold_info}

    # ---- ranker (OOF)
    def rank_eval(mask, name):
        mm = M[mask]
        top1 = (mm.k1_player == mm.ev_player).mean()
        top2 = ((mm.k1_player == mm.ev_player) | (mm.k2_player == mm.ev_player)).mean()
        gen1 = (mm.g_player == mm.ev_player).mean()
        tt = R[R.y_toucher == 1].drop_duplicates(["gameId", "frame_idx"]).set_index(["gameId", "frame_idx"]).team
        true_team = tt.reindex(pd.MultiIndex.from_frame(mm[["gameId", "frame_idx"]])).values
        team_acc = (mm.k1_team.values == true_team).mean()
        rr = R[R.moment_has_event == 1].set_index(["gameId", "frame_idx"])
        key = pd.MultiIndex.from_frame(mm[["gameId", "frame_idx"]])
        r0 = rr[rr["rank"] == 0].playerId.reindex(key).values
        r1 = rr[rr["rank"] == 1].playerId.reindex(key).values
        b1 = (r0 == mm.ev_player.values).mean()
        b2 = ((r0 == mm.ev_player.values) | (r1 == mm.ev_player.values)).mean()
        return {"moments": int(mask.sum()), "clearer_ranker_top1": float(top1), "clearer_ranker_top2": float(top2),
                "clearing_team_acc": float(team_acc), "touch_ranker_top1": float(gen1), "nearest_top1": float(b1), "nearest_top2": float(b2), "name": name}

    met["ranker"] = {"cl_moments": rank_eval(M.y_cl == 1, "CL moments"),
                     "all_event_moments": rank_eval(M.ev_player >= 0, "all moments with a touch event")}
    for t in ["PA", "CR", "SH", "CH", "IT"]:
        met["ranker"][t] = rank_eval(M.ev_type == t, t)

    # ---- detector (OOF, fold-chosen thresholds)
    M["hit"] = ((M.y_cl == 1) & (M.k1_player == M.ev_player)).astype(int)
    M["pred"] = (M.score >= M.thr).astype(int)
    tp = int((M.pred & M.hit).sum())
    npred = int(M.pred.sum())
    prec, rec = tp / max(npred, 1), tp / n_cl
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    tp_m = int((M.pred & M.y_cl).sum())
    prec_m, rec_m = tp_m / max(npred, 1), tp_m / n_cl
    n_uncov = n_cl - int(M.y_cl.sum())
    # accuracy over all moments + uncovered CL events (counted as positives predicted "no")
    correct = ((M.pred == 1) & (M.hit == 1)).sum() + ((M.pred == 0) & (M.y_cl == 0)).sum()
    acc = correct / (len(M) + n_uncov)
    acc_no = ((M.y_cl == 0).sum()) / (len(M) + n_uncov)
    met["detection"] = {
        "hit_definition": "predicted moment matched to a CL event AND top-1 player == clearer",
        "predicted_positive_moments": npred, "true_positives": tp, "precision": prec, "recall": rec, "f1": f1,
        "max_reachable_recall": float(M.hit.sum() / n_cl),
        "moment_only": {"true_positives": tp_m, "precision": prec_m, "recall": rec_m,
                        "f1": 2 * prec_m * rec_m / max(prec_m + rec_m, 1e-12)},
        "accuracy": float(acc), "always_no_accuracy": float(acc_no),
        "precision_at_recall_50": precision_at_recall(M.score.values, M.hit.values, n_cl, 0.5)[0],
        "precision_at_recall_80": precision_at_recall(M.score.values, M.hit.values, n_cl, 0.8)[0],
        "moment_only_precision_at_recall_50": precision_at_recall(M.score.values, M.y_cl.values, n_cl, 0.5)[0],
        "moment_only_precision_at_recall_80": precision_at_recall(M.score.values, M.y_cl.values, n_cl, 0.8)[0],
        "pooled_best_f1_threshold_optimistic": dict(zip(["threshold", "f1"],
                                                        best_threshold(M.score.values, M.hit.values, n_cl))),
    }
    # PR curve points for the report
    s_, p_, r_ = pr_points(M.score.values, M.hit.values, n_cl)
    met["detection"]["pr_curve"] = [{"recall": float(r_[i]), "precision": float(p_[i]), "threshold": float(s_[i])}
                                    for i in np.unique(np.searchsorted(r_, np.linspace(0.05, r_[-1], 25)).clip(0, len(r_) - 1))]
    # clearer accuracy among detected clearance moments
    det_cl = M[(M.pred == 1) & (M.y_cl == 1)]
    met["clearer"] = {"detected_cl_moments": int(len(det_cl)),
                      "top1_accuracy_on_detected": float((det_cl.k1_player == det_cl.ev_player).mean()),
                      "top1_accuracy_all_cl_moments": met["ranker"]["cl_moments"]["clearer_ranker_top1"],
                      "top2_accuracy_all_cl_moments": met["ranker"]["cl_moments"]["clearer_ranker_top2"],
                      "nearest_player_baseline_all_cl_moments": met["ranker"]["cl_moments"]["nearest_top1"]}

    # ---- error analysis
    fp = M[(M.pred == 1) & (M.hit == 0)].copy()
    fp["what"] = np.where(fp.y_cl == 1, "CL, wrong player", fp.ev_type.fillna("nothing (no event matched)"))
    met["false_alarms"] = {k: int(v) for k, v in fp.what.value_counts().items()}
    CLm = CL.merge(M[["gameId", "frame_idx", "pred", "hit", "k1_player"]], on=["gameId", "frame_idx"], how="left")
    why = np.where(CLm.frame_idx < 0, "no candidate (coverage)",
                   np.where(CLm.hit == 0, "ranker picked another player",
                            np.where(CLm.pred == 0, "detector score below threshold", "hit")))
    CLm["result"] = why
    met["cl_events_breakdown"] = {k: int(v) for k, v in CLm.result.value_counts().items()}
    met["recall_by_outcome"] = CLm.assign(h=CLm.result == "hit").groupby("clearanceOutcomeType").h.mean().round(4).to_dict()
    body = CLm.bodyType.where(CLm.bodyType.isin(["HE", "R", "L"]), "other")
    met["recall_by_body"] = CLm.assign(h=CLm.result == "hit", b=body).groupby("b").h.mean().round(4).to_dict()

    # ================================================================ stage 3: outcome
    T = M[M.y_cl == 1].copy()
    Xo = T[["X_" + c for c in DET_F]].values.astype(np.float32)
    yo = T.y_outcome.values
    # out-of-fold outcome for every PREDICTED clearance too (false alarms included), for the demo export
    Xall_det = M[["X_" + c for c in DET_F]].values.astype(np.float32)
    M["pred_out_det"] = None
    M["p_out_det"] = np.nan
    for kind in ["out", "out_bal"]:
        pred = np.empty(len(T), dtype=object)
        for k in range(5):
            a = T.fold.values != k
            om = hgb(kind).fit(Xo[a], yo[a])
            pred[~a] = om.predict(Xo[~a])
            mk = (M.fold.values == k) & (M.pred.values == 1)
            if kind == "out" and mk.any():
                pr = om.predict_proba(Xall_det[mk])
                M.loc[mk, "pred_out_det"] = om.classes_[pr.argmax(1)]
                M.loc[mk, "p_out_det"] = pr.max(1)
        T["pred_" + kind] = pred
    labels = ["P", "O", "B", "S", "other"]
    outc = {}
    for kind in ["out", "out_bal"]:
        p = T["pred_" + kind].values
        cm = confusion_matrix(yo, p, labels=labels)
        acc_all = (p == yo).sum() / n_cl
        outc[kind] = {
            "n_true_clearances_scored": int(len(T)), "accuracy": float((p == yo).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(yo, p)),
            "macro_f1": float(f1_score(yo, p, labels=[l for l in labels if (yo == l).any()], average="macro")),
            "per_class_recall": {l: float(r) for l, r in zip(labels, recall_score(yo, p, labels=labels, average=None, zero_division=0))},
            "class_counts": {l: int((yo == l).sum()) for l in labels},
            "majority_baseline_accuracy": float(pd.Series(yo).value_counts(normalize=True).iloc[0]),
            "accuracy_over_all_2956_uncovered_as_wrong": float(acc_all),
            "accuracy_on_detected_hits": float((p[(T.pred.values == 1) & (T.hit.values == 1)] ==
                                                yo[(T.pred.values == 1) & (T.hit.values == 1)]).mean()),
            "confusion_rows_true_cols_pred": {"labels": labels, "matrix": cm.tolist()},
        }
    met["outcome"] = outc
    M = M.merge(T[["gameId", "frame_idx", "pred_out", "pred_out_bal"]], on=["gameId", "frame_idx"], how="left")

    # ================================================================ final models on all matches + save
    if not SMOKE:
        log("fitting final models on all matches")
        rk_cl_all = fit_ranker(R, M, gids, "cl")
        rk_gen_all = fit_ranker(R, M, gids, "gen")
        rs_all = summaries(R, np.ones(len(R), bool), oof_cl, oof_gen)   # OOF ranker features for detector training
        Xall, _ = moment_matrix(M, rs_all)
        det_all = hgb("det").fit(Xall.values, M.y_cl.values)
        out_all = hgb("out").fit(Xo, yo)
        joblib.dump({"model": rk_cl_all, "features": RANK_CL, "mode": V2_MODE if V2 else "single"}, RES / "clearer_ranker.joblib")
        joblib.dump({"model": rk_gen_all, "features": RANK_ALL, "sample_weights": HARD_W}, RES / "touch_ranker.joblib")
        joblib.dump({"model": det_all, "features": DET_F, "threshold": float(np.median([f["threshold"] for f in fold_info]))},
                    RES / "detector.joblib")
        joblib.dump({"model": out_all, "features": DET_F, "classes": list(out_all.classes_)}, RES / "outcome.joblib")
    ev = pd.read_csv(ROOT / "cache" / "events.csv")
    keep = ["gameId", "fold", "frame_idx", "t", "period", "score", "thr", "pred", "k1_player", "k2_player", "k1_team",
            "rk_p1", "rk_margin", "g_player", "pred_out", "pred_out_bal", "pred_out_det", "p_out_det", "ev_type", "ev_player", "ev_dt", "y_cl", "y_outcome", "hit"]
    out = M[keep].copy()
    out["ev_gameEventId"] = ev.gameEventId.reindex(M.ev_row.where(M.ev_row >= 0)).values
    out.to_csv(RES / "moment_predictions.csv.gz", index=False, float_format="%.4f")
    CLm.to_csv(RES / "cl_events_results.csv", index=False)
    met["runtime_min"] = (time.time() - t0) / 60
    with open(RES / ("metrics_smoke.json" if SMOKE else "metrics.json"), "w") as f:
        json.dump(met, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("done", json.dumps({k: met[k] for k in ["detection", "clearer"]}, default=str)[:1500])


if __name__ == "__main__":
    main()
