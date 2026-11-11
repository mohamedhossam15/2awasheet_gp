"""Clearer ranker v2: extra feature groups + optional high/ground split + optional team-first.

Feature groups (columns built by features.ranker_v2_features):
    high      ball height before / at the kick
    landing   predicted contact / landing / head-height point of the incoming ball, who gets there first
    speed     speed toward the ball in the last 1 s, speed drop at the kick
    path      order of the candidates along the incoming ball's path
    team_rk   within-moment and within-team ranks / gaps of distance features (to separate teammates)

Modes:
    single      one ranker on all clearance moments
    split_high  separate rankers for high-ball and ground-ball moments
    team_hard   team model picks the clearing team, a within-team ranker picks the player
    team_soft   score = P(team) * P(player | team)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

KEY = ["gameId", "frame_idx"]
GROUPS = {
    "high": ["v2_z_pre_max", "v2_z_m9", "v2_z_at", "v2_high"],
    "landing": ["v2_d_pred0", "v2_d_land", "v2_d_head", "v2_reach_d", "v2_reach_pred"]
               + [f"v2_{c}_{s}" for c in ["v2_d_pred0", "v2_d_land", "v2_reach_d"] for s in ("rk", "trk", "tgap")],
    "speed": ["v2_app_1s", "v2_app_05", "v2_s_app_05", "v2_sp_m15", "v2_sp_m3", "v2_sp_p9", "v2_sp_drop",
              "v2_sp_drop_max", "v2_radial_m6", "v2_app_1s_trk"],
    "path": ["v2_along", "v2_along_rel", "v2_perp", "v2_path_order", "v2_first_on_path"]
            + [f"v2_v2_perp_{s}" for s in ("rk", "trk", "tgap")],
    "team_rk": [f"v2_{c}_{s}" for c in ["dist", "s_d+0", "s_d_min"] for s in ("rk", "trk", "tgap")]
               + ["s_on_any_trk", "s_on_before_trk", "v2_n_team"],
}
ALL_V2 = [c for g in GROUPS.values() for c in g]

# team model: per (moment, team) aggregates of the candidates + team-relative moment features
TEAM_AGG = {"dist": "min", "s_d+0": "min", "s_d_min": "min", "s_on_any": "max", "s_on_before": "max",
            "s_on_after": "max", "v2_d_pred0": "min", "v2_d_land": "min", "v2_reach_d": "min", "v2_app_1s": "max",
            "v2_sp_drop": "max", "v2_first_on_path": "max", "near_share_prev1": "max", "pl_goal_side": "min"}
TEAM_M = ["own_line_dist", "in_own_box", "fwd_1", "in_fwd", "out_angle", "prev_k0_mate", "s_prev_snap_mate",
          "s_next_snap_mate", "opp_within3", "mate_within5", "land60_mate"]
M_COLS = KEY + [f"{c}_T{T}" for c in TEAM_M for T in (0, 1)] + ["ball_z", "dv", "zmax_1"]


class _Fit:
    """HGB that ignores columns constant (or all-NaN) in its training subset (sklearn binning fails on them)."""

    def __init__(self, X, y):
        Xn = np.where(np.isnan(X), np.inf, X)
        self.keep = np.where(np.nanmax(X, 0) != np.nanmin(X, 0))[0] if len(X) else np.arange(X.shape[1])
        self.keep = self.keep[np.isfinite(Xn[:, self.keep]).any(0)]
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                                min_samples_leaf=20, l2_regularization=1.0, random_state=0)
        self.m.fit(X[:, self.keep], y)

    def predict_proba(self, X):
        return self.m.predict_proba(X[:, self.keep])


def hgb():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def team_table(R, M):
    """One row per (moment, team present among the candidates)."""
    g = R.groupby(KEY + ["team"])
    T = g.agg(**{f"t_{c}": (c, f) for c, f in TEAM_AGG.items()})
    T["t_n"] = g.size()
    T["y"] = g.y_toucher.max() if "y_toucher" in R else 0
    T = T.reset_index()
    k0 = R[R["rank"] == 0].set_index(KEY).team
    k0 = k0[~k0.index.duplicated()]
    mi = M.set_index(KEY).reindex(pd.MultiIndex.from_frame(T[KEY]))
    for c in TEAM_M:
        T["t_" + c] = np.where(T.team.values == 1, mi[c + "_T1"].values, mi[c + "_T0"].values)
    for c in ["ball_z", "dv", "zmax_1"]:
        T["m_" + c] = mi[c].values
    T["t_is_k0"] = (T.team.values == k0.reindex(pd.MultiIndex.from_frame(T[KEY])).values).astype(float)
    return T


def team_feats(T):
    return [c for c in T.columns if c.startswith(("t_", "m_"))]


class ClearerRanker:
    def __init__(self, feats, mode="single"):
        self.feats, self.mode = list(feats), mode

    def fit(self, R, M):
        """R: candidate rows of clearance moments (label y_toucher); M: moment table."""
        X, y = R[self.feats].values, R.y_toucher.values
        if self.mode == "single":
            self.m = hgb().fit(X, y)
        elif self.mode == "split_high":
            h = R.v2_high.values == 1
            self.m_hi = _Fit(X[h], y[h])
            self.m_lo = _Fit(X[~h], y[~h])
        else:
            T = team_table(R, M)
            self.tf = team_feats(T)
            self.m_team = hgb().fit(T[self.tf].values, T.y.values)
            true_team = R.groupby(KEY).apply(lambda d: d.team[d.y_toucher == 1].iloc[0] if d.y_toucher.any() else -1,
                                             include_groups=False)
            tt = true_team.reindex(pd.MultiIndex.from_frame(R[KEY])).values
            w = R.team.values == tt
            self.m_in = _Fit(X[w], y[w])
        return self

    def score(self, R, M):
        X = R[self.feats].values
        if self.mode == "single":
            return self.m.predict_proba(X)[:, 1]
        if self.mode == "split_high":
            s = np.empty(len(R))
            h = R.v2_high.values == 1
            if h.any():
                s[h] = self.m_hi.predict_proba(X[h])[:, 1]
            if (~h).any():
                s[~h] = self.m_lo.predict_proba(X[~h])[:, 1]
            return s
        T = team_table(R, M)
        T["p_team"] = self.m_team.predict_proba(T[self.tf].values)[:, 1]
        T["p_team"] = T.p_team / T.groupby(KEY).p_team.transform("sum")
        T["best"] = (T.p_team == T.groupby(KEY).p_team.transform("max")).astype(float)
        key = pd.MultiIndex.from_frame(R[KEY + ["team"]])
        Ti = T.set_index(KEY + ["team"])
        pin = pd.Series(self.m_in.predict_proba(X)[:, 1], index=R.index)
        pin = pin / pin.groupby([R.gameId, R.frame_idx, R.team]).transform("sum")
        if self.mode == "team_soft":
            return Ti.p_team.reindex(key).values * pin.values
        return Ti.best.reindex(key).values * 10 + pin.values   # team_hard
