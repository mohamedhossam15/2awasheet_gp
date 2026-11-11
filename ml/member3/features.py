"""Step 3-4: labels + features per kick moment and per candidate player.

Inputs (model features): cache/tracking/<gid>.npz and cache/candidates/<gid>.csv.gz only.
The event table (cache/events.csv) is used ONLY to attach label columns
(prefixed `y_` / `ev_`), never to compute a feature.

Outputs (cache/features/):
    moments_<gid>.parquet  one row per kick moment
        team-dependent features exist twice, suffix _T0 (home kicker) / _T1 (away kicker);
        the model picks the column of the predicted kicker's team.
    rows_<gid>.parquet     one row per (moment, candidate player) for the clearer ranker
    cl_<gid>.parquet       every CL event of the match with its matched moment (-1 if none)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from candidates import CAND_DIR, FINAL, ball_track, load

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cache" / "features"
TOL = 0.5


# ---------------------------------------------------------------- helpers
def own_goal_x(z):
    """{(team, period): x of the goal that team defends}. Goalkeeper = most extreme mean x."""
    t, per, pos, team = z["t"], z["period"], z["pos"], z["pl_team"]
    half = float(z["pitch_length"]) / 2
    out = {}
    for p in np.unique(per):
        m = per == p
        P = pos[m, :, 0]
        pres = (~np.isnan(P)).mean(0)
        mx = np.nanmean(np.where(np.isnan(P), np.nan, P), axis=0)
        for T in (0, 1):
            ok = np.where((team == T) & (pres > 0.3))[0]
            if len(ok) == 0:
                continue
            gk = ok[np.argmax(np.abs(mx[ok]))]
            out[(T, int(p))] = np.sign(mx[gk]) * half
        # if both teams claim the same side (e.g. shoot-out), fall back to team mean x
        if (0, int(p)) in out and (1, int(p)) in out and out[(0, int(p))] == out[(1, int(p))]:
            for T in (0, 1):
                out[(T, int(p))] = np.sign(np.nanmean(P[:, team == T])) * half
    return out


def period_bounds(per):
    n = len(per)
    start = np.zeros(n, np.int64)
    end = np.zeros(n, np.int64)
    ch = np.r_[0, np.where(np.diff(per) != 0)[0] + 1, n]
    for a, b in zip(ch[:-1], ch[1:]):
        start[a:b] = a
        end[a:b] = b - 1
    return start, end


def player_vel(pos, t, h=3):
    v = np.full_like(pos, np.nan)
    dt = (t[2 * h:] - t[:-2 * h]).astype(np.float32)
    v[h:-h] = (pos[2 * h:] - pos[:-2 * h]) / dt[:, None, None]
    return v


# ---------------------------------------------------------------- labels
def match_events(c, evm):
    """One-to-one matching of events to (moment, player) candidates within +-TOL s.
    Pass 1: CL events. Pass 2: other touch events on moments without a CL."""
    rows_by_pl = {p: g for p, g in c.groupby("playerId")}
    taken_m, lab = set(), {}

    def run(evs):
        pairs = []
        for r in evs.itertuples():
            g = rows_by_pl.get(int(r.playerId))
            if g is None:
                continue
            d = (g.t - r.eventTime).abs()
            g = g[d <= TOL]
            for fi, dt in zip(g.frame_idx, (g.t - r.eventTime)):
                pairs.append((abs(dt), dt, r.Index, int(fi)))
        pairs.sort()
        used_e = set()
        for _, dt, ei, fi in pairs:
            if ei in used_e or fi in taken_m:
                continue
            used_e.add(ei)
            taken_m.add(fi)
            lab[fi] = (ei, dt)
        return used_e

    cl = evm[evm.possessionEventType == "CL"]
    other = evm[(evm.possessionEventType != "CL") & evm.possessionEventType.notna() & evm.playerId.notna()]
    run(cl)
    run(other)
    return lab


# ---------------------------------------------------------------- smoothed-ball features
SNAP = 0.10   # smoothed ball within 10 cm of a player = "sits on" that player


def smoothed_features(z, M, R, I, pst, pen, k0team, pl_team):
    """Features from ballsSmoothed (allowed as a model input from the 'with smoothed' variant on).
    Kick moments still come from the raw ball; these columns are only added, never replace raw ones."""
    t, pos = z["t"], z["pos"]
    Bs = z["ball"].astype(np.float64)
    n = len(t)
    dS = np.hypot(pos[:, :, 0] - Bs[:, None, 0], pos[:, :, 1] - Bs[:, None, 1])
    dS = np.where(np.isnan(dS), np.inf, dS)
    snap = np.argmin(dS, 1)
    snap[dS.min(1) > SNAP] = -1                      # player index the smoothed ball sits on, -1 none
    bnd = np.where(np.diff(snap) != 0)[0] + 1        # frames where the snapped player changes
    sf = np.where(snap >= 0)[0]                      # frames with a snapped player
    smiss = np.isnan(Bs[:, 0])

    # ---- per candidate row
    fi = R.frame_idx.values.astype(np.int64)
    col = {int(p): k for k, p in enumerate(z["pl_id"])}
    j = np.array([col[int(p)] for p in R.playerId])
    lo, hi = pst[fi], pen[fi]

    def atr(k):
        return np.clip(fi + k, lo, hi)

    def sd(k):
        a = atr(k)
        return np.hypot(pos[a, j, 0] - Bs[a, 0], pos[a, j, 1] - Bs[a, 1])

    for k in (-15, -9, -3, 0, 3, 9, 15):
        R[f"s_d{k:+d}"] = sd(k)
    win = np.stack([sd(k) for k in range(-15, 16)], 1)
    R["s_d_min"] = np.nanmin(np.where(np.isnan(win), np.inf, win), 1)
    R.loc[~np.isfinite(R.s_d_min), "s_d_min"] = np.nan
    on = np.stack([snap[atr(k)] == j for k in range(-15, 16)], 1)      # (rows, 31)
    R["s_on_before"] = on[:, :15].mean(1)
    R["s_on_at"] = on[:, 15].astype(float)
    R["s_on_after"] = on[:, 16:].mean(1)
    R["s_on_any"] = on.any(1).astype(float)
    offs = np.arange(-15, 16)
    R["s_last_on"] = np.where(on.any(1), offs[30 - np.argmax(on[:, ::-1], 1)], np.nan)
    R["s_first_on"] = np.where(on.any(1), offs[np.argmax(on, 1)], np.nan)
    R["s_on_prev2s"] = np.mean(np.stack([snap[atr(k)] == j for k in range(-60, 0, 3)], 1), 1)
    R["s_on_next2s"] = np.mean(np.stack([snap[atr(k)] == j for k in range(3, 61, 3)], 1), 1)

    # ---- per moment
    nM = len(I)
    M["s_miss_win"] = np.array([smiss[max(a, i - 15):min(b, i + 15) + 1].mean() for i, a, b in zip(I, pst[I], pen[I])])
    k = np.searchsorted(bnd, I)
    prev_b = np.where(k > 0, bnd[np.clip(k - 1, 0, len(bnd) - 1)], -10 ** 9)
    next_b = np.where(k < len(bnd), bnd[np.clip(k, 0, len(bnd) - 1)], 10 ** 9)
    M["s_bnd_near"] = np.minimum(I - prev_b, next_b - I).clip(max=300)
    M["s_bnd_n"] = np.searchsorted(bnd, I + 16) - np.searchsorted(bnd, I - 15)
    M["s_n_snapped"] = [len(set(snap[max(a, i - 15):min(b, i + 15) + 1]) - {-1}) for i, a, b in zip(I, pst[I], pen[I])]
    # who the smoothed ball sat on before the kick (within 3 s) and next after it (within 5 s)
    kp = np.searchsorted(sf, I - 3) - 1
    pf = np.where(kp >= 0, sf[np.clip(kp, 0, len(sf) - 1)], -1)
    pf_ok = (pf >= 0) & (I - pf <= 90) & (pf >= pst[I])
    kn = np.searchsorted(sf, I + 4)
    nf = np.where(kn < len(sf), sf[np.clip(kn, 0, len(sf) - 1)], -1)
    nf_ok = (nf >= 0) & (nf - I <= 150) & (nf <= pen[I])
    M["s_next_snap_dt"] = np.where(nf_ok, t[np.clip(nf, 0, n - 1)] - t[I], np.nan)
    M["s_next_snap_dist"] = np.where(nf_ok, np.hypot(*(Bs[np.clip(nf, 0, n - 1), :2] - Bs[I, :2]).T), np.nan)
    M["s_prev_snap_dt"] = np.where(pf_ok, t[I] - t[np.clip(pf, 0, n - 1)], np.nan)
    prev_team = np.where(pf_ok, pl_team[snap[np.clip(pf, 0, n - 1)]], -1)
    next_team = np.where(nf_ok, pl_team[snap[np.clip(nf, 0, n - 1)]], -1)
    for T in (0, 1):
        M[f"s_prev_snap_mate_T{T}"] = np.where(pf_ok, (prev_team == T).astype(float), np.nan)
        M[f"s_next_snap_mate_T{T}"] = np.where(nf_ok, (next_team == T).astype(float), np.nan)
    # moment-level summary of the candidates
    g = R.groupby("frame_idx")
    M["s_any_cand_on"] = g.s_on_any.max().reindex(I).values
    M["s_min_cand_d0"] = g["s_d+0"].min().reindex(I).values


# ---------------------------------------------------------------- clearer-ranker v2 features
G = 9.81


def ranker_v2_features(z, R, B, vel, pst, pen):
    """Extra candidate features for the clearer ranker (prefix v2_). B = raw ball track (interpolated)."""
    t, pos = z["t"], z["pos"]
    Bs = z["ball"].astype(np.float64)
    fi = R.frame_idx.values.astype(np.int64)
    col = {int(p): k for k, p in enumerate(z["pl_id"])}
    j = np.array([col[int(p)] for p in R.playerId])
    lo, hi = pst[fi], pen[fi]

    def atr(k):
        return np.clip(fi + k, lo, hi)

    def hyp(a):
        return np.hypot(a[:, 0], a[:, 1])

    pi = pos[fi, j]
    # 1. high ball vs ground ball
    zs = np.stack([B[atr(k), 2] for k in (-15, -12, -9, -6, -3, 0)], 1)
    R["v2_z_pre_max"] = np.nanmax(np.where(np.isnan(zs), -1, zs), 1)
    R["v2_z_m9"] = B[atr(-9), 2]
    R["v2_z_at"] = B[fi, 2]
    R["v2_high"] = (R.v2_z_pre_max.values > 1.5).astype(float)
    # 2. incoming trajectory: predicted contact point, ground landing, head-height point, who gets there first
    a, b = atr(-12), atr(-3)
    vin = (B[b] - B[a]) / np.maximum(t[b] - t[a], 1e-3)[:, None]
    P0 = B[b, :2] + vin[:, :2] * (t[fi] - t[b])[:, None]
    R["v2_d_pred0"] = hyp(pi - P0)
    z0, vz = np.nan_to_num(B[b, 2]), np.nan_to_num(vin[:, 2])
    tau = np.clip((vz + np.sqrt(vz ** 2 + 2 * G * np.maximum(z0, 0))) / G, 0, 3)
    R["v2_d_land"] = hyp(pi - (B[b, :2] + vin[:, :2] * tau[:, None]))
    dh = vz ** 2 + 2 * G * (z0 - 2.0)
    tau_h = (vz + np.sqrt(np.maximum(dh, 0))) / G
    okh = (dh >= 0) & (tau_h >= 0) & (tau_h <= 3)
    R["v2_d_head"] = np.where(okh, hyp(pi - (B[b, :2] + vin[:, :2] * tau_h[:, None])), np.nan)
    pm15 = pos[atr(-15), j]
    R["v2_reach_d"] = hyp(pm15 - B[fi, :2])          # distance to the kick point 0.5 s earlier
    R["v2_reach_pred"] = hyp(pm15 - P0)
    # 3. speed toward the ball and speed drop at the kick
    def d(k, ball):
        a_ = atr(k)
        return hyp(pos[a_, j] - ball[a_, :2])

    def dt(k):
        return np.maximum(t[fi] - t[atr(k)], 1e-3)

    R["v2_app_1s"] = (d(-30, B) - d(0, B)) / dt(-30)
    R["v2_app_05"] = (d(-15, B) - d(0, B)) / dt(-15)
    R["v2_s_app_05"] = (d(-15, Bs) - d(0, Bs)) / dt(-15)

    def sp(k):
        return hyp(vel[atr(k), j])

    R["v2_sp_m15"] = sp(-15)
    R["v2_sp_m3"] = sp(-3)
    R["v2_sp_p9"] = sp(9)
    R["v2_sp_drop"] = sp(-6) - sp(6)
    R["v2_sp_drop_max"] = np.nanmax(np.stack([sp(k) for k in range(-30, -2, 3)], 1), 1) - sp(6)
    a = atr(-6)
    rv = B[a, :2] - pos[a, j]
    R["v2_radial_m6"] = (vel[a, j] * rv).sum(1) / (hyp(rv) + 1e-6)
    # 4. order of the candidates along the incoming ball's path
    o = B[atr(-15), :2]
    vh = B[fi, :2] - o
    L = hyp(vh) + 1e-6
    u = vh / L[:, None]
    rel = pi - o
    along = (rel * u).sum(1)
    perp = np.abs(rel[:, 0] * u[:, 1] - rel[:, 1] * u[:, 0])
    R["v2_along"] = along
    R["v2_along_rel"] = along - L
    R["v2_perp"] = perp
    key = pd.Series(np.where((perp < 3) & (along > -1), along, np.inf), index=R.index)
    order = key.groupby(R.frame_idx).rank(method="first")
    R["v2_path_order"] = np.where(np.isfinite(key), order, np.nan)
    R["v2_first_on_path"] = (R.v2_path_order == 1).astype(float)
    # 5. within-moment and within-team ranks / gaps (to separate teammates)
    gm = R.groupby("frame_idx")
    gt = R.groupby(["frame_idx", "team"])
    for c in ["dist", "s_d+0", "s_d_min", "v2_d_pred0", "v2_d_land", "v2_reach_d", "v2_perp"]:
        R[f"v2_{c}_rk"] = gm[c].rank(method="min")
        R[f"v2_{c}_trk"] = gt[c].rank(method="min")
        R[f"v2_{c}_tgap"] = R[c] - gt[c].transform("min")
    for c in ["v2_app_1s", "s_on_any", "s_on_before"]:
        R[f"{c}_trk"] = gt[c].rank(method="min", ascending=False)
    R["v2_n_team"] = gt.dist.transform("size")


# ---------------------------------------------------------------- features
def build_match(gid, evm):
    z = load(gid)
    c = pd.read_csv(CAND_DIR / f"{gid}.csv.gz")
    t, per, pos = z["t"], z["period"], z["pos"]
    n = len(t)
    B = ball_track(z, FINAL)
    L, W = float(z["pitch_length"]), float(z["pitch_width"])
    gx = own_goal_x(z)
    pst, pen = period_bounds(per)
    pl_id, pl_team = z["pl_id"], z["pl_team"]
    col = {int(p): k for k, p in enumerate(pl_id)}
    vel = player_vel(pos, t)

    # nearest player to the ball in every frame (for possession features)
    dall = np.hypot(pos[:, :, 0] - B[:, None, 0], pos[:, :, 1] - B[:, None, 1])
    dall = np.where(np.isnan(dall), np.inf, dall)
    nearest = np.argmin(dall, axis=1)
    nearest[~np.isfinite(dall.min(1))] = -1

    m = c[c["rank"] == 0].sort_values("frame_idx").reset_index(drop=True)
    I = m.frame_idx.values.astype(np.int64)
    k0team = m.team.values
    nM = len(I)

    def at(k):  # frame index i+k clipped to the moment's period
        return np.clip(I + k, pst[I], pen[I])

    def dt_(a, b):
        return np.maximum(t[b] - t[a], 1e-3)

    F = {"gameId": np.full(nM, int(gid)), "frame_idx": I, "t": t[I], "period": per[I],
         "t_in_period": t[I] - t[pst[I]], "dv": m.dv.values, "ball_x": B[I, 0], "ball_y": B[I, 1],
         "ball_absy": np.abs(B[I, 1]), "ball_z": B[I, 2], "k0_dist": m.dist.values}
    # ball kinematics
    for k, nm in ((-6, "in"), (6, "out02"), (15, "out05"), (30, "out1")):
        a, b = (at(k), I) if k < 0 else (I, at(k))
        F[f"spd_{nm}"] = np.hypot(*(B[b, :2] - B[a, :2]).T) / dt_(a, b)
    F["vz_out"] = (B[at(6), 2] - B[I, 2]) / dt_(I, at(6))
    vin = B[I, :2] - B[at(-6), :2]
    vout = B[at(6), :2] - B[I, :2]
    cosang = (vin * vout).sum(1) / (np.linalg.norm(vin, axis=1) * np.linalg.norm(vout, axis=1) + 1e-6)
    F["turn_cos"] = cosang
    for k, nm in ((30, "1"), (60, "2")):
        F[f"travel_{nm}"] = np.hypot(*(B[at(k), :2] - B[I, :2]).T)
    zw = np.stack([B[at(k), 2] for k in range(0, 61, 3)], 1)
    F["zmax_1"] = np.nanmax(zw[:, :11], 1)
    F["zmax_2"] = np.nanmax(zw, 1)
    raw_miss = np.isnan(z["ball_raw"][:, 0])
    F["miss_after3"] = np.array([raw_miss[i:min(e, i + 90) + 1].mean() for i, e in zip(I, pen[I])])
    F["miss_before1"] = np.array([raw_miss[max(s, i - 30):i + 1].mean() for i, s in zip(I, pst[I])])

    # ball out of play within 3 s
    out_t = np.full(nM, np.nan)
    out_x = np.full(nM, np.nan)     # x where it left (for goal-line side)
    out_goalline = np.zeros(nM)
    for q, i in enumerate(I):
        e = min(pen[i], i + 90)
        seg = B[i + 1:e + 1, :2]
        ox = np.abs(seg[:, 0]) > L / 2 + 0.3
        oy = np.abs(seg[:, 1]) > W / 2 + 0.3
        hit = np.where(ox | oy)[0]
        if len(hit):
            h = hit[0]
            out_t[q] = t[i + 1 + h] - t[i]
            out_x[q] = seg[h, 0]
            out_goalline[q] = float(ox[h])
    F["out_3s"] = (~np.isnan(out_t)).astype(float)
    F["out_t"] = out_t
    F["out_goalline"] = out_goalline

    # previous / next kick moments
    nxt = np.r_[np.arange(1, nM), nM - 1]
    prv = np.r_[0, np.arange(0, nM - 1)]
    F["dt_next"] = np.where(nxt != np.arange(nM), t[I[nxt]] - t[I], np.nan)
    F["dt_prev"] = np.where(prv != np.arange(nM), t[I] - t[I[prv]], np.nan)
    F["next_dist"] = np.hypot(*(B[I[nxt], :2] - B[I, :2]).T)
    F["next_dv"] = m.dv.values[nxt]
    F["next_z"] = B[I[nxt], 2]
    F["prev_dist"] = np.hypot(*(B[I[prv], :2] - B[I, :2]).T)
    cnt = c.groupby("frame_idx").agg(n3=("dist", lambda d: (d <= 3).sum()), n5=("dist", lambda d: (d <= 5).sum()),
                                     n15=("dist", "size"))
    F["n_within3"] = cnt.n3.reindex(I).values
    F["n_within5"] = cnt.n5.reindex(I).values
    F["n_cands"] = cnt.n15.reindex(I).values

    # team-relative features, once per possible kicker team
    pos_i = pos[I]                                       # (nM, P, 2)
    dball = np.hypot(pos_i[:, :, 0] - B[I, None, 0], pos_i[:, :, 1] - B[I, None, 1])
    d_m6 = np.hypot(pos[at(-6), :, 0] - B[I, None, 0], pos[at(-6), :, 1] - B[I, None, 1])
    land = {k: (at(k), np.hypot(pos[at(k), :, 0] - B[at(k), None, 0], pos[at(k), :, 1] - B[at(k), None, 1]))
            for k in (30, 60)}
    perI = per[I]
    for T in (0, 1):
        g = np.array([gx.get((T, int(p)), np.nan) for p in perI])
        s = -np.sign(g)                                   # attacking direction of team T
        sfx = f"_T{T}"
        F["own_line_dist" + sfx] = np.abs(B[I, 0] - g)
        F["own_goal_dist" + sfx] = np.hypot(B[I, 0] - g, B[I, 1])
        F["own_goal_angle" + sfx] = np.degrees(np.arctan2(np.abs(B[I, 1]), np.abs(B[I, 0] - g)))
        F["in_own_box" + sfx] = ((np.abs(B[I, 0] - g) < 16.5) & (np.abs(B[I, 1]) < 20.16)).astype(float)
        for k, nm in ((15, "05"), (30, "1"), (60, "2")):
            F[f"fwd_{nm}" + sfx] = s * (B[at(k), 0] - B[I, 0])
        vo = B[at(15), :2] - B[I, :2]
        F["out_angle" + sfx] = np.degrees(np.arctan2(np.abs(vo[:, 1]), s * vo[:, 0]))
        F["in_fwd" + sfx] = s * (B[I, 0] - B[at(-15), 0])     # incoming ball direction (neg = coming at own goal)
        opp = (pl_team != T)
        mate = ~opp
        dO = np.where(opp[None, :], dball, np.nan)
        dM = np.where(mate[None, :], dball, np.nan)
        for r in (2, 3, 5):
            F[f"opp_within{r}" + sfx] = (dO <= r).sum(1)
        F["mate_within5" + sfx] = (dM <= 5).sum(1)
        with np.errstate(all="ignore"):
            jo = np.nanargmin(np.where(np.isnan(dO), np.inf, dO), 1)
        F["opp_nearest" + sfx] = dO[np.arange(nM), jo]
        F["opp_closing" + sfx] = (d_m6[np.arange(nM), jo] - dO[np.arange(nM), jo]) / dt_(at(-6), I)
        for k, (ia, dd) in land.items():
            dd = np.where(np.isnan(dd), np.inf, dd)
            jn = np.argmin(dd, 1)
            ok = np.isfinite(dd.min(1)) & ~np.isnan(B[ia, 0])
            F[f"land{k}_mate" + sfx] = np.where(ok, (pl_team[jn] == T).astype(float), np.nan)
            if k == 60:
                F["land60_mate_minus_opp5" + sfx] = np.where(
                    ok, ((dd <= 5) & mate[None, :]).sum(1) - ((dd <= 5) & opp[None, :]).sum(1), np.nan)
        F["next_k0_mate" + sfx] = np.where(nxt != np.arange(nM), (k0team[nxt] == T).astype(float), np.nan)
        F["prev_k0_mate" + sfx] = np.where(prv != np.arange(nM), (k0team[prv] == T).astype(float), np.nan)
        F["out_own_goalline" + sfx] = (out_goalline == 1) & (np.sign(out_x) == np.sign(g))
        F["out_opp_goalline" + sfx] = (out_goalline == 1) & (np.sign(out_x) == -np.sign(g))
        F["out_own_goalline" + sfx] = F["out_own_goalline" + sfx].astype(float)
        F["out_opp_goalline" + sfx] = F["out_opp_goalline" + sfx].astype(float)
    M = pd.DataFrame(F)

    # ------------------------------------------------ ranker rows
    R = c[["frame_idx", "rank", "playerId", "team", "dist", "dv", "ball_z"]].copy()
    fi = R.frame_idx.values.astype(np.int64)
    j = np.array([col[int(p)] for p in R.playerId])
    lo, hi = pst[fi], pen[fi]

    def atr(k):
        return np.clip(fi + k, lo, hi)

    def dpl(k):
        a = atr(k)
        return np.hypot(pos[a, j, 0] - B[a, 0], pos[a, j, 1] - B[a, 1])

    for k in (-15, -9, -3, 0, 3, 9, 15):
        R[f"d{k:+d}"] = dpl(k)
    prevd = np.stack([dpl(k) for k in range(-30, 0, 3)], 1)
    R["d_prev1_mean"] = np.nanmean(prevd, 1)
    R["d_prev1_min"] = np.nanmin(prevd, 1)
    dwin = np.stack([dpl(k) for k in range(-15, 16)], 1)
    R["argmin_off"] = np.nanargmin(np.where(np.isnan(dwin), np.inf, dwin), 1) - 15
    R["near_share_prev1"] = np.mean(np.stack([nearest[atr(k)] == j for k in range(-30, 0)], 1), 1)
    R["near_share_next05"] = np.mean(np.stack([nearest[atr(k)] == j for k in range(0, 16)], 1), 1)
    v = vel[fi, j]
    R["pl_speed"] = np.hypot(v[:, 0], v[:, 1])
    R["approach"] = (R["d-9"] - R["d+0"]) / np.maximum(t[fi] - t[atr(-9)], 1e-3)
    bo = B[atr(6), :2] - B[fi, :2]
    bin_ = B[fi, :2] - B[atr(-6), :2]
    pb = B[fi, :2] - pos[fi, j]
    nb = np.linalg.norm(bo, axis=1) + 1e-6
    R["cos_vel_ballout"] = (v * bo).sum(1) / ((np.linalg.norm(v, axis=1) + 1e-6) * nb)
    R["cos_away"] = (bo * pb).sum(1) / (nb * (np.linalg.norm(pb, axis=1) + 1e-6))
    R["cos_vel_ballin"] = (v * -bin_).sum(1) / ((np.linalg.norm(v, axis=1) + 1e-6) * (np.linalg.norm(bin_, axis=1) + 1e-6))
    g = np.array([gx.get((int(T), int(p)), np.nan) for T, p in zip(R.team, per[fi])])
    R["pl_own_goal_dist"] = np.hypot(pos[fi, j, 0] - g, pos[fi, j, 1])
    R["pl_goal_side"] = np.abs(pos[fi, j, 0] - g) - np.abs(B[fi, 0] - g)   # <0: player between ball and own goal
    grp = R.groupby("frame_idx").dist
    R["gap_to_min"] = R.dist - grp.transform("min")
    R["n_rows"] = grp.transform("size")
    R["same_team_as_k0"] = (R.team.values == pd.Series(k0team, index=I).reindex(fi).values).astype(int)
    R.insert(0, "gameId", int(gid))

    # ------------------------------------------------ smoothed-ball features (prefix s_)
    smoothed_features(z, M, R, I, pst, pen, k0team, pl_team)
    ranker_v2_features(z, R, B, vel, pst, pen)

    # ------------------------------------------------ labels (answer key only)
    lab = match_events(c, evm)
    ev_idx = np.array([lab[f][0] if f in lab else -1 for f in I])
    M["ev_row"] = ev_idx
    M["ev_dt"] = [lab[f][1] if f in lab else np.nan for f in I]
    evl = evm.reindex(ev_idx[ev_idx >= 0])
    M["ev_type"] = None
    M["ev_player"] = -1
    M.loc[ev_idx >= 0, "ev_type"] = evl.possessionEventType.values
    M.loc[ev_idx >= 0, "ev_player"] = evl.playerId.values.astype(np.int64)
    M["y_cl"] = (M.ev_type == "CL").astype(int)
    M["y_outcome"] = None
    M.loc[M.y_cl == 1, "y_outcome"] = evm.loc[M.loc[M.y_cl == 1, "ev_row"], "clearanceOutcomeType"].values
    M["ev_gameEventType_set"] = None
    toucher = pd.Series(M.ev_player.values, index=I)
    R["y_toucher"] = (R.playerId.values == toucher.reindex(fi).values).astype(int)
    R["moment_has_event"] = (toucher.reindex(fi).values >= 0).astype(int)
    R["moment_is_cl"] = pd.Series(M.y_cl.values, index=I).reindex(fi).values

    cl = evm[evm.possessionEventType == "CL"][["gameId", "eventTime", "clearerPlayerId", "clearanceOutcomeType", "bodyType"]].copy()
    m_of = {e: f for f, (e, _) in lab.items()}
    cl["frame_idx"] = [m_of.get(e, -1) for e in cl.index]
    cl["ev_row"] = cl.index
    return M, R, cl


def run_one(gid):
    t0 = time.time()
    ev = pd.read_csv(ROOT / "cache" / "events.csv")
    evm = ev[ev.gameId == int(gid)]
    M, R, cl = build_match(gid, evm)
    OUT.mkdir(parents=True, exist_ok=True)
    M.to_parquet(OUT / f"moments_{gid}.parquet")
    R.to_parquet(OUT / f"rows_{gid}.parquet")
    cl.to_parquet(OUT / f"cl_{gid}.parquet")
    return gid, len(M), len(R), int(M.y_cl.sum()), len(cl), time.time() - t0


if __name__ == "__main__":
    args = sys.argv[1:]
    workers = 2
    if "--workers" in args:
        k = args.index("--workers")
        workers = int(args[k + 1])
        del args[k:k + 2]
    gids = [a for a in args if a.isdigit()]
    if "--all" in args:
        gids = sorted(p.name.split(".")[0] for p in CAND_DIR.glob("*.csv.gz"))
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_one, g) for g in gids]
        for k, f in enumerate(as_completed(futs), 1):
            g, nm, nr, ncl_m, ncl, dt = f.result()
            print(f"[{k:2d}/{len(gids)}] {g}: {nm} moments, {nr} rows, CL matched {ncl_m}/{ncl} ({dt:.0f}s)"
                  f" | {(time.time() - t0) / 60:.1f} min", flush=True)
