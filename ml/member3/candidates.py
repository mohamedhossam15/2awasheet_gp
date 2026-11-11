"""Step 1-2: kick/touch candidates from tracking + coverage of the CL events.

A candidate is a moment where the ball's velocity vector changes sharply
(|v_after - v_before| over a short window, a local maximum above a threshold)
paired with a player who is close to the ball at that moment. One row per
(kick moment, nearby player); `rank` 0 is the nearest player (the "kicker").

Inputs: cache/tracking/<gameId>.npz only. The event table is used only in
`coverage()` to score the candidates.
"""
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRK = ROOT / "cache" / "tracking"
FPS = 29.97


@dataclass
class Params:
    ball: str = "raw"        # "raw" (balls) or "smoothed" (ballsSmoothed)
    max_gap: float = 1.5     # interpolate missing-ball gaps up to this many seconds
    smooth: int = 1          # centred moving-average window (frames) on ball position, 1 = none
    win: int = 6             # frames before/after used for v_before / v_after (6 ~ 0.2 s)
    dv_min: float = 4.0      # minimum |v_after - v_before| (m/s) for a kick moment
    nms: int = 6             # local-max half window (frames)
    radius: float = 3.0      # players within this distance (m) of the ball are candidates
    near_win: int = 4        # frames around the peak to take each player's min distance
    use_z: bool = True       # include z velocity in |dv|
    top_k: int = 99          # keep at most this many nearest players per kick moment
    lag: object = 0          # player frames are shifted by +lag vs ball frames; "auto" = estimate per match
    t_from_players: bool = True  # candidate time = player-frame time (t[i+lag]) instead of ball time


def estimate_lag(z, lo=-15, hi=15):
    """Tracking-only estimate of the ball/player clock offset (frames).

    Returns L minimising the median distance between ball(i) and the nearest player(i+L),
    over a sample of frames with a visible raw ball. No event data involved.
    """
    B, pos = z["ball_raw"], z["pos"]
    n = len(B)
    idx = np.arange(abs(lo) + 1, n - hi - 1, 3)
    idx = idx[~np.isnan(B[idx, 0])]

    def score(L):
        P = pos[idx + L]
        d = np.hypot(P[:, :, 0] - B[idx, None, 0], P[:, :, 1] - B[idx, None, 1])
        return np.median(np.nanmin(np.where(np.isnan(d), np.inf, d), axis=1))

    coarse = min(range(lo, hi + 1, 3), key=score)
    return min(range(max(lo, coarse - 2), min(hi, coarse + 2) + 1), key=score)


def load(gid):
    z = dict(np.load(TRK / f"{gid}.npz"))
    # some frames repeat the previous timestamp: keep the first of each
    keep = np.r_[True, np.diff(z["t"]) > 0]
    if not keep.all():
        for k in ("t", "period", "frame", "ball", "ball_raw", "pos"):
            z[k] = z[k][keep]
    return z


def _interp_ball(B, t, period, max_gap):
    B = B.astype(np.float64).copy()
    n = len(t)
    miss = np.isnan(B[:, 0])
    i = 0
    while i < n:
        if not miss[i]:
            i += 1
            continue
        j = i
        while j < n and miss[j]:
            j += 1
        a, b = i - 1, j          # last valid before, first valid after
        if a >= 0 and b < n and period[a] == period[b] and t[b] - t[a] <= max_gap:
            w = (t[i:j] - t[a]) / (t[b] - t[a])
            for k in range(3):
                if not (np.isnan(B[a, k]) or np.isnan(B[b, k])):
                    B[i:j, k] = B[a, k] + w * (B[b, k] - B[a, k])
        i = j
    return B


def _smooth(B, w):
    if w <= 1:
        return B
    k = np.ones(w)
    out = np.empty_like(B)
    for c in range(3):
        x = B[:, c]
        ok = ~np.isnan(x)
        num = np.convolve(np.where(ok, x, 0.0), k, "same")
        den = np.convolve(ok.astype(float), k, "same")
        out[:, c] = np.where(ok, num / np.maximum(den, 1), np.nan)
    return out


def ball_track(z, p: Params):
    B = z["ball_raw"] if p.ball == "raw" else z["ball"]
    B = _interp_ball(B, z["t"], z["period"], p.max_gap)
    return _smooth(B, p.smooth)


def detect(z, p: Params):
    t, per, pos = z["t"], z["period"], z["pos"]
    B = ball_track(z, p)
    n, w = len(t), p.win
    idx = np.arange(w, n - w)
    same_per = (per[idx - w] == per[idx]) & (per[idx + w] == per[idx])
    dims = 3 if p.use_z else 2
    vb = (B[idx, :dims] - B[idx - w, :dims]) / (t[idx] - t[idx - w])[:, None]
    va = (B[idx + w, :dims] - B[idx, :dims]) / (t[idx + w] - t[idx])[:, None]
    if p.use_z:  # z may be missing while x,y exist: fall back to 2D there
        zbad = np.isnan(vb[:, 2]) | np.isnan(va[:, 2])
        vb[zbad, 2] = 0.0
        va[zbad, 2] = 0.0
    dv = np.full(n, np.nan)
    dv[idx] = np.where(same_per, np.linalg.norm(va - vb, axis=1), np.nan)

    # local maxima above threshold
    d = np.nan_to_num(dv, nan=-1.0)
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.pad(d, p.nms, constant_values=-1.0)
    mx = sliding_window_view(pad, 2 * p.nms + 1).max(axis=1)
    peaks = np.where((d >= p.dv_min) & (d == mx))[0]
    # break ties on plateaus: keep first of consecutive equal peaks
    if len(peaks):
        keep = np.r_[True, np.diff(peaks) > p.nms]
        peaks = peaks[keep]

    rows = []
    pl_id, pl_team = z["pl_id"], z["pl_team"]
    nw = p.near_win
    L = estimate_lag(z) if p.lag == "auto" else int(p.lag)
    for i in peaks:
        lo, hi = max(i - nw, 0, -L), min(i + nw + 1, n, n - L)
        if hi <= lo:
            continue
        bx = B[lo:hi, :2]
        P = pos[lo + L:hi + L]
        dd = np.hypot(P[:, :, 0] - bx[:, None, 0], P[:, :, 1] - bx[:, None, 1])
        with np.errstate(all="ignore"):
            dmin = np.nanmin(np.where(np.isnan(dd), np.inf, dd), axis=0)
        near = np.where(dmin <= p.radius)[0]
        if len(near) == 0:
            continue
        near = near[np.argsort(dmin[near])][:p.top_k]
        ti = t[min(max(i + L, 0), n - 1)] if p.t_from_players else t[i]
        for r, j in enumerate(near):
            rows.append((ti, int(per[i]), int(i), r, int(pl_id[j]), int(pl_team[j]),
                         float(dmin[j]), float(dv[i]), float(B[i, 2]) if not np.isnan(B[i, 2]) else np.nan, L))
    return pd.DataFrame(rows, columns=["t", "period", "frame_idx", "rank", "playerId", "team",
                                       "dist", "dv", "ball_z", "lag"])


def coverage(cands_by_game, ev, tol=0.5, max_rank=None):
    """Fraction of CL events with a candidate by the same player within +-tol s."""
    cl = ev[ev.possessionEventType == "CL"]
    hit = []
    for gid, g in cl.groupby("gameId"):
        c = cands_by_game.get(gid)
        if c is None or len(c) == 0:
            hit += [False] * len(g)
            continue
        if max_rank is not None:
            c = c[c["rank"] <= max_rank]
        bypl = {p: np.sort(cc.t.values) for p, cc in c.groupby("playerId")}
        for et, pid in zip(g.eventTime, g.clearerPlayerId):
            ts = bypl.get(int(pid))
            hit.append(ts is not None and np.min(np.abs(ts - et)) <= tol)
    return np.array(hit)


def run(gids, p: Params, ev, verbose=True):
    cands = {}
    for g in gids:
        z = load(g)
        cands[int(g)] = detect(z, p)
        del z
    evg = ev[ev.gameId.isin([int(g) for g in gids])]
    n_cl = int((evg.possessionEventType == "CL").sum())
    res = {"n_cl": n_cl,
           "cov_any": coverage(cands, evg).mean(),
           "cov_nearest": coverage(cands, evg, max_rank=0).mean(),
           "moments_per_match": np.mean([c.frame_idx.nunique() for c in cands.values()]),
           "rows_per_match": np.mean([len(c) for c in cands.values()])}
    if verbose:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, asdict(p))
    return cands, res


# Final rule, tuned on 12 matches for coverage (see README notes in the report).
# Raw ball only: ballsSmoothed is post-processed with the event annotations (leak).
FINAL = Params(ball="raw", max_gap=1.5, smooth=5, win=6, dv_min=2.5, nms=6,
               radius=15.0, near_win=15, use_z=True, top_k=99, lag=0)
CAND_DIR = ROOT / "cache" / "candidates"


def cache_all(gids, p=FINAL, force=False):
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, g in enumerate(gids, 1):
        f = CAND_DIR / f"{g}.csv.gz"
        if f.exists() and not force:
            out[int(g)] = pd.read_csv(f)
            continue
        z = load(g)
        c = detect(z, p)
        del z
        c.insert(0, "gameId", int(g))
        c.to_csv(f, index=False, float_format="%.4f")
        out[int(g)] = c
        print(f"[{k:2d}/{len(gids)}] {g}: {c.frame_idx.nunique()} kick moments, {len(c)} rows", flush=True)
    return out


if __name__ == "__main__":
    ev = pd.read_csv(ROOT / "cache" / "events.csv")
    gids = [a for a in sys.argv[1:] if a.isdigit()]
    if "--all" in sys.argv:
        gids = sorted(p.stem for p in TRK.glob("*.npz"))
    gids = gids or ["10502", "10503"]
    t0 = time.time()
    cands = cache_all(gids, force="--force" in sys.argv)
    evg = ev[ev.gameId.isin(cands)]
    print(f"matches {len(cands)}, CL events {int((evg.possessionEventType == 'CL').sum())}, "
          f"coverage {coverage(cands, evg).mean():.3f}, {time.time() - t0:.0f}s")
