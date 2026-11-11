"""Parse each tracking .jsonl.bz2 once and cache it as cache/tracking/<gameId>.npz.

Only these frame fields are ever accessed:
    videoTimeMs, frameNum, period,
    homePlayersSmoothed / homePlayers, awayPlayersSmoothed / awayPlayers,
    ballsSmoothed, balls
The embedded game_event / possession_event / *_id fields are never read.

Cached arrays (F frames, P players seen in the match):
    t          float64 (F,)    videoTimeMs / 1000 (same clock as event eventTime)
    period     int8    (F,)
    frame      int32   (F,)
    ball       float32 (F,3)   ballsSmoothed (x,y,z), NaN if missing
    ball_raw   float32 (F,3)   balls[0] (x,y,z), NaN if missing
    pos        float32 (F,P,2) player x,y (smoothed, raw fallback), NaN if absent
    pos_raw    float32 (F,P,2) player x,y from homePlayers / awayPlayers only
    pl_team    int8    (P,)    0 home, 1 away
    pl_jersey  int16   (P,)
    pl_id      int64   (P,)    roster player.id (-1 if jersey not in roster)
    home_team_id, away_team_id, pitch_length, pitch_width

Usage: python cache_tracking.py [gameId ...] [--workers N] [--force]
"""
import bz2
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import orjson

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "cache" / "tracking"


def load_roster_meta(gid):
    md = orjson.loads((DATA / "Metadata" / f"{gid}.json").read_bytes())
    md = md[0] if isinstance(md, list) else md
    home_id, away_id = int(md["homeTeam"]["id"]), int(md["awayTeam"]["id"])
    pitch = (md.get("stadium") or {}).get("pitches") or [{}]
    length = float(pitch[0].get("length") or 105.0)
    width = float(pitch[0].get("width") or 68.0)
    ro = orjson.loads((DATA / "Rosters" / f"{gid}.json").read_bytes())
    jmap = {}
    for r in ro:
        tid = int(r["team"]["id"])
        team = 0 if tid == home_id else 1 if tid == away_id else None
        if team is None or r.get("shirtNumber") in (None, ""):
            continue
        jmap[(team, int(r["shirtNumber"]))] = int(r["player"]["id"])
    return home_id, away_id, length, width, jmap


def _ball(b):
    if not b:
        return (np.nan, np.nan, np.nan)
    z = b.get("z")
    return (b.get("x", np.nan), b.get("y", np.nan), np.nan if z is None else z)


def cache_match(gid, force=False):
    out = OUT / f"{gid}.npz"
    if out.exists() and not force:
        return gid, "skip", 0.0
    t0 = time.time()
    home_id, away_id, length, width, jmap = load_roster_meta(gid)

    ts, per, fr, ball, ball_raw = [], [], [], [], []
    slot = {}            # (team, jersey) -> column
    CH, MAXP = 20000, 80
    new = lambda: np.full((CH, MAXP, 2), np.nan, np.float32)  # noqa: E731
    chunks, chunks_raw, cur, cur_raw, k = [], [], new(), new(), 0

    def put(arr, plist, team, k):
        for p in plist:
            j = p.get("jerseyNum")
            x, y = p.get("x"), p.get("y")
            if j in (None, "") or x is None or y is None:
                continue
            key = (team, int(j))
            c = slot.get(key)
            if c is None:
                c = slot[key] = len(slot)
            arr[k, c, 0] = x
            arr[k, c, 1] = y

    with bz2.open(DATA / "Tracking Data" / f"{gid}.jsonl.bz2", "rb") as fh:
        for line in fh:
            o = orjson.loads(line)
            vt = o.get("videoTimeMs")
            if vt is None or o.get("period") is None:
                continue
            ts.append(vt / 1000.0)
            per.append(o["period"])
            fr.append(o.get("frameNum") or -1)
            ball.append(_ball(o.get("ballsSmoothed")))
            raw = o.get("balls") or []
            ball_raw.append(_ball(raw[0] if raw else None))
            for team, ks, kr in ((0, "homePlayersSmoothed", "homePlayers"),
                                 (1, "awayPlayersSmoothed", "awayPlayers")):
                put(cur, o.get(ks) or o.get(kr) or [], team, k)   # smoothed (raw fallback)
                put(cur_raw, o.get(kr) or [], team, k)            # raw only
            k += 1
            if k == CH:
                chunks.append(cur)
                chunks_raw.append(cur_raw)
                cur, cur_raw, k = new(), new(), 0
    chunks.append(cur[:k])
    chunks_raw.append(cur_raw[:k])

    F, P = len(ts), len(slot)
    pos = np.concatenate(chunks)[:, :P, :]
    pos_raw = np.concatenate(chunks_raw)[:, :P, :]
    del chunks, chunks_raw, cur, cur_raw
    keys = sorted(slot, key=slot.get)
    order = np.argsort([k[0] * 1000 + k[1] for k in keys])  # home first, by jersey
    keys = [keys[i] for i in order]
    pos = pos[:, order, :]
    pos_raw = pos_raw[:, order, :]

    t = np.asarray(ts, dtype=np.float64)
    srt = np.argsort(t, kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        t=t[srt], period=np.asarray(per, np.int8)[srt], frame=np.asarray(fr, np.int32)[srt],
        ball=np.asarray(ball, np.float32)[srt], ball_raw=np.asarray(ball_raw, np.float32)[srt],
        pos=pos[srt], pos_raw=pos_raw[srt],
        pl_team=np.array([k[0] for k in keys], np.int8),
        pl_jersey=np.array([k[1] for k in keys], np.int16),
        pl_id=np.array([jmap.get(k, -1) for k in keys], np.int64),
        home_team_id=home_id, away_team_id=away_id,
        pitch_length=length, pitch_width=width,
    )
    n_unmapped = sum(1 for k in keys if k not in jmap)
    return gid, f"ok F={F} P={P} unmapped_jerseys={n_unmapped}", time.time() - t0


def all_game_ids():
    return sorted(p.name.split(".")[0] for p in (DATA / "Tracking Data").glob("*.jsonl.bz2"))


def main():
    args = sys.argv[1:]
    force = "--force" in args
    workers = 3
    if "--workers" in args:
        workers = int(args[args.index("--workers") + 1])
    gids = [a for a in args if a.isdigit() and (DATA / "Tracking Data" / f"{a}.jsonl.bz2").exists()]
    gids = gids or all_game_ids()
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(cache_match, g, force): g for g in gids}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                gid, msg, dt = f.result()
            except Exception as e:
                gid, msg, dt = futs[f], f"FAILED {type(e).__name__}: {e}", 0.0
            print(f"[{i:2d}/{len(gids)}] {gid}: {msg} ({dt:.0f}s) | total {(time.time()-t0)/60:.1f} min",
                  flush=True)


if __name__ == "__main__":
    main()
