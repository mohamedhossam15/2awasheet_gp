"""Member 3: write the predicted clearances of one match as a PFF-style event file for the replay app.

    python export_events.py --game 3816 --out 3816_member3_clearances.json
        [--run clearance_results/with_smoothed_v2] [--data data]

Every clearance comes from the out-of-fold predictions in <run>/moment_predictions.csv.gz,
so the match was scored by models that never saw it during training. For each predicted
clearance the file holds: the clearer (clearer ranker top-1), the predicted outcome with its
probability, and the detector score. The comparison with PFF ("pffCheck": hit / wrong player /
other event / nothing) is added for display only; it is not a model input.

Load it in apps/web as the events file next to the match's tracking and metadata files and
pick the "Clearances" filter.
"""
import argparse
import bz2
import json
import math
import re
from pathlib import Path

import pandas as pd

from candidates import load

ROOT = Path(__file__).resolve().parent
OUTCOME = {"P": "to a player", "O": "out of play", "B": "blocked", "S": "stoppage", "other": "other"}
TYPES = {"PA": "pass", "CH": "challenge", "RE": "rebound", "SH": "shot", "IT": "first touch", "CR": "cross",
         "TC": "touch", "BC": "ball carry", "CL": "clearance"}


def exact_frame_times(tracking_file, frame_nums):
    """{frameNum: videoTimeMs} read from the tracking file exactly as written (only these two fields)."""
    want = set(int(f) for f in frame_nums)
    rx_t = re.compile(rb'"videoTimeMs":\s*(-?[0-9.eE+-]+)')
    rx_f = re.compile(rb'"frameNum":\s*(-?[0-9]+)')
    opener = bz2.open if str(tracking_file).endswith(".bz2") else open
    out = {}
    with opener(tracking_file, "rb") as fh:
        for ln in fh:
            head = ln[:600]
            mf, mt = rx_f.search(head), rx_t.search(head)
            if mf and mt and int(mf.group(1)) in want:
                out[int(mf.group(1))] = float(mt.group(1))
                if len(out) == len(want):
                    break
    return out


def event_seconds(video_ms):
    """eventTime (s) whose x1000 equals the frame's videoTimeMs exactly in IEEE doubles, as JS computes it.
    The app seeks to the frame at or before eventTime*1000 and shows the event at or before that frame,
    so the two must be equal or the pitch overlay is not drawn."""
    e = video_ms / 1000
    for _ in range(16):
        p = e * 1000
        if p == video_ms:
            return e
        e = math.nextafter(e, math.inf if p < video_ms else -math.inf)
    return e


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=str(ROOT / "clearance_results" / "with_smoothed_v2"))
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--tracking", default=None, help="tracking file (default data/Tracking Data/<game>.jsonl.bz2)")
    a = ap.parse_args(argv)
    data = Path(a.data)

    P = pd.read_csv(Path(a.run) / "moment_predictions.csv.gz")
    P = P[(P.gameId == a.game) & (P.pred == 1)].sort_values("t")
    if "pred_out_det" not in P:
        raise SystemExit("moment_predictions has no pred_out_det column: rerun model.py for this variant")
    # exact frame times: the CSV keeps t rounded, the app needs the frame's videoTimeMs to the last bit
    frame_num = load(str(a.game))["frame"][P.frame_idx.values.astype(int)]
    vt = exact_frame_times(a.tracking or data / "Tracking Data" / f"{a.game}.jsonl.bz2", frame_num)
    P["event_s"] = [event_seconds(vt[int(f)]) if int(f) in vt else float(t) for f, t in zip(frame_num, P.t)]
    meta = json.loads((data / "Metadata" / f"{a.game}.json").read_text(encoding="utf-8"))
    meta = meta[0] if isinstance(meta, list) else meta
    home = meta["homeTeam"]
    away = meta["awayTeam"]
    roster = json.loads((data / "Rosters" / f"{a.game}.json").read_text(encoding="utf-8"))
    name = {int(r["player"]["id"]): r["player"]["nickname"] for r in roster}
    lists = {True: [], False: []}
    for r in roster:
        if r.get("shirtNumber") in (None, ""):
            continue
        lists[str(r["team"]["id"]) == str(home["id"])].append(
            {"playerId": int(r["player"]["id"]), "jerseyNum": int(r["shirtNumber"]),
             "positionGroupType": r.get("positionGroupType")})

    starts = {p: meta.get(f"startPeriod{p}") for p in (1, 2, 3, 4)}
    offset = {1: 0, 2: 45, 3: 90, 4: 105}

    def clock(t, period):
        s = starts.get(period)
        if s is None:
            return "--:--"
        sec = max(0.0, t - float(s))
        return f"{offset.get(period, 0) + int(sec // 60):02d}:{int(sec % 60):02d}"

    out, n = [], {"hit": 0, "wrong player": 0, "other event": 0, "nothing": 0}
    for r in P.itertuples():
        pid = int(r.k1_player)
        is_home = int(r.k1_team) == 0
        team = home if is_home else away
        code = r.pred_out_det if isinstance(r.pred_out_det, str) else "P"
        if r.hit == 1:
            check, kind = "PFF: same clearance ✓", "hit"
        elif r.y_cl == 1:
            check, kind = f"PFF: clearance by {name.get(int(r.ev_player), 'another player')} ✗", "wrong player"
        elif isinstance(r.ev_type, str):
            check, kind = f"PFF: {TYPES.get(r.ev_type, r.ev_type)} ✗", "other event"
        else:
            check, kind = "PFF: no event ✗", "nothing"
        n[kind] += 1
        clk = clock(float(r.t), int(r.period))
        et = float(r.event_s)
        out.append({
            "gameId": a.game, "gameEventId": None, "possessionEventId": None,
            "startTime": et, "endTime": et, "eventTime": et, "duration": 0.0,
            "source": "member3-model",
            "gameEvents": {"gameEventType": "OTB", "period": int(r.period), "startFormattedGameClock": clk,
                           "teamId": int(team["id"]), "teamName": team.get("name"), "homeTeam": is_home,
                           "playerId": pid, "playerName": name.get(pid, f"Player {pid}")},
            "possessionEvents": {
                "possessionEventType": "CL", "formattedGameClock": clk,
                "clearerPlayerId": pid, "clearerPlayerName": name.get(pid, f"Player {pid}"),
                "clearanceOutcomeType": f"{OUTCOME.get(code, code)} {float(r.p_out_det):.0%} · "
                                        f"score {float(r.score):.0%} · {check}",
                "clearanceOutcomeCode": code, "outcomeProbability": round(float(r.p_out_det), 3),
                "detectorScore": round(float(r.score), 3), "detectorThreshold": round(float(r.thr), 3),
                "pffCheck": kind},
            "homePlayers": lists[True], "awayPlayers": lists[False],
        })
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {a.out}: {len(out)} predicted clearances "
          f"({home.get('shortName')} vs {away.get('shortName')}); PFF check: {n}")


if __name__ == "__main__":
    main()
