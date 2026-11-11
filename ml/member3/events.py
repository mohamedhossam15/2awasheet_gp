"""Answer key: flatten every possession event of every match into cache/events.csv.

The event file is used ONLY for labels and evaluation, never as a model input.
"""
from pathlib import Path

import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "cache" / "events.csv"


def match_events(gid):
    ev = orjson.loads((DATA / "Event Data" / f"{gid}.json").read_bytes())
    rows = []
    for e in ev:
        ge = e.get("gameEvents") or {}
        pe = e.get("possessionEvents") or {}
        rows.append({
            "gameId": int(e["gameId"]),
            "gameEventId": e.get("gameEventId"),
            "possessionEventId": e.get("possessionEventId"),
            "eventTime": e.get("eventTime"),
            "startTime": e.get("startTime"),
            "period": ge.get("period"),
            "gameEventType": ge.get("gameEventType"),
            "possessionEventType": pe.get("possessionEventType"),
            "playerId": ge.get("playerId"),
            "teamId": ge.get("teamId"),
            "homeTeam": ge.get("homeTeam"),
            "setpieceType": ge.get("setpieceType"),
            "clearerPlayerId": pe.get("clearerPlayerId"),
            "clearanceOutcomeType": pe.get("clearanceOutcomeType"),
            "bodyType": pe.get("bodyType"),
            "ballHeightType": pe.get("ballHeightType"),
        })
    return rows


def build(force=False):
    if OUT.exists() and not force:
        return pd.read_csv(OUT)
    gids = sorted(p.stem for p in (DATA / "Event Data").glob("*.json"))
    df = pd.DataFrame([r for g in gids for r in match_events(g)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    df = build(force=True)
    cl = df[df.possessionEventType == "CL"]
    print(f"{len(df)} possession-event rows in {df.gameId.nunique()} matches; CL events: {len(cl)}")
    print("clearerPlayerId == playerId:", (cl.clearerPlayerId == cl.playerId).mean())
    print(cl.clearanceOutcomeType.value_counts(dropna=False).to_string())
