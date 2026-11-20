"""Our own rules, to cross-check subtr-actor's detectors.

Ceiling shot: the car rides the ceiling on its wheels for a moment, then
hits the ball after leaving it and before landing on the ground. Carrying
the ball up first still counts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_mechanics.parse import INTERIM_DIR
from rl_mechanics.review import load_replay

CEILING_Z = 1990  # uu: car centre this high = on the ceiling (ceiling is 2044)
UPSIDE_DOWN = 2.5  # rad: |roll| above this = wheels up (roll is pi on the ceiling)
MIN_RIDE = 0.1  # s on the ceiling: shorter is a brush, not a ride
GROUND_Z = 40  # uu: car centre this low = on the ground (17 when resting)
FPS = 30  # frame table rows per second; also the estimate for start_frame
COLUMNS = ["id", "stream", "player", "start_time", "end_time", "start_frame"]


def ceiling_rule(frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Ceiling shots by our rule: start = leaving the ceiling, end = the touch.

    `id` is ceiling_rule:<frame>:<slot>, like the parser's stream:frame:n event ids.
    """
    touches = events[events["stream"] == "touch"]
    rows = []
    for player, slot in zip(players["player"], players["slot"], strict=True):
        p = f"p{slot}_"
        z = frames[p + "position_z"]
        on = (z > CEILING_Z) & (frames[p + "rotation_x"].abs() > UPSIDE_DOWN)
        ride = on.groupby((on != on.shift()).cumsum()).transform("sum")  # frames in each run
        exits = on.shift(fill_value=False) & ~on  # first frame off the ceiling
        long_ride = ride.shift(fill_value=0) >= round(MIN_RIDE * FPS)
        left = frames["time"][exits & long_ride]
        ground = frames["time"][z < GROUND_Z]
        mine = touches[touches["player"] == player]
        for t in left:
            landed = ground[ground > t]
            until = landed.iloc[0] if len(landed) else float("inf")
            hit = mine[(mine["start_time"] >= t) & (mine["start_time"] < until)]
            if len(hit):
                h = hit.iloc[0]
                frame = h["start_frame"] - (h["start_time"] - t) * FPS
                rule_id = f"ceiling_rule:{round(frame)}:{slot}"
                rows.append([rule_id, "ceiling_rule", player, t, h["start_time"], frame])
    out = pd.DataFrame(rows, columns=COLUMNS)
    # bouncing on the ceiling gives several exits before one touch: keep the last
    return out.drop_duplicates(["player", "end_time"], keep="last").reset_index(drop=True)


def unmatched(found: pd.DataFrame, reference: pd.DataFrame, slack: float = 2.0) -> pd.DataFrame:
    """Rows of `found` with no `reference` event by the same player within `slack` seconds."""
    keep = []
    for _, r in found.iterrows():
        same = reference[reference["player"] == r["player"]]
        near = same["start_time"].between(r["start_time"] - slack, r["end_time"] + slack)
        keep.append(not near.any())
    return found.loc[keep].copy()  # .loc keeps the columns when nothing was found


def missed_ceiling_shots(interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Rule hits the ceiling_shot detector did not report, across all parsed replays."""
    parts = []
    for path in sorted(interim.glob("*.events.parquet")):
        replay_id = path.name.removesuffix(".events.parquet")
        frames, players, events = load_replay(replay_id, interim)
        rule = ceiling_rule(frames, players, events)
        miss = unmatched(rule, events[events["stream"] == "ceiling_shot"])
        miss.insert(0, "replay_id", replay_id)
        miss.insert(0, "event_id", replay_id + ":" + miss["id"])
        parts.append(miss)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
