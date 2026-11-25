"""Our own rules, to cross-check subtr-actor's detectors.

Ceiling shot: the car rides the ceiling on its wheels for a moment, then
hits the ball after leaving it and before landing on the ground. Carrying
the ball up first still counts.

Flip reset: the car touches the ball with its wheels while in the air.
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
COLUMNS = ["id", "stream", "player", "start_time", "end_time", "start_frame", "touch"]
# Octane hitbox in the car's frame, from the car's centre: the wheels' footprint
FOOTPRINT_FORWARD = (-45, 73)  # uu
FOOTPRINT_LEFT = 42  # uu
FOOTPRINT_MARGIN = 30  # uu: about one frame of ball movement
BALL_BELOW = 80  # uu: ball centre this far below the car centre (ball radius 92)
SAME_RESET = 0.5  # s: wheel touches closer than this are one reset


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
                rows.append([rule_id, "ceiling_rule", player, t, h["start_time"], frame, h["id"]])
    out = pd.DataFrame(rows, columns=COLUMNS)
    # bouncing on the ceiling gives several exits before one touch: keep the last
    return out.drop_duplicates(["player", "end_time"], keep="last").reset_index(drop=True)


def wheel_touch(touches: pd.DataFrame) -> pd.Series:
    """Touches in the air with the ball under the wheels."""
    lo, hi = FOOTPRINT_FORWARD
    m = FOOTPRINT_MARGIN
    return (
        (touches["surface"] == "air")
        & (touches["ball_up"] < -BALL_BELOW)
        & touches["ball_forward"].between(lo - m, hi + m)
        & (touches["ball_left"].abs() < FOOTPRINT_LEFT + m)
    )


def flip_reset_rule(touches: pd.DataFrame) -> pd.DataFrame:
    """Flip resets by our rule, from the touch table of `rlm touches`."""
    hits = touches[wheel_touch(touches)].sort_values(["replay_id", "player", "time"])
    gap = hits.groupby(["replay_id", "player"])["time"].diff()
    hits = hits[~(gap < SAME_RESET)]
    rule_id = "flip_reset_rule:" + hits["event_id"].str.split("touch:").str[-1]
    return pd.DataFrame(
        {
            "event_id": hits["replay_id"] + ":" + rule_id,
            "replay_id": hits["replay_id"],
            "id": rule_id,
            "stream": "flip_reset_rule",
            "player": hits["player"],
            "start_time": hits["time"],
            "end_time": hits["time"],
            "start_frame": hits["frame"],
        }
    ).reset_index(drop=True)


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


def touch_labels(touches: pd.DataFrame, interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Our rules as one yes/no per touch: ceiling_shot and flip_reset."""
    shots = [
        str(replay_id) + ":" + ceiling_rule(*load_replay(str(replay_id), interim))["touch"]
        for replay_id in touches["replay_id"].unique()
    ]
    ceiling = touches["event_id"].isin(pd.concat(shots)) if shots else False
    return pd.DataFrame({"ceiling_shot": ceiling, "flip_reset": wheel_touch(touches)})
