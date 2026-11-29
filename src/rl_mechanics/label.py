"""Our own rules for each mechanic. They are the label source: in the human
reviews they beat subtr-actor's detectors.

Ceiling shot: the car rides the ceiling on its wheels for at least MIN_RIDE,
then hits the ball after leaving it and before landing on the ground. Every
touch on the way down counts. Carrying the ball up first still counts; a brief
touch of the ceiling without a ride does not.

Flip reset: the car touches the ball with all four wheels while in the air.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_mechanics.arena import (
    FOOTPRINT_FORWARD,
    FOOTPRINT_LEFT,
    FPS,
    car_column,
    on_ceiling,
    on_ground,
)
from rl_mechanics.parse import INTERIM_DIR, load_replay, parsed_replays

MIN_RIDE = 0.1  # s on the ceiling: shorter is a brush, not a ride
FOOTPRINT_MARGIN = 30  # uu: about one frame of ball movement
BALL_BELOW = 80  # uu: ball centre this far below the car centre (ball radius 92)
SAME_RESET = 0.5  # s: wheel touches closer than this are one reset
COLUMNS = ["id", "stream", "player", "start_time", "end_time", "start_frame", "touch"]


def ceiling_rule(frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Ceiling shots in one replay, one per touch on the way down: start = leaving
    the ceiling, end = the touch.

    `id` is ceiling_rule:<frame>:<slot> for the first touch after leaving (like the
    parser's stream:frame:n event ids), with :2, :3... for later ones; `touch` is
    the id of the touch event.
    """
    touches = events[events["stream"] == "touch"]
    shots = []
    for player, slot in zip(players["player"], players["slot"], strict=True):
        own_touches = touches[touches["player"] == player]
        landings = landing_times(frames, slot)
        for left in ceiling_exits(frames, slot):
            on_the_way_down = touches_between(own_touches, left, next_after(landings, left))
            for nth, (_, touch) in enumerate(on_the_way_down.iterrows(), start=1):
                shots.append(ceiling_shot(player, slot, left, touch, nth))
    return keep_last_exit_per_touch(pd.DataFrame(shots, columns=COLUMNS))


def ceiling_exits(frames: pd.DataFrame, slot: int) -> pd.Series:
    """Times the car leaves the ceiling after riding it for at least MIN_RIDE."""
    riding = on_ceiling(
        frames[car_column(slot, "position_z")], frames[car_column(slot, "rotation_x")]
    )
    first_frame_off = riding.shift(fill_value=False) & ~riding
    after_long_ride = ride_length(riding).shift(fill_value=0) >= round(MIN_RIDE * FPS)
    return frames["time"][first_frame_off & after_long_ride]


def ride_length(riding: pd.Series) -> pd.Series:
    """For each frame, the length in frames of the run of equal values it is in."""
    run = (riding != riding.shift()).cumsum()
    return riding.groupby(run).transform("sum")


def landing_times(frames: pd.DataFrame, slot: int) -> pd.Series:
    return frames["time"][on_ground(frames[car_column(slot, "position_z")])]


def next_after(times: pd.Series, t: float) -> float:
    later = times[times > t]
    return later.iloc[0] if len(later) else float("inf")


def touches_between(touches: pd.DataFrame, start: float, end: float) -> pd.DataFrame:
    return touches[touches["start_time"].between(start, end, inclusive="left")]


def ceiling_shot(player: str, slot: int, left: float, touch: pd.Series, nth: int = 1) -> dict:
    """One touch on the way down; `nth` counts the touches since leaving the ceiling."""
    frame = touch["start_frame"] - (touch["start_time"] - left) * FPS
    later = f":{nth}" if nth > 1 else ""
    return {
        "id": f"ceiling_rule:{round(frame)}:{slot}{later}",
        "stream": "ceiling_rule",
        "player": player,
        "start_time": left,
        "end_time": touch["start_time"],
        "start_frame": frame,
        "touch": touch["id"],
    }


def keep_last_exit_per_touch(shots: pd.DataFrame) -> pd.DataFrame:
    """Bouncing on the ceiling gives several exits before one touch: keep the last."""
    return shots.drop_duplicates(["player", "end_time"], keep="last").reset_index(drop=True)


def wheel_touch(touches: pd.DataFrame) -> pd.Series:
    """Touches in the air with the ball under the wheels."""
    back, front = FOOTPRINT_FORWARD
    return (
        (touches["surface"] == "air")
        & (touches["ball_up"] < -BALL_BELOW)
        & touches["ball_forward"].between(back - FOOTPRINT_MARGIN, front + FOOTPRINT_MARGIN)
        & (touches["ball_left"].abs() < FOOTPRINT_LEFT + FOOTPRINT_MARGIN)
    )


def flip_reset_hits(touches: pd.DataFrame) -> pd.DataFrame:
    """The wheel touches that are our rule's flip resets, one per contact."""
    return first_touch_per_contact(touches[wheel_touch(touches)])


def flip_reset_rule(touches: pd.DataFrame) -> pd.DataFrame:
    """Flip resets across the touch table of `rlm touches`, one per contact."""
    hits = flip_reset_hits(touches)
    rule_id = "flip_reset_rule:" + frame_and_number(hits["event_id"])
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


def first_touch_per_contact(hits: pd.DataFrame) -> pd.DataFrame:
    """Drop touches that follow the same player's previous one within SAME_RESET."""
    hits = hits.sort_values(["replay_id", "player", "time"])
    gap = hits.groupby(["replay_id", "player"])["time"].diff()
    return hits[~(gap < SAME_RESET)]


def frame_and_number(touch_event_ids: pd.Series) -> pd.Series:
    """'<replay>:touch:<frame>:<n>' -> '<frame>:<n>'."""
    return touch_event_ids.str.split("touch:").str[-1]


def unmatched(found: pd.DataFrame, reference: pd.DataFrame, slack: float = 2.0) -> pd.DataFrame:
    """Rows of `found` with no `reference` event by the same player within `slack` seconds."""
    keep = []
    for _, event in found.iterrows():
        same_player = reference[reference["player"] == event["player"]]
        near = same_player["start_time"].between(
            event["start_time"] - slack, event["end_time"] + slack
        )
        keep.append(not near.any())
    return found.loc[keep].copy()  # .loc keeps the columns when nothing was found


def missed_ceiling_shots(interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Rule hits the ceiling_shot detector did not report, across all parsed replays."""
    parts = []
    for replay_id in parsed_replays(interim):
        frames, players, events = load_replay(replay_id, interim)
        shots = ceiling_rule(frames, players, events)
        missed = unmatched(shots, events[events["stream"] == "ceiling_shot"])
        missed.insert(0, "replay_id", replay_id)
        missed.insert(0, "event_id", replay_id + ":" + missed["id"])
        parts.append(missed)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)


def touch_labels(touches: pd.DataFrame, interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Our rules as one yes/no per touch: ceiling_shot and flip_reset.

    A flip reset is one contact, so a touch in the same contact as an earlier hit
    is not a reset of its own; the labels count the same events the rule does.
    """
    shots = ceiling_shot_touches(touches["replay_id"].unique(), interim)
    resets = set(flip_reset_hits(touches)["event_id"])
    return pd.DataFrame(
        {
            "ceiling_shot": touches["event_id"].isin(shots),
            "flip_reset": touches["event_id"].isin(resets),
        }
    )


def ceiling_shot_touches(replay_ids, interim: Path = INTERIM_DIR) -> list[str]:
    """Event ids of the touches that are ceiling shots by our rule."""
    return [
        replay_id + ":" + touch
        for replay_id in replay_ids
        for touch in ceiling_rule(*load_replay(replay_id, interim))["touch"]
    ]
