"""Touch table: one row per ball touch, with the car and the ball at contact
and at a few moments around it."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_mechanics.arena import BOOST_MAX, car_axes, car_column, on_ceiling, on_ground
from rl_mechanics.parse import INTERIM_DIR, load_replay, parsed_replays

PROCESSED_DIR = Path("data/processed")
TOUCH_TABLE = PROCESSED_DIR / "touches.parquet"  # written by `rlm touches`
WINDOW = {"m10": -30, "m05": -15, "p05": 15, "p10": 30}  # frames from the contact (30 Hz)
WINDOW_COLUMNS = ["car_z", "car_vz", "car_up_z", "car_speed", "ball_distance", "ball_up", "jump"]


def _tags(payload: dict) -> dict[str, str]:
    """The parser's tags of a touch, e.g. {"surface": "air", "kind": "control"}."""
    tags: dict[str, list[str]] = {}
    for tag in payload.get("tags", []):
        tags.setdefault(tag["group"], []).append(tag["value"])
    return {group: "|".join(values) for group, values in tags.items()}


def _contacts(events: pd.DataFrame, players: pd.DataFrame, time: np.ndarray) -> pd.DataFrame:
    """One row per touch by a known player: ids, contact time, frame row `i`, tags."""
    known = set(players["player"])
    rows = []
    for _, event in events[events["stream"] == "touch"].iterrows():
        if event["player"] not in known:
            continue
        payload = json.loads(event["payload"]) if event.get("payload") else {}
        contact = payload.get("time", event["start_time"])
        rows.append(
            {
                "event_id": event["id"],
                "player": event["player"],
                "time": contact,
                "frame": payload.get("frame", event.get("start_frame")),
                "i": max(int(time.searchsorted(contact, side="right")) - 1, 0),
            }
            | _tags(payload)
        )
    return pd.DataFrame(rows)


def _state(frames: pd.DataFrame, slots: np.ndarray, at: np.ndarray) -> dict[str, np.ndarray]:
    """Car and ball at frame rows `at`, one per touch; `slots` says whose car."""

    def car(name: str) -> np.ndarray:
        by_slot = {s: frames[car_column(s, name)].to_numpy() for s in set(slots)}
        return np.array([by_slot[s][i] for s, i in zip(slots, at, strict=True)])

    def ball(name: str) -> np.ndarray:
        return frames[f"ball_{name}"].to_numpy()[at]

    pos = np.stack([car(f"position_{a}") for a in "xyz"], axis=1)
    vel = np.stack([car(f"linear_velocity_{a}") for a in "xyz"], axis=1)
    ball_pos = np.stack([ball(f"position_{a}") for a in "xyz"], axis=1)
    ball_vel = np.stack([ball(f"linear_velocity_{a}") for a in "xyz"], axis=1)
    forward, left, up = car_axes(car("rotation_x"), car("rotation_y"), car("rotation_z"))
    offset = ball_pos - pos
    return {
        "car_x": pos[:, 0],
        "car_y": pos[:, 1],
        "car_z": pos[:, 2],
        "car_speed": np.linalg.norm(vel, axis=1),
        "car_vz": vel[:, 2],
        "car_up_z": up[:, 2],
        "boost": car("boost_level_raw_replay_units") * 100 / BOOST_MAX,
        "jump": car("any_jump_active") > 0,
        "ball_z": ball_pos[:, 2],
        "ball_speed": np.linalg.norm(ball_vel, axis=1),
        "ball_distance": np.linalg.norm(offset, axis=1),
        "ball_forward": np.einsum("ij,ij->i", offset, forward),
        "ball_left": np.einsum("ij,ij->i", offset, left),
        "ball_up": np.einsum("ij,ij->i", offset, up),
    }


def touch_table(frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per touch. `time` is the contact, a frame before the touch event.
    `air_time` counts walls and the ceiling as air; `ceiling_time` is since the
    last ride on the ceiling, NaN if none; `since_last_touch` is since the same
    player's previous touch, NaN for their first."""
    table = _contacts(events, players, frames["time"].to_numpy())
    if table.empty:
        return table
    tag_columns = sorted(set(table.columns) - {"event_id", "player", "time", "frame", "i"})
    by_player = players.set_index("player")
    table.insert(2, "team", table["player"].map(by_player["team"]))
    slots = table["player"].map(by_player["slot"]).to_numpy()
    at = table.pop("i").to_numpy()
    gap = _since_last_touch(table)
    table = table.assign(
        **_state(frames, slots, at),
        **_history(frames, slots, at),
        **_window(frames, slots, at),
        since_last_touch=gap,
    )
    return _columns_last(table, tag_columns)


def _since_last_touch(table: pd.DataFrame) -> pd.Series:
    """Seconds since the same player's previous touch, NaN for their first."""
    return table.sort_values("time").groupby("player")["time"].diff().reindex(table.index)


def _history(frames: pd.DataFrame, slots: np.ndarray, at: np.ndarray) -> dict[str, list[float]]:
    """Seconds since the car was last on the ground and last on the ceiling."""
    z = {s: frames[car_column(s, "position_z")].to_numpy() for s in set(slots)}
    roll = {s: frames[car_column(s, "rotation_x")].to_numpy() for s in set(slots)}
    time = frames["time"].to_numpy()
    return {
        "air_time": _seconds_since({s: on_ground(z[s]) for s in z}, slots, at, time),
        "ceiling_time": _seconds_since({s: on_ceiling(z[s], roll[s]) for s in z}, slots, at, time),
    }


def _seconds_since(
    where: dict[int, np.ndarray], slots: np.ndarray, at: np.ndarray, time: np.ndarray
) -> list[float]:
    """Per touch, seconds since the car was last where `where[slot]` is true; NaN if never."""
    seconds = []
    for slot, i in zip(slots, at, strict=True):
        last = np.flatnonzero(where[slot][: i + 1])
        seconds.append(time[i] - time[last[-1]] if len(last) else np.nan)
    return seconds


def _window(frames: pd.DataFrame, slots: np.ndarray, at: np.ndarray) -> dict[str, np.ndarray]:
    """WINDOW_COLUMNS at each WINDOW offset from the contact, e.g. car_z_m10 1 s before.
    NaN where the offset falls outside the replay."""
    columns: dict[str, np.ndarray] = {}
    for name, step in WINDOW.items():
        rows = at + step
        outside = (rows < 0) | (rows >= len(frames))
        state = _state(frames, slots, np.clip(rows, 0, len(frames) - 1))
        for column in WINDOW_COLUMNS:
            columns[f"{column}_{name}"] = np.where(outside, np.nan, state[column].astype(float))
    return columns


def _columns_last(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return table[[c for c in table.columns if c not in columns] + columns]


def touch_tables(interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """The touch table of every parsed replay, with replay-wide event ids."""
    parts = []
    for replay_id in parsed_replays(interim):
        part = touch_table(*load_replay(replay_id, interim))
        if len(part):
            part.insert(0, "replay_id", replay_id)
            part["event_id"] = replay_id + ":" + part["event_id"]
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
