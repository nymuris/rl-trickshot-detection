"""Touch table: one row per ball touch, with the car and the ball at contact."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_mechanics.label import GROUND_Z
from rl_mechanics.parse import INTERIM_DIR
from rl_mechanics.review import load_replay

PROCESSED_DIR = Path("data/processed")
BOOST_MAX = 255  # raw replay units


def car_axes(rx, ry, rz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, left and up unit vectors, each (n, 3). The parser's rotation is
    Rx @ Ry @ Rz (checked against its quaternions), not the usual roll/pitch/yaw."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    forward = np.stack([cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz], axis=1)
    left = np.stack([-cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz], axis=1)
    up = np.stack([sy, -sx * cy, cx * cy], axis=1)
    return forward, left, up


def _tags(payload: dict) -> dict[str, str]:
    tags: dict[str, list[str]] = {}
    for t in payload.get("tags", []):
        tags.setdefault(t["group"], []).append(t["value"])
    return {g: "|".join(v) for g, v in tags.items()}


def touch_table(frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per touch. `time` is the contact, a frame before the touch event.
    `air_time` counts walls and the ceiling as air."""
    touches = events[events["stream"] == "touch"]
    time = frames["time"].to_numpy()
    slot_of = dict(zip(players["player"], players["slot"], strict=True))
    team_of = dict(zip(players["player"], players["team"], strict=True))
    rows: list[dict] = []
    tag_groups: set[str] = set()
    for _, e in touches.iterrows():
        if e["player"] not in slot_of:
            continue
        payload = json.loads(e["payload"]) if e.get("payload") else {}
        t = payload.get("time", e["start_time"])
        i = max(int(time.searchsorted(t, side="right")) - 1, 0)
        tags = _tags(payload)
        tag_groups |= tags.keys()
        frame = payload.get("frame", e.get("start_frame"))
        rows.append(
            {"event_id": e["id"], "player": e["player"], "time": t, "frame": frame, "i": i} | tags
        )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out.insert(2, "team", out["player"].map(team_of))
    slots = out["player"].map(slot_of).to_numpy()
    idx = out.pop("i").to_numpy()

    def car(col: str) -> np.ndarray:
        by_slot = {s: frames[f"p{s}_{col}"].to_numpy() for s in set(slots)}
        return np.array([by_slot[s][i] for s, i in zip(slots, idx, strict=True)])

    def ball(col: str) -> np.ndarray:
        return frames[f"ball_{col}"].to_numpy()[idx]

    pos = np.stack([car(f"position_{a}") for a in "xyz"], axis=1)
    vel = np.stack([car(f"linear_velocity_{a}") for a in "xyz"], axis=1)
    ball_pos = np.stack([ball(f"position_{a}") for a in "xyz"], axis=1)
    ball_vel = np.stack([ball(f"linear_velocity_{a}") for a in "xyz"], axis=1)
    forward, left, up = car_axes(car("rotation_x"), car("rotation_y"), car("rotation_z"))
    offset = ball_pos - pos

    air_time = []
    for s, i in zip(slots, idx, strict=True):
        on_ground = frames[f"p{s}_position_z"].to_numpy()[: i + 1] < GROUND_Z
        last = np.flatnonzero(on_ground)
        air_time.append(time[i] - time[last[-1]] if len(last) else np.nan)

    out = out.assign(
        car_x=pos[:, 0],
        car_y=pos[:, 1],
        car_z=pos[:, 2],
        car_speed=np.linalg.norm(vel, axis=1),
        car_vz=vel[:, 2],
        car_up_z=up[:, 2],
        air_time=air_time,
        boost=car("boost_level_raw_replay_units") * 100 / BOOST_MAX,
        jump=car("any_jump_active") > 0,
        ball_z=ball_pos[:, 2],
        ball_speed=np.linalg.norm(ball_vel, axis=1),
        ball_distance=np.linalg.norm(offset, axis=1),
        ball_forward=np.einsum("ij,ij->i", offset, forward),
        ball_left=np.einsum("ij,ij->i", offset, left),
        ball_up=np.einsum("ij,ij->i", offset, up),
    )
    return out[[c for c in out.columns if c not in tag_groups] + sorted(tag_groups)]


def touch_tables(interim: Path = INTERIM_DIR) -> pd.DataFrame:
    parts = []
    for path in sorted(interim.glob("*.events.parquet")):
        replay_id = path.name.removesuffix(".events.parquet")
        part = touch_table(*load_replay(replay_id, interim))
        if len(part):
            part.insert(0, "replay_id", replay_id)
            part["event_id"] = replay_id + ":" + part["event_id"]
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
