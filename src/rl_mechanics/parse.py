"""Replay -> frame table (30 Hz) + subtr-actor's built-in mechanic events.

Player names and platform IDs never leave this module since each player becomes a
salted hash (PLAYER_ID_SALT in .env).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import subtr_actor
from dotenv import load_dotenv

FPS = 30.0
GLOBAL_FEATURES = ["CurrentTime", "BallRigidBody"]
TIME_COLUMN = "current_time"
PLAYER_FEATURES = ["PlayerRigidBody", "PlayerBoost", "PlayerAnyJump"]
INTERIM_DIR = Path("data/interim")
# every platform a replay remote_id can be keyed by
PLATFORMS = {"Steam", "Epic", "PlayStation", "PsyNet", "Xbox", "Switch", "QQ", "SplitScreen"}


def _salt() -> str:
    load_dotenv()
    salt = os.environ.get("PLAYER_ID_SALT")
    if not salt:
        raise RuntimeError("PLAYER_ID_SALT is not set (put it in .env)")
    return salt


def player_hash(remote_id: dict | None, salt: str) -> str:
    """Stable, salted ID from a replay remote_id like {"Steam": "7656..."}."""
    if not remote_id:
        return "unknown"
    platform, value = next(iter(remote_id.items()))
    if isinstance(value, dict):
        value = value.get("online_id") or value.get("id") or value.get("name")
    raw = f"{salt}:{platform}:{value}".encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _col(name: str) -> str:
    return name.lower().replace(" - ", "_").replace(" ", "_").replace("(", "").replace(")", "")


def _mask_absent_cars(frames: pd.DataFrame, n_players: int) -> None:
    """Set a car's physics to NaN on frames where it is not on the field.

    The parser writes an absent car (between a goal and the next kickoff) as all
    zeros, and no real car sits at the exact origin. Boost and jump are kept.
    """
    for i in range(n_players):
        car = [c for c in frames.columns if c.startswith(f"p{i}_")]
        body = [c for c in car if "boost" not in c and "jump" not in c]
        position = [c for c in body if "position_" in c]
        if position:
            frames.loc[(frames[position] == 0).all(axis=1), body] = np.nan


def parse_frames(path: Path, salt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frames, players). Frames has one row per 1/30 s; `time` is the
    replay clock in seconds, the same clock as the event times. Player columns
    are prefixed p0_..pN_ in the parser's order (team 0 then team 1). A car that
    is not on the field has NaN position, rotation and velocities."""
    meta, arr = subtr_actor.get_ndarray_with_info_from_replay_filepath(
        str(path), GLOBAL_FEATURES, PLAYER_FEATURES, FPS
    )
    arr = np.asarray(arr, dtype=np.float64)
    g = [_col(h) for h in meta["column_headers"]["global_headers"]]
    if TIME_COLUMN not in g:
        raise ValueError(f"{path.name}: parser returned no {TIME_COLUMN!r} column")
    ph = [_col(h) for h in meta["column_headers"]["player_headers"]]
    rm = meta["replay_meta"]
    roster = [(0, p) for p in rm["team_zero"]] + [(1, p) for p in rm["team_one"]]
    n_players = (arr.shape[1] - len(g)) // len(ph)
    if n_players != len(roster):
        raise ValueError(f"{path.name}: {n_players} player blocks but {len(roster)} on roster")

    cols = g + [f"p{i}_{h}" for i in range(n_players) for h in ph]
    frames = pd.DataFrame(arr, columns=cols)
    time = frames.pop(TIME_COLUMN)  # float64: keeps sub-ms precision late in a match
    frames = frames.astype(np.float32)
    _mask_absent_cars(frames, n_players)
    frames.insert(0, "time", time)

    players = pd.DataFrame(
        {
            "slot": range(len(roster)),
            "team": [t for t, _ in roster],
            "player": [player_hash(p.get("remote_id"), salt) for _, p in roster],
        }
    )
    return frames, players


def _hash_players(value: Any, salt: str) -> Any:
    """Copy of an event payload with every remote_id like {"Steam": "7656..."} hashed."""
    if isinstance(value, dict):
        if len(value) == 1 and next(iter(value)) in PLATFORMS:
            return player_hash(value, salt)
        return {k: _hash_players(v, salt) for k, v in value.items()}
    if isinstance(value, list):
        return [_hash_players(v, salt) for v in value]
    return value


def parse_events(path: Path, salt: str) -> pd.DataFrame:
    """Built-in detector events as segments: id, stream, start/end time, player,
    confidence, payload.

    Times are on the replay clock, like the frame table's `time`. Events come as
    spans (start_time/end_time) or moments (a single `time`); a moment becomes a
    segment with start_time == end_time. `id` is subtr-actor's own event id
    (stream:frame:n), unique within a replay. `payload` is the detector's
    measurements for the event as JSON, e.g. a dodge reset's `time_to_use`.
    """
    rows = []
    for e in subtr_actor.get_stats_events(str(path))["events"]:
        m = e["meta"]
        t = m.get("timing", {})
        start = t.get("start_time", t.get("time"))
        end = t.get("end_time", t.get("time"))
        payload = e.get("payload", {}).get("payload")
        rows.append(
            {
                "id": m.get("id"),
                "stream": m["stream"],
                "start_time": start,
                # raw replay frame; ballchasing's viewer timeline is frame / 30
                "start_frame": t.get("start_frame", t.get("frame")),
                "end_time": end,
                "player": player_hash(m.get("primary_player"), salt)
                if m.get("primary_player")
                else None,
                "confidence": m.get("confidence"),
                "payload": json.dumps(_hash_players(payload, salt)) if payload else None,
            }
        )
    return pd.DataFrame(rows)


def num_frames(path: Path) -> int:
    """Raw frames recorded in a replay (header NumFrames). ballchasing's viewer
    stretches these over the replay's duration, so the rate is often not 30/s."""
    headers = subtr_actor.get_replay_meta(str(path))["replay_meta"]["all_headers"]
    return int(next(v for k, v in headers if k == "NumFrames"))


def parse_replay(path: Path, out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    salt = _salt()
    frames, players = parse_frames(path, salt)
    events = parse_events(path, salt)
    out_dir.mkdir(parents=True, exist_ok=True)
    rid = path.stem
    out = {
        "frames": out_dir / f"{rid}.frames.parquet",
        "players": out_dir / f"{rid}.players.parquet",
        "events": out_dir / f"{rid}.events.parquet",
    }
    frames.to_parquet(out["frames"], index=False)
    players.to_parquet(out["players"], index=False)
    events.to_parquet(out["events"], index=False)
    return out
