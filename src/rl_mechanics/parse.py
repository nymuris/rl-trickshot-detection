"""Replay -> frame table (30 Hz) + subtr-actor's built-in mechanic events, and
reading them back from data/interim/.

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

from rl_mechanics.arena import FPS, car_column

GLOBAL_FEATURES = ["CurrentTime", "BallRigidBody"]
TIME_COLUMN = "current_time"
PLAYER_FEATURES = ["PlayerRigidBody", "PlayerBoost", "PlayerAnyJump"]
INTERIM_DIR = Path("data/interim")
# every platform a replay remote_id can be keyed by
PLATFORMS = {"Steam", "Epic", "PlayStation", "PsyNet", "Xbox", "Switch", "QQ", "SplitScreen"}


def player_salt() -> str:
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
        car = [c for c in frames.columns if c.startswith(car_column(i, ""))]
        body = [c for c in car if "boost" not in c and "jump" not in c]
        position = [c for c in body if "position_" in c]
        if position:
            frames.loc[(frames[position] == 0).all(axis=1), body] = np.nan


def parse_frames(path: Path, salt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frames, players). Frames has one row per 1/30 s; `time` is the
    replay clock in seconds, the same clock as the event times. Player columns
    are prefixed p0_..pN_ in the parser's order (team 0 then team 1). A car that
    is not on the field has NaN position, rotation and velocities."""
    meta, values = subtr_actor.get_ndarray_with_info_from_replay_filepath(
        str(path), GLOBAL_FEATURES, PLAYER_FEATURES, float(FPS)
    )
    values = np.asarray(values, dtype=np.float64)
    global_columns = [_col(h) for h in meta["column_headers"]["global_headers"]]
    player_columns = [_col(h) for h in meta["column_headers"]["player_headers"]]
    if TIME_COLUMN not in global_columns:
        raise ValueError(f"{path.name}: parser returned no {TIME_COLUMN!r} column")
    roster = _roster(meta["replay_meta"])
    n_players = (values.shape[1] - len(global_columns)) // len(player_columns)
    if n_players != len(roster):
        raise ValueError(f"{path.name}: {n_players} player blocks but {len(roster)} on roster")
    columns = global_columns + [car_column(i, c) for i in range(n_players) for c in player_columns]
    return _frame_table(values, columns, n_players), _player_table(roster, salt)


def _roster(replay_meta: dict) -> list[tuple[int, dict]]:
    """(team, player info) in the parser's order: team 0 first."""
    return [(0, p) for p in replay_meta["team_zero"]] + [(1, p) for p in replay_meta["team_one"]]


def _frame_table(values: np.ndarray, columns: list[str], n_players: int) -> pd.DataFrame:
    frames = pd.DataFrame(values, columns=columns)
    time = frames.pop(TIME_COLUMN)  # float64: keeps sub-ms precision late in a match
    frames = frames.astype(np.float32)
    _mask_absent_cars(frames, n_players)
    frames.insert(0, "time", time)
    return frames


def _player_table(roster: list[tuple[int, dict]], salt: str) -> pd.DataFrame:
    """Players without a remote_id (bots, LAN) get unknown-<slot>, so they never collide."""
    hashes = [player_hash(info.get("remote_id"), salt) for _, info in roster]
    return pd.DataFrame(
        {
            "slot": range(len(roster)),
            "team": [team for team, _ in roster],
            "player": [h if h != "unknown" else f"unknown-{i}" for i, h in enumerate(hashes)],
        }
    )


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
    events = subtr_actor.get_stats_events(str(path))["events"]
    return pd.DataFrame([_event_row(event, salt) for event in events])


def _event_row(event: dict, salt: str) -> dict[str, Any]:
    meta = event["meta"]
    timing = meta.get("timing", {})
    payload = event.get("payload", {}).get("payload")
    player = meta.get("primary_player")
    return {
        "id": meta.get("id"),
        "stream": meta["stream"],
        "start_time": timing.get("start_time", timing.get("time")),
        # raw replay frame, for the viewer time (see review.seconds_per_frame)
        "start_frame": timing.get("start_frame", timing.get("frame")),
        "end_time": timing.get("end_time", timing.get("time")),
        "player": player_hash(player, salt) if player else None,
        "confidence": meta.get("confidence"),
        "payload": json.dumps(_hash_players(payload, salt)) if payload else None,
    }


def num_frames(path: Path) -> int:
    """Raw frames recorded in a replay (header NumFrames). ballchasing's viewer
    stretches these over the replay's duration, so the rate is often not 30/s."""
    headers = subtr_actor.get_replay_meta(str(path))["replay_meta"]["all_headers"]
    return int(next(v for k, v in headers if k == "NumFrames"))


def parse_replay(path: Path, out_dir: Path = INTERIM_DIR) -> dict[str, Path]:
    salt = player_salt()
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


def parsed_replays(interim: Path = INTERIM_DIR) -> list[str]:
    """IDs of every replay parsed into `interim`, sorted."""
    return sorted(p.name.removesuffix(".events.parquet") for p in interim.glob("*.events.parquet"))


def load_replay(
    replay_id: str, interim: Path = INTERIM_DIR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(frames, players, events) of one parsed replay."""
    frames, players, events = (
        pd.read_parquet(interim / f"{replay_id}.{kind}.parquet")
        for kind in ("frames", "players", "events")
    )
    return frames, players, events


def all_events(stream: str, interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Every event of one stream across all parsed replays. `event_id` is the
    replay id plus the parser's own event id, so it is unique across replays."""
    parts = []
    for replay_id in parsed_replays(interim):
        events = pd.read_parquet(interim / f"{replay_id}.events.parquet")
        events = events[events["stream"] == stream]
        events.insert(0, "replay_id", replay_id)
        events.insert(0, "event_id", replay_id + ":" + events["id"])
        parts.append(events)
    if not parts:
        return pd.DataFrame(columns=["event_id", "replay_id"])
    return pd.concat(parts, ignore_index=True)
