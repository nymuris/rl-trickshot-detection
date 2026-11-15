"""Replay -> frame table (30 Hz) + subtr-actor's built-in mechanic events.

Player names and platform IDs never leave this module since each player becomes a
salted hash (PLAYER_ID_SALT in .env).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import subtr_actor
from dotenv import load_dotenv

FPS = 30.0
GLOBAL_FEATURES = ["BallRigidBody"]
PLAYER_FEATURES = ["PlayerRigidBody", "PlayerBoost", "PlayerAnyJump"]
INTERIM_DIR = Path("data/interim")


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


def parse_frames(path: Path, salt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frames, players). Frames has one row per 1/30 s; player columns
    are prefixed p0_..pN_ in the parser's order (team 0 then team 1)."""
    meta, arr = subtr_actor.get_ndarray_with_info_from_replay_filepath(
        str(path), GLOBAL_FEATURES, PLAYER_FEATURES, FPS
    )
    arr = np.asarray(arr, dtype=np.float32)
    g = [_col(h) for h in meta["column_headers"]["global_headers"]]
    ph = [_col(h) for h in meta["column_headers"]["player_headers"]]
    rm = meta["replay_meta"]
    roster = [(0, p) for p in rm["team_zero"]] + [(1, p) for p in rm["team_one"]]
    n_players = (arr.shape[1] - len(g)) // len(ph)
    if n_players != len(roster):
        raise ValueError(f"{path.name}: {n_players} player blocks but {len(roster)} on roster")

    cols = g + [f"p{i}_{h}" for i in range(n_players) for h in ph]
    frames = pd.DataFrame(arr, columns=cols)
    frames.insert(0, "time", np.arange(len(frames), dtype=np.float32) / FPS)

    players = pd.DataFrame(
        {
            "slot": range(len(roster)),
            "team": [t for t, _ in roster],
            "player": [player_hash(p.get("remote_id"), salt) for _, p in roster],
            "hitbox": [p.get("car_hitbox_family") for _, p in roster],
        }
    )
    return frames, players


def parse_events(path: Path, salt: str) -> pd.DataFrame:
    """Built-in detector events as segments: stream, start/end time, player, confidence."""
    rows = []
    for e in subtr_actor.get_stats_events(str(path))["events"]:
        m = e["meta"]
        t = m.get("timing", {})
        rows.append(
            {
                "stream": m["stream"],
                "scope": m.get("scope"),
                "start_time": t.get("start_time"),
                "end_time": t.get("end_time"),
                "player": player_hash(m.get("primary_player"), salt)
                if m.get("primary_player")
                else None,
                "team": 0 if m.get("team_is_team_0") else 1 if "team_is_team_0" in m else None,
                "confidence": m.get("confidence"),
            }
        )
    return pd.DataFrame(rows)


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


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(parse_replay(Path(arg)))
