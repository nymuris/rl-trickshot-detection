"""A tiny synthetic replay for tests: one car hovering at x=y=0, ball straight above or below."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

PLAYERS = pd.DataFrame({"slot": [0], "team": [1], "player": ["aaa"]})


def frames(z, roll, ball_z):
    n = len(z)
    f = {"time": 5 + np.arange(n) / 30}
    for a, v in (("x", 0.0), ("y", 0.0), ("z", ball_z)):
        f[f"ball_position_{a}"] = np.full(n, v)
        f[f"ball_linear_velocity_{a}"] = np.zeros(n)
    for a, v in (("x", 0.0), ("y", 0.0), ("z", z)):
        f[f"p0_position_{a}"] = np.broadcast_to(v, n).astype(float)
        f[f"p0_linear_velocity_{a}"] = np.zeros(n)
    f["p0_rotation_x"] = np.full(n, roll)
    f["p0_rotation_y"] = f["p0_rotation_z"] = np.zeros(n)
    f["p0_boost_level_raw_replay_units"] = np.full(n, 255.0)
    f["p0_any_jump_active"] = np.zeros(n)
    return pd.DataFrame(f)


def touch(time, player="aaa", tags=()):
    payload = {"time": time, "tags": [{"group": g, "value": v} for g, v in tags]}
    return pd.DataFrame(
        {
            "id": ["touch:1:0"],
            "stream": ["touch"],
            "start_time": [time + 1 / 30],
            "player": [player],
            "payload": [json.dumps(payload)],
        }
    )
