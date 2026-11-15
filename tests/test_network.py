"""End-to-end check against the real API: download one recent replay and parse it.

Needs BALLCHASING_TOKEN and PLAYER_ID_SALT in .env.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from rl_mechanics.ingest import Ballchasing
from rl_mechanics.parse import parse_replay

load_dotenv()
pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(
        not (os.environ.get("BALLCHASING_TOKEN") and os.environ.get("PLAYER_ID_SALT")),
        reason="needs BALLCHASING_TOKEN and PLAYER_ID_SALT",
    ),
]


def test_download_and_parse_recent_replay(tmp_path):
    bc = Ballchasing()
    rep = next(bc.list_replays(limit=1, playlist="ranked-doubles"))
    out = parse_replay(bc.download(rep["id"], out_dir=tmp_path), out_dir=tmp_path)

    frames = pd.read_parquet(out["frames"])
    players = pd.read_parquet(out["players"])
    events = pd.read_parquet(out["events"])
    assert len(frames) > 30 * 60  # more than a minute at 30 Hz
    assert frames["ball_position_z"].between(0, 2100).all()  # floor to ceiling
    assert len(players) == 4
    assert events["start_time"].notna().all()
    assert events["start_time"].between(frames["time"].min(), frames["time"].max()).all()

    slot = dict(zip(players["player"], players["slot"], strict=True))
    touches = events[(events["stream"] == "touch") & events["player"].isin(slot)]
    assert len(touches) > 20

    def at(t, col):
        return np.interp(t, frames["time"], frames[col])

    dists = [
        np.linalg.norm(
            [
                at(e.start_time, f"ball_position_{a}")
                - at(e.start_time, f"p{slot[e.player]}_position_{a}")
                for a in "xyz"
            ]
        )
        for e in touches.itertuples()
    ]
    assert np.median(dists) < 350
