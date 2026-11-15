"""End-to-end check against the real API: download one recent replay and parse it.

Needs BALLCHASING_TOKEN and PLAYER_ID_SALT in .env.
"""

from __future__ import annotations

import os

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
    assert len(frames) > 30 * 60  # more than a minute at 30 Hz
    assert frames["ball_position_z"].between(0, 2100).all()  # floor to ceiling
    assert len(pd.read_parquet(out["players"])) == 4
    assert not pd.read_parquet(out["events"]).empty
