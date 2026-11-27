"""Tests for the touch table."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_mechanics.arena import car_axes
from rl_mechanics.features import touch_table
from synthetic import PLAYERS, frames, touch


@pytest.mark.parametrize(
    ("rx", "rz", "forward", "up"),
    [
        (0, 0, [1, 0, 0], [0, 0, 1]),
        (0, np.pi / 2, [0, 1, 0], [0, 0, 1]),
        (np.pi, 0, [1, 0, 0], [0, 0, -1]),  # upside down
    ],
)
def test_car_axes(rx, rz, forward, up):
    f, _, u = car_axes(np.array([rx]), np.array([0.0]), np.array([rz]))
    np.testing.assert_allclose(f[0], forward, atol=1e-9)
    np.testing.assert_allclose(u[0], up, atol=1e-9)


def test_ball_under_the_wheels_of_an_upside_down_car():
    z = np.r_[np.full(10, 17.0), np.full(20, 1000.0)]
    t = touch(5 + 25 / 30, tags=[("surface", "air"), ("kind", "a"), ("kind", "b")])
    row = touch_table(frames(z, np.pi, ball_z=1100.0), PLAYERS, t).iloc[0]
    assert row["time"] == pytest.approx(5 + 25 / 30)
    assert row["team"] == 1
    assert row["ball_up"] == pytest.approx(-100, abs=1e-3)
    assert row["ball_distance"] == pytest.approx(100)
    assert row["car_up_z"] == pytest.approx(-1)
    assert row["air_time"] == pytest.approx(16 / 30)
    assert row["boost"] == pytest.approx(100)
    assert row["surface"] == "air"
    assert row["kind"] == "a|b"
    assert row["car_z_m05"] == 1000  # frame 10
    assert np.isnan(row["car_z_m10"])  # frame -5, before the replay starts
    assert np.isnan(row["car_z_p10"])  # past the end


def test_since_last_touch_counts_from_the_players_previous_touch():
    events = pd.concat([touch(5.5), touch(5.7)], ignore_index=True)
    events["id"] = ["touch:1:0", "touch:2:0"]
    table = touch_table(frames(np.full(30, 17.0), 0.0, 110.0), PLAYERS, events)
    assert table["since_last_touch"].isna().tolist() == [True, False]
    assert table["since_last_touch"].iloc[1] == pytest.approx(0.2, abs=1e-3)


def test_touch_by_a_player_not_on_the_roster_is_skipped():
    f = frames(np.full(30, 17.0), 0.0, 110.0)
    assert touch_table(f, PLAYERS, touch(5.5, player="zzz")).empty
