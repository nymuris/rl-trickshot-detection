"""Offline tests for our own ceiling-shot rule."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_mechanics.label import (
    ceiling_rule,
    flip_reset_hits,
    flip_reset_rule,
    touch_labels,
    unmatched,
)

PLAYERS = pd.DataFrame({"slot": [0], "team": [0], "player": ["aaa"]})


def frames_with(z, roll):
    t = np.arange(len(z)) / 30
    return pd.DataFrame({"time": t, "p0_position_z": z, "p0_rotation_x": roll})


def touches(*times):
    return pd.DataFrame(
        {
            "stream": "touch",
            "player": "aaa",
            "start_time": list(times),
            "end_time": list(times),
            "start_frame": [t * 30 for t in times],
            "id": [f"touch:{t * 30:.0f}:0" for t in times],
        }
    )


def test_upside_down_on_ceiling_then_touch_is_a_ceiling_shot():
    # 1 s on the ceiling upside down, then falling; touch 0.5 s after leaving
    z = np.r_[np.full(30, 2030.0), np.linspace(1900, 500, 60)]
    roll = np.r_[np.full(30, 3.14), np.full(60, 0.5)]
    hits = ceiling_rule(frames_with(z, roll), PLAYERS, touches(1.5))
    assert len(hits) == 1
    assert hits.loc[0, "start_time"] == 1.0  # first frame off the ceiling
    assert hits.loc[0, "end_time"] == 1.5
    assert hits.loc[0, "id"] == "ceiling_rule:30:0"  # frame 30, slot 0
    assert hits.loc[0, "touch"] == "touch:45:0"


def test_roof_against_ceiling_does_not_count():
    z = np.r_[np.full(30, 2030.0), np.linspace(1900, 500, 60)]
    roll = np.zeros(90)  # upright: roof touches the ceiling, wheels do not
    assert ceiling_rule(frames_with(z, roll), PLAYERS, touches(1.5)).empty


def test_touch_after_landing_does_not_count():
    # leaves the ceiling at 1 s, lands at about 3 s
    z = np.r_[np.full(30, 2030.0), np.linspace(1900, 17, 60), np.full(30, 17.0)]
    roll = np.r_[np.full(30, 3.14), np.zeros(90)]
    assert ceiling_rule(frames_with(z, roll), PLAYERS, touches(3.5)).empty


def test_late_touch_before_landing_counts():
    z = np.r_[np.full(30, 2030.0), np.linspace(1900, 300, 120)]  # still in the air at 5 s
    roll = np.r_[np.full(30, 3.14), np.zeros(120)]
    assert len(ceiling_rule(frames_with(z, roll), PLAYERS, touches(4.0))) == 1


def test_brushing_the_ceiling_does_not_count():
    z = np.r_[np.linspace(1500, 1980, 20), [2030.0, 2030.0], np.linspace(1900, 500, 60)]
    roll = np.full(len(z), 3.14)  # 2 frames on the ceiling: under 0.1 s
    assert ceiling_rule(frames_with(z, roll), PLAYERS, touches(1.5)).empty


def test_bouncing_on_ceiling_gives_one_shot():
    on, off = np.full(10, 2030.0), np.full(5, 1950.0)
    z = np.r_[on, off, on, np.linspace(1900, 500, 60)]
    roll = np.full(len(z), 3.14)
    hits = ceiling_rule(frames_with(z, roll), PLAYERS, touches(1.8))
    assert len(hits) == 1
    assert hits.loc[0, "start_time"] == 25 / 30  # the last exit


def test_unmatched_keeps_only_events_without_a_nearby_reference():
    found = pd.DataFrame(
        {
            "player": ["aaa", "aaa", "bbb"],
            "start_time": [10.0, 50.0, 10.0],
            "end_time": [11.0, 51.0, 11.0],
        }
    )
    reference = pd.DataFrame({"player": ["aaa"], "start_time": [12.5]})
    assert unmatched(found, reference)["start_time"].tolist() == [50.0, 10.0]
    assert list(unmatched(found.iloc[:0], reference).columns) == list(found.columns)


def wheel_touches(rows):
    cols = ["time", "ball_up", "ball_forward", "ball_left", "surface"]
    t = pd.DataFrame(rows, columns=cols)
    return t.assign(
        replay_id="r1",
        player="aaa",
        frame=(t["time"] * 30).round().astype(int),
        event_id=[f"touch:{f}:0" for f in (t["time"] * 30).round().astype(int)],
    )


def test_ball_under_the_wheels_in_the_air_is_a_flip_reset():
    hits = flip_reset_rule(wheel_touches([(10.0, -100, 20, 0, "air")]))
    assert hits.loc[0, "event_id"] == "r1:flip_reset_rule:300:0"
    assert hits.loc[0, "start_frame"] == 300


def test_nose_hit_wall_touch_and_ball_beside_the_car_are_not_flip_resets():
    rows = [
        (10.0, -100, 150, 0, "air"),  # under the nose
        (20.0, -100, 20, 0, "wall"),
        (30.0, -100, 20, 100, "air"),  # beside the car
        (40.0, 10, 20, 0, "air"),  # not below the car
    ]
    assert flip_reset_rule(wheel_touches(rows)).empty


def test_touches_in_one_contact_give_one_flip_reset():
    rows = [(10.0, -100, 20, 0, "air"), (10.1, -100, 20, 0, "air"), (12.0, -100, 20, 0, "air")]
    assert flip_reset_rule(wheel_touches(rows))["start_time"].tolist() == [10.0, 12.0]


def test_flip_reset_hits_drop_the_rest_of_one_contact():
    rows = [(10.0, -100, 20, 0, "air"), (10.1, -100, 20, 0, "air"), (12.0, -100, 20, 0, "air")]
    assert flip_reset_hits(wheel_touches(rows))["time"].tolist() == [10.0, 12.0]


def test_touch_labels_count_one_flip_reset_per_contact(tmp_path):
    frames = pd.DataFrame({"time": np.arange(30) / 30, "p0_position_z": 17.0, "p0_rotation_x": 0.0})
    players = pd.DataFrame({"slot": [0], "team": [0], "player": ["aaa"]})
    events = pd.DataFrame(
        {
            "id": pd.Series(dtype="string"),
            "stream": pd.Series(dtype="string"),
            "player": pd.Series(dtype="string"),
            "start_time": pd.Series(dtype="float64"),
            "start_frame": pd.Series(dtype="int64"),
        }
    )
    for name, frame in (("frames", frames), ("players", players), ("events", events)):
        frame.to_parquet(tmp_path / f"r1.{name}.parquet", index=False)
    rows = [(10.0, -100, 20, 0, "air"), (10.1, -100, 20, 0, "air"), (12.0, -100, 20, 0, "air")]
    labels = touch_labels(wheel_touches(rows), tmp_path)
    assert labels["flip_reset"].tolist() == [True, False, True]
    assert not labels["ceiling_shot"].any()


def test_every_touch_on_the_way_down_is_a_ceiling_shot():
    z = np.r_[np.full(30, 2030.0), np.linspace(1900, 500, 60)]
    roll = np.r_[np.full(30, 3.14), np.full(60, 0.5)]
    hits = ceiling_rule(frames_with(z, roll), PLAYERS, touches(1.5, 2.2))
    assert hits["end_time"].tolist() == [1.5, 2.2]
    assert hits["id"].tolist() == ["ceiling_rule:30:0", "ceiling_rule:30:0:2"]
    assert (hits["start_time"] == 1.0).all()  # both after the same exit
