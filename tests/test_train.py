"""Tests for the model's features and the check against human verdicts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_mechanics.train import feature_matrix, human_check


def test_features_leave_out_ids_tags_and_where():
    t = pd.DataFrame(
        {"replay_id": ["r"], "time": [1.0], "car_x": [0.0], "car_z": [500.0], "jump": [True]}
    )
    t["surface"] = "air"
    assert list(feature_matrix(t).columns) == ["car_z", "jump"]


def test_human_check_counts_agreement_per_event(tmp_path):
    touches = pd.DataFrame({"replay_id": "r", "team": [0, 0, 1], "time": [10.0, 20.0, 20.0]})
    sheet = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "replay_id": "r",
            "car": ["blue", "blue", "orange"],
            "start_time": [10.0, 20.0, 30.0],
            "end_time": [10.0, 20.0, 30.0],
            "verdict": ["y", "n", "y"],  # the last one has no touch at all
        }
    ).to_csv(sheet, index=False)
    scores = np.array([0.9, 0.8, 0.9])  # the model says yes to both blue touches
    rule = pd.Series([True, False, False])
    assert human_check(touches, scores, rule, [sheet]) == (3, 1, 2)
