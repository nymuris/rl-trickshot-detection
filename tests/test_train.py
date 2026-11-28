"""Tests for the model's features and the check against human verdicts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_mechanics.train import (
    AFTER,
    RULE_INPUTS,
    best_threshold,
    feature_matrix,
    feature_names,
    human_check,
    reviewed_events,
)


def test_flip_reset_model_does_not_see_the_rules_inputs():
    names = feature_names("flip_reset")
    assert not set(RULE_INPUTS["flip_reset"]) & set(names)
    assert "ball_up" in feature_names("ceiling_shot")
    assert "ceiling_time" not in feature_names("ceiling_shot")
    assert "ball_up_m05" in names  # the offset before the touch is allowed


def test_both_models_see_the_time_since_the_last_touch():
    assert "since_last_touch" in feature_names("ceiling_shot")
    assert "since_last_touch" in feature_names("flip_reset")


def test_feature_matrix_says_how_to_rebuild_a_stale_table():
    with pytest.raises(ValueError, match="rlm touches"):
        feature_matrix(pd.DataFrame({"car_z": [1.0]}), ["car_z", "since_last_touch"])


def test_features_never_carry_ids_tags_or_where():
    where = {"time", "frame", "team", "car_x", "car_y", "replay_id", "event_id", "player"}
    for mechanic in ("ceiling_shot", "flip_reset"):
        assert not set(feature_names(mechanic)) & where
        assert not set(feature_names(mechanic, after=False)) & where


def test_before_only_features_leave_out_the_window_after_the_touch():
    assert not set(AFTER) & set(feature_names("ceiling_shot", after=False))
    assert set(AFTER) <= set(feature_names("ceiling_shot"))


def test_best_threshold_separates_the_two_classes():
    y = pd.Series([False, False, True, True])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold = best_threshold(y, scores)
    assert ((scores >= threshold) == y.to_numpy()).all()


def test_human_check_reports_agreement_next_to_always_yes(tmp_path):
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
    assert human_check(touches, scores, rule, [sheet], 0.5) == (
        "2 events (1 yes, 1 no, 1 without a touch skipped):"
        " model agrees on 1, rule on 2, always-yes on 1"
    )


def test_human_check_uses_the_threshold_it_is_given(tmp_path):
    touches = pd.DataFrame({"replay_id": "r", "team": [0], "time": [10.0]})
    sheet = tmp_path / "s.csv"
    pd.DataFrame(
        {
            "replay_id": "r",
            "car": ["blue"],
            "start_time": [10.0],
            "end_time": [10.0],
            "verdict": ["n"],
        }
    ).to_csv(sheet, index=False)
    rule = pd.Series([False])
    # the only touch scores 0.6: a yes at 0.5, a no at 0.7
    assert "model agrees on 0" in human_check(touches, np.array([0.6]), rule, [sheet], 0.5)
    assert "model agrees on 1" in human_check(touches, np.array([0.6]), rule, [sheet], 0.7)


def test_reviewed_events_count_an_event_once_across_sheets(tmp_path):
    row = {
        "replay_id": "r",
        "car": "blue",
        "start_time": 10.0,
        "end_time": 10.0,
        "verdict": "y",
        "event_id": "r:ceiling_shot:300:0",
    }
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    pd.DataFrame([row]).to_csv(first, index=False)
    pd.DataFrame([row | {"verdict": "n"}]).to_csv(second, index=False)  # the same event again
    assert len(reviewed_events([first, second])) == 1


def test_reviewed_events_ignore_a_row_that_is_only_a_duplicate(tmp_path):
    """A row marked as a duplicate carries no verdict of its own: the real row wins."""
    rows = [
        {
            "replay_id": "r",
            "car": "blue",
            "start_time": 10.0,
            "end_time": 11.0,
            "event_id": "r:ceiling_shot:300:1",
            "verdict": "n",
            "note": "duplicate of the next row (same shot, same start)",
        },
        {
            "replay_id": "r",
            "car": "blue",
            "start_time": 10.0,
            "end_time": 11.0,
            "event_id": "r:ceiling_shot:300:0",
            "verdict": "y",
            "note": "",
        },
    ]
    sheet = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(sheet, index=False)
    assert reviewed_events([sheet])["event_id"].tolist() == ["r:ceiling_shot:300:0"]


def test_reviewed_events_count_one_contact_once_across_detectors(tmp_path):
    """The detector and the rule give one reset different ids at the same moment."""
    common = {
        "replay_id": "r",
        "car": "blue",
        "start_time": 47.4,
        "end_time": 47.4,
        "verdict": "y",
    }
    detector = tmp_path / "detector.csv"
    rule = tmp_path / "rule.csv"
    pd.DataFrame([common | {"event_id": "r:flip_reset:1422:0"}]).to_csv(detector, index=False)
    pd.DataFrame([common | {"event_id": "r:flip_reset_rule:1422:0"}]).to_csv(rule, index=False)
    assert len(reviewed_events([detector, rule])) == 1


def test_near_rule_hit_marks_touches_of_the_same_player_close_to_a_hit():
    from rl_mechanics.train import near_rule_hit

    touches = pd.DataFrame(
        {"replay_id": "r", "player": ["a", "a", "a", "b"], "time": [10.0, 10.5, 13.0, 10.2]}
    )
    y = pd.Series([True, False, False, False])
    assert near_rule_hit(touches, y).tolist() == [True, True, False, False]
