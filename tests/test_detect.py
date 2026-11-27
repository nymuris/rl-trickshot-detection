"""Tests for `rlm detect`: what it lists, how it reports it, where it parses."""

from __future__ import annotations

import pandas as pd

from rl_mechanics import detect
from rl_mechanics.detect import detections, find_replay, notes, report

TOUCHES = pd.DataFrame(
    {"time": [10.0, 20.0, 30.0, 40.0], "frame": [300, 600, 900, 1200], "team": [0, 1, 0, 1]}
)
LABELS = pd.DataFrame(
    {"ceiling_shot": [True, False, False, False], "flip_reset": [False, False, True, False]}
)
SCORES = pd.DataFrame({"ceiling_shot": [0.9, 0.8, 0.1, 0.2], "flip_reset": [0.1, 0.1, 0.4, 0.7]})


def test_rule_hits_are_listed_and_model_only_touches_apart():
    found = detections(TOUCHES, LABELS, SCORES, {"ceiling_shot": 0.5, "flip_reset": 0.5})
    rows = found[["mechanic", "by_rule", "time"]].to_numpy().tolist()
    assert rows == [
        ["ceiling_shot", True, 10.0],
        ["ceiling_shot", False, 20.0],  # model 0.8, rule no
        ["flip_reset", True, 30.0],  # listed although the model says 0.4
        ["flip_reset", False, 40.0],
    ]


def test_without_models_only_the_rules_are_listed():
    found = detections(TOUCHES, LABELS, pd.DataFrame(index=TOUCHES.index), {})
    assert found["by_rule"].all()
    assert found["score"].isna().all()


def test_report_shows_viewer_time_team_and_score():
    found = detections(TOUCHES, LABELS, SCORES, {"ceiling_shot": 0.5, "flip_reset": 0.5})
    text = report("r1", found, sec_per_frame=1 / 30)
    assert "ceiling shots by the rule: 1" in text
    assert "0:10  blue    model 0.90" in text
    assert "the model also rates these as ceiling shots (worth a look):" in text
    assert "(times: ballchasing viewer time)" in text
    assert "(times: approximate: not on ballchasing)" in report("r1", found, None)


def test_notes_warn_about_in_sample_scores_and_missing_models():
    assert notes({}, in_training=True) == [
        "no trained models in models/: run `rlm train` for scores"
    ]
    assert any("training data" in line for line in notes({"m": {}}, in_training=True))
    assert not any("training data" in line for line in notes({"m": {}}, in_training=False))


def test_find_replay_uses_a_parsed_replay_without_downloading(tmp_path, monkeypatch):
    interim, detect_dir = tmp_path / "interim", tmp_path / "detect"
    interim.mkdir()
    (interim / "abc.events.parquet").touch()
    monkeypatch.setattr(detect, "Ballchasing", None)  # any download would fail
    assert find_replay("abc", interim, detect_dir) == ("abc", interim)
    assert find_replay(str(tmp_path / "abc.replay"), interim, detect_dir) == ("abc", interim)


def test_find_replay_parses_a_new_file_outside_the_dataset(tmp_path, monkeypatch):
    interim, detect_dir = tmp_path / "interim", tmp_path / "detect"
    replay = tmp_path / "game.replay"
    replay.touch()
    parsed = []
    monkeypatch.setattr(detect, "parse_replay", lambda path, out: parsed.append((path, out)))
    assert find_replay(str(replay), interim, detect_dir) == ("game", detect_dir)
    assert parsed == [(replay, detect_dir)]
