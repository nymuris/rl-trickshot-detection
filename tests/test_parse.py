"""Offline tests for parse.py. A fake subtr_actor stands in for real replays,
which cannot be committed."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rl_mechanics import parse
from rl_mechanics.parse import FPS, player_hash

SALT = "test-salt"
STEAM = {"Steam": "76561198000000001"}
PSN = {"PlayStation": {"name": "someone", "online_id": "5479606092649864511"}}

GLOBAL_HEADERS = ["current time", "Ball - position x", "Ball - position z"]
CLOCK_START = 5.62  # replay clocks do not start at 0
PLAYER_HEADERS = ["position z", "boost level (raw replay units)"]


def fake_meta(team_zero, team_one):
    return {
        "column_headers": {"global_headers": GLOBAL_HEADERS, "player_headers": PLAYER_HEADERS},
        "replay_meta": {"team_zero": team_zero, "team_one": team_one},
    }


def player(remote_id):
    return {"name": "visible-name", "remote_id": remote_id}


@pytest.fixture
def fake_replay(monkeypatch):
    """Two players, three frames on the replay clock, plus three events."""
    meta = fake_meta([player(STEAM)], [player(PSN)])
    arr = np.array(
        [
            [CLOCK_START + i / FPS, *row]
            for i, row in enumerate(
                [
                    [0.0, 93.0, 17.0, 85.0, 17.0, 33.0],
                    [1.0, 94.0, 18.0, 80.0, 17.0, 34.0],
                    [2.0, 95.0, 2044.0, 75.0, 17.0, 35.0],
                ]
            )
        ]
    )
    events = {
        "events": [
            {
                "meta": {
                    "id": "flick:300:0",
                    "stream": "flick",
                    "scope": "player",
                    "timing": {"start_time": 10.0, "end_time": 10.5},
                    "primary_player": PSN,
                    "team_is_team_0": False,
                    "confidence": 0.57,
                },
                "payload": {
                    "kind": "flick",
                    "payload": {"player": PSN, "ball_speed_change": 900.0, "near": [{"p": STEAM}]},
                },
            },
            {"meta": {"stream": "ball_half", "scope": "team", "timing": {"start_time": 5.6}}},
            {
                "meta": {
                    "stream": "boost_respawn",
                    "scope": "player",
                    "timing": {"frame": 0, "time": 6.83, "type": "moment"},
                    "primary_player": STEAM,
                    "team_is_team_0": True,
                }
            },
        ]
    }
    monkeypatch.setattr(
        parse.subtr_actor,
        "get_ndarray_with_info_from_replay_filepath",
        lambda path, g, p, fps: (meta, arr),
    )
    monkeypatch.setattr(parse.subtr_actor, "get_stats_events", lambda path: events)
    return meta, arr


# --- player_hash --------------------------------------------------------------


def test_hash_is_stable_and_short():
    assert player_hash(STEAM, SALT) == player_hash(dict(STEAM), SALT)
    assert len(player_hash(STEAM, SALT)) == 12


def test_hash_depends_on_salt():
    assert player_hash(STEAM, SALT) != player_hash(STEAM, "other-salt")


def test_hash_separates_platforms():
    assert player_hash({"Steam": "1"}, SALT) != player_hash({"Epic": "1"}, SALT)


def test_hash_uses_online_id_not_display_name():
    renamed = {"PlayStation": {**PSN["PlayStation"], "name": "new-name"}}
    assert player_hash(PSN, SALT) == player_hash(renamed, SALT)


def test_hash_never_contains_the_raw_id():
    assert "76561198000000001" not in player_hash(STEAM, SALT)


@pytest.mark.parametrize("remote_id", [None, {}])
def test_missing_remote_id_is_unknown(remote_id):
    assert player_hash(remote_id, SALT) == "unknown"


# --- column names and salt ----------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Ball - position x", "ball_position_x"),
        ("boost level (raw replay units)", "boost_level_raw_replay_units"),
        ("any_jump_active", "any_jump_active"),
    ],
)
def test_column_names(raw, clean):
    assert parse._col(raw) == clean


def test_missing_salt_raises(monkeypatch):
    monkeypatch.setattr(parse, "load_dotenv", lambda: None)
    monkeypatch.delenv("PLAYER_ID_SALT", raising=False)
    with pytest.raises(RuntimeError, match="PLAYER_ID_SALT"):
        parse.player_salt()


# --- parse_frames / parse_events ----------------------------------------------


def test_frames_have_time_and_prefixed_player_columns(fake_replay, tmp_path):
    frames, _ = parse.parse_frames(tmp_path / "x.replay", SALT)
    assert list(frames.columns) == [
        "time",
        "ball_position_x",
        "ball_position_z",
        "p0_position_z",
        "p0_boost_level_raw_replay_units",
        "p1_position_z",
        "p1_boost_level_raw_replay_units",
    ]
    assert frames["time"].tolist() == pytest.approx([CLOCK_START + i / FPS for i in range(3)])
    assert frames["time"].dtype == np.float64
    assert frames["p0_position_z"].iloc[2] == 2044.0
    assert all(dtype == np.float32 for dtype in frames.dtypes.drop("time"))


def test_absent_car_becomes_nan_but_keeps_its_boost(fake_replay, tmp_path):
    _, arr = fake_replay
    arr[1, 5] = 0.0  # p1 position z in frame 1: the parser's value for "no car"
    frames, _ = parse.parse_frames(tmp_path / "x.replay", SALT)
    assert frames["p1_position_z"].isna().tolist() == [False, True, False]
    assert frames["p1_boost_level_raw_replay_units"].tolist() == [33.0, 34.0, 35.0]
    assert frames["p0_position_z"].notna().all()
    assert frames["ball_position_x"].iloc[0] == 0.0  # a zero in the ball columns is data


def test_missing_clock_column_raises(fake_replay, tmp_path):
    meta, _ = fake_replay
    meta["column_headers"]["global_headers"] = ["Ball - position x", "Ball - position z"]
    with pytest.raises(ValueError, match="current_time"):
        parse.parse_frames(tmp_path / "x.replay", SALT)


def test_players_are_hashed_in_team_order(fake_replay, tmp_path):
    _, players = parse.parse_frames(tmp_path / "x.replay", SALT)
    assert players["team"].tolist() == [0, 1]
    assert players["player"].tolist() == [player_hash(STEAM, SALT), player_hash(PSN, SALT)]
    assert "visible-name" not in players.to_string()


def test_roster_mismatch_raises(fake_replay, tmp_path):
    meta, _ = fake_replay
    meta["replay_meta"]["team_one"].append(player({"Epic": "x"}))
    with pytest.raises(ValueError, match="roster"):
        parse.parse_frames(tmp_path / "x.replay", SALT)


def test_events_become_segments(fake_replay, tmp_path):
    ev = parse.parse_events(tmp_path / "x.replay", SALT)
    flick, half = ev.iloc[0], ev.iloc[1]
    assert flick["stream"] == "flick"
    assert (flick["start_time"], flick["end_time"]) == (10.0, 10.5)
    assert flick["player"] == player_hash(PSN, SALT)
    assert flick["confidence"] == pytest.approx(0.57)
    assert pd.isna(half["player"])
    assert pd.isna(half["end_time"])


def test_moment_events_get_start_equal_to_end(fake_replay, tmp_path):
    moment = parse.parse_events(tmp_path / "x.replay", SALT).iloc[2]
    assert moment["stream"] == "boost_respawn"
    assert moment["start_time"] == moment["end_time"] == pytest.approx(6.83)
    assert moment["player"] == player_hash(STEAM, SALT)
    assert moment["start_frame"] == 0


def test_events_keep_the_parser_id_and_a_payload_without_raw_player_ids(fake_replay, tmp_path):
    ev = parse.parse_events(tmp_path / "x.replay", SALT)
    assert ev["id"].iloc[0] == "flick:300:0"
    payload = json.loads(ev["payload"].iloc[0])
    assert payload == {
        "player": player_hash(PSN, SALT),
        "ball_speed_change": 900.0,
        "near": [{"p": player_hash(STEAM, SALT)}],
    }
    assert "5479606092649864511" not in ev["payload"].iloc[0]
    assert pd.isna(ev["payload"].iloc[1])  # event without a payload


def test_parse_replay_writes_three_parquet_files(fake_replay, monkeypatch, tmp_path):
    monkeypatch.setattr(parse, "player_salt", lambda: SALT)
    out = parse.parse_replay(tmp_path / "abc.replay", out_dir=tmp_path / "interim")
    assert {k: p.name for k, p in out.items()} == {
        "frames": "abc.frames.parquet",
        "players": "abc.players.parquet",
        "events": "abc.events.parquet",
    }
    assert len(pd.read_parquet(out["frames"])) == 3
    assert len(pd.read_parquet(out["events"])) == 3
