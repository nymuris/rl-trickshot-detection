"""Offline tests for review.py and the CLI, on small synthetic parsed replays."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_mechanics import cli, review
from rl_mechanics.cli import main
from rl_mechanics.ingest import RateLimited


def write_replay(interim, replay_id, events):
    """A 20 s two-player replay on a clock starting at 5 s, plus the given events."""
    t = 5 + np.arange(600) / 30
    frames = {"time": t}
    for prefix in ("ball_", "p0_", "p1_"):
        for a in "xyz":
            frames[f"{prefix}position_{a}"] = np.full_like(t, 100.0)
    interim.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frames).to_parquet(interim / f"{replay_id}.frames.parquet")
    pd.DataFrame({"slot": [0, 1], "team": [0, 1], "player": ["aaa", "bbb"]}).to_parquet(
        interim / f"{replay_id}.players.parquet"
    )
    events = [(*e, e[1] * 30, f"{e[0]}:{e[1] * 30:.0f}:0") for e in events]  # start_frame, id
    cols = ["stream", "start_time", "end_time", "player", "start_frame", "id"]
    pd.DataFrame(events, columns=cols).to_parquet(interim / f"{replay_id}.events.parquet")


@pytest.fixture
def interim(tmp_path):
    d = tmp_path / "interim"
    write_replay(
        d,
        "r1",
        [("touch", 9.0, 9.0, "aaa"), ("flick", 8.0, 9.0, "aaa"), ("flick", 15.0, 15.5, "bbb")],
    )
    write_replay(d, "r2", [("flick", 10.0, 10.0, None)])
    return d


def test_all_events_has_stable_ids(interim):
    ids = review.all_events("flick", interim)["event_id"].tolist()
    assert ids == ["r1:flick:240:0", "r1:flick:450:0", "r2:flick:300:0"]
    assert review.all_events("nope", interim).empty


@pytest.mark.parametrize("player", ["aaa", None])
def test_plot_event_with_and_without_player(interim, player):
    frames, players, events = review.load_replay("r1", interim)
    event = pd.Series(
        {"event_id": "r1:flick:240:0", "start_time": 8.0, "end_time": 9.0, "player": player}
    )
    fig = review.plot_event(frames, players, events, event)
    assert len(fig.axes) == 2
    review.plt.close(fig)


def test_resampling_keeps_verdicts_and_adds_only_new_events(interim, tmp_path):
    out, labels, manifest = tmp_path / "review", tmp_path / "labels", tmp_path / "manifest.csv"
    # r1's viewer plays 600 frames in 25 s (24 per second); r2 is not in the manifest
    pd.DataFrame({"replay_id": ["r1"], "duration": [25], "frames": [600]}).to_csv(manifest)
    kw = {"interim": interim, "label_dir": labels, "png_dir": out, "manifest": manifest}
    sheet = review.sample_for_review("flick", n=2, **kw)
    assert sheet == labels / "flick.csv"
    df = pd.read_csv(sheet, dtype=str)
    assert len(df) == 2
    assert len(list((out / "flick").glob("*.png"))) == 2
    df.loc[0, "verdict"] = "y"
    df.to_csv(sheet, index=False)

    review.sample_for_review("flick", n=10, **kw)
    after = pd.read_csv(sheet, dtype=str)
    assert len(after) == 3  # only one flick was left
    assert after.loc[0, "verdict"] == "y"
    rows = after.set_index("event_id")
    first = rows.loc["r1:flick:240:0"]
    assert (first["car"], first["watch_from"]) == ("blue", "0:07")  # frame 240 = 10 s, - 3 s
    assert rows.loc["r2:flick:300:0", "watch_from"] == "0:07"  # 30 per second: 10 s - 3 s
    assert rows.loc["r1:flick:450:0", "car"] == "orange"
    assert rows["car"].isna()["r2:flick:300:0"]  # event without a player


def test_score(tmp_path):
    sheet = tmp_path / "x.csv"
    pd.DataFrame({"verdict": ["y", "Y ", "n", None]}).to_csv(sheet, index=False)
    assert review.score(sheet) == (2, 3)


def test_cli_score(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="rlm review flick"):
        main(["score", "flick"])

    (tmp_path / "labels").mkdir()
    pd.DataFrame({"verdict": ["y", "n"]}).to_csv("labels/flick.csv", index=False)
    main(["score", "flick"])
    assert "flick: 1 of 2 real" in capsys.readouterr().out


def test_cli_fetch_skips_parsed_and_survives_broken_replays(tmp_path, monkeypatch, capsys):
    interim = tmp_path / "interim"
    interim.mkdir()
    (interim / "old.events.parquet").touch()  # already parsed

    def listed(rid, steam_id="1"):
        return {"id": rid, "map_code": "cs_day_p", "uploader": {"steam_id": steam_id, "name": "N"}}

    class FakeBC:
        def list_replays(self, limit, **filters):
            yield from (listed(i) for i in ["old", "bad", "a"])
            yield from (listed(i, "2") for i in ["bulk1", "bulk2", "bulk3"])
            yield from (listed(i, "3") for i in ["b", "c"])

        def download(self, rid, out_dir):
            return tmp_path / f"{rid}.replay"

    def fake_parse(path):
        if path.stem == "bad":
            raise ValueError("unsupported replay")

    monkeypatch.setattr(cli, "Ballchasing", FakeBC)
    monkeypatch.setattr(cli, "parse_replay", fake_parse)
    monkeypatch.setattr(cli, "INTERIM_DIR", interim)
    monkeypatch.setattr(cli, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(cli, "_salt", lambda: "test-salt")
    monkeypatch.setattr(cli, "num_frames", lambda path: 5000)

    main(["fetch", "--n", "4", "--per-uploader", "2"])
    out = capsys.readouterr().out
    assert "skip bad: ValueError" in out
    assert "parsed 4 new replays, 1 failed" in out
    assert "[4/4] b" in out
    assert "bulk3" not in out  # third replay of the same uploader
    assert " c\n" not in out

    rows = pd.read_csv(tmp_path / "manifest.csv", dtype=str).set_index("replay_id").to_dict("index")
    assert list(rows) == ["bad", "a", "bulk1", "bulk2", "b"]
    assert rows["bad"]["status"] == "failed"
    assert rows["bad"]["error"] == "ValueError: unsupported replay"
    assert (rows["a"]["status"], rows["a"]["map"], rows["a"]["frames"]) == (
        "ok",
        "cs_day_p",
        "5000",
    )
    assert pd.isna(rows["bad"]["frames"])
    assert len(rows["a"]["uploader"]) == 12  # hashed, like players
    assert rows["a"]["uploader"] != rows["b"]["uploader"]

    main(["fetch", "--n", "1", "--per-uploader", "2"])  # failed replays are tried again
    assert "skip bad: ValueError" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "manifest.csv")) == 5  # still one row per replay


def test_cli_fetch_stops_at_the_daily_limit(tmp_path, monkeypatch, capsys):
    class FakeBC:
        def list_replays(self, limit, **filters):
            yield from ({"id": i, "uploader": {"steam_id": i}} for i in ["a", "b", "c"])

        def download(self, rid, out_dir):
            if rid != "a":
                raise RateLimited("daily limit reached")
            return tmp_path / f"{rid}.replay"

    monkeypatch.setattr(cli, "Ballchasing", FakeBC)
    monkeypatch.setattr(cli, "parse_replay", lambda path: None)
    monkeypatch.setattr(cli, "INTERIM_DIR", tmp_path)
    monkeypatch.setattr(cli, "MANIFEST", tmp_path / "manifest.csv")
    monkeypatch.setattr(cli, "_salt", lambda: "test-salt")
    monkeypatch.setattr(cli, "num_frames", lambda path: 5000)

    main(["fetch", "--n", "3"])
    out = capsys.readouterr().out
    assert "stopped: daily limit reached" in out
    assert "parsed 1 new replays, 0 failed" in out
    assert pd.read_csv(tmp_path / "manifest.csv")["replay_id"].tolist() == ["a"]


def test_viewer_time():
    assert review.viewer_time(717) == "0:23"  # goal 1 of a real replay, seen at 0:24
    assert review.viewer_time(1616) == "0:53"  # goal 2, seen at 0:54
    assert review.viewer_time(float("nan")) == ""
    # a replay whose 9791 frames the viewer shows over 340 s: a shot at frame 7546, seen at 4:22
    assert review.viewer_time(7546, 340 / 9791) == "4:22"
