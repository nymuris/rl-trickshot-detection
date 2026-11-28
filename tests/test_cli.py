"""Offline tests for the command line, with a fake ballchasing client."""

from __future__ import annotations

import pandas as pd
import pytest

from rl_mechanics import cli
from rl_mechanics.cli import main
from rl_mechanics.ingest import RateLimited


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
    monkeypatch.setattr(cli, "player_salt", lambda: "test-salt")
    monkeypatch.setattr(cli, "num_frames", lambda path: 5000)

    main(["fetch", "--n", "4", "--per-uploader", "2"])
    out = capsys.readouterr().out
    assert "skip bad: ValueError" in out
    assert "parsed 4 new replays, 1 failed" in out
    assert "skipped 1 already parsed, 1 uploader has enough" in out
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
    monkeypatch.setattr(cli, "player_salt", lambda: "test-salt")
    monkeypatch.setattr(cli, "num_frames", lambda path: 5000)

    main(["fetch", "--n", "3"])
    out = capsys.readouterr().out
    assert "stopped: daily limit reached" in out
    assert "parsed 1 new replays, 0 failed" in out
    assert pd.read_csv(tmp_path / "manifest.csv")["replay_id"].tolist() == ["a"]


def test_download_and_parse_does_not_parse_when_the_frame_count_fails(tmp_path, monkeypatch):
    class FakeBC:
        def download(self, rid, out_dir):
            return tmp_path / f"{rid}.replay"

    def broken_header(path):
        raise KeyError("NumFrames")

    parsed: list = []
    monkeypatch.setattr(cli, "num_frames", broken_header)
    monkeypatch.setattr(cli, "parse_replay", parsed.append)
    row = cli.download_and_parse(FakeBC(), {"replay_id": "x", "status": "ok"})  # type: ignore[arg-type]
    assert row["status"] == "failed"
    assert parsed == []  # no parsed files, so the next fetch tries it again


def test_who_was_right_counts_the_side_the_verdict_agrees_with():
    verdicts = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "verdict": ["y", "n", "y", ""]})
    key = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "rule": ["n", "n", "y", "n"]})
    # a: model said yes and was right; b: rule right; c: rule right; d: not reviewed
    assert cli.who_was_right(verdicts, key) == (
        "  where they disagree: model right on 1, rule right on 2 of 3"
    )
