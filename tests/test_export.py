"""Tests for the dataset export: what it holds, its metadata, and that the
schema documents every column."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from rl_mechanics.export import REPLAY_COLUMNS, VERSION, dataset, write_dataset
from rl_mechanics.features import touch_table
from synthetic import PLAYERS, frames, touch

SCHEMA = Path(__file__).parent.parent / "docs" / "schema.md"
MANIFEST = pd.DataFrame(
    {
        "replay_id": ["r1"],
        "date": ["2026-04-01T20:00:00Z"],
        "map": ["cs_day_p"],
        "min_rank": ["grand-champion"],
        "max_rank": ["grand-champion-2"],
        "uploader": ["hash-of-uploader"],
        "status": ["ok"],
    }
)


def synthetic_dataset(interim: Path, manifest: pd.DataFrame = MANIFEST) -> pd.DataFrame:
    """The export of one synthetic replay, saved to `interim` so the rules can read it."""
    z = np.r_[np.full(10, 17.0), np.full(20, 1000.0)]
    replay_frames = frames(z, np.pi, ball_z=1100.0)
    events = touch(5 + 25 / 30, tags=[("surface", "air"), ("kind", "control")])
    events["start_frame"] = 26
    interim.mkdir()
    for name, table in (("frames", replay_frames), ("players", PLAYERS), ("events", events)):
        table.to_parquet(interim / f"r1.{name}.parquet", index=False)
    touches = touch_table(replay_frames, PLAYERS, events)
    touches.insert(0, "replay_id", "r1")
    touches["event_id"] = "r1:" + touches["event_id"]
    return dataset(touches, manifest, interim)


def test_dataset_joins_replay_facts_and_labels_without_the_uploader(tmp_path):
    table = synthetic_dataset(tmp_path / "interim")
    assert list(table.columns[:5]) == ["replay_id", *REPLAY_COLUMNS.values()]
    assert table.loc[0, "min_rank"] == "grand-champion"
    assert "uploader" not in table
    assert table.loc[0, "flip_reset"]  # ball 100 uu under an upside-down car, in the air
    assert not table.loc[0, "ceiling_shot"]


def test_written_file_carries_version_and_schema(tmp_path):
    path = write_dataset(pd.DataFrame({"replay_id": ["r1"]}), tmp_path / "d.parquet")
    metadata = pq.ParquetFile(path).schema_arrow.metadata
    assert metadata[b"dataset_version"] == VERSION.encode()
    assert metadata[b"schema"] == b"docs/schema.md"


def test_schema_documents_every_column(tmp_path):
    documented = set(re.findall(r"`([a-z_<>]+)`", SCHEMA.read_text(encoding="utf-8")))
    for column in synthetic_dataset(tmp_path / "interim").columns:
        window_form = re.sub(r"_(m10|m05|p05|p10)$", "_<w>", column)
        assert column in documented or window_form in documented, column


def test_labels_stay_with_their_touch_when_rows_are_reordered(tmp_path):
    interim = tmp_path / "interim"
    z = np.r_[np.full(10, 17.0), np.full(20, 1000.0)]
    replay_frames = frames(z, np.pi, ball_z=1100.0)
    # two wheel touches 0.33 s apart: one reset, so only the first is labelled
    in_the_air = [("surface", "air")]
    events = pd.concat(
        [touch(5 + 15 / 30, tags=in_the_air), touch(5 + 25 / 30, tags=in_the_air)],
        ignore_index=True,
    )
    events = events.assign(id=["touch:16:0", "touch:26:0"], start_frame=[16, 26])
    interim.mkdir()
    for name, table in (("frames", replay_frames), ("players", PLAYERS), ("events", events)):
        table.to_parquet(interim / f"r1.{name}.parquet", index=False)
    touches = touch_table(replay_frames, PLAYERS, events)
    touches.insert(0, "replay_id", "r1")
    touches["event_id"] = "r1:" + touches["event_id"]
    table = dataset(touches.iloc[::-1], MANIFEST, interim)  # later touch first
    assert len(table) == len(touches)
    assert table.set_index("event_id")["flip_reset"].to_dict() == {
        "r1:touch:26:0": False,
        "r1:touch:16:0": True,
    }


def test_a_replay_missing_from_the_manifest_stops_the_export(tmp_path):
    with pytest.raises(ValueError, match="not in the manifest"):
        synthetic_dataset(tmp_path / "interim", manifest=MANIFEST.iloc[:0])


def test_schema_heading_names_the_dataset_version():
    assert f"(version {VERSION})" in SCHEMA.read_text(encoding="utf-8")
