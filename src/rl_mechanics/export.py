"""The dataset as one versioned Parquet file: the touch table, our rules' labels
and a few facts per replay. Columns are documented in docs/schema.md.

rlm export   # data/processed/rl_mechanics_v<VERSION>.parquet
"""

from __future__ import annotations

from datetime import date
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rl_mechanics.features import PROCESSED_DIR
from rl_mechanics.ingest import read_manifest
from rl_mechanics.label import touch_labels
from rl_mechanics.parse import INTERIM_DIR

VERSION = "1"  # raise when a column or a label definition changes
DATASET = PROCESSED_DIR / f"rl_mechanics_v{VERSION}.parquet"
# replay facts from the ballchasing listing; the uploader is left out (player data)
REPLAY_COLUMNS = {
    "date": "replay_date",
    "map": "map",
    "min_rank": "min_rank",
    "max_rank": "max_rank",
}


def dataset(
    touches: pd.DataFrame, manifest: pd.DataFrame, interim: Path = INTERIM_DIR
) -> pd.DataFrame:
    """One row per touch: replay facts, the touch table, then the rule labels."""
    labelled = touches.join(touch_labels(touches, interim))  # aligned by index, not position
    replays = _replay_facts(manifest)
    _require_all_replays(touches, replays)
    table = labelled.merge(replays, on="replay_id", how="left", validate="many_to_one")
    first = ["replay_id", *REPLAY_COLUMNS.values()]
    return table[first + [c for c in labelled.columns if c != "replay_id"]]


def _require_all_replays(touches: pd.DataFrame, replays: pd.DataFrame) -> None:
    """A shipped dataset must not have touches without their replay's facts."""
    missing = set(touches["replay_id"]) - set(replays["replay_id"])
    if missing:
        raise ValueError(f"{len(missing)} replays are not in the manifest, e.g. {min(missing)}")


def _replay_facts(manifest: pd.DataFrame) -> pd.DataFrame:
    ok = manifest[manifest["status"] == "ok"]
    return (
        ok[["replay_id", *REPLAY_COLUMNS]]
        .rename(columns=REPLAY_COLUMNS)
        .drop_duplicates("replay_id")
    )


def write_dataset(table: pd.DataFrame, path: Path = DATASET) -> Path:
    """Write the table with its version, build date and parser version in the file's metadata."""
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    metadata = {
        b"dataset_version": VERSION.encode(),
        b"built": date.today().isoformat().encode(),
        b"parser": f"subtr-actor-py {version('subtr-actor-py')}".encode(),
        b"schema": b"docs/schema.md",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        arrow.replace_schema_metadata({**(arrow.schema.metadata or {}), **metadata}), path
    )
    return path


def export(touches: pd.DataFrame, path: Path = DATASET) -> Path:
    return write_dataset(dataset(touches, read_manifest()), path)
