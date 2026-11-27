"""Find trick shots in one replay: our rules decide, the models add a score.

rlm detect <replay file or ballchasing id>

The rules are the label source and the only thing the human reviews support, so
they decide what is listed. The model's score sits next to each event, and
touches the model rates high but the rule rejects are listed apart: those are
the ones worth reviewing.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from rl_mechanics.arena import FPS
from rl_mechanics.features import touch_table
from rl_mechanics.ingest import RAW_DIR, Ballchasing
from rl_mechanics.label import touch_labels
from rl_mechanics.parse import INTERIM_DIR, load_replay, parse_replay
from rl_mechanics.review import TEAM_COLOR, seconds_per_frame, viewer_time
from rl_mechanics.train import MODEL_DIR, feature_matrix

DETECT_DIR = Path("data/detect")  # replays parsed only for `rlm detect`, kept out of the dataset
NAMES = {"ceiling_shot": "ceiling shot", "flip_reset": "flip reset"}
CANDIDATES = 5  # model-only touches listed per mechanic


def find_replay(
    replay: str, interim: Path = INTERIM_DIR, detect_dir: Path = DETECT_DIR
) -> tuple[str, Path]:
    """(replay id, folder it is parsed in) for a replay file or a ballchasing id.
    Parses or downloads it first if needed; a download uses one of the day's quota."""
    path = Path(replay)
    replay_id = path.stem if path.suffix == ".replay" else replay
    for folder in (interim, detect_dir):
        if (folder / f"{replay_id}.events.parquet").exists():
            return replay_id, folder
    if not path.exists():
        path = Ballchasing().download(replay_id, RAW_DIR)
    parse_replay(path, detect_dir)
    return replay_id, detect_dir


def replay_touches(replay_id: str, folder: Path) -> pd.DataFrame:
    """The touch table of one replay, with replay-wide event ids like `rlm touches`."""
    touches = touch_table(*load_replay(replay_id, folder))
    touches.insert(0, "replay_id", replay_id)
    touches["event_id"] = replay_id + ":" + touches["event_id"]
    return touches


def load_models(model_dir: Path = MODEL_DIR) -> dict[str, dict]:
    """Saved models by mechanic: {"model", "features", "threshold"}; missing ones are skipped."""
    return {
        mechanic: joblib.load(model_dir / f"{mechanic}.joblib")
        for mechanic in NAMES
        if (model_dir / f"{mechanic}.joblib").exists()
    }


def model_scores(touches: pd.DataFrame, models: dict[str, dict]) -> pd.DataFrame:
    """One score column per loaded model, aligned with the touches."""
    return pd.DataFrame(
        {
            mechanic: saved["model"].predict_proba(feature_matrix(touches, saved["features"]))[:, 1]
            for mechanic, saved in models.items()
        },
        index=touches.index,
    )


def detections(
    touches: pd.DataFrame, labels: pd.DataFrame, scores: pd.DataFrame, thresholds: dict[str, float]
) -> pd.DataFrame:
    """One row per touch the rule calls a mechanic, plus the touches the model
    rates at or above its threshold but the rule rejects (`by_rule` False)."""
    parts = []
    for mechanic in labels.columns:
        score = scores[mechanic] if mechanic in scores else pd.Series(np.nan, index=touches.index)
        by_rule = labels[mechanic]
        picked = list(touches.index[by_rule]) + list(
            _top_model_only(by_rule, score, thresholds.get(mechanic))
        )
        part = touches.loc[picked, ["time", "frame", "team"]]
        parts.append(
            part.assign(
                mechanic=mechanic,
                by_rule=by_rule[picked].to_numpy(),
                score=score[picked].to_numpy(),
            )
        )
    columns = ["mechanic", "by_rule", "time", "frame", "team", "score"]
    found = pd.concat(parts)[columns] if parts else pd.DataFrame(columns=columns)
    return found.sort_values(["mechanic", "time"], ignore_index=True)


def _top_model_only(by_rule: pd.Series, score: pd.Series, threshold: float | None) -> pd.Index:
    """The CANDIDATES highest-scoring touches at or above the threshold the rule rejects."""
    if threshold is None:
        return pd.Index([])
    model_only = ~by_rule & (score >= threshold)
    return score[model_only].sort_values(ascending=False).index[:CANDIDATES]


def report(replay_id: str, found: pd.DataFrame, sec_per_frame: float | None) -> str:
    """The detections as text, with times on the ballchasing viewer when known."""
    clock = "ballchasing viewer time" if sec_per_frame else "approximate: not on ballchasing"
    lines = [f"replay {replay_id}  (times: {clock})"]
    for mechanic, name in NAMES.items():
        mine = found[found["mechanic"] == mechanic]
        by_rule, model_only = mine[mine["by_rule"]], mine[~mine["by_rule"]]
        lines.append(f"{name}s by the rule: {len(by_rule)}")
        lines += [_line(row, sec_per_frame) for _, row in by_rule.iterrows()]
        if len(model_only):
            lines.append(f"  the model also rates these as {name}s (worth a look):")
            lines += ["  " + _line(row, sec_per_frame) for _, row in model_only.iterrows()]
    return "\n".join(lines)


def _line(row: pd.Series, sec_per_frame: float | None) -> str:
    score = "no model" if pd.isna(row["score"]) else f"model {row['score']:.2f}"
    when = viewer_time(row["frame"], sec_per_frame or 1 / FPS)
    return f"  {when:>6}  {TEAM_COLOR.get(row['team'], '?'):<6}  {score}"


def detect(replay: str) -> str:
    """Everything `rlm detect` does: find or parse the replay, run rules and models, report."""
    replay_id, folder = find_replay(replay)
    touches = replay_touches(replay_id, folder)
    if touches.empty:
        return f"replay {replay_id}: no touches"
    models = load_models()
    found = detections(
        touches,
        touch_labels(touches, folder),
        model_scores(touches, models),
        {mechanic: saved["threshold"] for mechanic, saved in models.items()},
    )
    text = report(replay_id, found, seconds_per_frame().get(replay_id))
    return "\n".join([text, *notes(models, in_training=folder == INTERIM_DIR)])


def notes(models: dict[str, dict], in_training: bool) -> list[str]:
    """What the reader must know to read the model scores."""
    if not models:
        return ["no trained models in models/: run `rlm train` for scores"]
    lines = ["the rules decide; model scores are hints, and the flip-reset model is weak"]
    if in_training:
        lines.append("this replay is in the training data, so its model scores are optimistic")
    return lines
