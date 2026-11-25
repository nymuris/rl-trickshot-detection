"""Gradient-boosted trees on the touch table, one yes/no model per mechanic.

Trained on our rules' labels. Scores are out of fold: each touch is scored by a
model that never saw its replay.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from rl_mechanics.label import touch_labels
from rl_mechanics.review import LABEL_DIR

MODEL_DIR = Path("models")
FOLDS = 5
THRESHOLD = 0.5
NOT_FEATURES = ["team", "time", "frame", "car_x", "car_y"]  # when and where, not how
# hand-checked review sheets per mechanic
SHEETS = {
    "ceiling_shot": ["ceiling_shot.csv", "ceiling_shot_missed.csv"],
    "flip_reset": ["flip_reset.csv", "flip_reset_rule.csv"],
}
TEAM = {"blue": 0, "orange": 1}
UNCHECKED = r"airborne|car only"  # notes of guessed verdicts in flip_reset.csv


def feature_matrix(touches: pd.DataFrame) -> pd.DataFrame:
    numeric = touches.select_dtypes(include=["number", "bool"])
    return numeric.drop(columns=NOT_FEATURES, errors="ignore").astype(float)


def out_of_fold(x: pd.DataFrame, y: pd.Series, groups: pd.Series) -> np.ndarray:
    scores = np.zeros(len(y))
    for train_rows, held_out in GroupKFold(FOLDS).split(x, y, groups):
        model = fit(x.iloc[train_rows], y.iloc[train_rows])
        scores[held_out] = model.predict_proba(x.iloc[held_out])[:, 1]
    return scores


def human_check(
    touches: pd.DataFrame, scores: np.ndarray, rule: pd.Series, sheets: list[Path]
) -> tuple[int, int, int]:
    """(reviewed, model agrees, rule agrees) over the y/n verdicts in `sheets`.
    An event counts as found if a touch by that team within it is."""
    reviewed = model_ok = rule_ok = 0
    for _, event in reviewed_events(sheets).iterrows():
        near = touches_during(touches, event)
        real = event["verdict"] == "y"
        reviewed += 1
        model_ok += bool((scores[near] >= THRESHOLD).any()) == real
        rule_ok += bool(rule[near].any()) == real
    return reviewed, model_ok, rule_ok


def reviewed_events(sheets: list[Path]) -> pd.DataFrame:
    """Events with a human y/n verdict, from the sheets that exist."""
    parts = []
    for sheet in sheets:
        if sheet.exists():
            verdicts = pd.read_csv(sheet, dtype={"verdict": str, "note": str})
            if "note" in verdicts:
                verdicts = verdicts[~verdicts["note"].fillna("").str.match(UNCHECKED)]
            parts.append(verdicts[verdicts["verdict"].isin(["y", "n"])])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def touches_during(touches: pd.DataFrame, event: pd.Series) -> np.ndarray:
    """Mask of the touches by the event's team from 1 s before it to just after."""
    return (
        (touches["replay_id"] == event["replay_id"])
        & (touches["team"] == TEAM.get(event["car"]))
        & touches["time"].between(event["start_time"] - 1, event["end_time"] + 0.2)
    ).to_numpy()


def train(touches: pd.DataFrame, label_dir: Path = LABEL_DIR, model_dir: Path = MODEL_DIR) -> str:
    """Score, report and save one model per mechanic. Returns the report."""
    labels = touch_labels(touches)
    x = feature_matrix(touches)
    report = [f"{len(touches)} touches, {touches['replay_id'].nunique()} replays, {FOLDS} folds"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for mechanic in labels.columns:
        y = labels[mechanic]
        scores = out_of_fold(x, y, touches["replay_id"])
        report.append(f"{mechanic}: " + rule_comparison(y, scores))
        sheets = [label_dir / name for name in SHEETS.get(mechanic, [])]
        reviewed, model_ok, rule_ok = human_check(touches, scores, y, sheets)
        if reviewed:
            report.append(
                f"  your verdicts: model agrees on {model_ok} of {reviewed}, rule on {rule_ok}"
            )
        save_model(fit(x, y), list(x.columns), model_dir / f"{mechanic}.joblib")
    return "\n".join(report)


def rule_comparison(rule: pd.Series, scores: np.ndarray) -> str:
    """How the out-of-fold scores compare with the rule's labels."""
    said_yes = scores >= THRESHOLD
    found = int((said_yes & rule).sum())
    extra = int(said_yes.sum()) - found
    return (
        f"{int(rule.sum())} by the rule; on unseen replays the model finds "
        f"{found} of them ({found / max(rule.sum(), 1):.0%}) and {extra} more, "
        f"average precision {average_precision_score(rule, scores):.2f}"
    )


def fit(x: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(random_state=0).fit(x, y)


def save_model(model: HistGradientBoostingClassifier, features: list[str], path: Path) -> None:
    joblib.dump({"model": model, "features": features}, path)
