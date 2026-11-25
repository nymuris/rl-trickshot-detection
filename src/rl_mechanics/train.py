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
# hand-checked sheets per mechanic; flip_reset.csv also holds unchecked guesses
SHEETS = {
    "ceiling_shot": ["ceiling_shot.csv", "ceiling_shot_missed.csv"],
    "flip_reset": ["flip_reset.csv", "flip_reset_rule.csv"],
}
TEAM = {"blue": 0, "orange": 1}


def feature_matrix(touches: pd.DataFrame) -> pd.DataFrame:
    numeric = touches.select_dtypes(include=["number", "bool"])
    return numeric.drop(columns=NOT_FEATURES, errors="ignore").astype(float)


def out_of_fold(x: pd.DataFrame, y: pd.Series, groups: pd.Series) -> np.ndarray:
    scores = np.zeros(len(y))
    for fit, held_out in GroupKFold(FOLDS).split(x, y, groups):
        model = HistGradientBoostingClassifier(random_state=0).fit(x.iloc[fit], y.iloc[fit])
        scores[held_out] = model.predict_proba(x.iloc[held_out])[:, 1]
    return scores


def human_check(
    touches: pd.DataFrame, scores: np.ndarray, rule: pd.Series, sheets: list[Path]
) -> tuple[int, int, int]:
    """(reviewed, model agrees, rule agrees) over the y/n verdicts in `sheets`.
    An event counts as found if a touch by that team within it is."""
    reviewed = model_ok = rule_ok = 0
    for sheet in sheets:
        if not sheet.exists():
            continue
        s = pd.read_csv(sheet, dtype={"verdict": str, "note": str})
        if "note" in s:
            s = s[~s["note"].fillna("").str.match(r"airborne|car only")]  # unchecked guesses
        for _, ev in s[s["verdict"].isin(["y", "n"])].iterrows():
            near = (
                (touches["replay_id"] == ev["replay_id"])
                & (touches["team"] == TEAM.get(ev["car"]))
                & touches["time"].between(ev["start_time"] - 1, ev["end_time"] + 0.2)
            ).to_numpy()
            real = ev["verdict"] == "y"
            reviewed += 1
            model_ok += bool((scores[near] >= THRESHOLD).any()) == real
            rule_ok += bool(rule[near].any()) == real
    return reviewed, model_ok, rule_ok


def train(touches: pd.DataFrame, label_dir: Path = LABEL_DIR, model_dir: Path = MODEL_DIR) -> str:
    """Score, report and save one model per mechanic. Returns the report."""
    labels = touch_labels(touches)
    x = feature_matrix(touches)
    lines = [f"{len(touches)} touches, {touches['replay_id'].nunique()} replays, {FOLDS} folds"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for mechanic in labels.columns:
        y = labels[mechanic]
        scores = out_of_fold(x, y, touches["replay_id"])
        said = scores >= THRESHOLD
        hit = int((said & y).sum())
        lines.append(
            f"{mechanic}: {int(y.sum())} by the rule; on unseen replays the model finds "
            f"{hit} of them ({hit / max(y.sum(), 1):.0%}) and {int(said.sum()) - hit} more, "
            f"average precision {average_precision_score(y, scores):.2f}"
        )
        sheets = [label_dir / name for name in SHEETS.get(mechanic, [])]
        n, model_ok, rule_ok = human_check(touches, scores, y, sheets)
        if n:
            lines.append(f"  your verdicts: model agrees on {model_ok} of {n}, rule on {rule_ok}")
        model = HistGradientBoostingClassifier(random_state=0).fit(x, y)
        joblib.dump({"model": model, "features": list(x.columns)}, model_dir / f"{mechanic}.joblib")
    return "\n".join(lines)
