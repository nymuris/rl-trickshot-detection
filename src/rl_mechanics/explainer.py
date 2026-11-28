"""A visual, interactive explainer of the project for people without machine-learning
background: a real replayed example, a threshold slider over the models' real scores,
and the hand-checked results. One standalone HTML file, e.g. for GitHub Pages.

rlm explainer   # docs/explainer.html
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from rl_mechanics.arena import car_axes, car_column
from rl_mechanics.figures import REVIEWED, example_ceiling_shot, example_flip_reset, real_share
from rl_mechanics.label import touch_labels
from rl_mechanics.parse import load_replay
from rl_mechanics.review import LABEL_DIR
from rl_mechanics.train import (
    AFTER,
    BEFORE,
    CONTACT,
    HISTORY,
    SHEETS,
    best_threshold,
    feature_matrix,
    feature_names,
    human_counts,
    out_of_fold,
)

TEMPLATE = Path(__file__).with_name("explainer.html")
PAGE = Path("docs/explainer.html")
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def side_view(example: dict, before: float, after: float) -> dict:
    """Car and ball seen from the side around one touch: distance along the car's
    path and height per frame, the car's tilt, and which side its roof faces."""
    frames = load_replay(example["replay_id"])[0]
    window = frames[frames["time"].between(example["touch"] - before, example["touch"] + after)]
    slot = example["slot"]
    car = window[[car_column(slot, f"position_{a}") for a in "xyz"]].to_numpy()
    ball = window[[f"ball_position_{a}" for a in "xyz"]].to_numpy()
    path = _direction(car[-1, :2] - car[0, :2])
    rotation = (window[car_column(slot, f"rotation_{a}")].to_numpy() for a in "xyz")
    forward, _, up = car_axes(*rotation)
    tilt = np.arctan2(forward[:, 2], forward[:, :2] @ path)
    roof = -np.sin(tilt) * (up[:, :2] @ path) + np.cos(tilt) * up[:, 2]
    start = (car[:, :2] @ path).min()
    return {
        "t": np.round(window["time"].to_numpy() - example["touch"], 3).tolist(),
        "car": np.round(np.c_[car[:, :2] @ path - start, car[:, 2]]).tolist(),
        "ball": np.round(np.c_[ball[:, :2] @ path - start, ball[:, 2]]).tolist(),
        "angle": np.round(np.degrees(tilt), 1).tolist(),
        "up": np.round(up[:, 2], 2).tolist(),
        "roof": np.sign(roof).astype(int).tolist(),
    }


def _direction(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector)
    return vector / length if length else np.array([1.0, 0.0])


def model_results(touches: pd.DataFrame, labels: pd.DataFrame, label_dir: Path) -> dict:
    """Per mechanic: found, false alarms and missed at each threshold on unseen
    replays, the saved threshold, honest and leaky AP, and the human-check counts."""
    results = {}
    for mechanic in labels.columns:
        y = labels[mechanic]
        scores = out_of_fold(
            feature_matrix(touches, feature_names(mechanic)), y, touches["replay_id"]
        )
        threshold = best_threshold(y, scores)
        sheets = [label_dir / name for name in SHEETS[mechanic]]
        results[mechanic] = {
            "thresholds": THRESHOLDS.tolist(),
            "found_false_missed": [_outcomes(y.to_numpy(), scores >= t) for t in THRESHOLDS],
            "saved": round(threshold, 2),
            "ap": round(average_precision_score(y, scores), 2),
            "ap_leaky": round(_leaky_ap(touches, y), 2),
            "positives": int(y.sum()),
            "touches": len(y),
            "human": human_counts(touches, scores, y, sheets, threshold),
        }
    return results


def _outcomes(real: np.ndarray, said_yes: np.ndarray) -> list[int]:
    return [
        int((said_yes & real).sum()),
        int((said_yes & ~real).sum()),
        int((~said_yes & real).sum()),
    ]


def _leaky_ap(touches: pd.DataFrame, y: pd.Series) -> float:
    """AP of a model that also sees the columns its rule is made of: what leakage looks like."""
    x = feature_matrix(touches, CONTACT + HISTORY + BEFORE + AFTER)
    return float(average_precision_score(y, out_of_fold(x, y, touches["replay_id"])))


def explainer_data(touches: pd.DataFrame, label_dir: Path = LABEL_DIR) -> dict:
    labels = touch_labels(touches)
    return {
        "examples": {
            "ceiling_shot": side_view(example_ceiling_shot(label_dir), 2.0, 0.8),
            "flip_reset": side_view(example_flip_reset(touches, label_dir), 1.5, 1.0),
        },
        "models": model_results(touches, labels, label_dir),
        "reviewed": {
            mechanic: {source: real_share(label_dir / sheet) for source, sheet in sheets.items()}
            for mechanic, sheets in REVIEWED.items()
        },
        "replays": int(touches["replay_id"].nunique()),
    }


def write_explainer(touches: pd.DataFrame, out: Path = PAGE) -> Path:
    """Fill the page template with the data and write one standalone HTML file."""
    data = json.dumps(explainer_data(touches), separators=(",", ":")).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    page = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)
    out.write_text(page, encoding="utf-8", newline="\n")
    return out
