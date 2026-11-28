"""Gradient-boosted trees on the touch table, one yes/no model per mechanic.

Trained on our rules' labels, without the columns a rule is a direct function
of, so the model cannot just copy the rule. Scores are out of fold: each touch
is scored by a model that never saw its replay. The report has one operating
point per mechanic — the out-of-fold threshold with the best F1 — and the human
check uses that same threshold, saved with the model.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import GroupKFold

from rl_mechanics.features import WINDOW, WINDOW_COLUMNS
from rl_mechanics.label import SAME_RESET, touch_labels
from rl_mechanics.review import LABEL_DIR, read_verdicts

MODEL_DIR = Path("models")
FOLDS = 5
L2 = 1.0
CONTACT = [
    "car_z",
    "car_speed",
    "car_vz",
    "car_up_z",
    "boost",
    "jump",
    "ball_z",
    "ball_speed",
    "ball_distance",
    "ball_forward",
    "ball_left",
    "ball_up",
]
# since_last_touch partly mirrors the label's one-per-contact step: a wheel touch
# right after another is labelled no. On its own it is at chance, so it is not a
# leak, but it does let the model learn the dedupe: read the flip-reset score with
# that in mind.
HISTORY = ["air_time", "ceiling_time", "since_last_touch"]
BEFORE = [f"{c}_{w}" for w, step in WINDOW.items() if step < 0 for c in WINDOW_COLUMNS]
AFTER = [f"{c}_{w}" for w, step in WINDOW.items() if step > 0 for c in WINDOW_COLUMNS]
# columns a rule is a direct function of, left out so the model cannot copy it:
# the flip-reset rule is the ball's offset in the car's frame (ball_distance is its
# length); a ceiling shot is nearly "ceiling_time shorter than air_time"
RULE_INPUTS = {
    "flip_reset": ["ball_up", "ball_forward", "ball_left", "ball_distance"],
    "ceiling_shot": ["ceiling_time"],
}
SHEETS = {  # hand-checked review sheets per mechanic
    # the *_blind sheets re-review events already on these under the same ids, so
    # listing them would add nothing; `rlm score` reads them on their own
    "ceiling_shot": ["ceiling_shot.csv", "ceiling_shot_missed.csv", "ceiling_shot_disagree.csv"],
    "flip_reset": ["flip_reset.csv", "flip_reset_rule.csv", "flip_reset_disagree.csv"],
}
TEAM = {"blue": 0, "orange": 1}
# notes that mean the verdict is not about the mechanic: a guess (flip_reset.csv)
# or a row that is a duplicate of another one (ceiling_shot.csv)
NOT_A_VERDICT = r"airborne|car only|duplicate"


def feature_names(mechanic: str, after: bool = True) -> list[str]:
    """The model's inputs; `after` adds the window after the touch (fine offline)."""
    names = CONTACT + HISTORY + BEFORE + (AFTER if after else [])
    return [n for n in names if n not in RULE_INPUTS.get(mechanic, [])]


def feature_matrix(touches: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    missing = [name for name in names if name not in touches]
    if missing:
        raise ValueError(f"touch table has no {', '.join(missing)}: run `rlm touches` again")
    return touches[names].astype(float)


def fit(x: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    # no early stopping: its validation split is random, so it would mix replays.
    # Without it the default fit is unstable on rare labels; l2 regularization steadies it.
    return HistGradientBoostingClassifier(
        early_stopping=False, l2_regularization=L2, random_state=0
    ).fit(x, y)


def out_of_fold(x: pd.DataFrame, y: pd.Series, groups: pd.Series) -> np.ndarray:
    scores = np.zeros(len(y))
    for train_rows, held_out in GroupKFold(FOLDS).split(x, y, groups):
        model = fit(x.iloc[train_rows], y.iloc[train_rows])
        scores[held_out] = model.predict_proba(x.iloc[held_out])[:, 1]
    return scores


def best_threshold(y: pd.Series, scores: np.ndarray) -> float:
    """The out-of-fold threshold with the best F1: the report's one operating point.

    Picked on the pooled out-of-fold scores, so each replay's labels help choose
    it and the precision and recall reported at it are slightly optimistic.
    """
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def at_threshold(y: pd.Series, scores: np.ndarray, threshold: float) -> tuple[float, float]:
    """(precision, recall) of `scores >= threshold`."""
    said_yes = scores >= threshold
    hits = int((said_yes & y.to_numpy()).sum())
    return hits / max(int(said_yes.sum()), 1), hits / max(int(y.sum()), 1)


def train(touches: pd.DataFrame, label_dir: Path = LABEL_DIR, model_dir: Path = MODEL_DIR) -> str:
    """Score, report and save one model per mechanic. Returns the report."""
    labels = touch_labels(touches)
    groups = touches["replay_id"]
    report = [f"{len(touches)} touches, {groups.nunique()} replays, {FOLDS} folds by replay"]
    model_dir.mkdir(parents=True, exist_ok=True)
    for mechanic in labels.columns:
        y = labels[mechanic]
        x = feature_matrix(touches, feature_names(mechanic))
        scores = out_of_fold(x, y, groups)
        threshold = best_threshold(y, scores)
        sheets = [label_dir / name for name in SHEETS.get(mechanic, [])]
        report += [
            f"{mechanic}: {rule_count(mechanic, y)}",
            "  unseen replays: " + score_summary(touches, mechanic, y, scores, threshold),
            f"  your verdicts at {threshold:.2f}: "
            + human_check(touches, scores, y, sheets, threshold),
        ]
        save_model(fit(x, y), list(x.columns), threshold, model_dir / f"{mechanic}.joblib")
    return "\n".join(report)


def score_summary(
    touches: pd.DataFrame, mechanic: str, y: pd.Series, scores: np.ndarray, threshold: float
) -> str:
    """Average precision with and without the window after the touch, and the
    precision and recall at the report's operating point."""
    x_before = feature_matrix(touches, feature_names(mechanic, after=False))
    before_only = out_of_fold(x_before, y, touches["replay_id"])
    precision, recall = at_threshold(y, scores, threshold)
    return (
        f"average precision {average_precision_score(y, scores):.2f}"
        f" ({average_precision_score(y, before_only):.2f} from before the touch only),"
        f" at threshold {threshold:.2f}: precision {precision:.0%}, recall {recall:.0%}"
    )


def rule_count(mechanic: str, y: pd.Series) -> str:
    """Positives in the unit the rule counts: a flip reset is a contact, not a touch."""
    unit = "resets" if mechanic == "flip_reset" else "touches"
    return f"{int(y.sum())} {unit} by the rule"


def human_check(
    touches: pd.DataFrame,
    scores: np.ndarray,
    rule: pd.Series,
    sheets: list[Path],
    threshold: float,
) -> str:
    """Agreement with the human y/n verdicts, next to always saying yes."""
    c = human_counts(touches, scores, rule, sheets, threshold)
    if not c["events"]:
        return "none"
    return (
        f"{c['events']} events ({c['yes']} yes, {c['events'] - c['yes']} no,"
        f" {c['skipped']} without a touch skipped):"
        f" model agrees on {c['model']}, rule on {c['rule']}, always-yes on {c['yes']}"
    )


def human_counts(
    touches: pd.DataFrame,
    scores: np.ndarray,
    rule: pd.Series,
    sheets: list[Path],
    threshold: float,
) -> dict[str, int]:
    """Reviewed events, how many were real, and how many the model and the rule got
    right. An event is found if a touch by that team within it is; events without a
    touch are skipped."""
    counts = dict.fromkeys(["events", "yes", "model", "rule", "skipped"], 0)
    for _, event in reviewed_events(sheets).iterrows():
        near = touches_during(touches, event)
        if not near.any():
            counts["skipped"] += 1
            continue
        real = event["verdict"] == "y"
        counts["events"] += 1
        counts["yes"] += real
        counts["model"] += bool((scores[near] >= threshold).any()) == real
        counts["rule"] += bool(rule[near].any()) == real
    return counts


def reviewed_events(sheets: list[Path]) -> pd.DataFrame:
    """Events with a human y/n verdict, one row per event.

    The same event can be on two sheets: the detector and our rule report one
    flip reset under different ids. Rows are deduplicated by event id and then by
    contact, so nothing is counted twice.
    """
    parts = []
    for sheet in sheets:
        if not sheet.exists():
            continue
        verdicts = read_verdicts(sheet)
        if "note" in verdicts:
            verdicts = verdicts[~verdicts["note"].fillna("").str.match(NOT_A_VERDICT)]
        parts.append(verdicts[verdicts["verdict"].isin(["y", "n"])])
    if not parts:
        return pd.DataFrame()
    events = pd.concat(parts, ignore_index=True)
    if "event_id" in events:
        events = events.drop_duplicates("event_id")
    return _first_per_contact(events)


def _first_per_contact(events: pd.DataFrame) -> pd.DataFrame:
    """Drop a row within SAME_RESET of an earlier row of the same replay and car:
    the detector and the rule give one contact two ids. The first row wins.

    The sheets carry only a team colour, so that is the key: two teammates' events
    less than SAME_RESET apart would merge. Rare, and the alternative is no dedupe.
    """
    keep: list[bool] = []
    seen: dict[tuple[object, str], list[float]] = {}
    for _, event in events.iterrows():
        key = (event["replay_id"], str(event["car"]))
        earlier = seen.setdefault(key, [])
        if all(abs(event["start_time"] - t) >= SAME_RESET for t in earlier):
            keep.append(True)
            earlier.append(event["start_time"])
        else:
            keep.append(False)
    return events[keep].reset_index(drop=True)


def touches_during(touches: pd.DataFrame, event: pd.Series) -> np.ndarray:
    """Mask of the touches by the event's team from 1 s before it to just after."""
    return (
        (touches["replay_id"] == event["replay_id"])
        & (touches["team"] == TEAM.get(event["car"]))
        & touches["time"].between(event["start_time"] - 1, event["end_time"] + 0.2)
    ).to_numpy()


def save_model(
    model: HistGradientBoostingClassifier, features: list[str], threshold: float, path: Path
) -> None:
    joblib.dump({"model": model, "features": features, "threshold": threshold}, path)


def disagreements(
    touches: pd.DataFrame, mechanic: str, per_side: int = 5, seed: int = 0
) -> pd.DataFrame:
    """Touches where the out-of-fold model and the rule disagree: up to `per_side`
    the model calls the mechanic and the rule does not, and as many the other way.

    Scores are out of fold, so the model never saw the replay it is judged on. A
    model-only touch close to a rule hit by the same player is left out: it is the
    same contact, not a disagreement about the mechanic. `rule` says which side the
    rule took (keep it away from the reviewer).
    """
    y = touch_labels(touches)[mechanic]
    scores = out_of_fold(feature_matrix(touches, feature_names(mechanic)), y, touches["replay_id"])
    said_yes = scores >= best_threshold(y, scores)
    model_only = said_yes & ~y.to_numpy() & ~near_rule_hit(touches, y)
    rule_only = y.to_numpy() & ~said_yes
    picked = pd.concat(
        [
            _sample(touches[model_only], per_side, seed).assign(rule="n"),
            _sample(touches[rule_only], per_side, seed).assign(rule="y"),
        ]
    )
    picked["model_score"] = pd.Series(scores, index=touches.index)[picked.index]
    return _as_review_events(picked).sample(frac=1, random_state=seed)  # mix the two kinds


def near_rule_hit(touches: pd.DataFrame, y: pd.Series, seconds: float = 1.0) -> np.ndarray:
    """Per touch: a rule hit by the same player lies within `seconds`."""
    near = np.zeros(len(touches), dtype=bool)
    times = touches["time"].to_numpy()
    for (replay_id, player), hits in touches[y].groupby(["replay_id", "player"])["time"]:
        same_player = (
            (touches["replay_id"] == replay_id) & (touches["player"] == player)
        ).to_numpy()
        for hit in hits:
            near |= same_player & (np.abs(times - hit) <= seconds)
    return near


def _sample(touches: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return touches.sample(n=min(n, len(touches)), random_state=seed)


def _as_review_events(picked: pd.DataFrame) -> pd.DataFrame:
    """The columns `sample_for_review` takes as candidates, plus the hidden key."""
    return pd.DataFrame(
        {
            "event_id": picked["event_id"],
            "replay_id": picked["replay_id"],
            "player": picked["player"],
            "start_time": picked["time"],
            "end_time": picked["time"],
            "start_frame": picked["frame"],
            "rule": picked["rule"],
            "model_score": picked["model_score"],
        }
    )
