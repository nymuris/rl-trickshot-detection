"""Figures for the README: how often reviewed events were real, the models'
precision-recall curves, and one example of each mechanic.

rlm figures   # docs/figures/*.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve

from rl_mechanics.arena import CEILING, car_column
from rl_mechanics.label import ceiling_rule, touch_labels
from rl_mechanics.parse import INTERIM_DIR, load_replay
from rl_mechanics.review import LABEL_DIR, read_verdicts
from rl_mechanics.train import (
    best_threshold,
    feature_matrix,
    feature_names,
    out_of_fold,
    reviewed_events,
)

FIGURE_DIR = Path("docs/figures")
OURS, THEIRS = "#257de0", "#f47230"  # reference palette slots 1 and 2, validated together
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"ceiling_shot": "Ceiling shot", "flip_reset": "Flip reset"}
COLORS = {"ceiling_shot": OURS, "flip_reset": THEIRS}
# reviewed sheets: the detector's events, and the events only our rule found
REVIEWED = {
    "ceiling_shot": {"detector": "ceiling_shot.csv", "rule": "ceiling_shot_missed.csv"},
    "flip_reset": {"detector": "flip_reset.csv", "rule": "flip_reset_rule.csv"},
}


def style(ax: Axes) -> None:
    """Recessive axes: no box, light grid behind the marks, muted tick labels."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def real_share(sheet: Path) -> tuple[int, int]:
    """(real, reviewed) among the human verdicts on a sheet, guesses left out."""
    events = reviewed_events([sheet])
    return int((events["verdict"] == "y").sum()), len(events)


def review_figure(label_dir: Path = LABEL_DIR) -> Figure:
    """Share of reviewed events that were real: subtr-actor's detector against our rule."""
    fig, ax = plt.subplots(figsize=(7.5, 2.8), layout="constrained")
    rows = list(REVIEWED.items())
    for row, (_, sheets) in enumerate(rows):
        for offset, (source, color, name) in enumerate(
            [("detector", THEIRS, "subtr-actor's detector"), ("rule", OURS, "our rule")]
        ):
            real, reviewed = real_share(label_dir / sheets[source])
            y = row - 0.2 + offset * 0.4
            ax.barh(y, real / reviewed, height=0.34, color=color, label=name if row == 0 else None)
            ax.text(
                real / reviewed + 0.01,
                y,
                f"{real} of {reviewed}",
                va="center",
                color=INK,
                fontsize=9,
            )
    ax.set_yticks(range(len(rows)), [NAMES[m] for m, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("Reviewed events that were real", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=2, frameon=False, fontsize=9)
    style(ax)
    ax.grid(axis="y", visible=False)
    return fig


def curves_figure(touches: pd.DataFrame) -> Figure:
    """Out-of-fold precision-recall of each model against its rule's labels."""
    labels = touch_labels(touches)
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    for mechanic in labels.columns:
        y = labels[mechanic]
        scores = out_of_fold(
            feature_matrix(touches, feature_names(mechanic)), y, touches["replay_id"]
        )
        precision, recall, _ = precision_recall_curve(y, scores)
        ap = average_precision_score(y, scores)
        color = COLORS[mechanic]
        ax.plot(
            recall, precision, color=color, linewidth=2, label=f"{NAMES[mechanic]} (AP {ap:.2f})"
        )
        said_yes = scores >= best_threshold(y, scores)
        point = ((said_yes & y).sum() / y.sum(), (said_yes & y).sum() / said_yes.sum())
        ax.plot(*point, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("recall", color=MUTED)
    ax.set_ylabel("precision", color=MUTED)
    ax.set_title(
        "Models on unseen replays, against the rules' labels\n(dot: the saved threshold)",
        loc="left",
        color=INK,
        fontsize=11,
    )
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    style(ax)
    return fig


def example_ceiling_shot(label_dir: Path = LABEL_DIR, interim: Path = INTERIM_DIR) -> dict:
    """The reviewed real ceiling shot hit highest: the clearest one to show."""
    verdicts = read_verdicts(label_dir / "ceiling_shot_missed.csv")
    shots = [
        _ceiling_shot(event, interim)
        for _, event in verdicts[verdicts["verdict"] == "y"].iterrows()
    ]
    return max(shots, key=lambda shot: shot["touch_height"])


def _ceiling_shot(event: pd.Series, interim: Path) -> dict:
    """Replay, slot, time of leaving the ceiling and of the touch, and the car's height then."""
    slot = int(event["event_id"].rsplit(":", 1)[1])
    frames, players, events = load_replay(event["replay_id"], interim)
    shots = ceiling_rule(frames, players, events)
    shot = shots[shots["id"] == event["event_id"].split(":", 1)[1]].iloc[0]
    at_touch = frames["time"].searchsorted(shot["end_time"])
    return {
        "replay_id": event["replay_id"],
        "slot": slot,
        "start": shot["start_time"],
        "touch": shot["end_time"],
        "touch_height": frames[car_column(slot, "position_z")].iloc[at_touch],
    }


def example_flip_reset(
    touches: pd.DataFrame, label_dir: Path = LABEL_DIR, interim: Path = INTERIM_DIR
) -> dict:
    """A reviewed real flip reset from our rule's sheet."""
    verdicts = read_verdicts(label_dir / "flip_reset_rule.csv")
    event = verdicts[verdicts["verdict"] == "y"].iloc[0]
    touch_id = event["event_id"].replace(":flip_reset_rule:", ":touch:")
    touch = touches[touches["event_id"] == touch_id].iloc[0]
    players = load_replay(event["replay_id"], interim)[1]
    slot = int(players.set_index("player").loc[touch["player"], "slot"])
    return {
        "replay_id": event["replay_id"],
        "slot": slot,
        "start": touch["time"],
        "touch": touch["time"],
    }


def plot_heights(ax: Axes, example: dict, title: str, interim: Path = INTERIM_DIR) -> None:
    """Car and ball height around one event, the ceiling and the touch marked."""
    frames = load_replay(example["replay_id"], interim)[0]
    window = frames[frames["time"].between(example["start"] - 1.5, example["touch"] + 1.0)]
    t = window["time"] - example["touch"]
    ax.axhline(CEILING, color=MUTED, linestyle="--", linewidth=1)
    ax.text(t.min(), CEILING + 40, "ceiling", color=MUTED, fontsize=8)
    ax.plot(t, window["ball_position_z"], color=MUTED, linewidth=2)
    ax.plot(t, window[car_column(example["slot"], "position_z")], color=OURS, linewidth=2)
    ax.axvline(0, color=INK, linewidth=1)
    ax.text(0.05, CEILING - 150, "touch", color=INK, fontsize=8)
    ax.text(
        t.iloc[-1],
        window["ball_position_z"].iloc[-1],
        "  ball",
        color=MUTED,
        fontsize=8,
        va="center",
    )
    car_z = window[car_column(example["slot"], "position_z")]
    ax.text(t.iloc[-1], car_z.iloc[-1], "  car", color=OURS, fontsize=8, va="center")
    ax.set_ylim(0, CEILING + 200)
    ax.set_xlabel("seconds from the touch", color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    style(ax)


def examples_figure(touches: pd.DataFrame) -> Figure:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    plot_heights(
        left, example_ceiling_shot(), "Ceiling shot: rides the ceiling, drops, hits the ball"
    )
    plot_heights(
        right, example_flip_reset(touches), "Flip reset: ball under the wheels, high in the air"
    )
    left.set_ylabel("height (uu)", color=MUTED)
    return fig


def save_figures(touches: pd.DataFrame, out: Path = FIGURE_DIR) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    figures = {
        "reviewed.png": review_figure(),
        "models.png": curves_figure(touches),
        "examples.png": examples_figure(touches),
    }
    paths = []
    for name, fig in figures.items():
        fig.savefig(out / name, dpi=150, facecolor="white")
        plt.close(fig)
        paths.append(out / name)
    return paths
