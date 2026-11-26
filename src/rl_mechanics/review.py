"""Hand-check detected mechanics.

rlm review ceiling_shot --n 50   # labels/ceiling_shot.csv + PNGs in data/review/
(open each link, jump to watch_from, follow that car, set verdict to y or n)
rlm score ceiling_shot           # how many were real
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from rl_mechanics.arena import CEILING, FPS, car_column
from rl_mechanics.ingest import MANIFEST
from rl_mechanics.parse import INTERIM_DIR, all_events, load_replay

LABEL_DIR = Path("labels")  # review sheets with the verdicts: hand-made, so kept in git
REVIEW_DIR = Path("data/review")  # event plots: rebuilt from the parsed replays
PAD = 2.0  # s shown before and after an event
LEAD = 3  # s: start watching before the event, which follows the setup
REPLAY_URL = "https://ballchasing.com/replay/{}"
TEAM_COLOR = {0: "blue", 1: "orange"}
COLUMNS = [
    "event_id",
    "replay_id",
    "start_time",
    "end_time",
    "watch_from",
    "car",
    "link",
    "png",
    "verdict",
]
VERDICT = r"^(yes|no|y|n)(?![?\w/])"  # a verdict, not "nope", "n/a" or an unsure "y?"
VERDICT_CODE = {"yes": "y", "y": "y", "no": "n", "n": "n"}


def viewer_time(frame: float, sec_per_frame: float = 1 / FPS) -> str:
    """Position on the ballchasing viewer timeline for a raw replay frame, e.g. '1:20'."""
    if pd.isna(frame):
        return ""
    s = int(frame * sec_per_frame)
    return f"{s // 60}:{s % 60:02d}"


def seconds_per_frame(manifest: Path = MANIFEST) -> dict[str, float]:
    """Viewer seconds per raw frame, per replay. The viewer stretches a replay's
    frames over its duration, which is often about 29 frames per second, not 30."""
    if not manifest.exists():
        return {}
    m = pd.read_csv(manifest, dtype=str)
    if "frames" not in m:
        return {}
    m = m.dropna(subset=["duration", "frames"])
    rate = m["duration"].astype(float) / m["frames"].astype(float)
    return dict(zip(m["replay_id"], rate, strict=True))


def plot_event(
    frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame, event: pd.Series
) -> Figure:
    """Height and car-ball distance around one event, with the player's touches marked."""
    start, end = float(event["start_time"]), float(event["end_time"])
    window = frames[frames["time"].between(start - PAD, end + PAD)]
    slot = players.set_index("player")["slot"].get(event["player"])

    fig, (height, dist) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    _plot_heights(height, window, slot)
    _plot_distance(dist, window, slot)
    touches = _touch_times(events, event["player"], window["time"])
    for ax in (height, dist):
        _mark_event_and_touches(ax, start, end, touches)
    fig.suptitle(f"{event['event_id']}  (red = event, black = touches)", fontsize=10)
    return fig


def _plot_heights(ax: Axes, window: pd.DataFrame, slot: int | None) -> None:
    ax.plot(window["time"], window["ball_position_z"], color="0.3", label="ball")
    ax.axhline(CEILING, color="tab:orange", ls="--", lw=1, label="ceiling")
    if slot is not None:
        ax.plot(
            window["time"], window[car_column(slot, "position_z")], color="tab:blue", label="car"
        )
    ax.set_ylabel("height (uu)")
    ax.legend(loc="upper right", fontsize=8)


def _plot_distance(ax: Axes, window: pd.DataFrame, slot: int | None) -> None:
    if slot is not None:
        car = window[[car_column(slot, f"position_{a}") for a in "xyz"]].to_numpy()
        ball = window[[f"ball_position_{a}" for a in "xyz"]].to_numpy()
        ax.plot(window["time"], np.linalg.norm(car - ball, axis=1), color="tab:blue")
    ax.set_ylabel("car-ball distance (uu)")
    ax.set_xlabel("replay time (s)")


def _touch_times(events: pd.DataFrame, player: str, time: pd.Series) -> pd.Series:
    """Start times of the player's touches within the plotted time range."""
    touches = events[
        (events["stream"] == "touch")
        & (events["player"] == player)
        & events["start_time"].between(time.min(), time.max())
    ]
    return touches["start_time"]


def _mark_event_and_touches(ax: Axes, start: float, end: float, touches: pd.Series) -> None:
    ax.axvspan(start, max(end, start + 1 / FPS), color="tab:red", alpha=0.15)
    for touch in touches:
        ax.axvline(touch, color="black", lw=0.8)


def sample_for_review(
    stream: str,
    n: int = 50,
    seed: int = 0,
    interim: Path = INTERIM_DIR,
    label_dir: Path = LABEL_DIR,
    png_dir: Path = REVIEW_DIR,
    candidates: pd.DataFrame | None = None,
    manifest: Path = MANIFEST,
) -> Path:
    """Add up to n new events to the review sheet `<stream>.csv`. Keeps existing verdicts.
    The sheet goes to label_dir, one plot per event to png_dir/<stream>/.

    Events come from the detector stream `stream`, or from `candidates` if given
    (same columns as all_events: event_id, replay_id, start/end time, frame, player).
    """
    sheet = label_dir / f"{stream}.csv"
    existing = _read_sheet(sheet)
    events = all_events(stream, interim) if candidates is None else candidates
    new = _sample_new(events, existing, n, seed)

    png_dir = png_dir / stream
    png_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    rate = seconds_per_frame(manifest)
    rows = []
    for replay_id, group in new.groupby("replay_id"):
        frames, players, events = load_replay(str(replay_id), interim)
        sec_per_frame = rate.get(str(replay_id), 1 / FPS)
        for _, event in group.iterrows():
            png = png_dir / f"{event['event_id'].replace(':', '_')}.png"
            _save_figure(plot_event(frames, players, events, event), png)
            rows.append(_sheet_row(event, players, png, sec_per_frame))
    _write_sheet(sheet, existing, rows)
    return sheet


def _read_sheet(sheet: Path) -> pd.DataFrame:
    return pd.read_csv(sheet, dtype=str) if sheet.exists() else pd.DataFrame(columns=COLUMNS)


def _sample_new(events: pd.DataFrame, existing: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Up to n random events that are not on the sheet yet."""
    new = events[~events["event_id"].isin(existing["event_id"])]
    return new.sample(n=min(n, len(new)), random_state=seed)


def _save_figure(fig: Figure, png: Path) -> None:
    fig.savefig(png, dpi=80)
    plt.close(fig)


def _sheet_row(event: pd.Series, players: pd.DataFrame, png: Path, sec_per_frame: float) -> dict:
    watch_from = max(0, event["start_frame"] - LEAD / sec_per_frame)
    team = players.set_index("player")["team"].get(event["player"], -1)
    return {
        "event_id": event["event_id"],
        "replay_id": event["replay_id"],
        "start_time": float(event["start_time"]),
        "end_time": event["end_time"],
        "watch_from": viewer_time(watch_from, sec_per_frame),
        "car": TEAM_COLOR.get(team, ""),
        "link": REPLAY_URL.format(event["replay_id"]),
        "png": png.as_posix(),
        "verdict": "",
    }


def _write_sheet(sheet: Path, existing: pd.DataFrame, rows: list[dict]) -> None:
    out = pd.concat([existing, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    out.to_csv(sheet, index=False, lineterminator="\n")


def read_verdicts(sheet: Path) -> pd.DataFrame:
    """The sheet with one normalized `verdict` per row: y, n, or "" (blank or unclear).

    Generated sheets have a `verdict` column; the hand-made blind sheets free-text
    a `your_verdict`, e.g. "no frontal". Free text that does not start with yes or
    no, or that questions itself ("y?"), is left as "", so a doubtful note never
    counts as a verdict.
    """
    # only the text columns are forced: start_time/end_time must stay numeric
    table = pd.read_csv(sheet, dtype={"verdict": str, "your_verdict": str, "note": str})
    column = "verdict" if "verdict" in table else "your_verdict"
    leading = table[column].fillna("").str.strip().str.lower().str.extract(VERDICT, expand=False)
    return table.assign(verdict=leading.map(VERDICT_CODE).fillna(""))


def score(sheet: Path) -> tuple[int, int]:
    """(real, reviewed): events marked y, and events marked y or n."""
    verdict = read_verdicts(sheet)["verdict"]
    return int((verdict == "y").sum()), int(verdict.isin(["y", "n"]).sum())
