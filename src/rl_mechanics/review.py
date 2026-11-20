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
from matplotlib.figure import Figure

from rl_mechanics.ingest import MANIFEST
from rl_mechanics.parse import INTERIM_DIR

LABEL_DIR = Path("labels")  # review sheets with the verdicts: hand-made, so kept in git
REVIEW_DIR = Path("data/review")  # event plots: rebuilt from the parsed replays
CEILING = 2044  # uu
PAD = 2.0  # seconds shown before and after an event
REPLAY_URL = "https://ballchasing.com/replay/{}"
VIEWER_FPS = 30  # fallback when the manifest lacks a replay's duration or frame count
LEAD = 3  # seconds: start watching before the event, which follows the setup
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


def viewer_time(frame: float, sec_per_frame: float = 1 / VIEWER_FPS) -> str:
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
    return dict(
        zip(m["replay_id"], m["duration"].astype(float) / m["frames"].astype(float), strict=True)
    )


def load_replay(replay_id: str, interim: Path = INTERIM_DIR):
    """Return (frames, players, events) for one parsed replay."""
    return tuple(
        pd.read_parquet(interim / f"{replay_id}.{kind}.parquet")
        for kind in ("frames", "players", "events")
    )


def all_events(stream: str, interim: Path = INTERIM_DIR) -> pd.DataFrame:
    """Every event of one stream across all parsed replays.

    event_id is the replay id plus the parser's own event id (stream:frame:n), so
    it does not depend on the order of the events table.
    """
    parts = []
    for path in sorted(interim.glob("*.events.parquet")):
        replay_id = path.name.removesuffix(".events.parquet")
        ev = pd.read_parquet(path)
        ev = ev[ev["stream"] == stream]
        ev.insert(0, "replay_id", replay_id)
        ev.insert(0, "event_id", replay_id + ":" + ev["id"])
        parts.append(ev)
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["event_id", "replay_id"])
    )


def plot_event(
    frames: pd.DataFrame, players: pd.DataFrame, events: pd.DataFrame, event: pd.Series
) -> Figure:
    """Height and car-ball distance around one event, with the player's touches marked."""
    start, end = float(event["start_time"]), float(event["end_time"])
    win = frames[frames["time"].between(start - PAD, end + PAD)]
    t = win["time"]

    slots = dict(zip(players["player"], players["slot"], strict=True))
    slot = slots.get(event["player"])
    touches = events[
        (events["stream"] == "touch")
        & (events["player"] == event["player"])
        & events["start_time"].between(t.min(), t.max())
    ]["start_time"]

    fig, (height, dist) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    height.plot(t, win["ball_position_z"], color="0.3", label="ball")
    height.axhline(CEILING, color="tab:orange", ls="--", lw=1, label="ceiling")
    height.set_ylabel("height (uu)")
    if slot is not None:
        car = [f"p{slot}_position_{a}" for a in "xyz"]
        ball = [f"ball_position_{a}" for a in "xyz"]
        height.plot(t, win[car[2]], color="tab:blue", label="car")
        gap = np.linalg.norm(win[car].to_numpy() - win[ball].to_numpy(), axis=1)
        dist.plot(t, gap, color="tab:blue")
    dist.set_ylabel("car-ball distance (uu)")
    dist.set_xlabel("replay time (s)")
    height.legend(loc="upper right", fontsize=8)

    for ax in (height, dist):
        ax.axvspan(start, max(end, start + 1 / 30), color="tab:red", alpha=0.15)
        for tt in touches:
            ax.axvline(tt, color="black", lw=0.8)
    fig.suptitle(f"{event['event_id']}  (red = event, black = touches)", fontsize=10)
    return fig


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
    existing = pd.read_csv(sheet, dtype=str) if sheet.exists() else pd.DataFrame(columns=COLUMNS)
    new = all_events(stream, interim) if candidates is None else candidates
    new = new[~new["event_id"].isin(existing["event_id"])]
    new = new.sample(n=min(n, len(new)), random_state=seed)

    png_dir = png_dir / stream
    png_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    spf = seconds_per_frame(manifest)
    rows = []
    for replay_id, group in new.groupby("replay_id"):
        frames, players, events = load_replay(str(replay_id), interim)
        sec = spf.get(str(replay_id), 1 / VIEWER_FPS)
        for _, ev in group.iterrows():
            png = png_dir / f"{ev['event_id'].replace(':', '_')}.png"
            fig = plot_event(frames, players, events, ev)
            fig.savefig(png, dpi=80)
            plt.close(fig)
            start = float(ev["start_time"])
            watch_from = viewer_time(max(0, ev["start_frame"] - LEAD / sec), sec)
            team = dict(zip(players["player"], players["team"], strict=True)).get(ev["player"])
            car = TEAM_COLOR.get(team, "") if team is not None else ""
            link = REPLAY_URL.format(replay_id)
            rows.append(
                [
                    ev["event_id"],
                    replay_id,
                    start,
                    ev["end_time"],
                    watch_from,
                    car,
                    link,
                    png.as_posix(),
                    "",
                ]
            )

    out = pd.concat([existing, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    out.to_csv(sheet, index=False, lineterminator="\n")
    return sheet


def score(sheet: Path) -> tuple[int, int]:
    """(real, reviewed): events marked y, and events marked y or n."""
    verdict = pd.read_csv(sheet, dtype=str)["verdict"].fillna("").str.strip().str.lower()
    return int((verdict == "y").sum()), int(verdict.isin(["y", "n"]).sum())
