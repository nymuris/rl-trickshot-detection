"""Tests for the README figures that need no parsed replays."""

from __future__ import annotations

import pandas as pd

from rl_mechanics.figures import REVIEWED, real_share, review_figure


def sheet_rows(verdicts: list[str], **extra: list[str]) -> pd.DataFrame:
    """A review sheet with one event per verdict, each far apart in time."""
    n = len(verdicts)
    times = [10.0 * (i + 1) for i in range(n)]
    columns = {"replay_id": "r1", "car": "blue", "start_time": times, "end_time": times}
    return pd.DataFrame(
        columns | {"event_id": [f"e{i}" for i in range(n)], "verdict": verdicts} | extra
    )


def test_real_share_leaves_out_guesses(tmp_path):
    sheet = tmp_path / "s.csv"
    notes = ["", "", "airborne at 900 uu, guessed", ""]
    sheet_rows(["y", "n", "y", "?"], note=notes).to_csv(sheet, index=False)
    assert real_share(sheet) == (1, 2)


def test_review_figure_draws_one_bar_per_sheet(tmp_path):
    for sheets in REVIEWED.values():
        for name in sheets.values():
            sheet_rows(["y", "y", "n"]).to_csv(tmp_path / name, index=False)
    fig = review_figure(tmp_path)
    assert len(fig.axes[0].patches) == 4
