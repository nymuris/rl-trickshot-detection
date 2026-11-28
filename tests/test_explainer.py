"""Tests for the explainer page generator."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from rl_mechanics import explainer
from rl_mechanics.explainer import _outcomes, write_explainer


def test_outcomes_count_found_false_alarms_and_missed():
    real = np.array([True, True, False, False])
    said_yes = np.array([True, False, True, False])
    assert _outcomes(real, said_yes) == [1, 1, 1]


def test_page_is_standalone_and_carries_its_data(tmp_path, monkeypatch):
    data = {"replays": 3, "note": "a </script> inside the data stays escaped"}
    monkeypatch.setattr(explainer, "explainer_data", lambda touches: data)
    page = write_explainer(pd.DataFrame(), tmp_path / "page.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    embedded = re.search(r'id="data">(.*?)</script>', page, re.S)
    assert embedded is not None
    assert json.loads(embedded.group(1)) == data
