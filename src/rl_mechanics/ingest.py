"""ballchasing.com API client: list, inspect and download replays.

Free-tier limits: list 2/s and 500/h, download 1/s and 50 replays per day (UTC).
The token is read from BALLCHASING_TOKEN inside the .env.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

API = "https://ballchasing.com/api"
RAW_DIR = Path("data/raw")
MANIFEST = Path("data/manifest.csv")  # one row per replay tried, written by `rlm fetch`
MAX_WAIT = 60  # s: a longer Retry-After means a daily limit, so give up instead


class RateLimited(RuntimeError):
    """ballchasing asks to wait longer than MAX_WAIT, e.g. the daily download limit."""


class Ballchasing:
    def __init__(self, token: str | None = None, max_retries: int = 5):
        load_dotenv()
        token = token or os.environ.get("BALLCHASING_TOKEN")
        if not token:
            raise RuntimeError("BALLCHASING_TOKEN is not set (put it in .env)")
        self.session = requests.Session()
        self.session.headers["Authorization"] = token
        self.max_retries = max_retries
        self._last: dict[str, float] = {}

    def _get(self, path: str, kind: str, min_interval: float, **kw) -> requests.Response:
        url = path if path.startswith("http") else f"{API}{path}"
        for attempt in range(self.max_retries):
            wait = self._last.get(kind, 0) + min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last[kind] = time.monotonic()
            r = self.session.get(url, timeout=60, **kw)
            if r.status_code != 429:
                r.raise_for_status()
                return r
            wait = float(r.headers.get("Retry-After", 2 ** (attempt + 1)))
            if wait > MAX_WAIT:
                try:
                    reason = r.json()["error"]
                except Exception:
                    reason = f"retry after {wait:.0f} s"
                raise RateLimited(reason)
            time.sleep(wait)
        raise RuntimeError(f"rate limited after {self.max_retries} retries: {url}")

    def list_replays(self, limit: int = 50, **filters) -> Iterator[dict]:
        """Yield replay summaries. Filters map to API params, e.g.
        playlist="ranked-doubles", min_rank="grand-champion",
        replay_date_after="2026-09-01T00:00:00Z"."""
        query = {k.replace("_", "-"): v for k, v in filters.items()}
        query["count"] = min(limit, 200)
        params: dict[str, Any] | None = query
        url, seen = "/replays", 0
        while url and seen < limit:
            data = self._get(url, "list", 0.5, params=params).json()
            params = None  # the `next` URL already carries the query
            for rep in data.get("list", []):
                yield rep
                seen += 1
                if seen >= limit:
                    return
            url = data.get("next")

    def download(self, replay_id: str, out_dir: Path = RAW_DIR) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{replay_id}.replay"
        if path.exists() and path.stat().st_size > 0:
            return path
        r = self._get(f"/replays/{replay_id}/file", "download", 1.0)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return path
