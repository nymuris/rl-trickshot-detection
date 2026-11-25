"""ballchasing.com API client (list and download replays) and the manifest of
every replay tried.

Free-tier limits: list 2/s and 500/h, download 1/s and 50 replays per day (UTC).
The token is read from BALLCHASING_TOKEN inside the .env.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from rl_mechanics.parse import player_hash

API = "https://ballchasing.com/api"
RAW_DIR = Path("data/raw")
MANIFEST = Path("data/manifest.csv")  # one row per replay tried, written by `rlm fetch`
MAX_WAIT = 60  # s: a longer Retry-After means a daily limit, so give up instead


class RateLimited(RuntimeError):
    """ballchasing asks to wait longer than MAX_WAIT, e.g. the daily download limit."""


def _limit_reason(response: requests.Response, wait: float) -> str:
    """ballchasing's own explanation of a rate limit, e.g. 'daily limit reached: ...'."""
    try:
        return response.json()["error"]
    except Exception:
        return f"retry after {wait:.0f} s"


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
        """GET with calls of one kind spaced min_interval apart; short 429 waits are retried."""
        url = path if path.startswith("http") else f"{API}{path}"
        for attempt in range(self.max_retries):
            self._space_calls(kind, min_interval)
            r = self.session.get(url, timeout=60, **kw)
            if r.status_code != 429:
                r.raise_for_status()
                return r
            wait = float(r.headers.get("Retry-After", 2 ** (attempt + 1)))
            if wait > MAX_WAIT:
                raise RateLimited(_limit_reason(r, wait))
            time.sleep(wait)
        raise RuntimeError(f"rate limited after {self.max_retries} retries: {url}")

    def _space_calls(self, kind: str, min_interval: float) -> None:
        wait = self._last.get(kind, 0) + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last[kind] = time.monotonic()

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


def manifest_row(listing: dict, salt: str) -> dict[str, Any]:
    """What the ballchasing listing says about one replay, without names or raw IDs."""
    steam_id = (listing.get("uploader") or {}).get("steam_id")
    return {
        "replay_id": listing["id"],
        "date": listing.get("date"),
        "uploaded": listing.get("created"),
        "playlist": listing.get("playlist_id"),
        "map": listing.get("map_code"),
        "duration": listing.get("duration"),  # s, the length of ballchasing's viewer timeline
        "frames": None,  # raw frames in the replay, filled in after download
        "min_rank": (listing.get("min_rank") or {}).get("id"),
        "max_rank": (listing.get("max_rank") or {}).get("id"),
        "uploader": player_hash({"Steam": steam_id}, salt) if steam_id else None,
        "parser": version("subtr-actor-py"),
        "status": "ok",
        "error": None,
    }


def read_manifest(path: Path = MANIFEST) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype=str)
    return pd.DataFrame(columns=list(manifest_row({"id": ""}, "")), dtype=str)


def update_manifest(manifest: pd.DataFrame, row: dict, path: Path = MANIFEST) -> pd.DataFrame:
    """Replace the replay's row (or add it), write the file and return the new manifest."""
    others = manifest[manifest["replay_id"] != row["replay_id"]]
    manifest = pd.concat([others, pd.DataFrame([row]).astype(str)])
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False, lineterminator="\n")
    return manifest
