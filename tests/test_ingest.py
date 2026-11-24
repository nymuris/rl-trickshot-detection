"""Offline tests for the ballchasing client. A fake session stands in for HTTP."""

from __future__ import annotations

import pytest
import requests

from rl_mechanics import ingest
from rl_mechanics.ingest import API, Ballchasing


class FakeResponse:
    def __init__(self, status=200, json=None, content=b"", headers=None):
        self.status_code = status
        self._json = json
        self.content = content
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class FakeSession:
    """Returns queued responses in order and records every call."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.headers = {}

    def get(self, url, **kw):
        self.calls.append((url, kw))
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_env_and_no_sleep(monkeypatch):
    """Never read the real .env, never touch the network, never really sleep."""
    monkeypatch.setattr(ingest, "load_dotenv", lambda: None)
    monkeypatch.delenv("BALLCHASING_TOKEN", raising=False)
    sleeps: list[float] = []
    monkeypatch.setattr(ingest.time, "sleep", sleeps.append)
    return sleeps


def client(*responses: FakeResponse) -> tuple[Ballchasing, FakeSession]:
    bc = Ballchasing(token="test-token")
    fake = FakeSession(*responses)
    bc.session = fake  # type: ignore[assignment]
    return bc, fake


def test_missing_token_raises():
    with pytest.raises(RuntimeError, match="BALLCHASING_TOKEN"):
        Ballchasing()


def test_token_from_env_goes_into_auth_header(monkeypatch):
    monkeypatch.setenv("BALLCHASING_TOKEN", "from-env")
    assert Ballchasing().session.headers["Authorization"] == "from-env"


def first(bc: Ballchasing) -> dict:
    return next(bc.list_replays(limit=1))


def test_filters_become_dashed_params_and_count_is_capped():
    bc, session = client(FakeResponse(json={"list": [{"id": "a"}]}))
    list(bc.list_replays(limit=500, min_rank="grand-champion", replay_date_after="2026-01-01"))
    url, kw = session.calls[0]
    assert url == f"{API}/replays"
    params = kw["params"]
    assert params == {"min-rank": "grand-champion", "replay-date-after": "2026-01-01", "count": 200}


def test_list_follows_next_without_resending_params():
    bc, session = client(
        FakeResponse(json={"list": [{"id": "a"}, {"id": "b"}], "next": f"{API}/replays?after=b"}),
        FakeResponse(json={"list": [{"id": "c"}]}),
    )
    ids = [r["id"] for r in bc.list_replays(limit=10, playlist="ranked-doubles")]
    assert ids == ["a", "b", "c"]
    (url2, kw2) = session.calls[1]
    assert url2 == f"{API}/replays?after=b"
    assert kw2["params"] is None


def test_list_stops_at_limit_without_fetching_next_page():
    bc, session = client(FakeResponse(json={"list": [{"id": "a"}, {"id": "b"}], "next": "more"}))
    assert [r["id"] for r in bc.list_replays(limit=1)] == ["a"]
    assert len(session.calls) == 1


def test_429_retries_using_retry_after(no_env_and_no_sleep):
    bc, session = client(
        FakeResponse(status=429, headers={"Retry-After": "3"}),
        FakeResponse(json={"list": [{"id": "a"}]}),
    )
    assert first(bc) == {"id": "a"}
    assert 3.0 in no_env_and_no_sleep
    assert len(session.calls) == 2


def test_429_without_header_backs_off_exponentially(no_env_and_no_sleep):
    bc, _ = client(
        FakeResponse(status=429),
        FakeResponse(status=429),
        FakeResponse(json={"list": [{"id": "a"}]}),
    )
    first(bc)
    backoffs = [s for s in no_env_and_no_sleep if s >= 1]
    assert backoffs[:2] == [2.0, 4.0]


def test_gives_up_after_max_retries():
    bc, _ = client(*[FakeResponse(status=429, headers={"Retry-After": "0"})] * 5)
    with pytest.raises(RuntimeError, match="rate limited"):
        first(bc)


def test_daily_limit_raises_with_the_server_message(no_env_and_no_sleep):
    daily = {"error": "daily limit reached"}
    bc, session = client(FakeResponse(status=429, json=daily, headers={"Retry-After": "15379"}))
    with pytest.raises(ingest.RateLimited, match="daily limit reached"):
        first(bc)
    assert len(session.calls) == 1
    assert not [s for s in no_env_and_no_sleep if s > 1]


def test_other_http_errors_are_not_retried():
    bc, session = client(FakeResponse(status=404))
    with pytest.raises(requests.HTTPError):
        first(bc)
    assert len(session.calls) == 1


def test_calls_of_same_kind_are_spaced(monkeypatch, no_env_and_no_sleep):
    clock = iter([100.0, 100.0, 100.2, 100.2])  # second call comes 0.2 s after the first
    monkeypatch.setattr(ingest.time, "monotonic", lambda: next(clock))
    bc, _ = client(
        FakeResponse(json={"list": [{"id": "a"}]}), FakeResponse(json={"list": [{"id": "a"}]})
    )
    first(bc)
    first(bc)
    assert no_env_and_no_sleep == [pytest.approx(0.3)]  # list interval is 0.5 s


def test_download_writes_file_and_skips_existing(tmp_path):
    bc, session = client(FakeResponse(content=b"REPLAY"))
    path = bc.download("abc", out_dir=tmp_path)
    assert path == tmp_path / "abc.replay"
    assert path.read_bytes() == b"REPLAY"
    assert not (tmp_path / "abc.part").exists()
    assert session.calls[0][0] == f"{API}/replays/abc/file"

    assert bc.download("abc", out_dir=tmp_path) == path  # cached: no second request
    assert len(session.calls) == 1


def test_failed_download_leaves_no_file(tmp_path):
    bc, _ = client(FakeResponse(status=500))
    with pytest.raises(requests.HTTPError):
        bc.download("abc", out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []
