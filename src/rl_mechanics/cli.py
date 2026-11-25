"""Command line: `rlm fetch`, `review`, `missed`, `score`, `touches`, `train`."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from rl_mechanics.features import PROCESSED_DIR, touch_tables
from rl_mechanics.ingest import MANIFEST, RAW_DIR, Ballchasing, RateLimited
from rl_mechanics.label import flip_reset_rule, missed_ceiling_shots
from rl_mechanics.parse import INTERIM_DIR, _salt, num_frames, parse_replay, player_hash
from rl_mechanics.review import LABEL_DIR, sample_for_review, score
from rl_mechanics.train import train


def manifest_row(rep: dict, salt: str) -> dict[str, Any]:
    """What the ballchasing listing says about one replay, without names or raw IDs."""
    steam_id = (rep.get("uploader") or {}).get("steam_id")
    return {
        "replay_id": rep["id"],
        "date": rep.get("date"),
        "uploaded": rep.get("created"),
        "playlist": rep.get("playlist_id"),
        "map": rep.get("map_code"),
        "duration": rep.get("duration"),  # s, the length of ballchasing's viewer timeline
        "frames": None,  # raw frames in the replay, filled in after download
        "min_rank": (rep.get("min_rank") or {}).get("id"),
        "max_rank": (rep.get("max_rank") or {}).get("id"),
        "uploader": player_hash({"Steam": steam_id}, salt) if steam_id else None,
        "parser": version("subtr-actor-py"),
        "status": "ok",
        "error": None,
    }


def read_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, dtype=str)
    return pd.DataFrame(columns=list(manifest_row({"id": ""}, "")), dtype=str)


def fetch(args: argparse.Namespace) -> None:
    """Download and parse replays that are not parsed yet. Every replay tried gets
    a row in the manifest; failed ones are tried again next time."""
    bc = Ballchasing()
    salt = _salt()
    manifest = read_manifest(MANIFEST)
    ok = manifest[manifest["status"] == "ok"]
    per_uploader = ok["uploader"].value_counts().to_dict()
    filters = {"playlist": args.playlist}
    if args.min_rank:
        filters["min_rank"] = args.min_rank
    if args.before:
        filters["replay_date_before"] = f"{args.before}T00:00:00Z"
    if args.after:
        filters["replay_date_after"] = f"{args.after}T00:00:00Z"

    done = failed = 0
    try:
        for rep in bc.list_replays(limit=args.n * 20, **filters):  # spare ones for skips
            if done >= args.n:
                break
            rid = rep["id"]
            if (INTERIM_DIR / f"{rid}.events.parquet").exists():
                continue
            row = manifest_row(rep, salt)
            # one person uploading in bulk must not become most of the dataset
            if per_uploader.get(row["uploader"], 0) >= args.per_uploader:
                continue
            try:
                path = bc.download(rid, RAW_DIR)
                parse_replay(path)
                row["frames"] = num_frames(path)
            except RateLimited:
                raise
            except Exception as e:  # one broken replay must not stop a batch
                failed += 1
                row.update(status="failed", error=f"{type(e).__name__}: {e}")
                print(f"  skip {rid}: {row['error']}")
            else:
                done += 1
                per_uploader[row["uploader"]] = per_uploader.get(row["uploader"], 0) + 1
                print(f"[{done}/{args.n}] {rid}")
            manifest = pd.concat(
                [manifest[manifest["replay_id"] != rid], pd.DataFrame([row]).astype(str)]
            )
            MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            manifest.to_csv(MANIFEST, index=False, lineterminator="\n")
    except RateLimited as e:
        print(f"stopped: {e}")
    print(f"parsed {done} new replays, {failed} failed")


def review(args: argparse.Namespace) -> None:
    rule = flip_reset_rule(touch_tables()) if args.stream == "flip_reset_rule" else None
    sheet = sample_for_review(args.stream, n=args.n, seed=args.seed, candidates=rule)
    print(f"review sheet: {sheet}")
    print("open each link, jump to watch_from, follow that car, set verdict to y or n")


def missed(args: argparse.Namespace) -> None:
    candidates = missed_ceiling_shots()
    sheet = sample_for_review("ceiling_shot_missed", n=len(candidates), candidates=candidates)
    print(f"{len(candidates)} possible ceiling shots the detector did not report: {sheet}")
    print("open each link, jump to watch_from, follow that car, set verdict to y or n")


def score_cmd(args: argparse.Namespace) -> None:
    sheet = LABEL_DIR / f"{args.stream}.csv"
    if not sheet.exists():
        raise SystemExit(f"no review sheet yet: run `rlm review {args.stream}` first")
    real, reviewed = score(sheet)
    print(f"{args.stream}: {real} of {reviewed} real")


def touches(args: argparse.Namespace) -> None:
    table = touch_tables()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "touches.parquet"
    table.to_parquet(out, index=False)
    print(f"{len(table)} touches from {table['replay_id'].nunique()} replays: {out}")


def train_cmd(args: argparse.Namespace) -> None:
    table = PROCESSED_DIR / "touches.parquet"
    if not table.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    print(train(pd.read_parquet(table)))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rlm", description="Rocket League mechanics detection")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download and parse replays from ballchasing")
    f.add_argument("--n", type=int, default=20, help="new replays to parse (default 20)")
    f.add_argument("--playlist", default="ranked-doubles")
    # ballchasing stopped recording ranks around May 2026, so the filter needs --before
    f.add_argument("--min-rank", default="grand-champion", help="default grand-champion")
    f.add_argument("--before", default="2026-05-01", help="upload date, default 2026-05-01")
    f.add_argument("--after", help="upload date, YYYY-MM-DD")
    f.add_argument(
        "--per-uploader", type=int, default=5, help="most replays from one uploader (default 5)"
    )
    f.set_defaults(func=fetch)

    r = sub.add_parser("review", help="sample events of one mechanic for hand-checking")
    r.add_argument(
        "stream", help="e.g. ceiling_shot, flip_reset, or flip_reset_rule (our own rule)"
    )
    r.add_argument("--n", type=int, default=50)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=review)

    m = sub.add_parser("missed", help="ceiling shots our own rule finds but the detector missed")
    m.set_defaults(func=missed)

    s = sub.add_parser("score", help="precision of a detector from your review verdicts")
    s.add_argument("stream")
    s.set_defaults(func=score_cmd)

    t = sub.add_parser("touches", help="one row per ball touch, from all parsed replays")
    t.set_defaults(func=touches)

    tr = sub.add_parser("train", help="train and check one model per mechanic on the touch table")
    tr.set_defaults(func=train_cmd)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
