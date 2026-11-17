"""Command line: `rlm fetch`, `rlm review`, `rlm score`. Run `rlm <command> -h` for options."""

from __future__ import annotations

import argparse

from rl_mechanics.ingest import RAW_DIR, Ballchasing
from rl_mechanics.label import missed_ceiling_shots
from rl_mechanics.parse import INTERIM_DIR, parse_replay
from rl_mechanics.review import REVIEW_DIR, sample_for_review, score


def fetch(args: argparse.Namespace) -> None:
    """Download and parse replays that are not parsed yet."""
    bc = Ballchasing()
    filters = {"playlist": args.playlist}
    if args.min_rank:
        filters["min_rank"] = args.min_rank
    if args.before:
        filters["replay_date_before"] = f"{args.before}T00:00:00Z"
    if args.after:
        filters["replay_date_after"] = f"{args.after}T00:00:00Z"

    done = failed = 0
    for rep in bc.list_replays(limit=args.n * 3, **filters):  # spare ones for skips/failures
        if done >= args.n:
            break
        rid = rep["id"]
        if (INTERIM_DIR / f"{rid}.events.parquet").exists():
            continue
        try:
            parse_replay(bc.download(rid, RAW_DIR))
        except Exception as e:  # one broken replay must not stop a batch
            failed += 1
            print(f"  skip {rid}: {type(e).__name__}: {e}")
            continue
        done += 1
        print(f"[{done}/{args.n}] {rid}")
    print(f"parsed {done} new replays, {failed} failed")


def review(args: argparse.Namespace) -> None:
    sheet = sample_for_review(args.stream, n=args.n, seed=args.seed)
    print(f"review sheet: {sheet}")
    print("open each link, jump to watch_from, follow that car, set verdict to y or n")


def missed(args: argparse.Namespace) -> None:
    candidates = missed_ceiling_shots()
    sheet = sample_for_review("ceiling_shot_missed", n=len(candidates), candidates=candidates)
    print(f"{len(candidates)} possible ceiling shots the detector did not report: {sheet}")
    print("open each link, jump to watch_from, follow that car, set verdict to y or n")


def score_cmd(args: argparse.Namespace) -> None:
    sheet = REVIEW_DIR / f"{args.stream}.csv"
    if not sheet.exists():
        raise SystemExit(f"no review sheet yet: run `rlm review {args.stream}` first")
    real, reviewed = score(sheet)
    print(f"{args.stream}: {real} of {reviewed} real")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="rlm", description="Rocket League mechanics detection")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download and parse replays from ballchasing")
    f.add_argument("--n", type=int, default=20, help="new replays to parse (default 20)")
    f.add_argument("--playlist", default="ranked-doubles")
    f.add_argument("--min-rank", help="e.g. grand-champion (only works before ~May 2026)")
    f.add_argument("--before", help="upload date, YYYY-MM-DD")
    f.add_argument("--after", help="upload date, YYYY-MM-DD")
    f.set_defaults(func=fetch)

    r = sub.add_parser("review", help="sample events of one mechanic for hand-checking")
    r.add_argument("stream", help="e.g. ceiling_shot, flick, air_dribble, flip_reset")
    r.add_argument("--n", type=int, default=50)
    r.add_argument("--seed", type=int, default=0)
    r.set_defaults(func=review)

    m = sub.add_parser("missed", help="ceiling shots our own rule finds but the detector missed")
    m.set_defaults(func=missed)

    s = sub.add_parser("score", help="precision of a detector from your review verdicts")
    s.add_argument("stream")
    s.set_defaults(func=score_cmd)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
