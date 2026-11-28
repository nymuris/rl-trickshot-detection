"""Command line for the whole pipeline: fetch, touches, train, detect, export, and reviews."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from rl_mechanics.detect import detect
from rl_mechanics.explainer import write_explainer
from rl_mechanics.export import export
from rl_mechanics.features import TOUCH_TABLE, touch_tables
from rl_mechanics.figures import save_figures
from rl_mechanics.ingest import (
    MANIFEST,
    RAW_DIR,
    Ballchasing,
    RateLimited,
    manifest_row,
    read_manifest,
    update_manifest,
)
from rl_mechanics.label import flip_reset_rule, missed_ceiling_shots
from rl_mechanics.parse import INTERIM_DIR, num_frames, parse_replay, player_salt
from rl_mechanics.review import LABEL_DIR, REVIEW_DIR, read_verdicts, sample_for_review, score
from rl_mechanics.train import disagreements, train

# listings to page through at most; a few bulk uploaders fill most of the listing, so
# new replays can be 1000+ listings deep. 200 per call: well under the 500 calls/hour limit
MAX_LISTINGS = 20_000
REVIEW_HINT = "open each link, jump to watch_from, follow that car, set verdict to y or n"


def listing_filters(args: argparse.Namespace) -> dict[str, str]:
    filters = {"playlist": args.playlist}
    if args.min_rank:
        filters["min_rank"] = args.min_rank
    if args.before:
        filters["replay_date_before"] = f"{args.before}T00:00:00Z"
    if args.after:
        filters["replay_date_after"] = f"{args.after}T00:00:00Z"
    return filters


def uploader_counts(manifest: pd.DataFrame) -> Counter:
    """Replays parsed so far per uploader."""
    return Counter(manifest.loc[manifest["status"] == "ok", "uploader"].dropna())


def skip_reason(row: dict, per_uploader: Counter, cap: int) -> str | None:
    """Why the replay is not fetched, or None if it is wanted. An uploader with `cap`
    replays already is skipped, so one person uploading in bulk does not become most
    of the dataset."""
    if (INTERIM_DIR / f"{row['replay_id']}.events.parquet").exists():
        return "already parsed"
    if per_uploader[row["uploader"]] >= cap:
        return "uploader has enough"
    return None


def download_and_parse(client: Ballchasing, row: dict) -> dict:
    """The manifest row after trying the replay; a broken replay is marked failed.
    Parsing goes last: its output marks the replay as done, so nothing may fail after it."""
    try:
        path = client.download(row["replay_id"], RAW_DIR)
        frames = num_frames(path)
        parse_replay(path)
        return row | {"frames": frames}
    except RateLimited:
        raise
    except Exception as e:  # one broken replay must not stop a batch
        return row | {"status": "failed", "error": f"{type(e).__name__}: {e}"}


def cmd_fetch(args: argparse.Namespace) -> None:
    """Download and parse replays that are not parsed yet. Every replay tried gets
    a row in the manifest; failed ones are tried again next time."""
    client = Ballchasing()
    salt = player_salt()
    manifest = read_manifest(MANIFEST)
    per_uploader = uploader_counts(manifest)
    done = failed = 0
    skipped: Counter = Counter()
    try:
        for listing in client.list_replays(limit=MAX_LISTINGS, **listing_filters(args)):
            if done >= args.n:
                break
            row = manifest_row(listing, salt)
            reason = skip_reason(row, per_uploader, args.per_uploader)
            if reason:
                skipped[reason] += 1
                continue
            row = download_and_parse(client, row)
            if row["status"] == "ok":
                done += 1
                per_uploader[row["uploader"]] += 1
                print(f"[{done}/{args.n}] {row['replay_id']}")
            else:
                failed += 1
                print(f"  skip {row['replay_id']}: {row['error']}")
            manifest = update_manifest(manifest, row, MANIFEST)
    except RateLimited as e:
        print(f"stopped: {e}")
    print(f"parsed {done} new replays, {failed} failed")
    if skipped:
        print("skipped " + ", ".join(f"{n} {why}" for why, n in skipped.items()))


def cmd_review(args: argparse.Namespace) -> None:
    rule = flip_reset_rule(touch_tables()) if args.stream == "flip_reset_rule" else None
    sheet = sample_for_review(args.stream, n=args.n, seed=args.seed, candidates=rule)
    print(f"review sheet: {sheet}")
    print(REVIEW_HINT)


def cmd_missed(args: argparse.Namespace) -> None:
    candidates = missed_ceiling_shots()
    sheet = sample_for_review("ceiling_shot_missed", n=len(candidates), candidates=candidates)
    print(f"{len(candidates)} possible ceiling shots the detector did not report: {sheet}")
    print(REVIEW_HINT)


def cmd_score(args: argparse.Namespace) -> None:
    sheet = LABEL_DIR / f"{args.stream}.csv"
    if not sheet.exists():
        raise SystemExit(f"no review sheet yet: run `rlm review {args.stream}` first")
    real, reviewed = score(sheet)
    print(f"{args.stream}: {real} of {reviewed} real")
    key = disagreement_key(args.stream)
    if key.exists():
        print(who_was_right(read_verdicts(sheet), pd.read_csv(key)))


def disagreement_key(stream: str) -> Path:
    """Which side said yes on a disagreement sheet, kept out of labels/ while reviewing."""
    return REVIEW_DIR / f"{stream}_key.csv"


def who_was_right(verdicts: pd.DataFrame, key: pd.DataFrame) -> str:
    """On reviewed disagreements: how often the model, and how often the rule, was right."""
    reviewed = verdicts[verdicts["verdict"].isin(["y", "n"])].merge(key, on="event_id")
    model_right = int((reviewed["verdict"] != reviewed["rule"]).sum())
    return (
        f"  where they disagree: model right on {model_right}, "
        f"rule right on {len(reviewed) - model_right} of {len(reviewed)}"
    )


def cmd_disagree(args: argparse.Namespace) -> None:
    if not TOUCH_TABLE.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    touches = pd.read_parquet(TOUCH_TABLE)
    for mechanic in ("ceiling_shot", "flip_reset"):
        stream = f"{mechanic}_disagree"
        events = disagreements(touches, mechanic, per_side=args.per_side, seed=args.seed)
        save_key(events[["event_id", "rule", "model_score"]], disagreement_key(stream))
        sheet = sample_for_review(stream, n=len(events), candidates=events)
        print(f"{len(events)} events where model and rule disagree: {sheet}")
    print(REVIEW_HINT)
    print("judge only the mechanic; the sheet does not say who said yes")


def save_key(key: pd.DataFrame, path: Path) -> None:
    """Add to the key file; events already in it keep their first key."""
    if path.exists():
        key = pd.concat([pd.read_csv(path), key]).drop_duplicates("event_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(path, index=False, lineterminator="\n")


def cmd_touches(args: argparse.Namespace) -> None:
    table = touch_tables()
    TOUCH_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(TOUCH_TABLE, index=False)
    print(f"{len(table)} touches from {table['replay_id'].nunique()} replays: {TOUCH_TABLE}")


def cmd_train(args: argparse.Namespace) -> None:
    if not TOUCH_TABLE.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    print(train(pd.read_parquet(TOUCH_TABLE)))


def cmd_detect(args: argparse.Namespace) -> None:
    print(detect(args.replay))


def cmd_export(args: argparse.Namespace) -> None:
    if not TOUCH_TABLE.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    path = export(pd.read_parquet(TOUCH_TABLE))
    table = pd.read_parquet(path)
    print(f"{len(table)} touches from {table['replay_id'].nunique()} replays: {path}")


def cmd_figures(args: argparse.Namespace) -> None:
    if not TOUCH_TABLE.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    for path in save_figures(pd.read_parquet(TOUCH_TABLE)):
        print(path)


def cmd_explainer(args: argparse.Namespace) -> None:
    if not TOUCH_TABLE.exists():
        raise SystemExit("no touch table yet: run `rlm touches` first")
    print(write_explainer(pd.read_parquet(TOUCH_TABLE)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rlm", description="Rocket League mechanics detection")
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download and parse replays from ballchasing")
    fetch.add_argument("--n", type=int, default=20, help="new replays to parse (default 20)")
    fetch.add_argument("--playlist", default="ranked-doubles")
    # ballchasing stopped recording ranks around May 2026, so the filter needs --before
    fetch.add_argument("--min-rank", default="grand-champion", help="default grand-champion")
    fetch.add_argument("--before", default="2026-05-01", help="upload date, default 2026-05-01")
    fetch.add_argument("--after", help="upload date, YYYY-MM-DD")
    fetch.add_argument(
        "--per-uploader", type=int, default=5, help="most replays from one uploader (default 5)"
    )
    fetch.set_defaults(func=cmd_fetch)

    review = commands.add_parser("review", help="sample events of one mechanic for hand-checking")
    review.add_argument(
        "stream", help="e.g. ceiling_shot, flip_reset, or flip_reset_rule (our own rule)"
    )
    review.add_argument("--n", type=int, default=50)
    review.add_argument("--seed", type=int, default=0)
    review.set_defaults(func=cmd_review)

    missed = commands.add_parser("missed", help="ceiling shots our rule finds, the detector not")
    missed.set_defaults(func=cmd_missed)

    score_ = commands.add_parser("score", help="precision of a detector from your review verdicts")
    score_.add_argument("stream")
    score_.set_defaults(func=cmd_score)

    touches = commands.add_parser("touches", help="one row per ball touch, from all parsed replays")
    touches.set_defaults(func=cmd_touches)

    train_ = commands.add_parser("train", help="train and check one model per mechanic")
    train_.set_defaults(func=cmd_train)

    detect_ = commands.add_parser("detect", help="ceiling shots and flip resets in one replay")
    detect_.add_argument("replay", help="a .replay file or a ballchasing replay id")
    detect_.set_defaults(func=cmd_detect)

    export_ = commands.add_parser("export", help="the dataset as one versioned Parquet file")
    export_.set_defaults(func=cmd_export)

    disagree = commands.add_parser(
        "disagree", help="blind review sheets of events where model and rule disagree"
    )
    disagree.add_argument("--per-side", type=int, default=5, help="per mechanic and side")
    disagree.add_argument("--seed", type=int, default=0)
    disagree.set_defaults(func=cmd_disagree)

    figures = commands.add_parser("figures", help="the README's figures, in docs/figures/")
    figures.set_defaults(func=cmd_figures)

    explainer = commands.add_parser(
        "explainer", help="an interactive page explaining the results, in docs/"
    )
    explainer.set_defaults(func=cmd_explainer)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
