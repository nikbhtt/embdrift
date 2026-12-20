"""embdrift command line.

    embdrift compare baseline.npz current.npz [--thresholds t.json] [--json out.json] [--md out.md] [--fail-on warn|drift]

Exit codes: 0 = below --fail-on, 1 = status at or above --fail-on, 2 = bad input.
"""
from __future__ import annotations

import argparse
import json
import sys

from .io import SnapshotError, load
from .report import LEVELS, Thresholds, compare, to_markdown


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="embdrift", description="Detect drift between two embedding snapshots.")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("current")
    c.add_argument("--thresholds", help="JSON file overriding default thresholds")
    c.add_argument("--json", help="write the full report as JSON here")
    c.add_argument("--md", help="write a markdown report here")
    c.add_argument("--fail-on", choices=["warn", "drift"], default="drift")
    c.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    try:
        th = Thresholds()
        if args.thresholds:
            with open(args.thresholds, encoding="utf-8") as fh:
                th = Thresholds.from_dict(json.load(fh))
        rep = compare(load(args.baseline), load(args.current), th, seed=args.seed)
    except (SnapshotError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    md = to_markdown(rep)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as fh:
            fh.write(md)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep.to_dict(), fh, indent=2)
    print(md, end="")
    return 1 if LEVELS[rep.status] >= LEVELS[args.fail_on] else 0


if __name__ == "__main__":
    sys.exit(main())
