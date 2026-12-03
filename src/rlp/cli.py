"""rlp run dev | run heldout | gate <split> | report"""

from __future__ import annotations

import argparse
import json
import sys

from . import config
from .lab import report, study


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rlp")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train, serve and compare every design on a split")
    r.add_argument("split", choices=["dev", "heldout"])
    g = sub.add_parser("gate", help="print the gate for a committed study; exit 1 if a model has no design that ships")
    g.add_argument("split", choices=["dev", "heldout"])
    sub.add_parser("report", help="regenerate REPORT.md, the README block and the dashboard data from reports/*.json")
    args = p.parse_args(argv)
    if args.cmd == "run":
        if args.split == "heldout":
            try:
                res = study.run_heldout_once()
            except study.HeldOutLocked as e:
                print(e, file=sys.stderr)
                return 3
        else:
            res = study.run_split("dev")
            study.write("dev", res)
        print(f"{args.split}: ships {res['gate']['chosen']}")
        return 0
    if args.cmd == "gate":
        path = config.REPORTS / f"{args.split}.json"
        if not path.exists():
            print(f"no {path.name}: run `rlp run {args.split}`", file=sys.stderr)
            return 2
        res = json.loads(path.read_text(encoding="utf-8"))
        for row in res["gate"]["rows"]:
            print(f"{'ships  ' if row['ships'] else 'blocked'}  {row['design']:<28} {'; '.join(row['reasons'])}")
        missing = [m for m, d in res["gate"]["chosen"].items() if d is None]
        print("chosen:", res["gate"]["chosen"])
        return 1 if missing else 0
    for path in report.write_all():
        print(f"wrote {path.relative_to(config.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
