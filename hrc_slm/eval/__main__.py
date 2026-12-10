from __future__ import annotations

import argparse

from hrc_slm.eval import categorize
from hrc_slm.eval.arms import make_arm


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hrc_slm.eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("categorize")
    c.add_argument("--data", required=True)
    c.add_argument("--arm", required=True, help="claude:<model> | openai-compat:<url>")
    c.add_argument("--limit", type=int)
    c.add_argument("--split")
    c.add_argument("--out-dir", default="results")
    c.add_argument("--runid")
    a = ap.parse_args(argv)
    rows = categorize.load_rows(a.data, a.split, a.limit)
    path = categorize.run(make_arm(a.arm), rows, a.out_dir, a.runid)
    print(path)


if __name__ == "__main__":
    main()
