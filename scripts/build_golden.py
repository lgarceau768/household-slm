"""Build the private real-data golden set (data/private/golden*.jsonl). Prints counts only.

uv run python scripts/build_golden.py --data-dir /path/to/ledger/data
uv run python scripts/build_golden.py --hrc-db /path/to/hrc-export.sqlite
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hrc_slm.eval.golden import build

DEFAULT_DATA_DIR = "/Users/lgarceau/Code/personal/money/analysis/data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--data-dir", default=DEFAULT_DATA_DIR, help="dir with nov_ledger.csv and category_map*.csv"
    )
    ap.add_argument("--hrc-db", help="SQLite export of the live HRC DB; adds verified-label rows")
    ap.add_argument("--no-csv", action="store_true", help="skip the CSV ledger/maps (use only --hrc-db)")
    ap.add_argument("--train", default="data/synth/train.jsonl", help="train split used for meta.seen_brand")
    ap.add_argument("--out-dir", default="data/private")
    a = ap.parse_args(argv)
    stats = build(
        data_dir=None if a.no_csv else a.data_dir,
        hrc_db=a.hrc_db,
        train_path=a.train,
        out_dir=a.out_dir,
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
