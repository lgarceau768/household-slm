"""uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth/ [--version v2]"""

from __future__ import annotations

import argparse
import json

from hrc_slm.synth.build import build, load_catalog_for


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hrc_slm.synth", description="Synthetic transaction generator")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate train/dev/test JSONL and stats.json")
    b.add_argument("--n", type=int, default=80000)
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("--out", default="data/synth/")
    b.add_argument(
        "--version",
        choices=["v1", "v2", "v3"],
        default="v1",
        help="v2 / v3: retrain catalog, templates, shapes",
    )
    b.add_argument(
        "--sample",
        default=None,
        help="also write a 50-row sample JSONL (e.g. tests/fixtures/synth_sample.jsonl)",
    )
    c = sub.add_parser("catalog", help="validate the brand catalog and print counts")
    c.add_argument("--version", choices=["v1", "v2", "v3"], default="v1")
    args = p.parse_args(argv)
    if args.cmd == "catalog":
        print(json.dumps(load_catalog_for(args.version).summary(), indent=2, ensure_ascii=False))
        return 0
    st = build(args.n, args.seed, args.out, args.sample, args.version)
    brief = {
        k: st[k]
        for k in ("total", "by_split", "by_issuer_format", "by_kind", "nonmerchant_rows", "brands_by_split")
    }
    brief["rejected_builtin_collisions"] = st["rejected_builtin_collisions"]
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    print(f"wrote {args.out} (stats.json has full counts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
