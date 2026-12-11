from __future__ import annotations

import argparse
import json
from pathlib import Path

from hrc_slm.encoder import cascade, train


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hrc_slm.encoder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fine-tune on synth_v2 train, select on dev (local, $0)")
    t.add_argument("--config", default="configs/encoder.yaml")
    t.add_argument("--out-dir")
    t.add_argument("--lr", type=float)
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", type=int)
    t.add_argument("--train-limit", type=int)
    t.add_argument("--dev-limit", type=int)
    t.add_argument("--device", help="mps | cpu | cuda (default: mps if available)")
    c = sub.add_parser("cascade", help="merge saved encoder + fallback results by confidence (offline)")
    c.add_argument("--encoder", required=True)
    c.add_argument("--fallback", required=True)
    c.add_argument("--threshold", type=float, required=True, help="choose on dev (see dev-threshold)")
    c.add_argument("--runid", required=True)
    c.add_argument("--out-dir", help="default: the encoder file's directory")
    d = sub.add_parser("dev-threshold", help="lowest confidence threshold reaching --target on dev results")
    d.add_argument("--dev", required=True, help="encoder results file on the dev split")
    d.add_argument("--target", type=float, default=0.97)
    a = ap.parse_args(argv)
    if a.cmd == "cascade":
        print(cascade.run(a.encoder, a.fallback, a.threshold, a.runid, a.out_dir))
        return
    if a.cmd == "dev-threshold":
        rows = json.loads(Path(a.dev).read_text())["predictions"]
        print(cascade.dev_threshold(rows, a.target))
        return
    cfg = train.load_config(
        a.config,
        {
            "out_dir": a.out_dir,
            "lr": a.lr,
            "epochs": a.epochs,
            "batch_size": a.batch_size,
            "train_limit": a.train_limit,
            "dev_limit": a.dev_limit,
            "device": a.device,
        },
    )
    log = train.train(cfg)
    print(json.dumps({"out_dir": cfg["out_dir"], "best": log["best"], "minutes": log["train_minutes"]}))


if __name__ == "__main__":
    main()
