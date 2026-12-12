from __future__ import annotations

import argparse
import json

from hrc_slm.train import format as fmt


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="hrc_slm.train")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-sft", help="build the mixed SFT jsonl")
    b.add_argument("--cat", help="categorization rows (data/synth/*.jsonl)")
    b.add_argument("--cat-n", type=int)
    b.add_argument("--agent", action="append", help="teacher trajectories jsonl (repeatable)")
    b.add_argument("--agent-n", type=int)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--cat-prior", help="category weights YAML (e.g. configs/cat_prior_v2.yaml)")
    b.add_argument("--cat-floor", type=int, default=0, help="min rows per subcategory with --cat-prior")
    b.add_argument(
        "--agent-max-chars", type=int, help="drop whole trajectories longer than this (JSON chars)"
    )

    sub.add_parser("train", help="local CUDA training; extra args go to hrc_slm.train.train")

    s = sub.add_parser("sagemaker", help="launch a SageMaker training job")
    s.add_argument("--bucket", required=True)
    s.add_argument("--role-arn")
    s.add_argument("--job-name")
    s.add_argument("--data-dir", default="data/sft")
    s.add_argument("--instance", default="ml.g5.2xlarge")
    s.add_argument("--spot", action="store_true")
    s.add_argument("--max-runtime", type=int, default=8 * 3600, help="seconds")
    s.add_argument("--image", help="training image: 'repo:tag' in the DLC account, or a full image URI")
    s.add_argument("--hp", action="append", default=[], metavar="KEY=VALUE", help="training hyperparameter")
    s.add_argument(
        "--env", action="append", default=[], metavar="KEY=VALUE", help="container environment variable"
    )
    s.add_argument("--profile")
    s.add_argument("--region")

    for name in ("status", "logs"):
        p = sub.add_parser(name)
        p.add_argument("job_name")
        p.add_argument("--profile")
        p.add_argument("--region")

    a, rest = ap.parse_known_args(argv)
    if a.cmd == "train":
        from hrc_slm.train import train

        train.main(rest)
        return
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    if a.cmd == "build-sft":
        res = fmt.build_sft(
            a.out, a.cat, a.cat_n, a.agent, a.agent_n, a.seed, a.cat_prior, a.cat_floor, a.agent_max_chars
        )
        print(json.dumps(res))
    elif a.cmd == "sagemaker":
        from hrc_slm.train import sagemaker_job as sj

        hp = dict(kv.split("=", 1) for kv in a.hp)
        res = sj.launch(
            bucket=a.bucket,
            role_arn=a.role_arn,
            job_name=a.job_name,
            data_dir=a.data_dir,
            instance=a.instance,
            spot=a.spot,
            max_runtime=a.max_runtime,
            hyperparameters=hp,
            image=a.image,
            env=dict(kv.split("=", 1) for kv in a.env),
            profile=a.profile,
            region=a.region,
        )
        print(json.dumps(res, indent=2))
    else:
        from hrc_slm.train import sagemaker_job as sj

        if a.cmd == "status":
            print(json.dumps(sj.status(a.job_name, a.profile, a.region), indent=2))
        else:
            print("\n".join(sj.logs(a.job_name, a.profile, a.region)))


if __name__ == "__main__":
    main()
