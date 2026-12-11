"""CLI: uv run python -m hrc_slm.serve {package,deploy,status,invoke,teardown} ..."""

from __future__ import annotations

import argparse
import json
import os
import sys

from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.aws import resolve_region


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hrc_slm.serve", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--endpoint", default="hrc-slm-qwen3-8b")
        sp.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
        sp.add_argument("--region", help="AWS region (default: env AWS_REGION, then us-east-1)")

    pk = sub.add_parser("package", help="upload a local merged model dir to S3 (or validate an S3 prefix)")
    pk.add_argument("--model-dir", required=True, help="local dir or s3:// prefix")
    pk.add_argument("--s3-prefix", help="destination s3://bucket/path/ for a local dir")
    common(pk)

    d = sub.add_parser("deploy", help="create model, endpoint, autoscaling and alarms")
    d.add_argument("--model-s3", required=True, help="s3:// prefix of the uncompressed merged model")
    d.add_argument("--instance", default=sm.DEFAULT_INSTANCE)
    d.add_argument(
        "--role-arn",
        default=os.environ.get("HRC_SLM_SAGEMAKER_ROLE_ARN") or os.environ.get("HRC_SLM_ROLE_ARN"),
    )
    d.add_argument("--scale-to-zero", action="store_true", help="inference-component mode, 0..2 copies")
    d.add_argument("--alarm-sns", help="SNS topic ARN notified by the alarms")
    d.add_argument(
        "--max-instances",
        type=int,
        default=2,
        help="autoscaling ceiling; use 1 for evals (load scales out to a second GPU that bills until scale-in)",
    )
    d.add_argument("--no-wait", action="store_true")
    common(d)

    common(sub.add_parser("status", help="show endpoint status"))
    iv = sub.add_parser("invoke", help="send one question to the endpoint")
    iv.add_argument("question")
    common(iv)
    common(sub.add_parser("teardown", help="delete endpoint, config, model, scaling and alarms"))
    return p


def main(argv: list[str] | None = None, clients: sm.Clients | None = None) -> int:
    a = _parser().parse_args(argv)
    region = resolve_region(a.region)

    def get_clients() -> sm.Clients:
        return clients or sm.make_clients(a.profile, region)

    if a.cmd == "package":
        print(sm.package(get_clients(), a.model_dir, a.s3_prefix))
    elif a.cmd == "deploy":
        if not a.role_arn:
            print("error: --role-arn (or env HRC_SLM_SAGEMAKER_ROLE_ARN) is required", file=sys.stderr)
            return 2
        cfg = sm.DeployConfig(
            endpoint=a.endpoint,
            model_s3=a.model_s3,
            role_arn=a.role_arn,
            region=region,
            instance=a.instance,
            scale_to_zero=a.scale_to_zero,
            alarm_sns=a.alarm_sns,
            max_instances=a.max_instances,
        )
        print(json.dumps(sm.deploy(get_clients(), cfg, wait=not a.no_wait), indent=2))
    elif a.cmd == "status":
        print(json.dumps(sm.status(get_clients(), a.endpoint), indent=2))
    elif a.cmd == "teardown":
        for item in sm.teardown(get_clients(), a.endpoint):
            print("deleted", item)
    elif a.cmd == "invoke":
        from hrc_slm.serve.client import SageMakerChatClient

        rec = sm.RECORD_DIR / f"{a.endpoint}.json"
        ic = json.loads(rec.read_text()).get("inference_component") if rec.exists() else None
        client = SageMakerChatClient(a.endpoint, region, a.profile, ic)
        resp = client.chat([{"role": "user", "content": a.question}])
        if resp.get("thinking_stripped"):
            print(
                "warning: the reply contained a <think> block: the endpoint is not applying "
                "chat_template_kwargs enable_thinking=false, so serving differs from training",
                file=sys.stderr,
            )
        print(json.dumps(resp["choices"][0]["message"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
