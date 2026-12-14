"""CLI: uv run python -m hrc_slm.serve {package,deploy,status,invoke,smoke,teardown} ..."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve.aws import resolve_region


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hrc_slm.serve", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def model_flags(sp):
        sp.add_argument(
            "--model",
            choices=sorted(sm.PROFILES),
            default=sm.DEFAULT_PROFILE,
            help="serving profile (default %(default)s)",
        )

    def reasoning_flag(sp):
        sp.add_argument(
            "--reasoning",
            choices=sm.REASONING_EFFORTS,
            default="off",
            help="thinking off (default) or a Qwen4 reasoning effort; replaces enable_thinking=false",
        )

    def common(sp):
        sp.add_argument("--endpoint", default="hrc-slm-qwen3-8b")
        sp.add_argument("--profile", help="AWS profile (default: env AWS_PROFILE)")
        sp.add_argument("--region", help="AWS region (default: env AWS_REGION, then us-east-1)")

    pk = sub.add_parser("package", help="upload a local merged model dir to S3 (or validate an S3 prefix)")
    pk.add_argument("--model-dir", required=True, help="local dir or s3:// prefix")
    pk.add_argument("--s3-prefix", help="destination s3://bucket/path/ for a local dir")
    common(pk)

    d = sub.add_parser("deploy", help="create model, endpoint, autoscaling and alarms")
    d.add_argument(
        "--model-s3",
        help="s3:// prefix of the uncompressed merged model (not for profiles that pull their own)",
    )
    model_flags(d)
    d.add_argument(
        "--image",
        help="full image URI; overrides the profile's (bring-your-own profiles need it or --account)",
    )
    d.add_argument(
        "--account", help="AWS account id whose ECR holds a bring-your-own image (e.g. qwen4-35b-a3b)"
    )
    d.add_argument("--instance", help="instance type (default: the profile's)")
    d.add_argument(
        "--instance-pool",
        help="capacity fallback: comma-separated instance types in priority order, e.g. "
        "ml.p5.4xlarge,ml.g6e.12xlarge,ml.g6e.24xlarge (SageMaker InstancePools, max 5; not with --instance "
        "or --scale-to-zero). The deploy record keeps the instance that came up, used for per-call GPU cost.",
    )
    d.add_argument(
        "--provision-timeout",
        type=int,
        default=sm.DEFAULT_PROVISION_TIMEOUT_S,
        help="seconds SageMaker waits for capacity across the pool (300..3600, default %(default)s)",
    )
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
    reasoning_flag(iv)
    common(iv)
    sk = sub.add_parser(
        "smoke",
        help="health check: one categorize + one agent task (synthetic household) against a live endpoint",
    )
    model_flags(sk)
    sk.add_argument(
        "--instance", help="for the per-call GPU cost figure (default: deploy record, then the profile's)"
    )
    reasoning_flag(sk)
    common(sk)
    common(sub.add_parser("teardown", help="delete endpoint, config, model, scaling and alarms"))
    return p


def _record(endpoint: str) -> dict:
    rec = sm.RECORD_DIR / f"{endpoint}.json"
    return json.loads(rec.read_text()) if rec.exists() else {}


def _inference_component(endpoint: str) -> str | None:
    return _record(endpoint).get("inference_component")


def _request_logs() -> None:
    """Show the client's structured request lines (no message text) on stderr."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)


# Smoke inputs are invented: a made-up merchant and a synthetic dev household (no real data).
SMOKE_TRANSACTION = {
    "description": "SQ *BLUE HERON COFFEE 0412 ASHEVILLE NC",
    "counterparty": None,
    "issuer_category": "Dining",
    "amount": -4.75,
    "account_kind": "credit",
    "date": "2026-05-02",
}
SMOKE_TASK = {
    "id": "smoke-agent",
    "split": "dev",
    "household_seed": 100000,
    "today": "2026-05-15",
    "intent": "smoke",
    "question": "What is our monthly budget target for groceries?",
    "write": False,
    "expected": {},
}


def run_smoke(arm) -> dict:
    """One categorize call and one agent task. ok = the categorize reply parses strictly, and the agent task stops
    normally after at least one valid tool call with a non-empty answer free of tool/think markup. This checks the
    pipeline (template, sampling, tool parsing, limits), not accuracy; it never prints answer text."""
    from hrc_slm.eval.agent_runner import run_task
    from hrc_slm.prompts import categorize_system, parse_categorize_output, render_categorize_user
    from hrc_slm.serve.client import InferenceError

    out: dict = {"endpoint": arm.endpoint}
    try:
        c = arm.complete(categorize_system(), render_categorize_user(SMOKE_TRANSACTION))
        parsed = parse_categorize_output(c.text)
        out["categorize"] = {
            "ok": parsed is not None,
            "category": parsed and parsed["category"],
            "latency_s": round(c.latency_s, 3),
            **c.usage,
        }
    except InferenceError as e:
        out["categorize"] = {"ok": False, "error": str(e)}
    try:
        t = run_task(arm, SMOKE_TASK)
        final = t["final_answer"] or ""
        ok = (
            t["stop_reason"] == "end_turn"
            and bool(t["tool_calls"])
            and not any(c.get("invalid") for c in t["tool_calls"])
            and bool(final.strip())
            and "<tool_call>" not in final
            and "<think>" not in final
        )
        out["agent"] = {
            "ok": ok,
            "stop_reason": t["stop_reason"],
            "steps": t["steps"],
            "tools": [c["name"] for c in t["tool_calls"]],
            "invalid_calls": sum(1 for c in t["tool_calls"] if c.get("invalid")),
            "answer_chars": len(final),
            "latency_s": round(t["latency"], 3),
            **t["usage"],
        }
    except InferenceError as e:
        out["agent"] = {"ok": False, "error": str(e)}
    out["ok"] = out["categorize"]["ok"] and out["agent"]["ok"]
    return out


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
            instance_pool=tuple(t.strip() for t in a.instance_pool.split(",") if t.strip())
            if a.instance_pool
            else (),
            provision_timeout_s=a.provision_timeout,
            model=a.model,
            image=a.image,
            account=a.account,
            scale_to_zero=a.scale_to_zero,
            alarm_sns=a.alarm_sns,
            max_instances=a.max_instances,
        )
        try:
            sm.model_request(cfg)  # profile, image and model_s3 checks, before any client or AWS call
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(json.dumps(sm.deploy(get_clients(), cfg, wait=not a.no_wait), indent=2))
    elif a.cmd == "status":
        print(json.dumps(sm.status(get_clients(), a.endpoint), indent=2))
    elif a.cmd == "teardown":
        for item in sm.teardown(get_clients(), a.endpoint):
            print("deleted", item)
    elif a.cmd == "smoke":
        from hrc_slm.serve.arm import SageMakerArm

        _request_logs()
        rec = _record(a.endpoint)
        if rec.get("instance_pool") and not (a.instance or rec.get("instance")):
            print(
                "error: the deploy record does not say which pool came up: pass --instance", file=sys.stderr
            )
            return 2
        instance = a.instance or rec.get("instance") or sm.PROFILES[a.model].default_instance
        arm = SageMakerArm(
            a.endpoint,
            instance,
            region,
            a.profile,
            _inference_component(a.endpoint),
            reasoning=a.reasoning,
            model=a.model,
        )
        report = run_smoke(arm)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1
    elif a.cmd == "invoke":
        from hrc_slm.serve.client import SageMakerChatClient

        _request_logs()
        client = SageMakerChatClient(a.endpoint, region, a.profile, _inference_component(a.endpoint))
        resp = client.chat(
            [{"role": "user", "content": a.question}], chat_template_kwargs=sm.reasoning_kwargs(a.reasoning)
        )
        if resp.get("thinking_stripped") and a.reasoning == "off":
            print(
                "warning: the reply contained a <think> block: the endpoint is not applying "
                "chat_template_kwargs enable_thinking=false, so serving differs from training",
                file=sys.stderr,
            )
        print(json.dumps(resp["choices"][0]["message"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
