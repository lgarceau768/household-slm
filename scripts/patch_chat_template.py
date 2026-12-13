"""Make Qwen3's chat template default to thinking OFF, in a merged model dir on S3 (or local).

Why: the LMI/vLLM endpoint does not forward chat_template_kwargs={"enable_thinking": false}, so served prompts lacked the
empty <think></think> block the model was trained with, and it started reasoning (and ran out of tokens). Flipping the
template default makes serving match training whatever the request carries; enable_thinking=true still turns it on.

    uv run python scripts/patch_chat_template.py s3://BUCKET/hrc-slm/models/JOB/output/model/merged/

Patches chat_template.jinja and tokenizer_config.json["chat_template"]; keeps the originals as *.orig next to them.
"""

from __future__ import annotations

import argparse
import json
import sys

OLD = "{%- if enable_thinking is defined and enable_thinking is false %}"
NEW = "{%- if not (enable_thinking is defined and enable_thinking is true) %}"


def patch_template(text: str) -> str:
    """Return the template with thinking defaulting to off. Idempotent; raises if the Qwen3 marker is missing."""
    if NEW in text:
        return text
    if text.count(OLD) != 1:
        raise ValueError("expected exactly one Qwen3 enable_thinking=false branch in the chat template")
    return text.replace(OLD, NEW)


def patch_tokenizer_config(raw: str) -> str:
    """Patch the embedded template; unchanged when there is none (Qwen3.5 ships only chat_template.jinja)."""
    cfg = json.loads(raw)
    if "chat_template" not in cfg:
        return raw
    cfg["chat_template"] = patch_template(cfg["chat_template"])
    return json.dumps(cfg, ensure_ascii=False, indent=2)


def _s3(prefix: str):
    import boto3

    bucket, _, key = prefix.removeprefix("s3://").partition("/")
    return boto3.client("s3"), bucket, key.rstrip("/") + "/"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_prefix", help="s3:// prefix of the merged model")
    a = ap.parse_args(argv)
    s3, bucket, key = _s3(a.model_prefix)
    for name, fn in (
        ("chat_template.jinja", patch_template),
        ("tokenizer_config.json", patch_tokenizer_config),
    ):
        raw = s3.get_object(Bucket=bucket, Key=key + name)["Body"].read().decode()
        new = fn(raw)
        if new == raw:
            print(f"{name}: already patched")
            continue
        s3.put_object(Bucket=bucket, Key=key + name + ".orig", Body=raw.encode())
        s3.put_object(Bucket=bucket, Key=key + name, Body=new.encode())
        print(f"{name}: patched (original saved as {name}.orig)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
