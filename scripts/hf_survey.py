"""Reproducible snapshot of the public Hugging Face models in docs/plans/hf-model-survey.md.

Reads only public metadata: the Hub model API (license, downloads, likes, last update, parameter count) and the
chat template (to name the tool-call wire format). Never downloads weights. Network is used only by `main`; the
helpers are pure so tests stay offline.

    uv run python scripts/hf_survey.py                      # markdown table to stdout
    uv run python scripts/hf_survey.py --out results/hf_survey.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import urllib.error
import urllib.request

HUB = "https://huggingface.co"

# Official repos only (no re-uploads, no uncensored/abliterated variants). Order = order in the survey doc.
MODELS = [
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-4B",
    "google/gemma-4-E4B-it",
    "google/gemma-4-12B-it",
    "ibm-granite/granite-4.2-8b",
    "mistralai/Ministral-3-8B-Instruct-2512",
    "LiquidAI/LFM3-1.7B",
    "LiquidAI/LFM2.5-8B-A1B",
    "Nanbeige/Nanbeige4.3-3B",
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    "Salesforce/Llama-xLAM-2-8b-fc-r",
    "openai/gpt-oss-20b",
    "answerdotai/ModernBERT-base",
    "jhu-clsp/ettin-encoder-150m",
    "Qwen/Qwen3-Embedding-0.6B",
]

# Marker in the chat template -> wire format. First match wins, so the more specific markers come first.
TOOL_FORMATS = [
    ("<function=", "XML <tool_call><function=..><parameter=..>"),
    ("<|tool_call>", "Gemma 4 <|tool_call>call:..."),
    ("<|tool_call_start|>", "LFM2 <|tool_call_start|>[pythonic]"),
    ("[TOOL_CALLS]", "Mistral [TOOL_CALLS]"),
    ("<TOOLCALL>", "Nemotron <TOOLCALL>[json]"),
    ("<|start|>", "Harmony (gpt-oss)"),
    ("<tool_call>", "Hermes JSON <tool_call>"),
]


def tool_format(chat_template: str) -> str:
    """Name the tool-call format a chat template renders ("-" if it has none)."""
    for marker, name in TOOL_FORMATS:
        if marker in chat_template:
            return name
    return "-"


def row(model_id: str, meta: dict, tokenizer_config: dict, chat_template: str) -> dict:
    card = meta.get("cardData") or {}
    params = (meta.get("safetensors") or {}).get("total")
    template = tokenizer_config.get("chat_template") or chat_template or ""
    if not isinstance(template, str):  # a list of named templates
        template = json.dumps(template)
    return {
        "id": model_id,
        "params_b": round(params / 1e9, 2) if params else None,
        "license": card.get("license_name") or card.get("license"),
        "gated": bool(meta.get("gated")),
        "downloads_30d": meta.get("downloads"),
        "likes": meta.get("likes"),
        "last_modified": (meta.get("lastModified") or "")[:10],
        "pipeline": meta.get("pipeline_tag"),
        "tool_format": tool_format(template),
        "response_template": "response_template" in tokenizer_config,
    }


def to_markdown(rows: list[dict]) -> str:
    cols = ["id", "params_b", "license", "downloads_30d", "likes", "last_modified", "tool_format"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join("" if r.get(c) is None else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "hf-survey/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError:
        return ""


def _json(text: str) -> dict:
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return out if isinstance(out, dict) else {}


def fetch(model_id: str) -> dict:
    meta = _json(_get(f"{HUB}/api/models/{model_id}"))
    tok = _json(_get(f"{HUB}/{model_id}/raw/main/tokenizer_config.json"))
    template = "" if tok.get("chat_template") else _get(f"{HUB}/{model_id}/raw/main/chat_template.jinja")
    return row(model_id, meta, tok, template)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", help="also write the rows as JSON here")
    a = ap.parse_args()
    rows = [fetch(m) for m in MODELS]
    print(to_markdown(rows))
    if a.out:
        snap = {"fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "rows": rows}
        with open(a.out, "w") as f:
            json.dump(snap, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
