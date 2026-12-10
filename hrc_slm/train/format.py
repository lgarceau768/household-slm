"""Build SFT conversations (OpenAI-style messages + tools) from categorization rows and agent trajectories."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from hrc_slm import prompts
from hrc_slm.tools.schema import TOOLS_BY_NAME, to_openai_tools


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cat_conversation(row: dict) -> dict:
    """One categorization row -> system / user / assistant(compact JSON of the target)."""
    target = {k: row["target"][k] for k in ("merchant_group", "category", "subcategory", "kind")}
    return {
        "id": row["id"],
        "source": "cat",
        "messages": [
            {"role": "system", "content": prompts.categorize_system()},
            {"role": "user", "content": prompts.render_categorize_user(row["input"])},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))},
        ],
    }


def _args(value) -> dict:
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else {}
    if not isinstance(value, dict):
        raise ValueError("tool call arguments must be an object")  # noqa: TRY004
    return value


def _norm_message(m: dict) -> dict:
    role = m["role"]
    if role == "assistant":
        out: dict = {"role": "assistant", "content": m.get("content") or ""}
        calls = []
        for c in m.get("tool_calls") or []:
            fn = c.get("function", c)  # accept OpenAI {"function": {...}} or flat {"name", "arguments"}
            name = fn["name"]
            if name not in TOOLS_BY_NAME:
                raise ValueError(f"unknown tool {name!r}")
            calls.append(
                {"type": "function", "function": {"name": name, "arguments": _args(fn.get("arguments"))}}
            )
        if calls:
            out["tool_calls"] = calls
        return out
    if role == "tool":
        content = m.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        return {"role": "tool", "content": content}
    if role in ("system", "user"):
        return {"role": role, "content": m["content"]}
    raise ValueError(f"unknown role {role!r}")


def agent_conversation(traj: dict, idx: int = 0) -> dict:
    """A teacher trajectory -> SFT record. Raises ValueError if the trajectory is not trainable."""
    msgs = [_norm_message(m) for m in traj["messages"]]
    if not msgs or msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": prompts.AGENT_SYSTEM})
    if not any(m["role"] == "user" for m in msgs):
        raise ValueError("trajectory has no user message")
    last = msgs[-1]
    if last["role"] != "assistant" or last.get("tool_calls") or not last["content"].strip():
        raise ValueError("trajectory must end with a final assistant answer")
    return {
        "id": traj.get("id") or traj.get("task_id") or f"agent-{idx:06d}",
        "source": "agent",
        "messages": msgs,
        "tools": to_openai_tools(),
    }


def stratified_sample(rows: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    """Deterministic sample of n rows, round-robin over (category, issuer_format) strata.

    Small strata are included whole before large ones are topped up, so rare categories and issuer
    formats stay represented. n=None or n >= len(rows) returns everything in a stable order.
    """
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        strata[(r["target"]["category"], (r.get("meta") or {}).get("issuer_format") or "")].append(r)
    if n is None or n >= len(rows):
        return sorted(rows, key=lambda r: r["id"])
    queues = []
    for key in sorted(strata):
        q = sorted(strata[key], key=lambda r: r["id"])
        random.Random(f"{seed}:{key}").shuffle(q)
        queues.append(q)
    out: list[dict] = []
    depth = 0
    while len(out) < n:
        for q in queues:
            if depth < len(q) and len(out) < n:
                out.append(q[depth])
        depth += 1
    return out


def build_sft(
    out: str | Path,
    cat: str | Path | None = None,
    cat_n: int | None = None,
    agent: str | Path | None = None,
    agent_n: int | None = None,
    seed: int = 0,
) -> dict:
    """Write the shuffled mixed SFT file. Returns counts (including skipped bad trajectories)."""
    records: list[dict] = []
    n_cat = n_agent = skipped = 0
    if cat:
        for row in stratified_sample(read_jsonl(cat), cat_n, seed):
            records.append(cat_conversation(row))
            n_cat += 1
    if agent:
        trajs = read_jsonl(agent)
        if agent_n is not None:
            random.Random(f"{seed}:agent").shuffle(trajs)
            trajs = trajs[:agent_n]
        for i, t in enumerate(trajs):
            try:
                records.append(agent_conversation(t, i))
                n_agent += 1
            except (ValueError, KeyError):
                skipped += 1
    random.Random(seed).shuffle(records)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    return {"out": str(out), "cat": n_cat, "agent": n_agent, "agent_skipped": skipped}
