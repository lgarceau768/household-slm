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


def _source_key(r: dict) -> str:
    meta = r.get("meta") or {}
    return meta.get("brand") or meta.get("template") or ""


def prior_sample(
    rows: list[dict], n: int, weights: dict[str, float], floor: int = 0, seed: int = 0
) -> list[dict]:
    """Deterministic sample with category shares from `weights` and at least `floor` rows per subcategory.

    Each category gets n * w / sum(w) rows (categories missing from `weights` get the smallest weight). Inside a
    category the quota is split across subcategories in proportion to their rows, but never below `floor` (or
    all of a subcategory's rows if it has fewer). Inside a subcategory rows are taken round-robin over brands /
    templates, so a few big brands cannot crowd out the rest. The result can exceed n by the floors.
    """
    by_cat: dict[str, dict[str, dict[str, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for r in rows:
        t = r["target"]
        by_cat[t["category"]][t["subcategory"]][_source_key(r)].append(r)
    wmin = min(weights.values()) if weights else 1.0
    w = {c: weights.get(c, wmin) for c in by_cat}
    total_w = sum(w.values())
    out: list[dict] = []
    for cat in sorted(by_cat):
        subs = by_cat[cat]
        cat_q = round(n * w[cat] / total_w)
        sizes = {s: sum(len(v) for v in g.values()) for s, g in subs.items()}
        cat_rows = sum(sizes.values())
        for sub in sorted(subs):
            q = max(floor, round(cat_q * sizes[sub] / cat_rows))
            q = min(q, sizes[sub])
            queues = []
            for key in sorted(subs[sub]):
                qq = sorted(subs[sub][key], key=lambda r: r["id"])
                random.Random(f"{seed}:{cat}:{sub}:{key}").shuffle(qq)
                queues.append(qq)
            random.Random(f"{seed}:{cat}:{sub}").shuffle(queues)
            took, depth = 0, 0
            while took < q:
                for qq in queues:
                    if depth < len(qq) and took < q:
                        out.append(qq[depth])
                        took += 1
                depth += 1
    return sorted(out, key=lambda r: r["id"])


def load_weights(path: str | Path) -> dict[str, float]:
    """Category weights from a YAML/JSON mapping (configs/cat_prior_v2.yaml)."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text())
    weights = doc.get("weights", doc) if isinstance(doc, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"{path}: expected a mapping of category -> weight")
    return {str(k): float(v) for k, v in weights.items()}


def _read_capped(spec: str | Path, seed: int) -> list[dict]:
    """'file.jsonl' -> every row; 'file.jsonl@N' -> a deterministic sample of N rows (seeded shuffle)."""
    path, _, n = str(spec).rpartition("@") if "@" in str(spec) else (str(spec), "", "")
    rows = read_jsonl(path)
    if n:
        random.Random(f"{seed}:cap:{Path(path).name}").shuffle(rows)
        rows = rows[: int(n)]
    return rows


def build_sft(
    out: str | Path,
    cat: str | Path | None = None,
    cat_n: int | None = None,
    agent: str | Path | list[str | Path] | None = None,
    agent_n: int | None = None,
    seed: int = 0,
    cat_prior: str | Path | None = None,
    cat_floor: int = 0,
    agent_max_chars: int | None = None,
) -> dict:
    """Write the shuffled mixed SFT file. Returns counts (including skipped bad trajectories).

    cat_prior: category weights file; with it, categorization rows come from prior_sample (cat_n rows plus the
    per-subcategory cat_floor) instead of the flat stratified sample. agent may be several files (concatenated,
    duplicate task ids dropped); 'file@N' takes a seeded sample of N rows from that file only. agent_max_chars drops whole trajectories whose serialized messages exceed it,
    instead of letting training drop only their long final turns.
    """
    records: list[dict] = []
    n_cat = n_agent = skipped = too_long = 0
    if cat:
        rows = read_jsonl(cat)
        if cat_prior:
            sample = prior_sample(rows, cat_n or len(rows), load_weights(cat_prior), cat_floor, seed)
        else:
            sample = stratified_sample(rows, cat_n, seed)
        for row in sample:
            records.append(cat_conversation(row))
            n_cat += 1
    if agent:
        paths = agent if isinstance(agent, list) else [agent]
        trajs, seen = [], set()
        for p in paths:
            for t in _read_capped(p, seed):
                tid = t.get("task_id") or t.get("id")
                if tid is not None and tid in seen:
                    continue
                seen.add(tid)
                trajs.append(t)
        if agent_max_chars:
            kept = [
                t
                for t in trajs
                if len(json.dumps(t.get("messages", []), ensure_ascii=False)) <= agent_max_chars
            ]
            too_long = len(trajs) - len(kept)
            trajs = kept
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
    return {
        "out": str(out),
        "cat": n_cat,
        "agent": n_agent,
        "agent_skipped": skipped,
        "agent_too_long": too_long,
    }
