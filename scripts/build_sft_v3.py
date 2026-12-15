"""Build and check the retrain-v3 SFT files (docs/plans/retrain-v3.md). Offline; no model calls.

    uv run python scripts/build_sft_v3.py build     # writes data/sft_v3/{train,dev}.jsonl and stats.json
    uv run python scripts/build_sft_v3.py check     # decontamination, length and balance checks; exits 1 on a failure
    uv run python scripts/build_sft_v3.py build --v31   # v3.1: writes data/sft_v31 (create_rule fix, below)
    uv run python scripts/build_sft_v3.py check --v31

Same recipe as sft_v2 (hrc_slm.train build-sft: prior-weighted categorization sample with floors, every kept
agent trajectory) with three changes:
  1. categorization rows come from data/synth_v3 (v3 brands and non-merchant templates), plus a merchant-disjoint
     slice of the Misata pool (CC BY 4.0; the pool never shares a merchant with data/external/misata_test.jsonl);
  2. v1/v2 agent trajectories go through the v3 shape filter (make_agent_tasks_v3.canonical);
  3. the v3 teacher trajectories and the retry-after-empty-search demonstrations are added.
With --v31 (docs/plans/retrain-v31.md) the categorization rows and every other agent record are exactly the v3 ones,
and only create_rule changes (operator decision D11): legacy create_rule trajectories that omit field="merchant" or
call anything after the rule executed are dropped, and scripts/make_create_rule_v31.py adds template-built ones
(list_categories, one create_rule on the merchant field, the answer; no teacher call, no cost).
Nothing here reads data/private except "check", which only counts (aggregate numbers, no strings are printed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrc_slm.tools.schema import V3_ONLY_TOOLS
from hrc_slm.train import format as fmt

_spec = importlib.util.spec_from_file_location("mk3", ROOT / "scripts/make_agent_tasks_v3.py")
mk3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk3)
_spec31 = importlib.util.spec_from_file_location("mk31", ROOT / "scripts/make_create_rule_v31.py")
mk31 = importlib.util.module_from_spec(_spec31)
_spec31.loader.exec_module(mk31)
_specs = importlib.util.spec_from_file_location("mks", ROOT / "scripts/make_sum_v31.py")
mks = importlib.util.module_from_spec(_specs)
_specs.loader.exec_module(mks)

A = "data/agent/"
OLD_TASKS = [
    A + f"tasks_train{s}.jsonl" for s in ("", "_retry", "_retry2", "_retry4", "_sonnet", "_v2", "_v2_retry")
]
OLD_TRAJ = [
    A + "traj_train_all_grounded.jsonl",
    A + "traj_train_v2_haiku.jsonl",
    A + "traj_train_v2_sonnet.jsonl",
]
V3_TASKS = [A + f"tasks_train_v3{b}.jsonl" for b in ("", "b", "c", "d", "_composite")]
# "rc" files: compare_months / cat_spend re-taught to quote report-card totals; they come first, so they win the
# task id over the first pass. First-pass trajectories that no longer pass the filter are dropped and counted.
V3_TRAJ = [
    A + f"traj_train_v3{b}_{m}.jsonl"
    for b in ("rc", "_composite", "", "b", "c", "d")
    for m in ("haiku", "sonnet")
]
DEV_OLD_TASKS = [A + "tasks_dev.jsonl", A + "tasks_dev_v2.jsonl"]
DEV_OLD_TRAJ = [A + "traj_dev_grounded.jsonl", A + "traj_dev_v2_haiku.jsonl"]
DEV_V3_TASKS = [A + f"tasks_dev_v3{b}.jsonl" for b in ("", "c", "d")]
DEV_V3_TRAJ = [A + f"traj_dev_v3{b}_haiku.jsonl" for b in ("rc", "", "c", "d")]
# Operator decision 2026-12-14: marking charges reimbursable is not something the model does. sft_v3 offers no
# mark_reimbursable tool, keeps no trajectory that calls it, and drops the mark / ask-which-trip task kinds (v1,
# v2 and the first v3 pass); reimb_redirect trajectories teach the replacement (point to the app's trip card).
PIPELINE = "v3"
REMOVED_TOOLS = frozenset({"mark_reimbursable"})
REMOVED_KINDS = frozenset(
    {
        "mark_reimb",
        "mark_reimb_decoy",
        "mark_reimb_named",
        "trip_label_ambiguous",
        "ambiguous_trip_v3",
        "ambiguous_trip",
    }
)
MISATA_POOL, MISATA_TEST = "data/external/misata_pool.jsonl", "data/external/misata_test.jsonl"
MISATA_DINING_CAP = (
    400  # the pool is two thirds restaurants; the rest (payments, transfers, utilities) is kept whole
)
N_AUGMENT = 80
# v1 catalog label noise found in the v3 error analysis: a grocery brand also carries the marketplace descriptor of
# its parent, so the same text had two labels. (brand, pattern in the description): such rows are not sampled.
LABEL_NOISE = [("Amazon Fresh", re.compile(r"MKTP", re.IGNORECASE))]
# The prior sample takes brands round-robin, so a merchant that fills real statements gets as few rows as a corner
# shop. These national train-split brands get up to HEAD_ROWS extra rows each (public knowledge, not household data).
HEAD_BRANDS = [
    "Amazon", "Target", "Costco", "Starbucks", "McDonald's", "Uber", "Lyft", "Netflix", "Spotify", "DoorDash",
    "Chick-fil-A", "Shell", "Harris Teeter", "CVS", "Walgreens", "The Home Depot", "Lowe's", "Apple", "Kroger", "Publix",
]  # fmt: skip
HEAD_ROWS = 30
CHARS_PER_TOKEN = 3.0  # conservative for this data (JSON tool results run about 3.3 characters per token)
MAX_TOKENS = 16384


def read(path: str) -> list[dict]:
    p = ROOT / path
    return fmt.read_jsonl(p) if p.exists() else []


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def misata_slice(pool: list[dict], test: list[dict], seed: int = 0) -> list[dict]:
    """Pool rows whose merchant is not in the external test set; every non-dining row, and one row per merchant of
    the dining rows up to MISATA_DINING_CAP."""
    held = {_key(r["target"]["merchant_group"]) for r in test}
    rows = sorted((r for r in pool if _key(r["target"]["merchant_group"]) not in held), key=lambda r: r["id"])
    other = [r for r in rows if r["target"]["category"] != "Dining & Bars"]
    first: dict[str, dict] = {}
    for r in rows:
        if r["target"]["category"] == "Dining & Bars":
            first.setdefault(_key(r["target"]["merchant_group"]), r)
    dining = list(first.values())
    random.Random(f"{seed}:misata").shuffle(dining)
    return other + sorted(dining[:MISATA_DINING_CAP], key=lambda r: r["id"])


def noisy(row: dict) -> bool:
    brand = (row.get("meta") or {}).get("brand")
    return any(brand == b and rx.search(row["input"]["description"]) for b, rx in LABEL_NOISE)


def head_rows(pool: list[dict], taken: set[str], seed: int = 0) -> list[dict]:
    """Up to HEAD_ROWS more rows for each HEAD_BRANDS brand present in the pool, beyond what the sample took."""
    out = []
    for brand in HEAD_BRANDS:
        rows = sorted(
            (r for r in pool if r["meta"].get("brand") == brand and r["id"] not in taken),
            key=lambda r: r["id"],
        )
        random.Random(f"{seed}:head:{brand}").shuffle(rows)
        out += rows[:HEAD_ROWS]
    return out


def _tasks(paths: list[str]) -> dict[str, dict]:
    return {t["id"]: t for p in paths for t in read(p)}


def task_kind(task: dict) -> str:
    return task.get("v3_kind") or (task.get("meta") or {}).get("abstain_type") or task["intent"]


def removed(traj: dict, task: dict) -> bool:
    """The trajectory belongs to a dropped task kind or calls a tool sft_v3 does not offer."""
    return task_kind(task) in REMOVED_KINDS or any(
        c["name"] in REMOVED_TOOLS for c in traj.get("tool_calls") or []
    )


def v3_tools(with_sum: bool = False) -> list[dict]:
    """The pipeline-v3 tool list (hrc_slm.tools.schema.tools_for), without the removed tools. sum_transactions is
    in it only for the v3.1 data (with_sum), so rebuilding sft_v3 reproduces the recorded v3 data."""
    skip = REMOVED_TOOLS | (frozenset() if with_sum else V3_ONLY_TOOLS)
    return [t for t in fmt.to_openai_tools(PIPELINE) if t["function"]["name"] not in skip]


def v3_system(content: str) -> str:
    """A recorded v2 system prompt with the base swapped for the pipeline-v3 base; the household header stays."""
    from hrc_slm.prompts import AGENT_SYSTEM
    from hrc_slm.tools import pipeline as pl

    base, header = content.rsplit("\n\n", 1)
    if not base.startswith(AGENT_SYSTEM) or not header.startswith("Household:"):
        raise ValueError("unexpected agent system prompt")
    return f"{AGENT_SYSTEM}\n{pl.SYSTEM_LINE}\n\n{header}"


def _agent_records(trajs: list[dict], with_sum: bool = False) -> tuple[list[dict], int]:
    out, skipped, seen = [], 0, set()
    tools = v3_tools(with_sum)
    for i, t in enumerate(trajs):
        if t["task_id"] in seen:
            continue
        seen.add(t["task_id"])
        try:
            rec = fmt.agent_conversation(t, i)
            rec["tools"] = tools
            rec["messages"][0]["content"] = v3_system(rec["messages"][0]["content"])
            out.append(rec)
        except (ValueError, KeyError):
            skipped += 1
    return out, skipped


def v31_filter(rows: list[dict], dropped: Counter) -> list[dict]:
    """Rows without the create_rule shapes v3.1 removes (mk31.create_rule_problem); the reasons are counted."""
    kept = []
    for r in rows:
        why = mk31.create_rule_problem(r)
        if why:
            dropped[why] += 1
        else:
            kept.append(r)
    return kept


def build_split(
    split: str, cat_n: int, floor: int, prior: str, seed: int = 0, v31: bool = False
) -> tuple[list[dict], dict]:
    train = split == "train"
    pool = [r for r in read(f"data/synth_v3/{split}.jsonl") if not noisy(r)]
    cat = fmt.prior_sample(pool, cat_n, fmt.load_weights(ROOT / prior), floor, seed)
    head = head_rows(pool, {r["id"] for r in cat}, seed) if train else []
    cat = cat + head
    misata = misata_slice(read(MISATA_POOL), read(MISATA_TEST), seed) if train else []
    old_tasks = _tasks(OLD_TASKS if train else DEV_OLD_TASKS)
    old, dropped = mk3.canonical(
        [r for p in (OLD_TRAJ if train else DEV_OLD_TRAJ) for r in read(p)], old_tasks
    )
    n_old = len(old)
    old = [r for r in old if not removed(r, old_tasks[r["task_id"]])]
    dropped["removed:mark_reimbursable"] = n_old - len(old)
    v3_tasks = _tasks(V3_TASKS if train else DEV_V3_TASKS)
    new, new_dropped, seen = [], Counter(), set()
    for r in (r for p in (V3_TRAJ if train else DEV_V3_TRAJ) for r in read(p)):
        if r["task_id"] in seen:
            continue
        task = v3_tasks[r["task_id"]]
        why = "removed:mark_reimbursable" if removed(r, task) else mk3.keep_reason(r, task)
        if why:
            new_dropped[why] += 1
        else:
            seen.add(r["task_id"])
            new.append(r)
    aug = []
    if train:
        rng = random.Random(f"hrc-v3-augment:{seed}")
        order = sorted(
            (r for r in new if v3_tasks[r["task_id"]]["intent"] in ("cat_spend", "compare_months")),
            key=lambda r: r["task_id"],
        )
        rng.shuffle(order)
        for r in order:
            if len(aug) == N_AUGMENT:
                break
            a = mk3.augment_retry(r, v3_tasks[r["task_id"]], rng)
            if a is not None and mk3.keep_reason(a, v3_tasks[r["task_id"]]) is None:
                aug.append(a)
    tpl: list[dict] = []
    sum_tpl: list[dict] = []
    sum_tasks: list[dict] = []
    v31_info: dict = {}
    if v31:
        dropped31: Counter = Counter()
        n_legacy = sum(any(c["name"] == "create_rule" for c in r["tool_calls"]) for r in old + new + aug)
        old, new, aug = (v31_filter(rows, dropped31) for rows in (old, new, aug))
        sum_status: Counter = Counter()
        old, new, aug = (mks.transform(rows, sum_status) for rows in (old, new, aug))
        tpl, _, tpl_why = mk31.build(mk31.N_TRAIN if train else mk31.N_DEV, split, seed)
        sum_tpl, sum_tasks, sum_why = mks.build(mks.N_TRAIN if train else mks.N_DEV, split, seed)
        tpl += sum_tpl
        v31_info = {
            "sum_transform": dict(sum_status),
            "sum_templates": len(sum_tpl),
            "sum_templates_by_kind": dict(Counter(t["v31_part"] for t in sum_tasks)),
            "sum_templates_rejected": dict(sum_why),
            "create_rule_legacy_before": n_legacy,
            "create_rule_legacy_dropped": dict(dropped31),
            "create_rule_templates": len(tpl) - len(sum_tpl),
            "create_rule_templates_rejected": dict(tpl_why),
        }
    agent, skipped = _agent_records(old + new + aug + tpl, with_sum=v31)
    records = [fmt.cat_conversation(r) for r in cat + misata] + agent
    random.Random(seed).shuffle(records)
    kinds = Counter()
    for r in old:
        kinds["old:" + task_kind(old_tasks[r["task_id"]])] += 1
    for r in new:
        t = v3_tasks[r["task_id"]]
        rc = ":report_card" if mk3.tracking_line(t) and t["intent"] in ("compare_months", "cat_spend") else ""
        kinds["v3:" + (t.get("v3_kind") or t["intent"]) + rc] += 1
    if tpl:
        kinds["v3:" + mk31.KIND] = len(tpl) - len(sum_tpl)
        for kind, n in Counter(t["v3_kind"] for t in sum_tasks).items():
            kinds["v3:" + kind] = n
    if v31:
        kinds["v31:records_with_a_sum_call"] = sum(
            any(c["function"]["name"] == mks.TOOL for m in r["messages"] for c in m.get("tool_calls") or [])
            for r in agent
        )
    info = {
        "records": len(records),
        "cat_synth_v3": len(cat),
        "cat_head_brand_rows": len(head),
        "cat_misata": len(misata),
        "agent": len(agent),
        "agent_old_kept": len(old),
        "agent_old_dropped": dict(dropped),
        "agent_v3": len(new),
        "agent_v3_first_pass_dropped": dict(new_dropped),
        "agent_v3_by_model": dict(Counter(r.get("model", "?") for r in new)),
        "agent_retry_demos": len(aug),
        "agent_skipped": skipped,
        "agent_by_kind": dict(sorted(kinds.items())),
        **({"v31": v31_info} if v31 else {}),
    }
    return records, info


def write(path: str, records: list[dict]) -> None:
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


# --- checks ----------------------------------------------------------------------------------------
def _user_fields(rec: dict) -> dict[str, str]:
    out = {}
    for line in rec["messages"][1]["content"].splitlines()[1:]:
        k, _, v = line.partition(": ")
        out[k] = v
    return out


def conversation_chars(rec: dict) -> int:
    return len(json.dumps(rec["messages"], ensure_ascii=False))


def length_report(records: list[dict]) -> dict:
    """Characters per conversation and how many would exceed the 16k training context at CHARS_PER_TOKEN (the
    tool schema is added once per conversation by the chat template: about 9,000 characters)."""
    schema = len(json.dumps(fmt.to_openai_tools(PIPELINE)))
    sizes = sorted(conversation_chars(r) + (schema if r["source"] == "agent" else 0) for r in records)
    pick = lambda q: sizes[min(len(sizes) - 1, int(q * len(sizes)))] if sizes else 0
    limit = int(MAX_TOKENS * CHARS_PER_TOKEN)
    return {
        "total_chars": sum(sizes),
        "est_tokens_millions": round(sum(sizes) / CHARS_PER_TOKEN / 1e6, 1),
        "p50": pick(0.5),
        "p99": pick(0.99),
        "max": sizes[-1] if sizes else 0,
        "over_16k_tokens_est": sum(s > limit for s in sizes),
    }


def balance_report(records: list[dict]) -> dict:
    cats, subs = Counter(), Counter()
    for r in records:
        if r["source"] == "cat":
            t = json.loads(r["messages"][2]["content"])
            cats[t["category"]] += 1
            subs[f"{t['category']} / {t['subcategory']}"] += 1
    n = sum(cats.values())
    return {
        "cat_rows": n,
        "agent_rows": sum(r["source"] == "agent" for r in records),
        "category_share": {c: round(v / n, 3) for c, v in cats.most_common()},
        "subcategories": len(subs),
        "smallest_subcategories": dict(subs.most_common()[-6:]),
    }


def check(train: list[dict], dev: list[dict]) -> tuple[dict, list[str]]:
    from hrc_slm.synth import build as sb
    from hrc_slm.tools.household import SEED_RANGES

    problems: list[str] = []
    catalog = sb.load_catalog_for("v3")
    held = {_key(b.merchant_group) for b in catalog.brands if sb.split_of(b.key) != "train"}
    held_v1 = {
        _key(b.merchant_group) for b in sb.load_catalog_for("v1").brands if sb.split_of(b.key) == "test"
    }
    splits, templates = sb.templates_v3()
    held_words = {sb._letters(t.description) for t in templates if splits[t.id] != "train"}
    misata_test = {_key(r["target"]["merchant_group"]) for r in read(MISATA_TEST)}
    cat = [r for r in train if r["source"] == "cat"]
    # sft_v2 is the baseline: a held-out brand group or wording it already contained is a known v1 quirk (one vet
    # chain filed under two categories, one retailer with a train-split sibling, "E-PAYMENT" / "EPAYMENT"), reported
    # but not a failure. Anything v3 adds on top fails the check.
    v2_cat = [r for r in read("data/sft_v2/train.jsonl") if r["source"] == "cat"]
    v2_groups = {_key(json.loads(r["messages"][2]["content"])["merchant_group"]) for r in v2_cat}
    v2_words = {sb._letters(_user_fields(r)["description"]) for r in v2_cat}
    groups = Counter(_key(json.loads(r["messages"][2]["content"])["merchant_group"]) for r in cat)
    leak = sorted(g for g in groups if g in held | held_v1)
    new_leak = [g for g in leak if g not in v2_groups]
    if new_leak:
        problems.append(
            f"{len(new_leak)} train merchant groups are dev/test brands and new in v3: {new_leak[:5]}"
        )
    words = {sb._letters(_user_fields(r)["description"]) for r in cat}
    new_words = (words & held_words) - v2_words
    if new_words:
        problems.append(
            f"{len(new_words)} train descriptions equal a held-out non-merchant wording, new in v3"
        )
    mis = [r for r in cat if r["id"].startswith("misata-")]
    mis_leak = [
        r["id"] for r in mis if _key(json.loads(r["messages"][2]["content"])["merchant_group"]) in misata_test
    ]
    if mis_leak:
        problems.append(f"{len(mis_leak)} Misata train rows share a merchant with the Misata test set")
    test_ids = {r["id"] for r in read(MISATA_TEST)} | {r["id"] for r in read("data/synth/test.jsonl")}
    if test_ids & {r["id"] for r in train}:
        problems.append("a test row id is in the train file")

    # agent: train households only, no test or held-out question on a test household
    lo, hi = SEED_RANGES["train"]
    seeds, questions = set(), set()
    for r in train:
        if r["source"] != "agent":
            continue
        questions.add(
            r["messages"][1]["content"].replace(" Yes, I confirm: go ahead and make this change.", "")
        )
        seeds.update(int(s) for s in re.findall(r"\bt(\d{1,6})-\d{4}\b", json.dumps(r["messages"])))
    outside = sorted(s for s in seeds if not lo <= s < hi)
    if outside:
        problems.append(f"{len(outside)} agent households are outside the train seed range: {outside[:5]}")
    held_q = {
        t["question"] for t in read(A + "tasks_test_heldout.jsonl") if t.get("task_type") != "paraphrase"
    }
    if questions & held_q:
        problems.append(
            f"{len(questions & held_q)} train questions equal a held-out abstain/composite question"
        )
    if any(
        "(Run one search per month" in q or "The tools cannot re-grade a hypothetical. Do not" in q
        for q in questions
    ):
        problems.append("a teacher hint leaked into a training question")
    from hrc_slm.prompts import AGENT_SYSTEM
    from hrc_slm.tools import pipeline as pl

    base = f"{AGENT_SYSTEM}\n{pl.SYSTEM_LINE}\n\n"
    agent = [r for r in train + dev if r["source"] == "agent"]
    offered = sum(any(t["function"]["name"] in REMOVED_TOOLS for t in r["tools"]) for r in agent)
    called = sum(
        any(c["function"]["name"] in REMOVED_TOOLS for m in r["messages"] for c in m.get("tool_calls") or [])
        for r in agent
    )
    stale = sum(not r["messages"][0]["content"].startswith(base) for r in agent)
    if offered or called:
        problems.append(f"mark_reimbursable is offered in {offered} and called in {called} agent records")
    if stale:
        problems.append(
            f"{stale} agent system prompts differ from the current pipeline-{PIPELINE} prompt: rebuild"
        )
    dev_ids = {r["id"] for r in dev}
    if dev_ids & {r["id"] for r in train}:
        problems.append("train and dev share record ids")

    report = {
        "train": {"length": length_report(train), "balance": balance_report(train)},
        "dev": {"records": len(dev)},
        "decontamination": {
            "train_merchant_groups": len(groups),
            "heldout_brand_groups_in_train": {
                "known_from_v2": len(leak) - len(new_leak),
                "new_in_v3": len(new_leak),
            },
            "heldout_wordings_in_train": {
                "known_from_v2": len((words & held_words) & v2_words),
                "new_in_v3": len(new_words),
            },
            "misata_rows": len(mis),
            "misata_rows_sharing_a_test_merchant": len(mis_leak),
            "agent_households": len(seeds),
            "agent_households_outside_train_range": len(outside),
            "heldout_questions_in_train": len(questions & held_q),
        },
        "pipeline": {
            "version": PIPELINE,
            "tools_offered": [t["function"]["name"] for t in v3_tools()],
            "records_offering_a_removed_tool": offered,
            "records_calling_a_removed_tool": called,
            "records_with_a_stale_system_prompt": stale,
        },
    }
    golden = ROOT / "data/private/golden.jsonl"
    if golden.exists():  # aggregate counts only: how many real descriptions also occur in the SFT text
        g = {(r["input"].get("description") or "").casefold() for r in fmt.read_jsonl(golden)}
        v2 = {
            _user_fields(r)["description"].casefold()
            for r in read("data/sft_v2/train.jsonl")
            if r["source"] == "cat"
        }
        v3d = {_user_fields(r)["description"].casefold() for r in cat}
        report["decontamination"]["golden_descriptions_also_in_sft"] = {"v2": len(g & v2), "v3": len(g & v3d)}
    return report, problems


def _calls_of(rec: dict) -> list[dict]:
    """The tool calls of an SFT agent record, each with its arguments and the result that answered it."""
    msgs, out = rec["messages"], []
    for i, m in enumerate(msgs):
        for j, c in enumerate(m.get("tool_calls") or []):
            args = c["function"]["arguments"]
            res = msgs[i + 1 + j]["content"] if i + 1 + j < len(msgs) else "{}"
            out.append(
                {
                    "name": c["function"]["name"],
                    "arguments": json.loads(args) if isinstance(args, str) else args,
                    "result": json.loads(res),
                }
            )
    return out


MIN_V31_TRAIN = 250
MIN_SUM_TRAIN = 300  # records with a sum_transactions call in train (template plus transformed)


def check_sums(train: list[dict], dev: list[dict]) -> tuple[dict, list[str]]:
    """v3.1 sum_transactions checks over every agent record: each call's result is what the tool returns for its ids
    (count, signed total to the cent, no missing id), its ids come from an earlier search result of the same record,
    and the final answer quotes the tool total when it states one. Template records (id contains "-sum31-") use
    train/dev households only and no test, held-out or probe merchant or question."""
    problems: list[str] = []
    agent = [r for r in train + dev if r["source"] == "agent"]
    excl = mks.eval_exclusions()
    bad, with_sum, tpl, shared_merchant, shared_question, unquoted = Counter(), 0, 0, 0, 0, 0
    parallel = 0
    for r in agent:
        calls = _calls_of(r)
        sums = [c for c in calls if c["name"] == mks.TOOL]
        if not sums:
            continue
        with_sum += 1
        parallel += any(
            sum(c["function"]["name"] == mks.TOOL for c in m.get("tool_calls") or []) > 1
            for m in r["messages"]
        )
        seen: dict[str, dict] = {}
        for c in calls:
            if c["name"] == "search_transactions":
                seen.update({t["id"]: t for t in c["result"].get("transactions", [])})
            if c["name"] != mks.TOOL:
                continue
            ids = c["arguments"]["ids"]
            res = c["result"]
            if "error" in res or res["missing_ids"]:
                bad["error_or_missing_id"] += 1
            elif not set(ids) <= set(seen):
                bad["ids_not_from_an_earlier_search"] += 1
            elif len(ids) > mks.MAX_IDS:
                bad["too_many_ids"] += 1
            else:
                want = round(sum(seen[i]["amount"] for i in dict.fromkeys(ids)), 2)
                if res["count"] != len(set(ids)) or abs(res["total"] - want) > 0.005:
                    bad["result_differs_from_the_rows"] += 1
        quoted = {round(abs(c["result"]["total"]), 2) for c in sums if "total" in c["result"]}
        figs = {round(abs(v), 2) for v in mks.ag.money_figures(r["messages"][-1]["content"])}
        unquoted += not quoted & figs
        if "-sum31-" in r["id"]:
            tpl += 1
            for c in calls:
                if c["name"] == "search_transactions":
                    m = mks._norm(c["arguments"].get("merchant", ""))
                    shared_merchant += bool(m) and m in excl["merchants"]
            shared_question += mks.question_of(r["messages"][1]["content"]) in excl["questions"]
    n_train = sum(r["source"] == "agent" and any(c["name"] == mks.TOOL for c in _calls_of(r)) for r in train)
    no_tool = sum(not any(t["function"]["name"] == mks.TOOL for t in r["tools"]) for r in agent)
    if no_tool:
        problems.append(f"{no_tool} v3.1 agent records do not offer sum_transactions")
    if bad:
        problems.append(f"sum_transactions calls that disagree with their records: {dict(bad)}")
    if shared_merchant:
        problems.append(f"{shared_merchant} v3.1 sum records use a test, held-out or probe merchant")
    if shared_question:
        problems.append(f"{shared_question} v3.1 sum records equal a test, held-out or probe question")
    if unquoted:
        problems.append(f"{unquoted} records with a sum call do not quote its total in the final answer")
    if n_train < MIN_SUM_TRAIN:
        problems.append(
            f"only {n_train} train records with a sum_transactions call (want at least {MIN_SUM_TRAIN})"
        )
    report = {
        "records_with_a_sum_call": {"train": n_train, "dev": with_sum - n_train},
        "template_records": tpl,
        "records_with_parallel_sums": parallel,
        "inconsistent_calls": dict(bad),
        "records_not_quoting_the_total": unquoted,
        "eval_merchants_excluded": len(excl["merchants"]),
        "eval_questions_excluded": len(excl["questions"]),
        "template_records_with_an_eval_merchant": shared_merchant,
        "template_records_with_an_eval_question": shared_question,
    }
    return report, problems


def check_v31(train: list[dict], dev: list[dict]) -> tuple[dict, list[str]]:
    """v3.1 create_rule checks: no record keeps the shapes v3.1 removes, the template records are on train/dev
    households and avoid every merchant and question of the test, held-out and probe create_rule tasks."""
    problems: list[str] = []
    agent = [r for r in train + dev if r["source"] == "agent"]
    bad = Counter()
    for r in agent:
        why = mk31.create_rule_problem({"tool_calls": _calls_of(r)})
        if why:
            bad[why] += 1
    if bad:
        problems.append(f"agent records keep a removed create_rule shape: {dict(bad)}")
    excl = mk31.eval_exclusions()
    tpl = [r for r in agent if f"-{mk31.KIND.split('_')[-1]}-" in r["id"]]
    shared_merchant, shared_question = 0, 0
    for r in tpl:
        rules = [c for c in _calls_of(r) if c["name"] == "create_rule"]
        shared_merchant += any(
            mk31._norm(c["arguments"].get("pattern", "")) in excl["merchants"] for c in rules
        )
        shared_question += mk31.question_of(r["messages"][1]["content"]) in excl["questions"]
    if shared_merchant:
        problems.append(f"{shared_merchant} v3.1 create_rule records use a test, held-out or probe merchant")
    if shared_question:
        problems.append(
            f"{shared_question} v3.1 create_rule records equal a test, held-out or probe question"
        )
    n_train = sum(r["id"].startswith("train-v31-") for r in train)
    if n_train < MIN_V31_TRAIN:
        problems.append(f"only {n_train} v3.1 create_rule records in train (want at least {MIN_V31_TRAIN})")
    sum_report, sum_problems = check_sums(train, dev)
    problems += sum_problems
    shapes = Counter()
    for r in tpl:
        res = [c["result"] for c in _calls_of(r) if c["name"] == "create_rule"]
        shapes["preview" if res and res[0].get("needs_confirmation") else "executed"] += 1
    report = {
        "v31_create_rule_records": {"train": n_train, "dev": len(tpl) - n_train, "shapes": dict(shapes)},
        "agent_create_rule_records": sum(
            any(c["name"] == "create_rule" for c in _calls_of(r)) for r in agent
        ),
        "removed_shapes_left": dict(bad),
        "sum_transactions": sum_report,
        "eval_create_rule_merchants_excluded": len(excl["merchants"]),
        "v31_records_with_an_eval_merchant": shared_merchant,
        "v31_records_with_an_eval_question": shared_question,
    }
    return report, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "check"])
    ap.add_argument(
        "--v31", action="store_true", help="v3.1 create_rule data pass (default --out data/sft_v31)"
    )
    ap.add_argument("--out")
    ap.add_argument("--cat-n", type=int, default=9000)
    ap.add_argument("--prior", default="configs/cat_prior_v2.yaml")
    a = ap.parse_args(argv)
    a.out = a.out or ("data/sft_v31" if a.v31 else "data/sft_v3")
    if a.cmd == "build":
        train, info_t = build_split("train", a.cat_n, 120, a.prior, v31=a.v31)
        dev, info_d = build_split("dev", 600, 5, a.prior, v31=a.v31)
        write(f"{a.out}/train.jsonl", train)
        write(f"{a.out}/dev.jsonl", dev)
        stats = {"train": info_t, "dev": info_d}
        (ROOT / a.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats, indent=2))
        return 0
    train, dev = read(f"{a.out}/train.jsonl"), read(f"{a.out}/dev.jsonl")
    report, problems = check(train, dev)
    if a.v31:
        report["pipeline"]["tools_offered"] = [t["function"]["name"] for t in v3_tools(True)]
        report["v31"], extra = check_v31(train, dev)
        problems += extra
    if (ROOT / "data/sft_v2/train.jsonl").exists():
        v2 = read("data/sft_v2/train.jsonl")
        report["sft_v2_for_comparison"] = {"length": length_report(v2), "balance": balance_report(v2)}
    report["problems"] = problems
    (ROOT / a.out / "checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
