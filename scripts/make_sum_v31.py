"""v3.1 sum_transactions data (docs/plans/retrain-v31.md): deterministic, no teacher call, no cost.

    uv run python scripts/make_sum_v31.py preview --n 12
    uv run python scripts/make_sum_v31.py write --out data/agent/traj_train_v31_sum.jsonl

Why (results/v3/): the v3 9B and 4B models fail multi-step arithmetic (reimb_trip trip totals 16/23 and 11/23,
compare_months, composite, probe_week date-range sums) because they add long lists of amounts themselves; Claude is
right about 97% of the time. The fix is a tool, sum_transactions (hrc_slm.tools.schema.SUM_TOOL): the model picks the
charges and code adds. Two pieces of data teach it:

(a) add_sum_calls transforms an existing trajectory. When its final answer states a total that is the sum of two or
    more transaction amounts from earlier search results (and not a number a tool already returned), a sum_transactions
    call with those ids and its simulated result is inserted before the final answer, and a stated total that
    disagrees with the tool total (a whole-dollar rounding) is fixed to the tool total. Ids that cannot be resolved
    (more than 200, or rows without an id) drop the record. A figure that matches no group of rows (a difference, a
    balance, a single amount) is left alone: it is not a sum.
(b) generate/build make template trajectories on train households: trip totals (the reimbursable total of a work trip
    and the spend total of any trip), merchant totals over a period, category totals over a date range ("Monday
    through today"), and month-versus-month differences (both tool totals quoted, then the one subtraction). Each
    trajectory is produced by agent_runner.run_task (pipeline v3) with a scripted arm, so the messages and tool
    results are byte-identical to what serving sends the model.

No question, merchant or household of the test, held-out or probe tasks is used (eval_exclusions; the check fails the
build if one slips in). Nothing here reads data/private.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrc_slm.eval import agent_grade as ag
from hrc_slm.eval import agent_runner
from hrc_slm.eval.arms import ChatTurn
from hrc_slm.tools import questions as q
from hrc_slm.tools.grading import r2
from hrc_slm.tools.household import SEED_RANGES, add_months, generate_household, month_bounds
from hrc_slm.tools.sim import HouseholdSim, sum_result

_spec = importlib.util.spec_from_file_location("mk3", ROOT / "scripts/make_agent_tasks_v3.py")
mk3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mk3)

KIND = "sum_v31"
PIPELINE = "v3"
MODEL = "scripted-sum-v31"
TOOL = "sum_transactions"
MAX_IDS = 200
MAX_SUMS_PER_RECORD = 4
N_TRAIN, N_DEV = 400, 40
SEED_OFFSET = 97_000  # create_rule v3.1 used 96,000; households are train seeds either way
MAX_HOUSEHOLDS = 3_000
KINDS = ("trip", "merchant", "range", "compare")
EVAL_TASKS = [
    "data/agent/tasks_test.jsonl",
    "data/agent/tasks_test_heldout.jsonl",
    "data/agent/tasks_probes_v3_dev.jsonl",
    "data/agent/tasks_probes_v3_locked.jsonl",
]


# --- decontamination ---------------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def question_of(user_message: str) -> str:
    return user_message.replace(agent_runner.CONFIRM_SUFFIX, "")


def eval_exclusions(paths: list[str] = EVAL_TASKS, root: Path = ROOT) -> dict[str, set[str]]:
    """Every question, and every merchant a task names or searches for, in the evaluation files."""
    questions, merchants = set(), set()
    for p in paths:
        for t in mk3.read_jsonl(root / p):
            questions.add(t["question"])
            merchants.add(_norm((t.get("meta") or {}).get("merchant", "")))
            for c in t["expected"].get("tool_calls", []):
                merchants.add(_norm((c.get("arguments") or {}).get("merchant", "")))
                merchants.add(_norm((c.get("arguments") or {}).get("pattern", "")))
    merchants.discard("")
    return {"questions": questions, "merchants": merchants}


# --- (a) the transformation --------------------------------------------------------------------------
def _search_results(traj: dict) -> list[list[dict]]:
    return [
        c["result"]["transactions"]
        for c in traj.get("tool_calls") or []
        if c["name"] == "search_transactions"
        and not c.get("invalid")
        and not c.get("guarded")
        and isinstance(c.get("result"), dict)
        and isinstance(c["result"].get("transactions"), list)
    ]


def _groups(rows: list[dict]) -> list[list[dict]]:
    """Row sets a model could have added up: everything, spend rows, reimbursable rows, and the buckets per merchant,
    category, month and (month, category) (the aggregates agent_grade accepts), each with two or more rows."""
    by: dict[str, list[dict]] = {}
    for r in rows:
        month = str(r.get("date", ""))[:7]
        for key in (
            "m:" + str(r.get("merchant")),
            "c:" + str(r.get("category")),
            "p:" + month,
            f"pc:{month}:{r.get('category')}",
        ):
            by.setdefault(key, []).append(r)
    out = [
        rows,
        [r for r in rows if r.get("kind") == "spend"],
        [r for r in rows if r.get("reimbursable")],
        *(by[k] for k in sorted(by)),
    ]
    return [g for g in out if len({r.get("id") for r in g}) >= 2]


def _total(rows: list[dict]) -> float:
    return abs(r2(sum(r["amount"] for r in {r["id"]: r for r in rows}.values())))


def _singles(traj: dict, rows: list[dict], question: str) -> list[float]:
    """Numbers a tool already returned, a single amount, or a figure in the question: not a sum the model computed."""
    out: list[float] = [*ag.money_figures(question)]
    for c in traj.get("tool_calls") or []:
        if isinstance(c.get("result"), dict):
            ag._leaves(c["result"], out, skip_rows=True)
    out.extend(r["amount"] for r in rows)
    return [round(abs(v), 2) for v in out]


def _replace_figure(text: str, value: float, exact: float) -> str:
    def sub(m):
        v = float(m.group(3).replace(",", "")) * (1000 if m.group(4) else 1)
        if abs(v - value) > 1e-9:
            return m.group(0)
        return f"{'-' if m.group(1) or m.group(2) else ''}${exact:,.2f}"

    return ag._MONEY.sub(sub, text)


def add_sum_calls(traj: dict) -> tuple[dict, str]:
    """(trajectory, status): status is "unchanged" (no stated sum), "transformed", or "dropped:<why>" (the stated sum
    is there but its ids cannot be resolved). The input is not modified."""
    msgs = traj.get("messages") or []
    final = traj.get("final_answer") or ""
    if not msgs or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls") or not final.strip():
        return traj, "unchanged"
    if any(c["name"] == "create_rule" for c in traj.get("tool_calls") or []):
        return (
            traj,
            "unchanged",
        )  # v3.1 allows no call after an executed create_rule; its answers state counts
    per_result = _search_results(traj)
    union = list({r["id"]: r for rows in per_result for r in rows if r.get("id")}.values())
    all_rows = [r for rows in per_result for r in rows]
    if not all_rows:
        return traj, "unchanged"
    question = next((m["content"] for m in msgs if m["role"] == "user"), "")
    singles = _singles(traj, all_rows, question)
    candidates = [g for rows in per_result for g in _groups(rows)] + _groups(union)
    figures = list(dict.fromkeys(round(abs(v), 2) for v in ag.money_figures(final)))
    picks: list[tuple[float, list[dict], bool]] = []  # (stated figure, rows, needs the figure rewritten)
    for x in figures:
        if x == 0 or any(abs(s - x) < 0.005 for s in singles):
            continue
        hit = next((g for g in candidates if abs(_total(g) - x) < 0.005), None)
        exact = hit is not None
        if hit is None and x == round(x):  # a whole-dollar figure for a cents total
            hit = next((g for g in candidates if abs(_total(g) - x) <= ag.GROUND_TOL), None)
        if hit is None:
            continue
        ids = list(dict.fromkeys(r.get("id") for r in hit))
        if any(not i for i in ids):
            return traj, "dropped:v31:sum_ids_unresolved"
        if len(ids) > MAX_IDS:
            return traj, "dropped:v31:sum_over_200_ids"
        if all(set(ids) != {r["id"] for r in p[1]} for p in picks):
            picks.append((x, hit, not exact))
    if not picks:
        return traj, "unchanged"
    picks = picks[:MAX_SUMS_PER_RECORD]
    lookup = {
        r["id"]: {"id": r["id"], "date": r["date"], "merchant": r["merchant"], "amount": r["amount"]}
        for r in all_rows
    }
    out = copy.deepcopy(traj)
    calls, tool_msgs, answer = [], [], final
    for n, (x, rows, rewrite) in enumerate(picks):
        ids = list(dict.fromkeys(r["id"] for r in rows))
        result = sum_result(lookup, ids)
        cid = f"sum_v31_{n + 1}"
        calls.append({"id": cid, "type": "function", "function": {"name": TOOL, "arguments": {"ids": ids}}})
        tool_msgs.append({"role": "tool", "tool_call_id": cid, "name": TOOL, "content": json.dumps(result)})
        out["tool_calls"].append({"name": TOOL, "arguments": {"ids": ids}, "result": result})
        if rewrite:
            answer = _replace_figure(answer, x, abs(result["total"]))
    out["messages"] = [
        *out["messages"][:-1],
        {"role": "assistant", "content": "", "tool_calls": calls},
        *tool_msgs,
        {**out["messages"][-1], "content": answer},
    ]
    out["final_answer"] = answer
    out["steps"] = out.get("steps", 0) + 1
    out["v31_sums"] = len(picks)
    return out, "transformed"


def transform(trajs: list[dict], counts: Counter) -> list[dict]:
    """add_sum_calls over trajectories; dropped ones leave the list, every outcome is counted."""
    kept = []
    for t in trajs:
        new, status = add_sum_calls(t)
        counts[status] += 1
        if not status.startswith("dropped:"):
            kept.append(new)
    return kept


# --- (b) template tasks ------------------------------------------------------------------------------
def _spend_rows_ok(rows: list[dict]) -> bool:
    return len(rows) >= 2 and all(r["kind"] == "spend" and not r["reimbursable"] for r in rows)


def _search(sim: HouseholdSim, **args) -> dict | None:
    res = sim.execute("search_transactions", args)
    if "error" in res or res["count"] != res["total_matches"] or res["count"] > MAX_IDS:
        return None
    return res


def _call(name: str, args: dict) -> dict:
    return q._call(name, args)


def _task(question: str, calls: list[dict], value: float, meta: dict, script: list, kind: str) -> dict:
    built = q._out(question, calls, value, "money", meta)
    return {**built, "script": script, "v31_part": kind}


def b_trip(sim, rng):
    trips = [t for t in sim.settings["trips"] if t["end"] < sim.today]
    if not trips:
        return None
    t = rng.choice(trips)
    res = _search(sim, start=t["start"], end=t["end"])
    if res is None:
        return None
    rows = res["transactions"]
    spend = [r for r in rows if r["kind"] == "spend"]
    label, person = t["label"], t["person"]
    plan = [_call("get_plan", {}), _call("search_transactions", {"start": t["start"], "end": t["end"]})]
    script = [[("get_plan", {})], [("search_transactions", {"start": t["start"], "end": t["end"]})]]
    meta = {"trip": t["id"]}
    if t["work"] and rng.random() < 0.6:  # the reimbursable total: the failing reimb_trip shape
        pick = [r for r in rows if r["reimbursable"]]
        if len(pick) < 2:
            return None
        text = rng.choice(
            [
                f"How much of the {label} is marked reimbursable?",
                f"What's the total of reimbursable charges from the {label}?",
                f"How much should we be getting paid back for the {label}?",
                f"Total reimbursable spend on {person}'s {label}?",
                f"Add up everything flagged reimbursable from the {label}.",
                f"How much does the {label} come to in reimbursable charges?",
                f"{person}'s {label}: what's the reimbursable amount so far?",
            ]
        )
        script.append([(TOOL, {"of": 1, "pick": "reimb"})])
        return _task(
            text, plan, r2(sum(-r["amount"] for r in pick)), {**meta, "pick": "reimb"}, script, "trip"
        )
    if len(spend) < 2:
        return None
    text = rng.choice(
        [
            f"How much did {person}'s {label} cost in total?",
            f"What did the {label} add up to?",
            f"Total spending on the {label}, please.",
            f"How much did we spend during the {label}?",
            f"Can you tell me what the {label} ran us overall?",
        ]
    )
    script.append([(TOOL, {"of": 1, "pick": "spend"})])
    return _task(text, plan, r2(sum(-r["amount"] for r in spend)), {**meta, "pick": "spend"}, script, "trip")


def _period(sim, rng):
    last = q._last(sim)
    p = rng.choice([last, last, add_months(sim.today[:7], -2)])
    s, e = month_bounds(p)
    return s, e, rng.choice(["last month", f"in {q._mname(p)}"]) if p == last else f"in {q._mname(p)}"


def b_merchant(sim, rng):
    s, e, when = _period(sim, rng)
    by: dict[str, list[dict]] = {}
    for r in sim.rows:
        if s <= r["date"] <= e and r["kind"] == "spend" and not r["reimbursable"] and r["merchant_group"]:
            by.setdefault(r["merchant_group"], []).append(r)
    names = sorted(m for m, rows in by.items() if len(rows) >= 2 and re.fullmatch(r"[A-Za-z0-9 '&.-]+", m))
    if not names:
        return None
    mg = rng.choice(names)
    res = _search(sim, merchant=mg.lower(), start=s, end=e)
    if res is None:
        return None
    rows = res["transactions"]
    if not _spend_rows_ok(rows) or any(r["merchant"] != mg for r in rows):
        return None
    text = rng.choice(
        [
            f"How much did we spend at {mg} {when}?",
            f"What was our total at {mg} {when}?",
            f"Total {mg} charges {when}?",
            f"{when.capitalize()}, how much did {mg} take from us?",
            f"Can you add up our {mg} spending {when}?",
        ]
    )
    args = {"merchant": mg.lower(), "start": s, "end": e}
    script = [[("search_transactions", args)], [(TOOL, {"of": 0, "pick": "spend"})]]
    return _task(
        text,
        [_call("search_transactions", args)],
        r2(sum(-r["amount"] for r in rows)),
        {"merchant": mg},
        script,
        "merchant",
    )


def _monday(iso: str) -> str:
    d = date.fromisoformat(iso)
    return (d - timedelta(days=d.weekday())).isoformat()


def b_range(sim, rng):
    cat = q._spend_cat(sim, rng)
    word = rng.choice(q.CAT_WORDS[cat])
    today = sim.today
    mon = _monday(today)
    form = rng.choice(["through_today", "since_monday", "last7", "last14", "between"])
    if form in ("through_today", "since_monday") and mon == today:
        return None
    if form == "through_today":
        s, text = mon, f"How much have we spent on {word} from Monday ({q._md(mon)}) through today?"
    elif form == "since_monday":
        s, text = (
            mon,
            rng.choice(
                [
                    f"What's our {word} total since Monday?",
                    f"Total {word} spending so far this week, Monday through today?",
                ]
            ),
        )
    elif form == "last7":
        s = (date.fromisoformat(today) - timedelta(days=6)).isoformat()
        text = rng.choice(
            [
                f"How much did {word} cost us over the last 7 days?",
                f"Add up {word} for the past week, counting today.",
            ]
        )
    elif form == "last14":
        s = (date.fromisoformat(today) - timedelta(days=13)).isoformat()
        text = f"What did we spend on {word} in the last two weeks?"
    else:
        s = (date.fromisoformat(today) - timedelta(days=rng.randint(9, 25))).isoformat()
        text = f"How much did we spend on {word} between {q._md(s)} and {q._md(today)}?"
    res = _search(sim, start=s, end=today, category=cat)
    if res is None or not _spend_rows_ok(res["transactions"]):
        return None
    args = {"start": s, "end": today, "category": cat}
    script = [[("search_transactions", args)], [(TOOL, {"of": 0, "pick": "spend"})]]
    value = r2(sum(-r["amount"] for r in res["transactions"]))
    return _task(text, [_call("search_transactions", args)], value, {"category": cat}, script, "range")


def b_compare(sim, rng):
    cat = q._spend_cat(sim, rng)
    p1, p2 = add_months(sim.today[:7], -1), add_months(sim.today[:7], -2)
    a, b = q._cat_rows(sim, cat, p1), q._cat_rows(sim, cat, p2)
    if not a or not b or len(a) < 2 or len(b) < 2 or abs(q._spent(a) - q._spent(b)) < 1:
        return None
    if mk3._tracking_line(generate_seed(sim), sim.state_split, sim.today, cat):
        return None  # a budget line counts exactly this category: v3 teaches the report card there
    word = rng.choice(q.CAT_WORDS[cat])
    big, small = (p1, p2) if q._spent(a) > q._spent(b) else (p2, p1)
    text = rng.choice(
        [
            f"How much more did we spend on {word} in {q._mname(big)} than in {q._mname(small)}?",
            f"Did we spend more on {word} in {q._mname(p1)} or in {q._mname(p2)}, and by how much?",
            f"What's the gap between our {word} spending in {q._mname(p1)} and {q._mname(p2)}?",
            f"By how much did {word} spending change from {q._mname(p2)} to {q._mname(p1)}?",
            f"Compare {word} in {q._mname(p2)} and {q._mname(p1)}: what's the difference?",
        ]
    )
    order = [p2, p1]
    args = [{"start": month_bounds(p)[0], "end": month_bounds(p)[1], "category": cat} for p in order]
    searches = [_search(sim, **x) for x in args]
    if any(s is None for s in searches) or any(not _spend_rows_ok(s["transactions"]) for s in searches):
        return None
    script = [
        [("search_transactions", args[0])],
        [("search_transactions", args[1])],
        [(TOOL, {"of": 0, "pick": "spend"}), (TOOL, {"of": 1, "pick": "spend"})],
    ]
    value = r2(abs(q._spent(a) - q._spent(b)))
    meta = {"category": cat, "months": order}
    return _task(text, [_call("search_transactions", x) for x in args], value, meta, script, "compare")


def generate_seed(sim: HouseholdSim) -> int:
    return sim.seed


BUILDERS = {"trip": b_trip, "merchant": b_merchant, "range": b_range, "compare": b_compare}


def generate(
    n: int, split: str = "train", seed: int = 0, per_household: int = 4, exclude: dict | None = None
) -> list[dict]:
    """n tasks on households no earlier data set used, KINDS in rotation, at most per_household per household."""
    exclude = exclude if exclude is not None else eval_exclusions()
    lo, hi = SEED_RANGES[split]
    rng = random.Random(f"hrc-sum-v31:{split}:{seed}")
    tasks: list[dict] = []
    for k in range(MAX_HOUSEHOLDS):
        if len(tasks) >= n:
            break
        hseed = lo + (SEED_OFFSET + seed * 7919 + k) % (hi - lo)
        state = generate_household(hseed, split)
        sim = HouseholdSim(state)
        sim.seed, sim.state_split = hseed, split
        made, seen_q = 0, set()
        for _ in range(per_household * 8):
            if made == per_household or len(tasks) >= n:
                break
            kind = KINDS[len(tasks) % len(KINDS)]
            built = BUILDERS[kind](sim, rng)
            if built is None or built["question"] in seen_q or built["question"] in exclude["questions"]:
                continue
            if _norm(built["meta"].get("merchant", "")) in exclude["merchants"]:
                continue
            seen_q.add(built["question"])
            task_id = f"{split}-sum31-{len(tasks):05d}"
            tasks.append(
                {
                    "id": task_id,
                    "split": split,
                    "intent": {
                        "trip": "reimb_trip",
                        "merchant": "cat_spend",
                        "range": "cat_spend",
                        "compare": "compare_months",
                    }[kind],
                    "household_seed": hseed,
                    "today": state["today"],
                    **built,
                    "task_type": "seen",
                    "v3_kind": f"{KIND}_{kind}",
                    "confirmation_flow": False,
                }
            )
            made += 1
    if len(tasks) < n:
        print(f"warning: ran out of households at {len(tasks)} of {n} tasks", file=sys.stderr)
    return tasks


# --- the scripted teacher ----------------------------------------------------------------------------
def _usd(x: float) -> str:
    return f"${abs(x):,.2f}"


def answer_text(task: dict, sums: list[dict], rng: random.Random) -> str:
    """The final answer: the tool total(s) quoted as they came back, and for a comparison the one subtraction."""
    kind = task["v31_part"]
    s = sums[0]
    n = s["count"]
    chg = f"{n} charges"
    if kind == "trip":
        what = "reimbursable" if task["meta"]["pick"] == "reimb" else "spent"
        return rng.choice(
            [
                f"That comes to {_usd(s['total'])} {what}, across {chg}.",
                f"{_usd(s['total'])} in total, from {chg} ({what}).",
                f"The total is {_usd(s['total'])} over {chg}.",
            ]
        )
    if kind in ("merchant", "range"):
        return rng.choice(
            [
                f"We spent {_usd(s['total'])} across {chg}.",
                f"That adds up to {_usd(s['total'])}, from {chg}.",
                f"The total is {_usd(s['total'])} over {chg}.",
            ]
        )
    a, b = sums
    first, second = task["meta"]["months"]
    diff = r2(abs(abs(a["total"]) - abs(b["total"])))
    more, less = (first, second) if abs(a["total"]) > abs(b["total"]) else (second, first)
    return rng.choice(
        [
            f"{q._mname(first)} was {_usd(a['total'])} and {q._mname(second)} was {_usd(b['total'])}, so {q._mname(more)} was {_usd(diff)} higher than {q._mname(less)}.",
            f"We spent {_usd(a['total'])} in {q._mname(first)} and {_usd(b['total'])} in {q._mname(second)}. The difference is {_usd(diff)}, with {q._mname(more)} the larger.",
        ]
    )


class ScriptedArm:
    """Runs the task's script: one step per assistant turn, sums built from the search rows it was shown."""

    name = MODEL

    def __init__(self, task: dict):
        self.task, self.rng = task, random.Random(f"v31-sum-answer:{task['id']}")
        self.tool_pipeline = PIPELINE

    def chat(self, system: str, messages: list[dict]) -> ChatTurn:
        results = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        turn = sum(m["role"] == "assistant" for m in messages)
        script = self.task["script"]
        if turn >= len(script):
            return ChatTurn(text=answer_text(self.task, [r for r in results if "total" in r], self.rng))
        calls = []
        for j, (name, args) in enumerate(script[turn]):
            if name == TOOL:
                rows = results[args["of"]]["transactions"]
                keep = {"spend": lambda r: r["kind"] == "spend", "reimb": lambda r: r["reimbursable"]}[
                    args["pick"]
                ]
                args = {"ids": [r["id"] for r in rows if keep(r)]}
            calls.append({"id": f"v31s_{turn}_{j}", "name": name, "arguments": args})
        return ChatTurn(tool_calls=calls, stop_reason="tool_use")


def keep_reason(traj: dict, task: dict) -> str | None:
    """The teacher filter plus the v3.1 shape: the script's calls, one sum per total, ids from the search, no error."""
    why = mk3.keep_reason(traj, task)
    if why:
        return why
    names = [c["name"] for c in traj["tool_calls"]]
    want = [n for step in task["script"] for n, _ in step]
    if names != want:
        return "v31:unexpected_calls"
    if any(
        c.get("invalid") or c["result"].get("missing_ids") for c in traj["tool_calls"] if c["name"] == TOOL
    ):
        return "v31:sum_error"
    return None


def build_trajectory(task: dict) -> dict:
    traj = agent_runner.run_task(ScriptedArm(task), task, pipeline=PIPELINE)
    head = {
        "task_id": task["id"],
        "intent": task["intent"],
        "v3_kind": task["v3_kind"],
        "split": task["split"],
        "model": MODEL,
    }
    return {**head, **traj}


def build(n: int, split: str = "train", seed: int = 0) -> tuple[list[dict], list[dict], Counter]:
    """(trajectories that pass keep_reason, their tasks, rejection counts)."""
    trajs, tasks, why = [], [], Counter()
    for t in generate(n, split, seed):
        traj = build_trajectory(t)
        if (r := keep_reason(traj, t)) is None:
            trajs.append(traj)
            tasks.append(t)
        else:
            why[r] += 1
    return trajs, tasks, why


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["preview", "write"])
    ap.add_argument("--n", type=int, default=N_TRAIN)
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--out", default="data/agent/traj_train_v31_sum.jsonl")
    a = ap.parse_args(argv)
    trajs, tasks, why = build(a.n, a.split)
    print(
        json.dumps(
            {"kept": len(trajs), "rejected": dict(why), "kinds": dict(Counter(t["v31_part"] for t in tasks))}
        )
    )
    if a.cmd == "preview":
        for t, tr in list(zip(tasks, trajs, strict=True))[:4]:
            print("\n" + tr["messages"][1]["content"])
            for c in tr["tool_calls"]:
                print(
                    "  call", c["name"], json.dumps(c["arguments"])[:100], "->", json.dumps(c["result"])[:120]
                )
            print("  answer:", tr["final_answer"])
        return 0
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in trajs))
    out.with_suffix(".tasks.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks)
    )
    print(f"wrote {out} and {out.with_suffix('.tasks.jsonl')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
