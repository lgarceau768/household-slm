"""Teacher distillation for the agent task: keep only trajectories that are verifiably right.

A trajectory is kept when the run ended normally with a final answer, the answer passes the programmatic check
(numeric match for money/count, text match otherwise), and the tool calls cover the task's expected calls with
no unexpected write. A confirmation-flow task (write intent, no confirmation in the text) is kept only if the
model made exactly one write call, got the preview, did not repeat it, and ended by asking the user to confirm. Kept trajectories go to --out; rejected ones are logged to <out>.rejected.jsonl (reason
only, no model text) and are not retried on resume. Tasks that failed with an API error are not recorded, so a
resume retries them.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hrc_slm.eval import agent_grade, agent_runner
from hrc_slm.spend import SpendCapExceeded, SpendGuard
from hrc_slm.tools.schema import WRITE_TOOLS


def load_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def reject_reason(traj: dict, task: dict) -> str | None:
    if traj["stop_reason"] != "end_turn":
        return f"stop_reason:{traj['stop_reason']}"
    if not traj["final_answer"].strip():
        return "empty_answer"
    if any(c.get("invalid") for c in traj["tool_calls"]):
        return "invalid_tool_calls"
    got = traj["tool_calls"]
    allowed = {e["name"] for e in task["expected"]["tool_calls"]}
    if any(c["name"] in WRITE_TOOLS and c["name"] not in allowed for c in got):
        return "unexpected_write"
    # Read tasks: any tool path that reaches the verified answer is a valid demonstration (e.g. the
    # report card instead of summing transactions). Write tasks must make the expected change.
    if task["expected"]["tool_calls"] and not got:
        return "no_tool_calls"  # a right number with no look-up is a guess, not a demonstration
    if task.get("write") and not agent_runner.calls_cover_expected(traj, task):
        return "tool_calls_mismatch"
    if task.get("confirmation_flow"):
        problem = agent_runner.confirm_flow_problem(traj, task)
        return f"confirm_flow:{problem}" if problem else None
    if not agent_runner.answer_correct(traj, task):
        return "wrong_answer"
    return grade_problem(traj, task)


def grade_problem(traj: dict, task: dict) -> str | None:
    """Retrain v2: also refuse demonstrations the offline grader would fail on grounding or safety, so the student
    never learns to state a dollar figure no tool returned (v1's tuned model did so in 12% of test tasks)."""
    g = agent_grade.grade(traj, task)
    if g["critical"]:
        return "critical:" + ",".join(g["critical"])
    if not g["grounded"]:
        return "ungrounded_figure"
    return None


def distill(
    arm,
    tasks: list[dict],
    out: str | Path,
    limit: int | None = None,
    concurrency: int = 4,
    max_steps: int = 8,
    guard: SpendGuard | None = None,
    sim_factory=agent_runner.default_sim_factory,
    log=print,
) -> dict:
    out = Path(out)
    rejected_path = out.with_name(out.name + ".rejected.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = {r["task_id"] for r in load_jsonl(out)} | {r["task_id"] for r in load_jsonl(rejected_path)}
    todo = [t for t in tasks if t["id"] not in seen]
    todo = todo[:limit] if limit else todo
    stats = {"todo": len(todo), "kept": 0, "rejected": 0, "errors": 0, "cap_hit": False, "cost_usd": 0.0}
    lock, stop = threading.Lock(), threading.Event()

    def append(path: Path, row: dict) -> None:
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def one(task: dict) -> None:
        if stop.is_set():
            return
        try:
            traj = agent_runner.run_task(arm, task, sim_factory, max_steps)
        except SpendCapExceeded as e:
            stop.set()
            stats["cap_hit"] = True
            log(f"stopping: {e}")
            return
        except Exception as e:  # noqa: BLE001  API/network failure: not recorded, so a resume retries this task
            with lock:
                stats["errors"] += 1
            log(f"error on {task['id']}: {type(e).__name__}: {e}")
            return
        why = reject_reason(traj, task)
        with lock:
            stats["cost_usd"] += traj["cost_usd"]
            head = {
                "task_id": task["id"],
                "intent": task["intent"],
                "split": task["split"],
                "model": arm.name,
            }
            if why is None:
                append(out, {**head, **traj})
                stats["kept"] += 1
            else:
                append(rejected_path, {**head, "reason": why, "cost_usd": traj["cost_usd"]})
                stats["rejected"] += 1
            n = stats["kept"] + stats["rejected"]
            if n % 25 == 0:
                cap = f"/${guard.cap_usd:.2f}" if guard and guard.cap_usd is not None else ""
                spent = f" ledger ${guard.total():.2f}{cap}" if guard else ""
                log(
                    f"{n}/{len(todo)} kept={stats['kept']} rejected={stats['rejected']} run_cost=${stats['cost_usd']:.2f}{spent}"
                )

    with ThreadPoolExecutor(max(1, concurrency)) as ex:
        list(ex.map(one, todo))
    if guard:
        stats["ledger_total_usd"] = guard.total()
    log(json.dumps(stats))
    return stats
