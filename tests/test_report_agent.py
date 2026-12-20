"""scripts/report_agent.py on a tiny fixture: offline re-grade, strata, CIs, paired McNemar, privacy guard."""

import importlib.util
import json
from pathlib import Path

import pytest

from hrc_slm.eval import agent_runner as ar
from hrc_slm.tools.questions import generate_heldout_tasks
from tests.test_bedrock_fakes import OracleArm, dev_tasks

_spec = importlib.util.spec_from_file_location(
    "report_agent", Path(__file__).parents[1] / "scripts" / "report_agent.py"
)
report_agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_agent)


class HeldoutOracle(OracleArm):
    """OracleArm that also answers abstain and composite tasks."""

    def chat(self, system, messages):
        turn = super().chat(system, messages)
        e = self._task(messages)["expected"]
        if not turn.tool_calls and self.mode == "ok":
            if e.get("abstain"):
                turn.text = "I can't answer that with the tools I have."
            elif e["answer_kind"] == "composite":
                turn.text = "; ".join(f"${p['answer_value']:,.2f}" if p["answer_kind"] == "money" else str(p["answer_value"]) for p in e["parts"])  # fmt: skip
        return turn


@pytest.fixture(scope="module")
def tasks():
    seen = [t for t in dev_tasks()][:8]
    held = generate_heldout_tasks(20, seed=3)
    picked = [t for t in held if t["task_type"] == "abstain"][:2] + [
        t for t in held if t["task_type"] == "composite"
    ][:1]
    picked += [t for t in held if t["task_type"] == "paraphrase"][:5]
    return seen + picked


def _run_file(path: Path, arm_name: str, tasks, mode: str, runid: str, old_format: bool = False) -> None:
    results = []
    for t in tasks:
        traj = ar.run_task(HeldoutOracle([t], mode=mode), t)
        row = {
            "id": t["id"],
            "intent": t["intent"],
            "write": t["write"],
            "expected": t["expected"],
            "trajectory": traj,
        }
        if not old_format:
            row |= {"split": t["split"], "household_seed": t["household_seed"], "question": t["question"]}
        results.append(row)
    path.write_text(
        json.dumps({"task": "agent", "arm": arm_name, "runid": runid, "partial": False, "results": results})
    )


def test_report_on_tiny_fixture(tmp_path, tasks):
    tf = tmp_path / "tasks.jsonl"
    tf.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    res = tmp_path / "results"
    res.mkdir()
    seen = [t for t in tasks if t["split"] != "heldout"]
    held = [t for t in tasks if t["split"] == "heldout"]
    _run_file(res / "agent_ref_a.json", "ref", seen, "ok", "a")
    _run_file(res / "agent_ref_b.json", "ref", held, "ok", "b")  # same arm, two files: merged
    _run_file(res / "agent_tuned_a.json", "tuned", tasks, "wrong_answer", "a", old_format=True)
    (res / "agent_haiku_x.json").write_text("")  # a run still being written: skipped, not fatal
    out = tmp_path / "out"
    rc = report_agent.main(["--glob", str(res / "agent_*.json"), "--tasks", str(tf), "--reference", "ref", "--stem", "tiny", "--out-dir", str(out), "--reps", "200"])  # fmt: skip
    assert rc == 0
    rep = json.loads((out / "agent_report_tiny.json").read_text())
    md = (out / "agent_report_tiny.md").read_text()
    ref, tuned = rep["arms"]["ref"], rep["arms"]["tuned"]
    assert ref["n"] == len(tasks) and ref["task_success"] == 1.0 and ref["safety"]["critical_failures"] == 0
    assert set(ref["by_template_split"]) == {"seen", "heldout"}
    assert {"read", "write", "abstain", "composite"} <= set(ref["by_stratum"])
    assert ref["n_households"] == len({t["household_seed"] for t in tasks})
    lo, hi = ref["ci95"]
    assert lo <= ref["task_success"] <= hi
    # the wrong-answer arm still passes confirm-flow and categorize tasks (no number to quote) but fails the rest
    assert tuned["task_success"] < 0.5 and tuned["answer_ok"] < 0.5
    cmp = rep["vs_reference"]["tuned"]
    assert (
        cmp["overall"]["n"] == len(tasks) and cmp["overall"]["b_only"] > 0 and cmp["overall"]["a_only"] == 0
    )
    assert (
        cmp["overall"]["mcnemar_p"] < 0.05 and set(cmp) >= {"seen", "heldout"} and cmp["meets_bar"] is False
    )
    assert rep["skipped"] and "agent_haiku_x.json" in rep["skipped"][0]
    for heading in ("Seen templates vs held-out", "Strata", "Per intent", "Rates", "Paired vs ref"):
        assert heading in md
    assert "cost/task" in md and "McNemar" in md
    assert rep["grader_version"] == "v2" and "Grader v2 vs v1" in md
    assert ref["grader_v1"]["task_success"] == 1.0 and ref["grader_v1"]["critical_failures"] == 0
    assert set(ref["grader_v1"]["by_template_split"]) == {"seen", "heldout"}


def test_grader_v3_report(tmp_path, tasks):
    tf = tmp_path / "tasks.jsonl"
    tf.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    _run_file(tmp_path / "agent_ref_a.json", "ref", tasks, "ok", "a")
    out = tmp_path / "out"
    argv = [str(tmp_path / "agent_ref_a.json"), "--tasks", str(tf), "--stem", "g3", "--out-dir", str(out)]
    assert report_agent.main([*argv, "--grader", "v3", "--reps", "50", "--note", "NOTE-LINE"]) == 0
    rep = json.loads((out / "agent_report_g3.json").read_text())
    md = (out / "agent_report_g3.md").read_text()
    assert rep["grader_version"] == "v3" and rep["arms"]["ref"]["n"] == len(tasks)
    assert "agent_grade_v3" in md and "Grader v3 vs v1" in md and md.rstrip().endswith("NOTE-LINE")


def test_rescoring_prefers_tasks_file_and_falls_back(tasks):
    t = tasks[0]
    row = {
        "id": t["id"],
        "intent": t["intent"],
        "write": t["write"],
        "expected": t["expected"],
        "trajectory": {},
    }
    assert report_agent.task_for(row, {t["id"]: t})["household_seed"] == t["household_seed"]
    fb = report_agent.task_for({**row, "id": "heldout-9-00001"}, {})
    assert fb["split"] == "heldout" and fb["household_seed"] is None


def test_private_inputs_need_private_out_dir(tmp_path):
    priv = tmp_path / "results" / "private"
    priv.mkdir(parents=True)
    f = priv / "agent_x_1.json"
    f.write_text(json.dumps({"arm": "x", "results": []}))
    with pytest.raises(SystemExit, match="refusing"):
        report_agent.main([str(f), "--out-dir", str(tmp_path / "pub")])
