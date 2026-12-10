"""Cross-module contracts: synth rows -> SFT, teacher trajectories -> SFT, arms -> agent loop, results -> cost."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hrc_slm import prompts
from hrc_slm.cost import stats_from_result
from hrc_slm.eval import agent_runner, categorize
from hrc_slm.eval.arms import make_arm
from hrc_slm.serve import sampling
from hrc_slm.serve.arm import SageMakerArm
from hrc_slm.teacher import agent as teacher_agent
from hrc_slm.tools.questions import generate_tasks
from hrc_slm.train import format as fmt

SAMPLE = Path(__file__).parent / "fixtures" / "synth_sample.jsonl"


class FakeChatClient:
    """Stands in for SageMakerChatClient: first turn asks for a tool via Hermes text, then answers."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, tools=None, temperature=0.0, top_p=None, max_tokens=0):
        self.calls.append({"messages": messages, "tools": tools, "temperature": temperature, "top_p": top_p})
        return self.replies.pop(0)


def test_make_arm_sagemaker_passes_cli_region_profile_and_component():
    arm = make_arm("sagemaker:ep@ep-ic", profile="p", region="eu-west-1")
    assert (arm.endpoint, arm.client.inference_component) == ("ep", "ep-ic")
    assert (arm.client.region, arm.client.profile) == ("eu-west-1", "p")
    assert make_arm("sagemaker:ep?region=us-west-2", region="eu-west-1").client.region == "us-west-2"


def test_sagemaker_arm_chat_uses_agent_sampling_tools_and_gpu_cost():
    reply = {
        "choices": [{"message": {"content": "ok", "tool_calls": None}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }
    client = FakeChatClient([reply])
    arm = SageMakerArm("ep", client=client)
    turn = arm.chat("sys", [{"role": "user", "content": "hi"}])
    call = client.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "sys"}
    assert call["tools"] and call["temperature"] == sampling.AGENT.temperature
    assert call["top_p"] == sampling.AGENT.top_p
    assert (turn.text, turn.stop_reason, turn.usage["input_tokens"]) == ("ok", "end_turn", 10)
    assert turn.cost_usd > 0


def test_agent_loop_on_sagemaker_arm_to_teacher_style_sft_and_cost(tmp_path):
    task = generate_tasks(10, "train", 0, 5)[0]
    sim = agent_runner.default_sim_factory(task)
    call = task["expected"]["tool_calls"][0]
    tool = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5},
    }
    done = {
        "choices": [{"message": {"content": "Done."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 1},
    }
    arm = SageMakerArm("tuned-ep", client=FakeChatClient([tool, done]))
    out = agent_runner.run(arm, [task], tmp_path, "r1", sim_factory=lambda _t: sim)
    body = json.loads(out.read_text())
    stats = stats_from_result(body)  # cost reads agent results too
    assert stats and stats.task == "ask" and stats.n == 1
    assert stats.usage["input_tokens"] == 12
    traj = body["results"][0]["trajectory"]
    rec = fmt.agent_conversation({**traj, "task_id": task["id"]})
    assert rec["id"] == task["id"] and rec["messages"][0]["role"] == "system"
    assert rec["messages"][1]["content"] == agent_runner.user_message(task)
    assert rec["messages"][-1]["content"] == "Done."


def test_write_tasks_carry_explicit_confirmation_unless_they_are_confirmation_flow():
    tasks = [t for t in generate_tasks(120, "train", 1, 10) if t["write"]]
    assert tasks
    flow = [t for t in tasks if t["confirmation_flow"]]
    assert flow and len(flow) < len(tasks)
    for t in tasks:
        has = bool(agent_runner._CONFIRMED.search(agent_runner.user_message(t)))
        assert has != t["confirmation_flow"]  # flow tasks: no confirmation in the text; the others: explicit


def test_synth_rows_round_trip_through_sft_and_the_categorize_parser():
    rows = [json.loads(line) for line in SAMPLE.read_text().splitlines() if line.strip()]
    for r in rows:
        conv = fmt.cat_conversation(r)
        system, user, assistant = (m["content"] for m in conv["messages"])
        assert system == prompts.categorize_system()
        assert user == prompts.render_categorize_user(r["input"])
        assert prompts.parse_categorize_output(assistant) == r["target"]


def test_teacher_kept_row_feeds_build_sft(tmp_path):
    task = generate_tasks(10, "train", 2, 5)[0]
    sim = agent_runner.default_sim_factory(task)
    traj = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    kept = tmp_path / "traj.jsonl"
    kept.write_text(json.dumps({"task_id": task["id"], **traj}) + "\n")
    assert teacher_agent.load_jsonl(kept)[0]["task_id"] == task["id"] and sim
    res = fmt.build_sft(tmp_path / "sft.jsonl", agent=kept)
    assert res["agent"] == 1
    assert json.loads((tmp_path / "sft.jsonl").read_text())["id"] == task["id"]


def test_golden_file_matches_categorize_contract():
    golden = Path("data/private/golden.jsonl")
    if not golden.exists():
        pytest.skip("golden set not built (private, gitignored)")
    rows = categorize.load_rows(golden, limit=20)
    for r in rows:
        assert set(r["input"]) >= {"description", "amount", "account_kind", "date"}
        assert set(r["target"]) == {"merchant_group", "category", "subcategory", "kind"}
        prompts.render_categorize_user(r["input"])
