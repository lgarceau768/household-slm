import json

import pytest

from hrc_slm.eval import categorize
from hrc_slm.eval.arms import ClaudeArm, FakeArm, OpenAICompatArm, make_arm
from tests.fakes import CATS, FakeAnthropicClient, make_row

GOOD = json.dumps(
    {
        "merchant_group": "harris teeter!",
        "category": "Groceries",
        "subcategory": "supermarket",
        "kind": "spend",
    }
)


def test_run_metrics_and_no_overwrite(tmp_path):
    rows = [make_row(0), make_row(1, seen=False), make_row(2, split="dev")]
    outs = iter(
        [
            GOOD,
            "garbage",
            json.dumps(
                {"merchant_group": "x", "category": "Dining & Bars", "subcategory": "Coffee", "kind": "spend"}
            ),
        ]
    )
    arm = FakeArm(lambda s, u: next(outs), name="fake:a", cost_per_call=0.001)
    p = categorize.run(arm, rows, tmp_path, "r1", categories=CATS)
    body = json.loads(p.read_text())
    m = body["metrics"]["overall"]
    assert m["n"] == 3 and m["invalid_rate"] == pytest.approx(1 / 3)
    assert m["category_acc"] == pytest.approx(1 / 3) and m["merchant_group_acc"] == pytest.approx(1 / 3)
    assert m["kind_acc"] == pytest.approx(2 / 3) and m["cat_sub_acc"] == pytest.approx(1 / 3)
    assert m["cost_per_1k_calls_usd"] == pytest.approx(1.0)
    assert set(body["metrics"]["by_split"]) == {"test", "dev"}
    assert set(body["metrics"]["by_seen_brand"]) == {"True", "False"}
    assert p.name == "categorize_fake-a_r1.json"
    with pytest.raises(FileExistsError):
        categorize.run(arm, rows[:1], tmp_path, "r1", categories=CATS)


def test_run_concurrency_keeps_row_order(tmp_path):
    import time

    rows = [make_row(i) for i in range(12)]

    def reply(s, u):
        time.sleep(0.01 * (hash(u) % 3))  # finish out of order
        return GOOD

    arm = FakeArm(reply, name="fake:c", cost_per_call=0.0)
    p = categorize.run(arm, rows, tmp_path, "c1", categories=CATS, concurrency=4)
    body = json.loads(p.read_text())
    assert [x["id"] for x in body["predictions"]] == [r["id"] for r in rows]
    assert body["concurrency"] == 4 and body["metrics"]["overall"]["n"] == 12


def test_load_rows_filters(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text("\n".join(json.dumps(make_row(i, split="test" if i % 2 else "dev")) for i in range(6)))
    assert len(categorize.load_rows(f, "test")) == 3
    assert len(categorize.load_rows(f, None, 2)) == 2


def test_claude_arm_uses_effort_low_and_costs():
    cl = FakeAnthropicClient(GOOD)
    c = ClaudeArm("claude-haiku-5-5", client=cl).complete("sys", "user")
    kw = cl.calls[0]
    assert kw["output_config"] == {"effort": "low"} and "temperature" not in kw and "tool_choice" not in kw
    assert c.text == GOOD and c.cost_usd == pytest.approx((1000 * 0.1 + 100 * 0.5) / 1e6)


def test_openai_compat_arm():
    seen = {}

    def post(url, payload, headers):
        seen.update(url=url, payload=payload)
        return {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    c = OpenAICompatArm("http://h:8000/", "m", http_post=post).complete("s", "u")
    assert seen["url"] == "http://h:8000/v1/chat/completions" and seen["payload"]["temperature"] == 0
    assert c.text == "hi" and c.usage["input_tokens"] == 5


def test_make_arm():
    assert make_arm("claude:claude-haiku-5-5").name == "claude:claude-haiku-5-5"
    assert make_arm("openai-compat:http://x").name.startswith("openai-compat:")
    with pytest.raises(ValueError):
        make_arm("zzz:1")
