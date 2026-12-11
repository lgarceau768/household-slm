import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "hf_survey", Path(__file__).parent.parent / "scripts" / "hf_survey.py"
)
hf_survey = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hf_survey)


def test_tool_format_names_each_wire_format():
    assert hf_survey.tool_format("{{ '<tool_call>\\n<function=' + name }}").startswith("XML")
    assert hf_survey.tool_format("<tool_call>{{ tool_call | tojson }}</tool_call>").startswith("Hermes")
    assert hf_survey.tool_format("[TOOL_CALLS]").startswith("Mistral")
    assert hf_survey.tool_format("<|tool_call>call:").startswith("Gemma")
    assert hf_survey.tool_format("plain chat") == "-"


def test_row_and_markdown_from_hub_metadata():
    meta = {
        "cardData": {"license": "apache-2.0"},
        "safetensors": {"total": 8_190_735_360},
        "downloads": 10,
        "likes": 2,
        "lastModified": "2025-07-26T03:49:13.000Z",
    }
    r = hf_survey.row("Qwen/Qwen3-8B", meta, {"chat_template": "<tool_call>"}, "")
    assert r["params_b"] == 8.19 and r["license"] == "apache-2.0" and r["last_modified"] == "2025-07-26"
    assert r["tool_format"].startswith("Hermes") and r["response_template"] is False
    md = hf_survey.to_markdown([r])
    assert md.splitlines()[2].startswith("| Qwen/Qwen3-8B | 8.19 | apache-2.0 |")
