import json

import pytest

from scripts.patch_chat_template import NEW, OLD, patch_template, patch_tokenizer_config

TEMPLATE = (
    "{%- if add_generation_prompt %}<|im_start|>assistant\n"
    + OLD
    + "<think>\n\n</think>\n\n{%- endif %}{%- endif %}"
)


def test_patch_flips_default_and_is_idempotent():
    out = patch_template(TEMPLATE)
    assert NEW in out and OLD not in out
    assert patch_template(out) == out


def test_patch_rejects_unknown_template():
    with pytest.raises(ValueError):
        patch_template("no qwen marker here")


def test_patch_tokenizer_config_only_touches_template():
    raw = json.dumps({"chat_template": TEMPLATE, "eos_token": "<|im_end|>"})
    cfg = json.loads(patch_tokenizer_config(raw))
    assert NEW in cfg["chat_template"] and cfg["eos_token"] == "<|im_end|>"


def test_patched_real_template_renders_empty_think_block_by_default():
    jinja2 = pytest.importorskip("jinja2")
    t = jinja2.Environment().from_string(patch_template(TEMPLATE))
    assert "<think>" in t.render(add_generation_prompt=True)
    assert "<think>" not in t.render(add_generation_prompt=True, enable_thinking=True)


def test_patch_tokenizer_config_without_embedded_template_is_unchanged():
    raw = json.dumps({"eos_token": "<|im_end|>"})
    assert patch_tokenizer_config(raw) == raw
