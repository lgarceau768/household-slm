"""Retrain-v2 data changes (docs/plans/retrain-v2.md): v2 catalog, templates and shapes; prior SFT sampling;
whole-conversation length drops; the v2 agent task generator. v1 behaviour is pinned by the older tests."""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from hrc_slm.synth import build as sb
from hrc_slm.synth.catalog import load_catalog
from hrc_slm.synth.nonmerchant import TEMPLATES, TEMPLATES_V2, V2_EXTRA
from hrc_slm.synth.render import FORMATS, render_merchant, render_nonmerchant
from hrc_slm.taxonomy import CATEGORIES
from hrc_slm.train import format as fmt
from hrc_slm.train import train as T

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cat_v2():
    return sb.load_catalog_for("v2")


@pytest.fixture(scope="module")
def built_v2(cat_v2):
    rows, _ = sb.build_rows(3000, 7, cat_v2, "v2")
    return rows


def test_v2_catalog_adds_new_brands_only(cat_v2):
    v1 = load_catalog()
    v1_keys = {b.key for b in v1.brands} | {c.lower() for c in v1.conflicts}
    new = [b for b in cat_v2.brands if b.source == "thin_subcategories.yaml"]
    assert len(new) >= 200
    assert not {b.key for b in new} & v1_keys
    assert cat_v2.conflicts == v1.conflicts
    assert {b.subcategory for b in new if b.category == "Dining & Bars"} >= {
        "Alcohol",
        "Bar",
        "Food delivery",
    }
    assert all(b.subcategory in CATEGORIES[b.category] for b in new)


def test_v2_catalog_does_not_reach_v1_heldout_brands(cat_v2):
    held = {b.merchant_group.lower() for b in load_catalog().brands if sb.split_of(b.key) != "train"}
    new_train = [
        b for b in cat_v2.brands if b.source == "thin_subcategories.yaml" and sb.split_of(b.key) == "train"
    ]
    assert not {b.merchant_group.lower() for b in new_train} & held


def test_v2_templates_agree_with_oracle_in_every_format():
    rng = random.Random(3)
    for tpl in V2_EXTRA:
        for f in [f for f, k in FORMATS.items() if k == tpl.account_kind]:
            for _ in range(3):
                sb.check_nonmerchant(tpl, render_nonmerchant(tpl, f, rng))


def test_v2_template_splits_keep_v1_and_pin_additions_to_train():
    v1, v2 = sb.template_splits(), sb.template_splits_v2()
    assert all(v2[t.id] == v1[t.id] for t in TEMPLATES)
    assert all(v2[t.id] == "train" for t in V2_EXTRA)
    assert len(TEMPLATES_V2) == len(TEMPLATES) + len(V2_EXTRA)
    held = {sb._letters(t.description) for t in TEMPLATES if v1[t.id] != "train"}
    assert not {sb._letters(t.description) for t in V2_EXTRA} & held


def test_v2_template_split_refuses_a_heldout_wording(monkeypatch):
    v1 = sb.template_splits()
    test_tpl = next(t for t in TEMPLATES if v1[t.id] == "test")
    clash = type(test_tpl)(**{**test_tpl.__dict__, "id": "clash:x"})
    monkeypatch.setattr(sb, "V2_EXTRA", [clash])
    with pytest.raises(ValueError, match="repeats a v1 dev/test wording"):
        sb.template_splits_v2()


def test_v1_build_ignores_v2_additions():
    rows, _ = sb.build_rows(600, 7)
    v2_ids = {t.id for t in V2_EXTRA}
    assert not any(r["meta"]["template"] in v2_ids for rs in rows.values() for r in rs)
    names = {b.brand for b in load_catalog().brands}
    assert all(r["meta"]["brand"] in names for rs in rows.values() for r in rs if r["meta"]["brand"])


def test_v2_build_is_deterministic_and_valid(cat_v2, built_v2):
    again, _ = sb.build_rows(3000, 7, cat_v2, "v2")
    assert again == built_v2
    rows = [r for rs in built_v2.values() for r in rs]
    assert all(r["target"]["subcategory"] in CATEGORIES[r["target"]["category"]] for r in rows)
    split_brands = {s: {r["meta"]["brand"] for r in built_v2[s] if r["meta"]["brand"]} for s in sb.SPLITS}
    assert not split_brands["train"] & (split_brands["dev"] | split_brands["test"])
    v2_ids = {t.id for t in V2_EXTRA}
    assert not any(r["meta"]["template"] in v2_ids for s in ("dev", "test") for r in built_v2[s])


def test_v2_rows_look_more_like_card_exports(built_v2):
    v1_rows, _ = sb.build_rows(3000, 7)
    v1 = [r for rs in v1_rows.values() for r in rs if r["meta"]["brand"]]
    v2 = [r for rs in built_v2.values() for r in rs if r["meta"]["brand"]]

    def share(rows, pred):
        return sum(map(pred, rows)) / len(rows)

    credit = lambda r: r["input"]["account_kind"] == "credit"
    state = lambda r: bool(re.search(r"\s[A-Z]{2}$", r["input"]["description"]))
    long_ = lambda r: len(r["input"]["description"]) > 30
    mixed = lambda r: r["input"]["description"] != r["input"]["description"].upper()
    padded = lambda r: "   " in r["input"]["description"]
    assert share(v2, credit) > 0.85 > share(v1, credit)
    assert share(v2, state) < share(v1, state) / 3
    assert share(v2, long_) < share(v1, long_) / 3
    assert share(v2, mixed) > 0.05 > share(v1, mixed)
    assert share(v2, padded) > 0.03


def test_render_v1_default_is_unchanged(cat_v2):
    brand = load_catalog().brands[0]
    a = render_merchant(brand, "chase-card", random.Random(5))
    b = render_merchant(brand, "chase-card", random.Random(5), False, "v1")
    assert a == b


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        sb.load_catalog_for("v9")


# --- SFT sampling --------------------------------------------------------------------------------


def _row(i, cat, sub, brand):
    return {
        "id": f"r{i:05d}",
        "input": {"description": "X", "amount": -1.0, "account_kind": "credit", "date": "2025-01-01"},
        "target": {"merchant_group": brand, "category": cat, "subcategory": sub, "kind": "spend"},
        "meta": {"brand": brand, "issuer_format": "chase-card"},
    }


def _pool():
    rows, i = [], 0
    for cat, sub, brands, per in [
        ("Dining & Bars", "Restaurant", 20, 50),
        ("Dining & Bars", "Bar", 3, 10),
        ("Groceries", "Supermarket", 10, 50),
        ("Loans", "Student loan", 2, 5),
    ]:
        for b in range(brands):
            for _ in range(per):
                rows.append(_row(i, cat, sub, f"{sub}-{b}"))
                i += 1
    return rows


def test_prior_sample_weights_floor_and_brand_round_robin():
    rows = _pool()
    out = fmt.prior_sample(rows, 400, {"Dining & Bars": 3, "Groceries": 1, "Loans": 1}, floor=20, seed=1)
    assert out == fmt.prior_sample(
        list(reversed(rows)), 400, {"Dining & Bars": 3, "Groceries": 1, "Loans": 1}, 20, 1
    )
    c = Counter(r["target"]["subcategory"] for r in out)
    assert c["Bar"] == 20  # floor beats its proportional share
    assert c["Student loan"] == 10  # capped at what exists
    assert c["Restaurant"] > c["Supermarket"]  # Dining weighted 3x Groceries
    per_brand = Counter(r["meta"]["brand"] for r in out if r["target"]["subcategory"] == "Supermarket")
    assert max(per_brand.values()) - min(per_brand.values()) <= 1
    assert len({r["id"] for r in out}) == len(out)


def test_load_weights(tmp_path):
    p = tmp_path / "w.yaml"
    p.write_text('weights:\n  "Groceries": 2\n')
    assert fmt.load_weights(p) == {"Groceries": 2.0}
    p.write_text("[]\n")
    with pytest.raises(ValueError):
        fmt.load_weights(p)
    assert fmt.load_weights(ROOT / "configs" / "cat_prior_v2.yaml")["Dining & Bars"] > 10


def _traj(tid, answer="Done.", pad=0):
    return {
        "task_id": tid,
        "messages": [
            {"role": "user", "content": "q" + "x" * pad},
            {"role": "assistant", "content": answer},
        ],
    }


def test_build_sft_prior_multi_agent_and_max_chars(tmp_path):
    cat = tmp_path / "cat.jsonl"
    cat.write_text("".join(json.dumps(r) + "\n" for r in _pool()))
    a1, a2 = tmp_path / "a1.jsonl", tmp_path / "a2.jsonl"
    a1.write_text(json.dumps(_traj("t1")) + "\n" + json.dumps(_traj("t2", pad=5000)) + "\n")
    a2.write_text(json.dumps(_traj("t1")) + "\n" + json.dumps(_traj("t3")) + "\n")
    w = tmp_path / "w.yaml"
    w.write_text("Groceries: 1\nDining & Bars: 1\nLoans: 1\n")
    res = fmt.build_sft(
        tmp_path / "o.jsonl", cat, 100, [a1, a2], cat_prior=w, cat_floor=5, agent_max_chars=1000
    )
    assert res["agent"] == 2 and res["agent_too_long"] == 1 and res["agent_skipped"] == 0
    assert 70 <= res["cat"] <= 110  # n=100 split by weight; Loans is capped at the 10 rows it has
    capped = fmt.build_sft(tmp_path / "p.jsonl", agent=[f"{a1}@1", a2])
    assert capped["agent"] + capped["agent_skipped"] in (
        2,
        3,
    )  # one row of a1, then a2 without the duplicate t1
    assert fmt._read_capped(f"{a1}@1", 0) == fmt._read_capped(f"{a1}@1", 0)
    assert len(fmt._read_capped(a1, 0)) == 2


# --- training length handling ------------------------------------------------------------------


class _Tok:
    def apply_chat_template(
        self, messages, tools=None, tokenize=False, add_generation_prompt=False, enable_thinking=True
    ):
        out = ""
        last = len(messages) - 1
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and i == last:
                out += "<|im_start|>assistant\n" + T.THINK_OFF + m["content"] + "<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + T.THINK_OFF
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


def test_build_texts_whole_conversation_drop():
    rec = {
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "call"},
            {"role": "tool", "content": "r" * 300},
            {"role": "assistant", "content": "answer"},
        ]
    }
    rows, dropped = T.build_texts(_Tok(), [rec], 200)
    assert len(rows) == 1 and dropped == 1  # v1: the early turn survives without its answer
    rows, dropped = T.build_texts(_Tok(), [rec], 200, whole_conversation=True)
    assert rows == [] and dropped == 2


def test_v2_config_parses():
    a = T.parse_args(["--config", str(ROOT / "configs" / "qwen3-8b-v2.yaml")], env={})
    assert a.max_seq_length == 16384 and a.drop_overlong_conversations is True
    assert (a.batch_size, a.grad_accum) == (1, 16)
    v1 = T.parse_args(["--config", str(ROOT / "configs" / "qwen3-8b.yaml")], env={})
    assert v1.max_seq_length == 16384 and v1.drop_overlong_conversations is False


# --- v2 agent tasks ------------------------------------------------------------------------------


def _tasks_mod():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_agent_tasks_v2 as m

    return m


def test_v2_tasks_new_households_and_retry():
    m = _tasks_mod()
    tasks = m.generate({"cat_spend": 3, "top_merchant": 2}, "train", seed=0, per_household=1)
    assert Counter(t["intent"] for t in tasks) == {"cat_spend": 3, "top_merchant": 2}
    assert all(t["household_seed"] >= m.SEED_OFFSET for t in tasks)
    assert len({t["id"] for t in tasks}) == 5
    assert tasks == m.generate({"cat_spend": 3, "top_merchant": 2}, "train", seed=0, per_household=1)
    left = m.retry(tasks, [{"task_id": tasks[0]["id"]}])
    assert [t["id"] for t in left] == [t["id"] for t in tasks[1:]]
    with pytest.raises(SystemExit):
        m.generate({"nope": 1}, "train")
