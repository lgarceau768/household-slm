"""Encoder arm: pure helpers, harness wiring with a fake predictor, and a tiny offline training run."""

from __future__ import annotations

import json

import pytest

from hrc_slm import prompts
from hrc_slm.encoder import arm as encoder_arm
from hrc_slm.encoder.text import label_of, merchant_group, parse_user, reply, split_label, to_text
from hrc_slm.eval import categorize
from hrc_slm.eval.arms import make_arm
from tests.fakes import make_row


def test_parse_user_inverts_the_rendered_prompt():
    row = make_row(1)
    inp = parse_user(prompts.render_categorize_user(row["input"]))
    assert inp == row["input"]
    blank = parse_user(prompts.render_categorize_user({"description": "X", "amount": None}))
    assert blank["counterparty"] is None and blank["amount"] is None


def test_to_text_keeps_the_prompt_fields_and_amount_sign():
    inp = make_row(1)["input"]
    assert to_text(inp) == "Harris Teeter #1 | counterparty: Harris Teeter | credit money out 12.50"
    inp2 = {**inp, "amount": 40.0, "counterparty": None, "issuer_category": "Payment"}
    assert to_text(inp2) == "Harris Teeter #1 | issuer: Payment | credit money in 40.00"


def test_joint_label_round_trip_and_reply_parses():
    t = {"merchant_group": "Vet Co", "category": "Pets", "subcategory": "Vet", "kind": "spend"}
    assert split_label(label_of(t)) == {k: t[k] for k in ("category", "subcategory", "kind")}
    inp = {"description": "TST* JOES BBQ #1234", "counterparty": None}
    assert merchant_group(inp) == "JOES BBQ"
    out = prompts.parse_categorize_output(reply(inp, label_of(t), 0.9))
    assert out == {"merchant_group": "JOES BBQ", "category": "Pets", "subcategory": "Vet", "kind": "spend"}


def test_encoder_arm_runs_in_the_harness(tmp_path, monkeypatch):
    seen = []

    def fake_predictor(text):
        seen.append(text)
        return "Groceries\tSupermarket\tspend", 0.97

    monkeypatch.setattr(encoder_arm, "load_predictor", lambda *a, **k: fake_predictor)
    arm = make_arm("encoder:outputs/encoder/modernbert-base-v2?device=cpu")
    assert arm.name == "encoder:modernbert-base-v2"
    rows = [make_row(i) for i in range(3)] + [make_row(9, "Starbucks", "Dining & Bars", "Coffee")]
    path = categorize.run(arm, rows, tmp_path, runid="t1")
    assert path.name == "categorize_encoder-modernbert-base-v2_t1.json"
    body = json.loads(path.read_text())
    m = body["metrics"]["overall"]
    assert m["n"] == 4 and m["category_acc"] == 0.75 and m["invalid_rate"] == 0.0
    assert m["merchant_group_acc"] == 1.0 and m["total_cost_usd"] == 0.0
    assert seen[0].startswith("Harris Teeter #0 | counterparty: Harris Teeter")


def test_cascade_merges_by_confidence_and_picks_threshold_on_dev(tmp_path):
    from hrc_slm.encoder import cascade

    def res(arm, rows):
        return {"arm": arm, "predictions": rows}

    def p(i, cat, conf=None, cost=0.0):
        pred = {"merchant_group": "m", "category": cat, "subcategory": "s", "kind": "spend"}
        raw = json.dumps({**pred, "confidence": conf}) if conf is not None else json.dumps(pred)
        t = {"merchant_group": "m", "category": "A", "subcategory": "s", "kind": "spend"}
        return {
            "id": f"r{i}",
            "split": "test",
            "meta": {},
            "target": t,
            "raw": raw,
            "pred": pred,
            "latency_s": 0.01,
            "cost_usd": cost,
            "usage": {},
        }

    enc = res("encoder:m", [p(0, "A", 0.99), p(1, "B", 0.5), p(2, "B", 0.97)])
    fb = res("sagemaker:x", [p(0, "B", cost=1.0), p(1, "A", cost=1.0), p(2, "A", cost=1.0)])
    body = cascade.merge(enc, fb, 0.98)
    assert body["encoder_coverage"] == 1 / 3
    assert body["metrics"]["overall"]["category_acc"] == 1.0
    assert body["metrics"]["overall"]["total_cost_usd"] == 2.0
    assert [r["route"] for r in body["predictions"]] == ["encoder", "fallback", "fallback"]
    assert cascade.dev_threshold(enc["predictions"], 0.97) == 0.98
    assert cascade.dev_threshold(enc["predictions"], 1.01) is None
    e, f = tmp_path / "e.json", tmp_path / "f.json"
    e.write_text(json.dumps(enc))
    f.write_text(json.dumps(fb))
    out = cascade.run(str(e), str(f), 0.98, "t1")
    assert out.name == "categorize_cascade-encoder-m-0.98-sagemaker-x_t1.json"


def test_training_rejects_test_rows(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from hrc_slm.encoder import train

    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(make_row(0, split="test")) + "\n")
    cfg = train.load_config(None, {"train": str(p), "dev": str(p), "out_dir": str(tmp_path / "m")})
    with pytest.raises(ValueError):
        train.train(cfg, model_factory=lambda *a: None, tokenizer_factory=lambda: None, device="cpu")


def test_tiny_offline_training_and_reload(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    from hrc_slm.encoder import train

    def rows(split, n):
        out = []
        for i in range(n):
            if i % 2:
                out.append(make_row(i, "Starbucks", "Dining & Bars", "Coffee", split=split))
            else:
                out.append(make_row(i, split=split))
        return out

    tr, dv = tmp_path / "train.jsonl", tmp_path / "dev.jsonl"
    tr.write_text("".join(json.dumps(r) + "\n" for r in rows("train", 16)))
    dv.write_text("".join(json.dumps(r) + "\n" for r in rows("dev", 4)))
    words = sorted({w for r in rows("train", 16) for w in to_text(r["input"]).split()})
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", *words])}
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()

    def tokenizer_factory():
        return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]")

    def model_factory(num_labels, id2label, label2id):
        cfg = BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=64,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
        )
        return BertForSequenceClassification(cfg)

    out = tmp_path / "model"
    cfg = train.load_config(
        None,
        {"train": str(tr), "dev": str(dv), "out_dir": str(out), "epochs": 2, "batch_size": 4, "lr": 1e-3},
    )
    log = train.train(cfg, model_factory, tokenizer_factory, device="cpu")
    assert log["labels"] == 2 and log["best_epoch"] in (1, 2)
    assert json.loads((out / "train_log.json").read_text())["n_dev"] == 4

    arm = encoder_arm.EncoderArm(str(out))
    reply_text = arm.complete("sys", prompts.render_categorize_user(make_row(1)["input"])).text
    assert prompts.parse_categorize_output(reply_text) is not None
