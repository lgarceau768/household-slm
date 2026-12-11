"""Fine-tune a small encoder (default ModernBERT-base) as a joint (category, subcategory, kind) classifier.

Train split only for weights, dev split only for picking the epoch/learning rate; test and golden are never read.
Runs locally on Apple MPS or CPU. torch/transformers come from the "encoder" uv group and are imported lazily.

    uv run --group encoder python -m hrc_slm.encoder train --config configs/encoder.yaml
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import yaml

from hrc_slm.encoder.text import label_of, split_label, to_text
from hrc_slm.eval.categorize import load_rows, norm

DEFAULTS = {
    "base_model": "answerdotai/ModernBERT-base",
    "train": "data/synth_v2/train.jsonl",
    "dev": "data/synth_v2/dev.jsonl",
    "out_dir": "outputs/encoder/modernbert-base-v2",
    "max_length": 64,
    "batch_size": 32,
    "epochs": 3,
    "lr": 5e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.06,
    "seed": 0,
    "train_limit": None,
    "dev_limit": None,
}


def load_config(path: str | None, overrides: dict | None = None) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return cfg


def pick_device(name: str | None = None) -> str:
    import torch

    if name:
        return name
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def dev_metrics(labels: list[str], gold: list[str]) -> dict:
    """Category / category+subcategory / kind / joint accuracy of predicted vs gold joint labels."""
    n = len(gold) or 1
    p = [split_label(x) for x in labels]
    g = [split_label(x) for x in gold]
    return {
        "n": len(gold),
        "category_acc": sum(a["category"] == b["category"] for a, b in zip(p, g, strict=True)) / n,
        "cat_sub_acc": sum(
            a["category"] == b["category"] and norm(a["subcategory"]) == norm(b["subcategory"])
            for a, b in zip(p, g, strict=True)
        )
        / n,
        "kind_acc": sum(a["kind"] == b["kind"] for a, b in zip(p, g, strict=True)) / n,
        "joint_acc": sum(a == b for a, b in zip(labels, gold, strict=True)) / n,
    }


def predict(model, tokenizer, texts: list[str], device: str, max_length: int, batch_size: int = 128):
    """-> (labels, confidences) via softmax argmax."""
    import torch

    model.eval()
    labels, confs = [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            probs = model(**enc).logits.float().softmax(-1)
            conf, idx = probs.max(-1)
            labels += [model.config.id2label[int(j)] for j in idx.tolist()]
            confs += conf.tolist()
    return labels, confs


def train(cfg: dict, model_factory=None, tokenizer_factory=None, device: str | None = None) -> dict:
    """Fine-tune, keep the epoch with the best dev category accuracy (ties: cat+sub), save it to cfg["out_dir"].

    model_factory(num_labels, id2label, label2id) / tokenizer_factory() are test seams; by default both load
    cfg["base_model"] from the Hugging Face cache (downloaded on first use)."""
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = pick_device(device or cfg.get("device"))
    train_rows = load_rows(cfg["train"], limit=cfg.get("train_limit"))
    dev_rows = load_rows(cfg["dev"], limit=cfg.get("dev_limit"))
    if any(r.get("split") not in (None, "train") for r in train_rows) or any(
        r.get("split") not in (None, "dev") for r in dev_rows
    ):
        raise ValueError("encoder training reads only train rows for weights and dev rows for selection")
    names = sorted({label_of(r["target"]) for r in train_rows})
    label2id = {n: i for i, n in enumerate(names)}
    id2label = dict(enumerate(names))
    x_train = [to_text(r["input"]) for r in train_rows]
    y_train = [label2id[label_of(r["target"])] for r in train_rows]
    x_dev = [to_text(r["input"]) for r in dev_rows]
    y_dev = [label_of(r["target"]) for r in dev_rows]

    tokenizer = tokenizer_factory() if tokenizer_factory else AutoTokenizer.from_pretrained(cfg["base_model"])
    if model_factory:
        model = model_factory(len(names), id2label, label2id)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg["base_model"], num_labels=len(names), id2label=id2label, label2id=label2id
        )
    model.to(device)
    bs, epochs = int(cfg["batch_size"]), int(cfg["epochs"])
    steps = epochs * ((len(x_train) + bs - 1) // bs)
    no_decay = ("bias", "norm")
    groups = [
        {
            "params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in no_decay)],
            "weight_decay": float(cfg["weight_decay"]),
        },
        {
            "params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(groups, lr=float(cfg["lr"]))
    sched = get_linear_schedule_with_warmup(opt, int(float(cfg["warmup_ratio"]) * steps), steps)
    out = Path(cfg["out_dir"])
    log = {
        "config": cfg,
        "device": device,
        "n_train": len(x_train),
        "n_dev": len(x_dev),
        "labels": len(names),
    }
    log["epochs"] = []
    best = None
    t_start = time.time()
    order = list(range(len(x_train)))
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(order)
        total, t0 = 0.0, time.time()
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            enc = tokenizer(
                [x_train[j] for j in idx],
                padding=True,
                truncation=True,
                max_length=int(cfg["max_length"]),
                return_tensors="pt",
            ).to(device)
            loss = model(**enc, labels=torch.tensor([y_train[j] for j in idx], device=device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item() * len(idx)
        pred, _ = predict(model, tokenizer, x_dev, device, int(cfg["max_length"]))
        m = {
            "epoch": epoch,
            "train_loss": total / len(order),
            "minutes": (time.time() - t0) / 60,
            **{"dev_" + k: v for k, v in dev_metrics(pred, y_dev).items()},
        }
        log["epochs"].append(m)
        print(json.dumps(m), flush=True)
        key = (m["dev_category_acc"], m["dev_cat_sub_acc"])
        if best is None or key > best:
            best = key
            log["best_epoch"] = epoch
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
    log["train_minutes"] = (time.time() - t_start) / 60
    log["best"] = next(e for e in log["epochs"] if e["epoch"] == log["best_epoch"])
    (out / "train_log.json").write_text(json.dumps(log, indent=2, default=str) + "\n")
    return log
