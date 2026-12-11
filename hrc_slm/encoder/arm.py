"""EncoderArm: the eval-harness arm over a fine-tuned encoder classifier, run locally.

Spec: `encoder:<model dir>[?device=cpu&threads=N]`. The arm gets the same rendered categorize prompt as every LLM
arm, parses the fields back out, classifies one row per call (batch 1, so latency is a per-call number) and
returns the categorize reply JSON. Cost is $0 (local CPU); a SageMaker CPU estimate is in docs/plans/encoder-arm.md.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs

from hrc_slm.encoder.text import parse_user, reply, to_text
from hrc_slm.eval.arms import Completion

Predictor = Callable[[str], tuple[str, float]]  # text -> (joint label, softmax confidence)


def load_predictor(
    model_dir: str, device: str = "cpu", max_length: int = 64, threads: int | None = None
) -> Predictor:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if threads:
        torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def predict(text: str) -> tuple[str, float]:
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            conf, idx = model(**enc).logits.float().softmax(-1).max(-1)
        return model.config.id2label[int(idx)], float(conf)

    return predict


class EncoderArm:
    def __init__(self, model_dir: str, predictor: Predictor | None = None, device: str = "cpu", threads=None):
        self.model_dir = model_dir
        self.name = f"encoder:{Path(model_dir).name}"
        self.device = device
        self._predict = predictor or load_predictor(model_dir, device, threads=threads)

    def complete(self, system: str, user: str) -> Completion:
        inp = parse_user(user)
        t0 = time.perf_counter()
        label, conf = self._predict(to_text(inp))
        dt = time.perf_counter() - t0
        return Completion(reply(inp, label, conf), {"input_tokens": 0, "output_tokens": 0}, dt, 0.0)


def make_encoder_arm(spec: str) -> EncoderArm:
    rest = spec.removeprefix("encoder:")
    path, _, query = rest.partition("?")
    if not path:
        raise ValueError(f"missing model dir in arm spec {spec!r}")
    q = {k: v[0] for k, v in parse_qs(query).items()}
    threads = int(q["threads"]) if q.get("threads") else None
    return EncoderArm(path, device=q.get("device", "cpu"), threads=threads)
