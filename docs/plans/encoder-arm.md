# Encoder classifier arm (ModernBERT-base), local, $0

Board item `encoder-arm` (rubric I: innovation, model). Decision-log entry 22 and the categorization section of
[hf-model-survey.md](hf-model-survey.md). Built and run 2026-12-11 on the operator's Mac (Apple M2 Pro, MPS for
training, CPU for inference). No AWS, Bedrock or SageMaker calls; the only network use was downloading the public
`answerdotai/ModernBERT-base` weights into the local Hugging Face cache. Real-data numbers below are aggregates only.

## Short answer

- **Alone, the encoder misses the bar by a wide margin.** Synthetic test 69.0% (Haiku 95.5%, tuned v1 90.4%);
  golden 85.0% (tuned v1 88.5%, Sonnet+JSON 97.0%). It knows brands it saw in training (golden "seen" 97.5%) but
  not unseen ones (golden strict-unseen 72.5%, synthetic strict-unseen 62.9%). This is the risk the survey named:
  an encoder has far less world knowledge than an 8B LLM.
- **It is strong where the LLM is weak: non-merchant rows** (payroll, interest, transfers, fees). Synthetic
  non-merchant 95.7% (tuned v1 84.1%, Haiku 95.4%); golden non-merchant 81.2% (tuned v1 65.2%).
- **As the first stage of a cascade it helps.** Keep the encoder's answer when its softmax confidence is at least
  0.98 (threshold chosen on dev only), else ask the tuned LLM. With the v1 tuned model as fallback: synthetic
  **91.4%** (tuned alone 90.4%) with 34.5% of rows never reaching the GPU; golden **89.2%** (tuned alone 88.5%)
  with 53.0% of rows answered by the encoder (98.3% accurate on those rows). Still below the Claude bars.
- Inference: about 31 ms per row on 2 CPU threads, $0 locally. v2 cascade numbers: {{V2_CASCADE_SYNTH}} /
  {{V2_CASCADE_GOLDEN}} once the v2 tuned results exist.

## Setup

| | |
|---|---|
| Base model | `answerdotai/ModernBERT-base` (about 150M parameters, Apache-2.0), `AutoModelForSequenceClassification` |
| Labels | one joint closed-set class per (category, subcategory, kind) seen in train: 152 classes over 80 category/subcategory pairs. Output is always a valid taxonomy label (invalid rate 0%). |
| Input | the LLM prompt's fields (`hrc_slm/prompts.py`) on one line: description, counterparty, issuer category, account kind, amount sign as "money out/in" and magnitude. The date is left out. The arm parses these back from the same rendered prompt every arm receives. |
| merchant_group | not predicted: the bank's counterparty if present, else `hrc_slm.oracle.normalize.clean_merchant` (the Python port of HRC's cleaner). HRC's merchant map is not used. |
| Data | weights: `data/synth_v2/train.jsonl` (64,000 rows, all of it, no prior resample); selection: `data/synth_v2/dev.jsonl` (8,000 rows, brands disjoint from train). Test and golden were never read during training or selection. |
| Training | AdamW, weight decay 0.01, linear schedule with 6% warmup, batch 32, max 64 tokens, 3 epochs, seed 0; checkpoint = epoch with the best dev category accuracy. About 12.5 min per epoch on MPS (37.5 min per run). |
| Sweep (dev only) | lr 5e-5: dev category 73.1 / 75.2 / **76.4%** (epochs 1-3); lr 1e-4: 72.9 / 68.9 / 72.6%. Picked lr 5e-5, epoch 3 (dev category+subcategory 56.6%, kind 100%). |
| Weights | `outputs/encoder/modernbert-base-v2/` (gitignored, 575 MB fp32), with `train_log.json` |

Train loss reaches 0.005 while dev stays at 76%: the model memorizes train brands. The dev and test brands are
unseen by construction, so most of the gap is brand knowledge, not optimization.

## Results (aggregates only)

Same harness and statistics as every other arm (`results/stats_synth8k.md`, `results/private/stats_golden2.md`;
merchant-clustered bootstrap CIs, paired McNemar vs Haiku). Strata use the default v1 train file, like the other arms.

| Arm | Synthetic test (8,000) | Golden (1,237, real, private) |
|---|---|---|
| Haiku 5.5 | 95.5% (92.7 to 97.6) | 96.4% |
| Tuned Qwen3-8B v1 | 90.4% (85.6 to 94.3) | 88.5% (81.8 to 93.7) |
| **Encoder alone** | **69.0%** (63.1 to 74.5) | **85.0%** (78.0 to 91.1) |
| **Cascade: encoder >= 0.98, else tuned v1** | **91.4%** (88.1 to 94.5), encoder answers 34.5% | **89.2%** (82.6 to 94.4), encoder answers 53.0% |
| Cascade with tuned v2 | {{V2_CASCADE_SYNTH}} | {{V2_CASCADE_GOLDEN}} |

Strata (category accuracy %):

| Arm | Synth seen / strict-unseen / non-merchant | Golden seen / strict-unseen / non-merchant |
|---|---|---|
| Tuned v1 | 88.6 / 91.9 / 84.1 | 97.8 / 81.6 / 65.2 |
| Encoder alone | 76.9 / 62.9 / 95.7 | 97.5 / 72.5 / 81.2 |
| Cascade | 87.7 / 90.1 / 98.5 | 98.2 / 82.1 / 71.0 |

Other fields of the encoder alone: kind accuracy 99.98% synthetic / 97.7% golden; category+subcategory 49.6% / 60.7%;
merchant_group 57.3% / 45.4% (rule-based, see limits).

Dev calibration (encoder confidence threshold -> share of dev rows kept, category accuracy on them): 0.9 -> 50.4%,
94.5%; 0.95 -> 43.1%, 95.9%; **0.98 -> 36.8%, 97.3%** (lowest threshold reaching 97%); 0.99 -> 32.7%, 97.7%.

## Latency and cost

| | Encoder (this arm) | Tuned Qwen3-8B v1 (harness) |
|---|---|---|
| Latency per call | p50 31 ms, p95 42 ms (synthetic); p50 29 ms (golden). Batch 1, 2 CPU threads, M2 Pro | p50 1.2 s on ml.g5.2xlarge at concurrency 8 |
| Cost per 1k calls in the harness | $0 (local) | $0.51 (synthetic) |
| **Estimate**, SageMaker ml.c7i.large (2 vCPU, $0.107/h hosting, us-west-2, AWS Price List API 2026-12-11) | about $0.001 per 1k calls if kept busy (31 ms x $0.107/h); **about $78/month always on**. Assumes a c7i vCPU is as fast as an M2 Pro core: unverified. | always-on g5.2xlarge about $1,110/month |

For one household (about 150 categorize calls a month) an always-on endpoint is the wrong shape for either model.
The encoder's real advantage is that it runs on hardware the household already has: CPU, under 600 MB, no GPU.

## Limits

- **Unseen brands.** The encoder has little world knowledge; strict-unseen accuracy is 20 to 30 points below the
  tuned LLM. That is why it is only useful as a first stage.
- **merchant_group** is rule-based (counterparty, else HRC's cleaner), so it does not produce the clean brand name the
  LLM writes. In HRC this is fine because the merchant normalizer and merchant map already supply it.
- **Subcategories outside the taxonomy** cannot be produced (22 golden rows carry a category/subcategory/kind combination that never occurs in v2 train); category
  accuracy is unaffected for most of them.
- The synthetic test set uses the v1 renderer while training used v2 text styles; the LLM arms face the same shift.
- The cascade arm is built offline from saved results of both arms (same rows), not run live; its latency is the
  sum of both arms' measured latencies on routed rows.
- One seed, two learning rates. Ettin-150M or Qwen3-Embedding-0.6B (more world knowledge) were not tried.

## Reproduce

```bash
uv sync --group dev --group encoder        # or: uv run --group encoder ...
uv run --group encoder python -m hrc_slm.encoder train --config configs/encoder.yaml --lr 5e-5 --out-dir outputs/encoder/sweep-lr5e-5
uv run --group encoder python -m hrc_slm.encoder train --config configs/encoder.yaml --lr 1e-4 --out-dir outputs/encoder/sweep-lr1e-4
cp -R outputs/encoder/sweep-lr5e-5 outputs/encoder/modernbert-base-v2       # best on dev
ARM='encoder:outputs/encoder/modernbert-base-v2?threads=2'
uv run --group encoder python -m hrc_slm.eval categorize --arm "$ARM" --data data/synth_v2/dev.jsonl --runid dev
uv run --group encoder python -m hrc_slm.eval categorize --arm "$ARM" --data data/synth/test.jsonl --runid full8k
uv run --group encoder python -m hrc_slm.eval categorize --arm "$ARM" --data data/private/golden.jsonl --runid golden2 --out-dir results/private
uv run python -m hrc_slm.encoder dev-threshold --dev results/categorize_encoder-modernbert-base-v2_dev.json --target 0.97   # -> 0.98
uv run python -m hrc_slm.encoder cascade --encoder results/categorize_encoder-modernbert-base-v2_full8k.json \
  --fallback results/categorize_sagemaker-hrc-slm-tuned_full8k.json --threshold 0.98 --runid full8k
uv run python -m hrc_slm.encoder cascade --encoder results/private/categorize_encoder-modernbert-base-v2_golden2.json \
  --fallback results/private/categorize_sagemaker-hrc-slm-tuned_golden2.json --threshold 0.98 --runid golden2
uv run python scripts/report_stats.py --glob 'results/categorize_*_full8k.json' --out results/stats_synth8k
uv run python scripts/report_stats.py --glob 'results/private/categorize_*_golden2.json' --out results/private/stats_golden2
```

For v2: rerun the two `cascade` commands with the v2 tuned results file as `--fallback` (same threshold, no retraining).

## What serving it would take

1. In HRC: a CPU stage in the categorization cascade after rules, built-ins, merchant map and issuer category, and
   before the LLM: load the saved directory with transformers (or export to ONNX for a Node runtime), classify, and
   keep the answer when confidence >= 0.98; otherwise call the LLM as today. merchant_group keeps coming from HRC's
   normalizer.
2. On AWS (if HRC moves there): the same container pattern as the LLM endpoint on a CPU instance (ml.c7i.large
   estimate above) or SageMaker serverless inference; or simply inside the HRC app process, which costs nothing extra.
3. Retrain when the taxonomy changes (the label set is fixed at training time): about 40 minutes on the Mac.
