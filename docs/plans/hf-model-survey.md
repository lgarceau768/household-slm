# Hugging Face model survey: public models for both lanes

Board item `hf-model-survey` (rubric I, innovation: "where the field currently sits and how it can be improved").
Written 2026-12-11 by a subagent, offline: only public Hugging Face metadata, model cards, chat templates and the
public BFCL leaderboard CSV were read. No weights were downloaded and nothing was trained, deployed or paid for.
Numbers not measured by this project are vendor claims and are labelled as such. `{{...}}` = not measured yet.

Qwen3.5-9B and Qwen4-35B-A3B are covered in [candidates.md](candidates.md) and are only referenced here.

Reproduce the metadata columns (license, size, downloads, last update, tool-call format from the chat template):

```bash
uv run python scripts/hf_survey.py --out results/hf_survey.json   # public Hub API only, no weights
```

## 1. Short answer

- **Agent lane:** no public tool-calling specialist beats a current general instruct model of the same size on
  the evidence available. The 2024-25 specialists (xLAM-2, Hammer 2.1, ToolACE, watt-tool) are built on Llama 3.1 /
  Qwen2.5, several are non-commercial, and on the official BFCL v4 board the 8B ones sit at or below Qwen3-8B.
  The 2026 general models (Qwen3.5, Gemma 4, Granite 4.2, LFM3, Nanbeige 4.3) now train tool use and multi-turn
  agent benchmarks (tau2) directly. Ranked: **Qwen3.5-9B** (already slated), then **Gemma-4-12B-it** as an
  other-family arm, then **Granite-4.2-8B**. **LFM3-1.7B** or **Nanbeige4.3-3B** are the edge option for the
  "runs on hardware the household already owns" cost story.
- **Categorization lane:** no public transaction model uses HRC's taxonomy or reports accuracy we can trust, so
  nothing can be dropped in as it is. The useful idea from the field is a **small encoder classifier**
  (ModernBERT-base, Ettin-150M, or Qwen3-Embedding-0.6B with a linear head) in front of the LLM. It can be trained
  and evaluated **locally for $0** on the existing v2 synthetic data. If it reaches the bar, categorization moves
  off the GPU altogether, the one change that could flip the cost curve for a single household.
- **Public data:** two permissively licensed synthetic US bank-descriptor sets (MIT and CC-BY-4.0) could add
  descriptor-shape variety after taxonomy mapping and brand decontamination. Neither is needed for v2.

## 2. How to read vendor numbers (the main caveat)

Tool-use scores in model cards are run with each vendor's own harness, prompt format and thinking setting.
That makes them hard to compare across cards. For example, Qwen3.5-9B's **BFCL v4** score is reported as:

| Source | Qwen3.5-9B BFCL v4 |
|---|---|
| Qwen's own card (thinking, per the table header) | 66.1 |
| LiquidAI LFM3-1.7B card (vLLM bf16, their harness) | 62.83 |
| LiquidAI LFM2.5-2.6B card | 60.13 |
| Same-harness comparison used in candidates.md (vs Qwen3-8B 43.6) | 53.0 |

That is a 13-point spread for one model. The official BFCL v4 leaderboard CSV (fetched 2026-12-11,
https://gorilla.cs.berkeley.edu/data_overall.csv, 109 models) has **no entry** for Qwen3.5, Gemma 4, Granite 4.2,
Ministral 3, LFM or Nanbeige 4.3. Its relevant rows: Claude Opus 4.5 (FC) 77.47%, Sonnet 4.5 73.24%, Haiku 4.5
68.70%, xLAM-2-32B 54.66%, xLAM-2-8B 46.68%, **Qwen3-8B (FC) 42.57%**, ToolACE-2-8B 42.44%, xLAM-2-3B 41.22%,
Hammer2.1-7B 31.67%. So the rule here is to **rank only inside one table** and treat every cross-card comparison as weak
evidence. Our own harness (agent test + held-out) is the only number that decides anything.

Two more reasons why public benchmarks predict our lane poorly:
- v1's agent failures were **arithmetic and grounding** (compare_months 24%, reimb_trip 22%, 12.3% ungrounded
  figures), not tool-call format (v1 beat Claude on confirm-flow and writes). BFCL mostly scores call syntax and
  argument choice. tau2 (multi-turn, policy-following) is closer to our task, but its scores usually have thinking on.
- We run **thinking off**. Most 2026 cards report thinking-on numbers.

## 3. Constraints a candidate must meet

From plan.md, decisions.md and candidates.md: official repo (no re-uploads; uncensored/abliterated variants are out
because they work against the safety bar); license that allows commercial use; a non-thinking mode; a 16k context
window; a vLLM tool parser in an image SageMaker can run (newest LMI = vLLM 0.33.0, newest vLLM DLC = 0.35.0,
per candidates.md); serving on one A10G 24 GB (bf16 weights at most about 18 GB, else FP8); a LoRA that trains on
g6e.xlarge/2xlarge 48 GB; enough world knowledge to know what a merchant brand is (decision 1).

## 4. Agent lane: shortlist

Size = total parameters from the Hub safetensors index. "bf16 GB" = 2 bytes per parameter (weights only; at 16k
context Qwen3-8B's KV cache adds about 2.4 GB). Downloads are the Hub's 30-day count, fetched 2026-12-11.

| Model | Size | License | Context | Tool format, vLLM parser | Fits A10G 24 GB | Vendor tool/agent numbers (thinking setting per card) | Hub 30d dl / likes / updated | Red flags |
|---|---|---|---|---|---|---|---|---|
| **Qwen/Qwen3-8B** (current) | 8.19B dense | Apache-2.0 | 32k (40,960 cfg) | Hermes JSON, `hermes` (in use) | bf16 16.4 GB, yes | BFCL v4 official board 42.57% (FC) | 5.3M / 1,567 / 2025-07 | baseline |
| **Qwen/Qwen3.5-9B** | 9.65B dense VLM | Apache-2.0 | 262k | XML, `qwen3_coder` (LMI 0.33 ok) | bf16 19.3 GB, tight; FP8 | Qwen card: BFCL v4 66.1, TAU2 79.1, IFEval 91.5 | 4.6M / 2,466 / 2026-03 | see candidates.md |
| Qwen/Qwen3.5-4B | 4.66B dense VLM | Apache-2.0 | 262k | XML, `qwen3_coder` | bf16 9.3 GB, yes | Qwen card: BFCL v4 50.3, TAU2 79.9; NVIDIA Bolt card: BFCL v3 70.95, Tau2 75.06 | 3.4M / 1,324 / 2026-03 | same pipeline as 9B; half the cost |
| **google/gemma-4-12B-it** | 11.96B dense, multimodal | Apache-2.0 | 256k | Gemma 4 `<\|tool_call>call:`; ships a `response_template`, so vLLM's generic `hf` parser | bf16 23.9 GB, **no**; FP8 or g6e | Google card: Tau2 avg 69.0 (E4B 42.2, 31B 76.9) | 1.3M / 1,784 / 2026-10 | `hf` parser not confirmed in vLLM 0.33/0.35; new template |
| google/gemma-4-E4B-it | 8.0B total (4B effective), multimodal | Apache-2.0 | 128k | as above | bf16 16 GB, yes | Google: Tau2 42.2; NVIDIA Bolt card: BFCL v3 66.39 | 3.7M / 2,075 / 2026-11 | weak tau2 |
| **ibm-granite/granite-4.2-8b** | 8.79B dense | Apache-2.0 | 128k | XML (same shape as Qwen3.5), `granite_toolcall_parser` | bf16 17.6 GB, yes; official FP8 | IBM card: BFCL v4 52.39 (3B 52.41, 30B 61.39) | 60k / 138 / 2026-10 | no Unsloth mirror (PEFT/TRL only); parser version unverified |
| mistralai/Ministral-3-8B-Instruct-2512 | 8.92B (with vision) | Apache-2.0 | 256k | `[TOOL_CALLS]`, `mistral` + `--tokenizer-mode mistral` | ships FP8 (~12 GB per card), yes | card gives no tool benchmark | 66k / 231 / 2026-11 | vLLM docs: required tool choice not guaranteed; Ministral-8B-2410 scored 11.10% on BFCL board |
| **LiquidAI/LFM3-1.7B** | 1.73B hybrid conv/attention | LFM Open License 1.0 (commercial use free under $10M annual revenue) | 256k | XML + `response_template` (`hf` parser) | 3.5 GB, yes; about 1 GB at 4-bit (card) | Liquid card: BFCL v4 71.39 vs Qwen3.5-9B 62.83, IFEval 96.66 | 160k / 1,437 / 2026-12 | vendor numbers above 9B models; custom arch; not Apache |
| Nanbeige/Nanbeige4.3-3B | 4.17B total (3B non-embedding) | Apache-2.0 | n/a | XML, `qwen3_coder` + `qwen3` reasoning parser (card) | 8.3 GB, yes | card claims it beats every <=4B baseline on 41 benchmarks; no table extracted | 6k / 790 / **updated today** | very new; claims unverified; predecessor 4-3B-Thinking 51.40% on BFCL board |
| nvidia/NVIDIA-Nemotron-Nano-9B-v2 | 8.89B hybrid Mamba | NVIDIA Open Model License | 128k | `<TOOLCALL>`, plugin parser `nemotron_json` + `--trust-remote-code` | bf16 17.8 GB, yes | NVIDIA card: BFCL v3 66.9 vs Qwen3-8B 66.3, IFEval 90.3 | 296k / 529 / 2026-03 | plugin parser file, remote code; roughly equal to Qwen3-8B |

**Looked at and ruled out**

| Model(s) | Why out |
|---|---|
| Salesforce xLAM-2 (1B/3B/8B/32B/70B) | CC-BY-NC-4.0; 2025 Llama-3.1/Qwen2.5 bases; official BFCL v4: 8B 46.68% (about Qwen3-8B), needs a custom chat template |
| MadeAgents Hammer2.1 | CC-BY-NC-4.0; official BFCL v4 31.67% (7B) |
| Team-ACE ToolACE-2/2.5, watt-tool-8B | Llama-3.1-8B era; ToolACE-2-8B 42.44% (= Qwen3-8B); custom system-prompt format, no vLLM parser |
| Team-ACE EnvACE-Qwen3-8B | research checkpoint trained in thinking mode, 39 downloads |
| katanemo Arch-Agent / Arch-Function | katanemo research license; Arch-Agent-3B 35.36% on BFCL board |
| openai/gpt-oss-20b | 21B MoE, Harmony format, reasoning can be lowered but not switched off (adds latency to every turn); MXFP4 on A10G (Ampere) not verified |
| zai-org/GLM-4.7-Flash, Qwen/Qwen3.6-35B-A3B | 31B and 36B: same size class as Qwen4-35B-A3B, which is already the large reference arm |
| LiquidAI/LFM2.5-8B-A1B | superseded by LFM3 (its card says `new_version`), BFCL v4 48.50, LFM license |
| NVIDIA-Nemotron-3.5-Bolt-E4B-4GB | Q4_K_M weights for llama.cpp only (a Gemma-4-E4B derivative), so no vLLM/LoRA path |
| google/functiongemma-270m-it | too small to know merchant brands; built for single-call edge tasks |
| Phi-4-mini, SmolLM3-3B | 2025 models; SmolLM3's "BFCL 92.3" is an older single-turn subset, not comparable |
| any "Uncensored", "abliterated", "Heretic" re-upload (heavily downloaded for Qwen4 and Qwen3.5) | unofficial and removes refusals: against the abstain/confirmation safety bar (decision-log entry 7) |

## 5. Categorization lane

### Public transaction models

| Model | What it is | Verdict |
|---|---|---|
| kuro-08/bert-transaction-categorization | bert-base, 25 consumer categories (Apache-2.0), no reported accuracy, unknown data | wrong taxonomy, no evidence |
| CobuildX-AI/cbx-bfs-transaction-categorizer-17M/68M | gated, license "other", empty card (updated 2026-12-08) | not usable |
| oleggat0r/LFM3-1.7B-transaction-categorization | a LoRA on LFM3, LFM license, undocumented data | anecdotal |
| rc-mathew/upi-transaction-categoriser-qwen2.5-1.5b, Sumeetgpt/indian-transaction-categorizer | Indian UPI descriptors | wrong market |

None reports accuracy on US bank descriptors against a held-out merchant split, and none uses HRC's 83
subcategories plus `kind`. The field's signal is the **pattern**: a fine-tuned 100-600M encoder used as the
classifier, an LLM only for the long tail.

### Should categorization be an encoder instead of a generative LLM?

Candidates: `answerdotai/ModernBERT-base` (150M, Apache-2.0, 8k context, 2.6M downloads), `jhu-clsp/ettin-encoder-150m`
(MIT, a paired encoder/decoder suite), `Qwen/Qwen3-Embedding-0.6B` (Apache-2.0, 4.9M downloads; frozen embeddings
plus logistic regression or kNN, with more world knowledge from its Qwen3 base).

| | Encoder classifier | Tuned Qwen3-8B (v1/v2) |
|---|---|---|
| Output | closed sets only: category, subcategory, kind (heads or one 83-way head with category derived) | all four fields including the free-text `merchant_group` |
| Invalid output | impossible (argmax over the taxonomy) | 0.2% invalid on real data in v1 |
| Brand knowledge (decision 1) | weaker. Encoders see far less text, so unseen brands (v1 strict-unseen real 81.6%) are the risk | stronger |
| Template-like rows (payroll, interest, transfers) | likely strong: these are surface patterns. v1 was weakest here (non-merchant real 65.2%) | v1 weak, v2 adds templates |
| Serving | CPU on the HRC host; latency {{ENC_CPU_P50}} to be measured | GPU endpoint (always-on g5 about $1,110/month, per cost_curve.md) |
| Confidence | calibrated softmax, so a cascade can hand low-confidence rows to the LLM | none natively |
| Training cost | minutes to an hour on the operator's Mac (MPS/CPU), **$0** | about $8 per SageMaker run |

**Weak evidence warning:** I found no public head-to-head of encoder vs LLM on bank descriptors with a brand-held-out
split. Whether the encoder can beat 90.4% (v1 synthetic) or 88.5% (v1 real) is an open question. It is cheap to
answer: {{ENC_SYNTH}} / {{ENC_GOLDEN}}.

### Split vs joint architecture

- **Joint (today):** one LoRA, one endpoint, one eval. Simplest. Categorization pays GPU time it may not need.
- **Split:** encoder (CPU, in HRC's cascade after rules, built-ins, merchant map and issuer category, before the LLM), plus a
  small tool model for the agent. `merchant_group` comes from HRC's existing merchant normalizer and map (or from
  the LLM only for rows the encoder hands on). Gain: categorization marginal cost goes to about $0 on the household's
  own hardware, the only regime where plan.md says self-hosting can win. The agent model can then be chosen for
  tool use alone. Risks: two artifacts to version; `merchant_group_acc` drops or must come from rules; it adds a
  stage to explain.
- **Recommended path:** keep joint for the graded v2 result. Run the encoder as an **extra eval arm** (no change to
  v2), and present the split as the "how it can be improved" result if the arm comes within the bar.

### Exact pipeline changes for the encoder arm (offline, $0)

1. `hrc_slm/encoder/train.py`: read the categorize rows of `data/sft_v2` (train and dev splits only, already
   brand-split). Label = subcategory id from `hrc_slm/taxonomy.py`, plus a `kind` head. Use `AutoModelForSequenceClassification`
   (ModernBERT-base), input = the same descriptor text the LLM prompt gets. Pick the checkpoint on dev accuracy, never
   on test or golden. Heavy imports go inside functions; a new `encoder` dependency group (transformers, torch).
2. `hrc_slm/eval/arms.py`: an `encoder:<dir>` arm that returns the same prediction dict as the LLM arms
   (`merchant_group` from the normalizer, cost 0, latency measured on CPU), so `categorize.metrics`, `stats.py`
   (clustered CIs, McNemar) and `cost_curve.py` work unchanged.
3. Optional cascade arm `encoder+llm`: send rows with encoder confidence below a dev-chosen threshold to the tuned
   LLM. Report coverage and accuracy at that threshold.
4. Run locally: train (Mac), eval on the 8,000-row synthetic test set and on the golden set (stays in
   `data/private`, aggregates only). No AWS.

## 6. Public datasets (categorization augmentation)

| Dataset | License | What | Use? |
|---|---|---|---|
| DoDataThings/us-bank-transaction-categories-v2 | MIT | 68,000 synthetic US bank descriptors, 17 categories, 500+ real merchant names, `[debit]/[credit]` prefix | yes, as extra descriptor shapes after mapping 17 -> HRC taxonomy and **dropping every test brand** |
| misatadata/us-bank-transactions (free preview) | CC-BY-4.0 (attribution) | 284k rows, 100 simulated households over two years, statement lines in Chase/BofA/Wells/Citi/Capital One formats with the clean merchant and category | best fit for realism (and households for agent tasks); preview only, the full set is paid (out) |
| mindweave/bank-transactions-us/uk/au | CC-BY-NC-4.0 | small synthetic sets | non-commercial: skip |
| mitulshah/transaction-categorization | MIT, gated | 1M+ rows, unknown provenance | skip (unknown source) |
| Salesforce/xlam-function-calling-60k; Team-ACE/ToolACE; Salesforce/APIGen-MT-5k | CC-BY-4.0 (gated); Apache-2.0; CC-BY-NC-4.0 | general function-calling data | low value: our agent misses are arithmetic, not call syntax |

Any public rows that go into training must pass the same leakage rule as our own synthetic data: no test-split brand
or template. The real household data stays eval-only.

## 7. Ranked recommendation

**Agent lane**
1. **Qwen3.5-9B LoRA** (as planned in candidates.md). Same family, same SFT files, parser already in the LMI image.
   Expected gain: unknown on our harness; the vendor and third-party BFCL v4 deltas over Qwen3-8B are +9 to +23
   points (weak evidence, see section 2). Cost and risk: in candidates.md.
2. **Gemma-4-12B-it LoRA** as the other-family arm, only if Qwen3.5 still misses: Apache-2.0, best tau2 among the
   small dense models with a published number (69.0, vendor, thinking setting not stated). Needed: a Gemma training
   template in `train.TEMPLATES` (the SFT messages need no re-render, like Qwen3.5), check that the SageMaker vLLM
   image has the `hf` tool parser for its `response_template` (else bring-your-own vLLM image), FP8 serving on the
   A10G or ml.g6e.xlarge, bf16 LoRA on g6e.2xlarge. Training cost {{GEMMA12_TRAIN_USD}}, eval {{GEMMA12_EVAL_USD}}.
3. **Granite-4.2-8B**: Apache-2.0, 8B dense, same XML tool shape as Qwen3.5, official FP8. A cheaper third family if
   (2) is blocked by the parser. Risks: no Unsloth mirror (plain PEFT/TRL); parser version in the DLC unverified.
- **Edge option (innovation slide, not a graded arm):** LFM3-1.7B or Nanbeige4.3-3B LoRA served as GGUF on the HRC
  host. Strong vendor claims, about 1-3 GB quantized. Worth one untuned run on the agent held-out set before
  any tuning, cost {{EDGE_EVAL_USD}}.

**Categorization lane**
1. **ModernBERT-base encoder arm**, local, $0 (section 5). Decides split vs joint.
2. **Qwen3-Embedding-0.6B + linear head**: a $0 variant with more brand knowledge, if (1) loses on unseen brands.
3. Otherwise keep the tuned LLM (v2) as the categorizer and report the encoder as a negative result.

## Sources (all fetched 2026-12-11)

- Hub API and cards: https://huggingface.co/api/models/<id> and https://huggingface.co/<id> for every model named
  above (snapshot in `results/hf_survey.json`).
- Qwen3.5 benchmarks: https://huggingface.co/Qwen/Qwen3.5-9B. Gemma 4 tau2: https://huggingface.co/google/gemma-4-12B-it.
  Granite 4.2 BFCL v4: https://huggingface.co/ibm-granite/granite-4.2-8b. LFM3: https://huggingface.co/LiquidAI/LFM3-1.7B.
  LFM2.5-2.6B: https://huggingface.co/LiquidAI/LFM2.5-2.6B. Nemotron-3.5-Bolt-E4B table (Qwen3.5-4B, Gemma-4-E4B):
  https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB. Nemotron-Nano-9B-v2: https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2.
  Nanbeige4.3-3B: https://huggingface.co/Nanbeige/Nanbeige4.3-3B. Ministral 3: https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512.
- BFCL v4 leaderboard data: https://gorilla.cs.berkeley.edu/data_overall.csv
- vLLM tool parsers: https://github.com/vllm-project/vllm/blob/main/docs/features/tool_calling.md
- LFM Open License v1.0: https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE
- Datasets: https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2,
  https://huggingface.co/datasets/misatadata/us-bank-transactions
