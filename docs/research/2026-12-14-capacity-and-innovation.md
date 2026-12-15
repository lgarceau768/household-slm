# Research: GPU capacity and new ideas (Fable workflow, 2026-12-14)

Run: 5 research lanes (regions/capacity, serverless/Bedrock, alternative models, novel approaches, on-device), 2 skeptic agents, 1 synthesis; read-only AWS checks, web sources cited inline. Raw options and skeptic verdicts: 2026-12-14-capacity-and-innovation.options.json.

# Decision brief: demo endpoint capacity (2026-12-14)

State at last check (22:44 UTC): `hrc-slm-demo` in us-west-2 no longer exists. `hrc-slm-demo-east` in us-east-1 is still Creating on the five old-family pools. Every paid step below is operator-run.

## D1. Today: fastest path to a working endpoint

- **A (pick): Blackwell-first pools in us-west-2.** Order: ml.g7.2xlarge ($3.15/h), ml.g7e.2xlarge ($4.20/h), ml.g5.2xlarge ($1.52/h), ml.g6e.2xlarge ($2.80/h), ml.g7.4xlarge ($3.80/h), with a 3600 s provision timeout.
  - Quota is 1 for each type, and g7.2xlarge has a spot placement score of 9 against 1 for g6e.xlarge. That score is a spot proxy, not a hosting guarantee.
  - G7 inference is live in Oregon, N. Virginia and Ohio (https://aws.amazon.com/about-aws/whats-new/2026/07/amazon-sagemaker-ai-g7/).
  - Pools fall back on capacity errors in priority order (https://docs.aws.amazon.com/sagemaker/latest/dg/realtime-endpoints-heterogeneous.html).
  - The g7 pools need their own `ModelNameOverride` without the 24 GB overrides (enforce-eager, 0.95 memory).
  - If the container fails to start, pin a newer `InferenceAmiVersion`. AWS's llama.cpp container page requires that for CUDA 13 images (https://aws.github.io/deep-learning-containers/llama-cpp/deployment/sagemaker/).
- **B: same pools in us-east-2, in parallel.** g5.2xlarge has quota 2 and score 9 there, and the region is untried. It needs the 18 GB model copied (about $1); the AWS-owned LMI image needs no ECR copy.
- **C: vLLM on EC2 in us-east-1 with an On-Demand Capacity Reservation.** EC2 G quota is 384 vCPU, and g5.2xlarge is about $1.21/h. The reservation is cancellable (https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-reservations.html). It takes 1-2 days of new infrastructure, so use it only if A and B fail for 24 h.

A failed create costs nothing. Run A now and B alongside it, and let the us-east-1 create finish.

## D2. Demo day: primary plus fallback

- **Primary (pick): hold the first endpoint that reaches InService.**
  - Exempt it from every watchdog (23:15 and 23:30 UTC) and freeze its config.
  - Record a delete date in the decision log.
  - Eight days costs about $235 (g6.2xlarge) to $605 (g7.2xlarge).
  - Do not use scale-to-zero.
- **Fallback (pick): the same tuned model on the presenter Mac.**
  - The Mac is an M2 Pro with 32 GB, and mlx-lm 0.32.2 already ships Qwen3.5 support and the `qwen3_coder` tool parser.
  - Expect about 34 tok/s at 4-bit (https://omlx.ai/benchmarks/performance/025nw9zj).
  - HRC needs an `LLM_BASE_URL` branch in `invokeChat`, about 25 lines.
  - Send `model: "default_model"`; the server does not map `"default"`.
  - Cost is $0. Build an 8-bit variant too, and rehearse with Wi-Fi off.
- **Insurance (optional): a 24 h ml.p5.4xlarge training plan bound to the endpoint.**
  - It costs $157.90 upfront and is final and non-cancellable.
  - Windows today: us-west-2b and us-east-2a from 12-18 11:30 UTC, us-east-1f from 12-19.
  - Docs: https://docs.aws.amazon.com/sagemaker/latest/dg/use-training-plan-for-inference-endpoints-using-api-cli-sdk.html
  - The same window can run the Qwen4 reference.
  - Buy only once the demo date is fixed; I could not find the date in the repo.

## D3. Three innovative ideas before 12-30

- **1 (pick first): deterministic write gate.**
  - What: `mark_reimbursable` ids must sit inside one trip window and on the named person's card; otherwise the agent asks.
  - Why novel: gate papers date from Oct-Nov 2026 and none targets household finance (https://arxiv.org/abs/2610.38620, https://arxiv.org/abs/2611.02332).
  - Effort and cost: 1-2 days, $0 offline against the 3 saved criticals and 12 flagged calls, then $3-6 to rerun.
  - Demo: a red "blocked: outside Oct 17-21" card, then the corrected confirm.
  - Caveats: it changes the yardstick for every arm, so it needs your approval. Expect criticals to reach zero with a flat pass rate. Skip the logprob layer; it is unverified on LMI.
- **2: risk-controlled three-tier cascade.**
  - What: encoder, then tuned model, then Haiku only when a conformal threshold says so.
  - Why novel: conformal cascades are 2026 preprints (https://arxiv.org/abs/2607.25018). An encoder-first version exists for banking intents (https://github.com/Kushagra514/downshift); the third tier and real household data are new.
  - Effort and cost: 1-2 days, $0 from saved per-row results.
  - Demo: an error-target slider that moves escalation rate and monthly cost.
  - Caveat: 1,237 rows from one household gives wide variance; say so.
- **3: quantization ladder as a measured on-device arm.**
  - What: fp16, 8-bit and 4-bit on the frozen eval, run overnight on the Mac. It replaces the estimated local line on the cost curve.
  - Why novel: published evidence on 4-bit tool-calling loss for a LoRA tune is thin (https://arxiv.org/abs/2608.06564 covers 3-bit).
  - Effort and cost: 1-2 days, $0.
  - Demo: the provider toggle to "this laptop". This is also the D2 fallback.
  - Caveat: run an fp16 baseline on the Mac so the top rung is like for like.

Runners-up: the browser ModernBERT tier, and a live LoRA on/off toggle in llama-server (needs a 30-minute conversion test first).

## D4. Model alternatives worth an eval run

- **A (pick first): $0 local bake-off, untuned, thinking off.** Candidates are MiniCPM5-2B (https://huggingface.co/openbmb/MiniCPM5-2B), Qwen3.5-4B (https://huggingface.co/Qwen/Qwen3.5-4B), LFM3-1.7B (https://huggingface.co/LiquidAI/LFM3-1.7B) and Nanbeige4.3-3B (https://huggingface.co/Nanbeige/Nanbeige4.3-3B). Check that llama.cpp build 12977 loads the last two.
- **B: LoRA Qwen3.5-4B.** It uses the same template and parser, costs $10-15, and gives a clean size ablation. It is the lowest-risk new model.
- **C: LoRA MiniCPM5-2B.** It costs $5-12 but needs vLLM 0.35 and a new parser.
- **D: MiniCPM5-15B-A2.5B as the reference in place of Qwen4** (https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B). It changes what the reference arm means, so it is your call.

All vendor scores are thinking-on and disagree by up to 6 points across harnesses. Training and eval still need a GPU.

## D5. Refuted or unverified

Refuted:
- Both endpoints are not still Creating; us-west-2 is gone.
- Tool parser `hermes` is wrong for the 9B in the EC2, Hugging Face and llama.cpp options. It is `qwen3_coder`.
- Quantization is not needed to open 24 GB cards; they already work in eager mode. It adds xlarge sizes and headroom.
- The CPU llama.cpp endpoint is not "zero app change": XML tool-call parsing in llama-server is untested.
- Bedrock import does not work for the 9B, and is doubtful for MiniCPM5-2B (131k context against a 128K limit) (https://docs.aws.amazon.com/bedrock/latest/userguide/model-customization-import-model.html).
- The Inferentia2 "SDK 2.28" pin is wrong; rule Inferentia2 out anyway (https://github.com/vllm-project/vllm-neuron).
- The llama.cpp rsLoRA converter fix is not merged; this does not matter for this adapter.

Unverified:
- LMI 31 starting on SageMaker G7 hosts.
- SageMaker and EC2 drawing on separate capacity.
- GGUF conversion of the tuned checkpoint (https://github.com/ggml-org/llama.cpp/issues/27019).
- Graviton speed for the 9B.
- Strict tool schemas on vLLM 0.33.
- Synchronous invoke on Lambda GPU (https://www.infoq.com/news/2026/11/aws-lambda-gpu-managed-instances).
- No GPU on SageMaker Serverless.
- The demo date.

## My picks

D1: A plus B in parallel. D2: hold plus the Mac fallback, and the plan only if the demo date fits a window. D3: 1, then 3, then 2. D4: A, then B.
