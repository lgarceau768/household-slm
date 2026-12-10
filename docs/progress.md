# Progress log

## 2026-12-10

- Offline pipeline done (synth data, oracle port, tools + simulator, eval harness, teacher, training, serving, cost model). 441 tests.
- Bedrock works through `AnthropicBedrock` with `global.anthropic.<model>` ids (the Mantle endpoint returns 404 for the 5.5 models in this account). Claude Code's own `AWS_BEARER_TOKEN_BEDROCK` points at another account; the code unsets it.
- Teacher: Haiku 5.5 kept about 97% of 3,000 train tasks after grader and question fixes (2,954 with Sonnet 5.5 filling gaps). Total Bedrock spend about $12.5 (ledger: `data/spend/ledger.jsonl`).
- Training smoke test passed in us-west-2 (10 steps, merge to fp16, uncompressed output in S3). us-east-1 had no g5 capacity.
- Full run: `hrc-slm-qwen3-8b-v1` (spot ml.g5.2xlarge, 12k categorization rows + 2k agent trajectories, max_seq_length 8192, 1 epoch).
- Next: eval of the tuned model, deploy to SageMaker, compare with Haiku / Sonnet / Opus baselines, cost curve, HRC integration, demo, slides.
