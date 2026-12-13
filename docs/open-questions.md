# Open questions for the HITL operator

1. **AWS credentials**: the `llm_class` profile's session token has expired. Refresh it so that Bedrock and SageMaker calls work.
2. **HRC host**: the operator named the .170 host (see decisions.md); reaching it from this Mac and pulling a DB backup is still operator-side.
3. ~~7B pick~~ Resolved 2026-12-10: Qwen3-8B (see decisions.md). Facts to check before deploying are in [aws-facts.md](aws-facts.md) (section "Unverified").

## Next session (operator picks up 2026-12-14)

State at end of 2026-12-13: all AWS work stopped by the operator ("stop all aws stuff we are all set"). No endpoints,
training jobs or watchers running; only S3 storage (about $2.50/month). Qwen3.5-9B is fully evaluated (5bb440b,
`docs/progress.md` 2026-12-13): synthetic 94.2% meets its bar; golden 90.7% misses by 0.7; agent 89.7% / 88.7% is
within 10 of Sonnet but has 3 critical failures.

4. **Another model family from Hugging Face** (operator asked; survey in
   [plans/hf-model-survey.md](plans/hf-model-survey.md) section 7):
   - **google/gemma-4-12B-it** (recommended): Apache-2.0, best tau2 among small dense models (vendor 69.0). Needs a
     Gemma template in `train.TEMPLATES` (SFT messages reuse as-is), a check that the LMI vLLM image has the `hf`
     tool parser (else bring-your-own image, as for Qwen4), FP8 on g5.2xlarge or bf16 on g6e.xlarge, bf16 LoRA on
     g6e.2xlarge. Rough estimate (extrapolated from Qwen3.5, not measured): $20 to $35 training + about $3 eval.
   - **ibm-granite/granite-4.2-8b**: Apache-2.0, same XML tool shape as Qwen3.5, official FP8. No Unsloth mirror
     (plain PEFT/TRL); parser in the DLC unverified.
   - Edge option for the cost slide (not a graded arm): untuned LFM3-1.7B or Nanbeige4.3-3B on the agent held-out set.
   - Suggested order: offline prep first (template, parser check, 30-step smoke run), then the paid full run.
5. **Qwen3.5's 3 critical agent failures** (heldout-0-00032, test-0-00291, test-0-00295): read the trajectories
   before any retrain ($0, offline). If the cause is data or prompt, the fix helps every candidate.
6. **Qwen4-35B-A3B reference**: 7 more capacity failures on 2026-12-13 (p5.4xlarge both regions, g6e.12xlarge
   us-west-2; no charge). Options: retry early in the day, add an `InstancePools` capacity fallback to the endpoint
   config (AWS suggests it; small serve change, testable offline), pay for g6e.24xlarge (about $75 to $110), or drop
   it.
7. **Pending small items**: note on board item `qwen35-9b-pilot` (results above). Untracked local
   `deploy/records/` and per-run result JSONs are not committed (same as before).
8. **Runner scripts** used on 2026-12-13 (smoke-gated eval, Qwen4 retry loop, cost watchdog) are in
   `~/.hermes/cache/scratch/hrc/` (pruned after 24 h idle); worth moving into `scripts/` if reused.
