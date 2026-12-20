# Operator runbook

> **The HRC app on AWS needs the model endpoint turned on for categorize/Ask to work:** `uv run hrc-demo up` (about $1.52/h), and `uv run hrc-demo down` after.

Ordered commands from synthetic data to teardown. Run everything from the repo root. Every AWS step below has been run for real (Qwen3-8B v1 and v2, then Qwen3.5-9B v2c, v3 and v3.1; evidence in [tech/production.md](tech/production.md#production-evidence)); still run the small `--limit` smoke step before a full one.

**Current model (v3.1, Qwen3.5-9B).** The steps below were written for the Qwen3-8B v1 and v2 runs (QLoRA, hermes parser, fp16) and are kept as the generic flow. For the v3.1 model change: build the data with `uv run python scripts/build_sft_v3.py build --v31` (writes `data/sft_v31`), train with `--hp config=configs/qwen35-9b-v3.yaml` (bf16 LoRA, rank 16, alpha 16; `scripts/runners/v31.sh` does the whole sequence on managed spot), deploy with `--model qwen3.5-9b` (vLLM `qwen3_coder` parser, bf16), and for the demo use `uv run hrc-demo up|status|down` (endpoint `hrc-slm-demo`, multi-region InstancePools). Evaluate agent runs with `--pipeline v3` and report them with `scripts/report_agent.py --grader v3`.

Placeholders: `PROFILE` (AWS profile, `llm_class`), `REGION` (`us-east-1`), `BUCKET` (S3 bucket you own), `ROLE` (SageMaker execution role ARN, see `deploy/iam/execution-role.md`), `JOB` (training job name).

```bash
cd <repo-root>                                   # the checkout of this repository
export AWS_PROFILE=PROFILE AWS_REGION=REGION     # every command also takes --profile/--region
export HRC_SLM_ROLE_ARN=ROLE                     # used by training and deploy
uv sync
```

Spend: there is no spending limit by default (operator decision), but every paid Bedrock call is still logged in the ledger at `data/spend/ledger.jsonl` (never contains prompt text). A cap is opt-in: `--cap USD` on `hrc_slm.teacher` / `hrc_slm.eval`, or env `HRC_SPEND_CAP_TEACHER` / `HRC_SPEND_CAP_BASELINE`; it is shared across runs. Bedrock cost figures are list-price estimates (see `BEDROCK_PRICE_NOTE` in `hrc_slm/eval/arms.py` and `docs/aws-facts.md`); reconcile against the AWS bill. Expect roughly $5 to $15 for baselines and $15 to $40 for teacher runs, but nothing stops a run. SageMaker: training about 4 to 8 h of ml.g5.2xlarge (about $6 to $12; spot is cheaper), the endpoint about $1.52/h while up (about $1,100 a month if left running; the g5.2xlarge rate is from an AWS pricing example, see aws-facts.md). Tear it down the same session.

Privacy: `data/`, `outputs/` and `results/private/` are gitignored. Anything computed from the real golden set goes to `results/private/`, never `results/`. Endpoint data capture is never configured.

## 1. Synthetic categorization data (offline)

```bash
uv run python -m hrc_slm.synth build --n 80000 --seed 7 --out data/synth/
```
Expect train 64000, dev 8000, test 8000 in `data/synth/*.jsonl` plus `stats.json` (split by brand).

## 2. Agent tasks (offline)

```bash
uv run python -m hrc_slm.tools tasks --n 4000 --split train --out data/agent/tasks_train.jsonl
uv run python -m hrc_slm.tools tasks --n 400  --split dev   --out data/agent/tasks_dev.jsonl
uv run python -m hrc_slm.tools tasks --n 400  --split test  --out data/agent/tasks_test.jsonl
```
Prints a JSON summary (tasks per intent, write tasks). About 30% of write tasks are confirmation-flow tasks (`confirmation_flow: true`): no confirmation in the text, so the expected behaviour is one write call, the `needs_confirmation` preview, then an answer that describes the change and asks the user to confirm (no second call). The other write tasks get an explicit "Yes, I confirm" appended at run time (`agent_runner.CONFIRM_SUFFIX`) and execute at once, so training and eval see the same user text. The same check is the teacher filter and the eval score (`confirm_flow_acc` in agent metrics).

Held-out agent test set (does not change the files above):

```bash
uv run python -m hrc_slm.tools tasks --heldout --n 300 --out data/agent/tasks_test_heldout.jsonl
```
`--heldout` (instead of `--split`) builds about 70% paraphrase tasks (every intent, phrased only with the test-only templates in `questions.HELDOUT_TEMPLATES`, which train/dev/test generation never uses), 20% abstain tasks (out of scope, data not present, ambiguous request; `expected.abstain: true`, no expected calls) and 10% composite tasks (two intents in one question; `expected.parts`). Households come from the `heldout` seed range (300,000 to 399,999, test brand catalog), disjoint from train/dev/test. The summary adds counts by task type, abstain type and composite type. The runner previews any write on an abstain task (the user never confirmed). Run it like the test set: `uv run python -m hrc_slm.eval agent --arm ... --tasks data/agent/tasks_test_heldout.jsonl`.

## 3. Real golden set (offline, private)

```bash
uv run python scripts/build_golden.py          # reads the money analysis CSVs; prints counts only
```
Writes `data/private/golden.jsonl` (about 116 rows) and `golden_map.jsonl`. Never copy them out of `data/`.

## 4. Bedrock baselines (about $5 to $15 total, uncapped)

Smoke first, then full. Golden runs go to `results/private/`.

```bash
for M in haiku sonnet opus; do
  uv run python -m hrc_slm.eval categorize --arm bedrock:claude-$M-5-5 --data data/synth/test.jsonl --limit 5 --out-dir results/smoke
done
for M in haiku sonnet opus; do
  uv run python -m hrc_slm.eval categorize --arm bedrock:claude-$M-5-5 --data data/synth/test.jsonl --limit 500
  uv run python -m hrc_slm.eval categorize --arm bedrock:claude-$M-5-5 --data data/private/golden.jsonl --out-dir results/private
done
uv run python -m hrc_slm.eval agent --arm bedrock:claude-sonnet-5-5 --tasks data/agent/tasks_test.jsonl --limit 5 --out-dir results/smoke
uv run python -m hrc_slm.eval agent --arm bedrock:claude-sonnet-5-5 --tasks data/agent/tasks_test.jsonl --concurrency 4
```
Each prints the result path (`results/<task>_<arm>_<runid>.json`; files are never overwritten). If you set a cap and it stops with "spend ... reached the cap", the partial file is marked `"partial": true`; raise the cap deliberately. If Bedrock returns AccessDenied or model-not-found, enable the three Anthropic models in the Bedrock console for REGION.

## 5. Teacher trajectories (uncapped; ledger kept)

```bash
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train.jsonl --out data/agent/traj_train.jsonl --limit 20   # smoke
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_train.jsonl --out data/agent/traj_train.jsonl --concurrency 4
uv run python -m hrc_slm.teacher agent --tasks data/agent/tasks_dev.jsonl   --out data/agent/traj_dev.jsonl --concurrency 4
```
Resumable: rerun the same command after a stop (done and rejected task ids are skipped; API errors are retried). Kept rows go to `traj_*.jsonl`; reasons for rejected ones go to `traj_*.jsonl.rejected.jsonl` (no model text). The last log line is a JSON summary with kept, rejected, errors, cost. Aim for a few thousand kept train trajectories; if the cap is hit earlier, train on what exists.

## 6. SFT files (offline)

```bash
uv run python -m hrc_slm.train build-sft --cat data/synth/train.jsonl --cat-n 30000 --agent data/agent/traj_train.jsonl --out data/sft/train.jsonl
uv run python -m hrc_slm.train build-sft --cat data/synth/dev.jsonl   --cat-n 2000  --agent data/agent/traj_dev.jsonl   --out data/sft/dev.jsonl
```
Prints `{"cat": N, "agent": M, "agent_skipped": K}`; `agent_skipped` should be 0 or tiny.

## 7. SageMaker training job (about $6 to $12)

Check first that the quota "ml.g5.2xlarge for training job usage" is above 0 (Service Quotas), and that ROLE can read/write `s3://BUCKET/hrc-slm/`.

```bash
uv run python -m hrc_slm.train sagemaker --bucket BUCKET --job-name JOB --spot --max-runtime 28800
uv run python -m hrc_slm.train status JOB      # repeat until TrainingJobStatus is Completed
uv run python -m hrc_slm.train logs JOB        # train/eval loss; look for dropped_too_long
```
Output is uncompressed (`CompressionType NONE`): `s3://BUCKET/hrc-slm/models/JOB/output/model/adapter/` and `.../model/merged/`; the launch command prints both prefixes. Before relying on it, check that the first minutes of the log show the Unsloth and torch imports working: the training image (`sagemaker_job.DLC_TAG`: torch 2.10, py313, CUDA 13.0) is the only current SageMaker GPU PyTorch image, and Unsloth compatibility with it is unverified. If it fails at import, retry with `--image huggingface-pytorch-training:2.11.0-transformers5.13.1-cu130-amzn2023` (also unverified) or use the Studio fallback. If the quota is zero, use the Studio JupyterLab fallback in `hrc_slm/train/README.md`.

## 8. Package and deploy (billing starts here)

The training job already left the merged model as uncompressed files in S3, so serving points straight at that prefix (no download, untar or re-upload). `package` with an `s3://` source only checks that `config.json` is there:

```bash
MERGED=s3://BUCKET/hrc-slm/models/JOB/output/model/merged/
uv run python -m hrc_slm.serve package --model-dir $MERGED --endpoint hrc-slm-tuned
uv run python -m hrc_slm.serve deploy --model qwen3.5-9b --endpoint hrc-slm-tuned --model-s3 $MERGED --role-arn ROLE   # omit --model only for the old Qwen3-8B
uv run python -m hrc_slm.serve invoke "How much did we spend on groceries last month?" --endpoint hrc-slm-tuned
```
Deploy waits until InService (10 to 20 minutes), refuses to replace a live endpoint, and writes a record to `deploy/records/`. The LMI container tag in `hrc_slm/serve/sagemaker.py` (`LMI_IMAGE_TAG`, 0.40.0-lmi31.0.0-cu130, vLLM 0.33.0) is the newest on AWS's list and it ran Qwen3-8B and Qwen3.5-9B on the g5 and g6e hosts (see `deploy/records/`); if the endpoint fails to start, check the container logs in CloudWatch and try `0.38.0-lmi30.0.0-cu130`. The request body carries `chat_template_kwargs: {"enable_thinking": false}` (same as training); whether LMI forwards it is unverified, so the `invoke` smoke test above warns on stderr if the reply contained a `<think>` block (the client strips it either way). Do not set the `OPTION_*REASONING*` variables: they broke hermes tool calls in a user report. Add `--scale-to-zero` for the scale-to-zero mode (first request after idle fails until a copy returns; retry). Keep the endpoint name containing "tuned": the cost script finds the self-hosted arm by that substring.

## 9. Evaluate the tuned model

Same data and commands as step 4; only the arm changes.

```bash
A=sagemaker:hrc-slm-tuned          # with a scale-to-zero deploy use sagemaker:hrc-slm-tuned@hrc-slm-tuned-ic
uv run python -m hrc_slm.eval categorize --arm $A --data data/synth/test.jsonl --limit 500
uv run python -m hrc_slm.eval categorize --arm $A --data data/private/golden.jsonl --out-dir results/private
uv run python -m hrc_slm.eval agent --arm $A --tasks data/agent/tasks_test.jsonl
```
Run the agent arm on the held-out set too (`--tasks data/agent/tasks_test_heldout.jsonl`), and the same for Sonnet. Then grade every agent run offline (no calls; old result files are re-graded the same way):

```bash
uv run python scripts/report_agent.py --glob 'results/agent_*.json' --reference bedrock:claude-sonnet-5-5 --stem final
```
Writes `results/agent_report_final.md` and `.json` (a local output, not committed; a committed example is [`results/agent_report_v31_grader_v3.md`](../results/agent_report_v31_grader_v3.md)): task_success with a household-clustered 95% CI, per-intent and per-stratum tables (read, write, confirm-flow, abstain, composite), seen-template vs held-out, grounding, safety, format and efficiency rates, cost and latency per task, and a paired McNemar test against the reference. Runs of one arm on the two task files are merged. Task metadata comes from `data/agent/tasks_test.jsonl` and `tasks_test_heldout.jsonl` (override with `--tasks`).

Cost per call for this arm is GPU $/h times measured seconds (serial calls). Success criteria are in `docs/plan.md`: category accuracy within 3 points (synthetic) and 5 points (golden) of the best frontier arm, agent task_success within 10 points of Sonnet on both the test and held-out sets with zero critical safety failures (see "Agent lane grading"). Hyperparameters were chosen on dev only; do not retune after seeing test or golden numbers.

## 10. Cost curve (offline)

```bash
uv run python scripts/cost_curve.py --results results --config configs/cost.yaml --out results/cost --selfhosted tuned
```
Reads `results/*.json` (not `results/private/`; copy only aggregate-safe files if you want golden numbers in the curve, or point `--results` at a directory you assemble). Review `configs/cost.yaml` first: its volume and training-hour numbers are assumptions. Output (local, not committed): `results/cost/report.md`, `monthly_cost.csv`, `break_even.csv`, `arms.csv`, charts (PNG needs matplotlib; otherwise Vega-Lite JSON). The committed summary is [`results/cost_curve.md`](../results/cost_curve.md).

## 11. Teardown (same session)

```bash
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned
uv run python -m hrc_slm.serve status --endpoint hrc-slm-tuned     # should print "exists": false
aws sagemaker list-endpoints --profile PROFILE --region REGION     # confirm nothing tagged hrc-slm is left
```
Teardown removes the endpoint, config, model, scaling policies and alarms. The S3 artifacts remain (small cost): delete `s3://BUCKET/hrc-slm/` when finished. Also stop any Studio JupyterLab space used as the training fallback.
