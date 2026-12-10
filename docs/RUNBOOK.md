# Operator runbook

Ordered commands from synthetic data to teardown. Run everything from the repo root. Nothing here has been run against AWS yet; the first run of each AWS step is the real test, so run the small `--limit` smoke step before the full one.

Placeholders: `PROFILE` (AWS profile, `llm_class`), `REGION` (`us-east-1`), `BUCKET` (S3 bucket you own), `ROLE` (SageMaker execution role ARN, see `deploy/iam/execution-role.md`), `JOB` (training job name).

```bash
cd /Users/lgarceau/Code/personal/llm-class-final
export AWS_PROFILE=PROFILE AWS_REGION=REGION     # every command also takes --profile/--region
export HRC_SLM_ROLE_ARN=ROLE                     # used by training and deploy
uv sync
```

Spend caps (hard, shared across runs, ledger at `data/spend/ledger.jsonl`, never contains prompt text): teacher $25 (`HRC_SPEND_CAP_TEACHER`), baseline $15 (`HRC_SPEND_CAP_BASELINE`). Bedrock cost figures are list-price estimates (see `BEDROCK_PRICE_NOTE` in `hrc_slm/eval/arms.py`); reconcile against the AWS bill. SageMaker has no cap: training about 4 to 8 h of ml.g5.2xlarge (about $6 to $12; spot is cheaper), the endpoint about $1.52/h while up (about $1,100 a month if left running). Tear it down the same session.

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
Prints a JSON summary (tasks per intent, write tasks). Write tasks get an explicit "Yes, I confirm" appended at run time (`agent_runner.CONFIRM_SUFFIX`), so training and eval see the same user text.

## 3. Real golden set (offline, private)

```bash
uv run python scripts/build_golden.py          # reads the money analysis CSVs; prints counts only
```
Writes `data/private/golden.jsonl` (about 116 rows) and `golden_map.jsonl`. Never copy them out of `data/`.

## 4. Bedrock baselines (about $5 to $15 total, capped at $15)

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
Each prints the result path (`results/<task>_<arm>_<runid>.json`; files are never overwritten). If it stops with "spend ... reached the cap", the partial file is marked `"partial": true`; raise the cap with `--cap USD` only deliberately. If Bedrock returns AccessDenied or model-not-found, enable the three Anthropic models in the Bedrock console for REGION.

## 5. Teacher trajectories (capped at $25)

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
Output: `s3://BUCKET/hrc-slm/models/JOB/output/model.tar.gz` with `adapter/` and `merged/`. If the quota is zero, use the Studio JupyterLab fallback in `hrc_slm/train/README.md`.

## 8. Package and deploy (billing starts here)

The endpoint needs the merged model as uncompressed files in S3:

```bash
aws s3 cp s3://BUCKET/hrc-slm/models/JOB/output/model.tar.gz outputs/model.tar.gz --profile PROFILE
mkdir -p outputs/model && tar -xzf outputs/model.tar.gz -C outputs/model
uv run python -m hrc_slm.serve package --model-dir outputs/model/merged --s3-prefix s3://BUCKET/hrc-slm/serve/JOB/ --endpoint hrc-slm-tuned
uv run python -m hrc_slm.serve deploy --endpoint hrc-slm-tuned --model-s3 s3://BUCKET/hrc-slm/serve/JOB/ --role-arn ROLE
uv run python -m hrc_slm.serve invoke "How much did we spend on groceries last month?" --endpoint hrc-slm-tuned
```
Deploy waits until InService (10 to 20 minutes), refuses to replace a live endpoint, and writes a record to `deploy/records/`. The LMI container tag in `hrc_slm/serve/sagemaker.py` (`LMI_IMAGE_TAG`) is unverified: if the endpoint fails to start, check the container logs in CloudWatch and bump it. Add `--scale-to-zero` for the scale-to-zero mode (first request after idle fails until a copy returns; retry). Keep the endpoint name containing "tuned": the cost script finds the self-hosted arm by that substring.

## 9. Evaluate the tuned model

Same data and commands as step 4; only the arm changes.

```bash
A=sagemaker:hrc-slm-tuned          # with a scale-to-zero deploy use sagemaker:hrc-slm-tuned@hrc-slm-tuned-ic
uv run python -m hrc_slm.eval categorize --arm $A --data data/synth/test.jsonl --limit 500
uv run python -m hrc_slm.eval categorize --arm $A --data data/private/golden.jsonl --out-dir results/private
uv run python -m hrc_slm.eval agent --arm $A --tasks data/agent/tasks_test.jsonl
```
Cost per call for this arm is GPU $/h times measured seconds (serial calls). Success criteria are in `docs/plan.md`: category accuracy within 3 points (synthetic) and 5 points (golden) of the best frontier arm, agent within 10 points of Sonnet. Hyperparameters were chosen on dev only; do not retune after seeing test or golden numbers.

## 10. Cost curve (offline)

```bash
uv run python scripts/cost_curve.py --results results --config configs/cost.yaml --out results/cost --selfhosted tuned
```
Reads `results/*.json` (not `results/private/`; copy only aggregate-safe files if you want golden numbers in the curve, or point `--results` at a directory you assemble). Review `configs/cost.yaml` first: its volume and training-hour numbers are assumptions. Output: `results/cost/report.md`, `monthly_cost.csv`, `break_even.csv`, `arms.csv`, charts (PNG needs matplotlib; otherwise Vega-Lite JSON).

## 11. Teardown (same session)

```bash
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-tuned
uv run python -m hrc_slm.serve status --endpoint hrc-slm-tuned     # should print "exists": false
aws sagemaker list-endpoints --profile PROFILE --region REGION     # confirm nothing tagged hrc-slm is left
```
Teardown removes the endpoint, config, model, scaling policies and alarms. The S3 artifacts remain (small cost): delete `s3://BUCKET/hrc-slm/` when finished. Also stop any Studio JupyterLab space used as the training fallback.
