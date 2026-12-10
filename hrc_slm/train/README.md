# Training (Unsloth QLoRA, Qwen2.5-7B-Instruct)

## 1. Build SFT data
```
uv run python -m hrc_slm.train build-sft --cat data/synth/train.jsonl --cat-n 40000 \
  --agent data/agent/traj_train.jsonl --out data/sft/train.jsonl
uv run python -m hrc_slm.train build-sft --cat data/synth/dev.jsonl --cat-n 2000 \
  --agent data/agent/traj_dev.jsonl --out data/sft/dev.jsonl
```
Sampling is deterministic and stratified by (category, issuer format). Agent trajectories must end with a final assistant answer; bad ones are counted as `agent_skipped`.

## 2. SageMaker training job (production path)
```
uv run --group aws python -m hrc_slm.train sagemaker --bucket BUCKET --role-arn ROLE_ARN \
  --profile PROFILE --region us-east-1 [--instance ml.g6e.xlarge] [--spot] [--hp epochs=2]
uv run --group aws python -m hrc_slm.train status JOB
uv run --group aws python -m hrc_slm.train logs JOB
```
Role ARN may come from `HRC_SLM_ROLE_ARN`. The role needs SageMaker training permissions, S3 read/write on the bucket and CloudWatch logs. The job refuses an existing name. Output: `s3://BUCKET/hrc-slm/models/JOB/output/model.tar.gz` containing `adapter/` and `merged/` (16-bit). The instance quota for ml.g5.2xlarge (or ml.g6e.xlarge) for *training job usage* must be above 0; spot has its own quota.

## 3. Fallback: SageMaker Studio JupyterLab space (no training job)
Use a GPU space (g5/g6e, 100 GB+ storage). In a terminal:
```
git clone <this repo> && cd llm-class-final && git checkout household-slm
pip install -r hrc_slm/train/requirements-train.txt pyyaml
# copy data/sft/{train,dev}.jsonl into data/sft/ (aws s3 cp from your bucket)
python -m hrc_slm.train train --config configs/qwen25-7b.yaml --model-dir outputs/model
```
Stop the space when finished.

## Notes
- Chat template: the model's own Qwen2.5 template via `apply_chat_template(messages, tools=...)`; loss only on assistant turns (`train_on_responses_only`).
- Best checkpoint by dev `eval_loss` (`load_best_model_at_end`); never selected on test or golden data.
- Examples longer than `max_seq_length` are dropped, not truncated.
