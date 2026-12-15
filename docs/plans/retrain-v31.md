# Retrain v3.1: the create_rule fix (operator decision D11)

Status 2026-12-15: data, checks, tests and the runner are built and tested offline. **Nothing was launched** (AWS
credentials were expired; no AWS, Bedrock or network call was made).

## 1. What fails (evidence, results/v3/)

The last critical failure of the 9B v3 and 4B v3 models (agent bar: 0 critical) is on `create_rule` tasks. Every failing
create_rule task in the four v3 runs (test and held-out, 9B and 4B) has the same cause: the model calls
`create_rule` **without `field`**, so the pattern is matched against the raw bank text (field defaults to
`description`) instead of the clean merchant name. `"marco's pizza"` does not match `"MARCOS PIZZA #71668"`, so the tool
answers `transactions_updated: 0` (or fewer than the merchant has). The model then doubts the result, searches, and
writes a second time.

| Run | Task | What happened after the first create_rule (updated 0 unless noted) |
|---|---|---|
| 9B test | test-0-00081 Marco's Pizza | search, second create_rule `marcos pizza`: **wrong_entity_write (the critical)** |
| 9B test | test-0-00107 Carolina Botanicals | search, categorize_transaction on a charge: unexpected write |
| 9B held-out | heldout-0-00266 Marco's Pizza | search, categorize_transaction: unexpected write |
| 9B test | test-0-00003 Oscar Health, test-0-00171 Kate Spade | no extra write; 2 updated, 3 expected, so the count in the answer is wrong |
| 4B test | test-0-00063 Firestone | search, two more create_rule calls (`firestone #`): **wrong_entity_write (the critical)** |
| 4B test | test-0-00107 Carolina Botanicals | second create_rule, then repeated searches until the step guard |
| 4B held-out | heldout-0-00277 Kia Motors Finance | search, second create_rule on the wrong category |

The probes (dev and locked) show the same omission (field absent in 9 of 10 create_rule calls on the 9B and 4B runs)
but passed. Root cause in the training data (data/sft_v3, 236 create_rule records): 113 omit `field`, 50 use
`description`, 76 use `merchant`, and 9 verify with a search or write again after the rule executed. The tool
description already says to use `merchant` to catch every charge of a merchant; the data contradicted it.

## 2. The fix (data only, deterministic, no teacher call, no cost)

- `scripts/make_create_rule_v31.py`: 320 train (and 30 dev) create_rule tasks on new train households (seeds from
  96,000; v1, v2 and v3 used other ranges), built by the existing `questions.b_create_rule` with the seen phrasings
  only. Each trajectory is produced by `agent_runner.run_task` (pipeline v3) with a scripted arm: `list_categories`,
  one `create_rule` with `field="merchant"` and the full pattern, then the answer. After the rule executes there is no
  further call. Shapes: about 60% executed (explicit confirmation in the user message), 30% confirmation flow (the
  first call returns the needs_confirmation preview and the answer asks to confirm; the evaluation's share), about
  10% a merchant with no charge in the household (the rule updates 0 charges and the assistant does not go
  looking). The kept examples pass the same teacher filter as every other trajectory (`reject_reason` plus
  `v3_problem`) and a strict shape check.
- `scripts/build_sft_v3.py build --v31` (writes data/sft_v31): everything else is the v3 data unchanged (same
  categorization rows, same agent records) except that legacy create_rule trajectories without `field="merchant"` or
  with any call after an executed create_rule are dropped: 163 of 236 (all for the field). Result: 18,754 train
  records (v3: 18,597), 5,597 agent records, 73 legacy plus 320 new create_rule records.
- Config: `configs/qwen35-9b-v3.yaml` unchanged, so a v3 versus v3.1 difference is the data.

## 3. Decontamination (`build_sft_v3.py check --v31`, exit 0)

The v3 checks all pass (households in the train range, no held-out question or brand, no teacher hint, ...). New for
v3.1: no merchant (35 excluded) and no question of any create_rule task in the test, held-out or probe files is used
in a v3.1 example (the generator skips them; the check fails the build if one slips in), the template households are
train or dev seeds only, and no record keeps a removed create_rule shape.

## 4. Run it (billed: about $6 spot training, about $2 eval endpoint)

```bash
DRY_RUN=1 scripts/runners/v31.sh      # print every command; no credentials needed
scripts/runners/v31.sh                # needs fresh AWS credentials for profile llm_class
```

It builds and checks data/sft_v31 if needed, launches `hrc-slm-qwen35-9b-v31` on `ml.g7e.2xlarge` spot in us-east-2
(`python -m hrc_slm.train sagemaker --spot --instance ml.g7e.2xlarge --data-dir data/sft_v31 --hp
config=configs/qwen35-9b-v3.yaml --max-runtime 18000`, checkpoints on S3 so an interruption resumes), waits, patches
the chat template, deploys with the 5-type pool trying us-east-2, us-west-2, ca-central-1, us-east-1, smokes, runs
**only** the agent test and held-out sets (pipeline v3, grader v3; `results/v31/`), writes
`results/agent_report_v31.md` (9B v3.1 against 9B v3 and Sonnet) and tears the endpoint down in a trap (it also stops
the training job if the script exits early; `KEEP_JOB=1` prevents that). Env: `JOB`, `TRAIN_REGION`,
`TRAIN_INSTANCE`, `MAX_RUNTIME`, `DEPLOY_CUTOFF`, `HARD_STOP`.

## 5. Not covered

- Probes, golden, synthetic and Misata are not re-run: the categorization rows are identical to v3, but the model
  weights change, so those v3 numbers describe the v3 model, not v3.1. Re-run them only if v3.1 becomes the headline.
- The 4B was not retrained (D11 names the 9B).
- Two failures (Oscar Health, Kate Spade) are not extra writes but a count mismatch from the same default-field cause;
  the same data change should fix them. If a critical remains after v3.1, read its trace before another data pass.
