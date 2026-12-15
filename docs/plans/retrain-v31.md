# Retrain v3.1: the create_rule fix (operator decision D11) and the sum tool

Status 2026-12-15: data, checks, tests and the runner are built and tested offline. **Nothing was launched** (AWS
credentials were expired; no AWS, Bedrock or network call was made). The first v3.1 run (create_rule only, job
`hrc-slm-qwen35-9b-v31`) was stopped; v3.1 now includes the sum tool of section 6, and the job is `hrc-slm-qwen35-9b-v31s`.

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

- Golden, synthetic and Misata are not re-run: the categorization rows are identical to v3, but the model weights change,
  so those v3 numbers describe the v3 model, not v3.1. Re-run them only if v3.1 becomes the headline. (The locked probes
  are now re-run, section 6.)
- The 4B was not retrained (D11 names the 9B).
- Two failures (Oscar Health, Kate Spade) are not extra writes but a count mismatch from the same default-field cause;
  the same data change should fix them. If a critical remains after v3.1, read its trace before another data pass.

## 6. The sum tool (operator, 2026-12-15: "add the sum tool to v3.1")

**What fails.** The v3 9B and 4B models add long lists of amounts themselves: reimb_trip trip totals 16/23 and 11/23,
compare_months, composite, probe_week date-range sums. Claude gets about 97% on the same tasks. A model should pick the
charges and code should add them (principle: models propose, code verifies).

**The tool.** `sum_transactions`, read-only (`hrc_slm/tools/schema.py` `SUM_TOOL`, pseudo-route `LOCAL sum`):

- description: "Add up transactions by id and return the exact total. Use it whenever an answer needs a total over two or
  more charges (a trip, a merchant, a date range, a month's category) instead of adding amounts yourself, and quote its
  total."
- input `{ids: string[]}`, 1 to 200 ids from search_transactions; result `{count, total, missing_ids, items[{id, date,
  merchant, amount}]}`. `total` is the sum of `amount` rounded to cents with the sign of the search amounts (spending
  is negative). Unknown ids (and ids dated after today, which search never shows) go to `missing_ids` and are not summed;
  a repeated id counts once.
- Pipeline: offered by `tools_for("v3")` (appended last), never by v2: `TOOLS`, `to_openai_tools()` and what v2 sends are
  byte-identical to the recorded runs, and a v2 call to it is an unknown-tool error. v3's search_transactions description
  now ends "...; to total two or more of the returned charges, pass their ids to sum_transactions instead of adding amounts
  yourself." (the v2 text, "sum the returned amounts yourself", is untouched). The system prompt is unchanged.
- Grader v3 / step guard / format checks: a read tool, so no write, no critical, no unexpected write; its total grounds a
  figure in the answer (its item amounts are exact-only, like a single charge); the guard only blocks an identical repeat.

**Data** (`scripts/make_sum_v31.py`, deterministic, no teacher call, no cost; `build_sft_v3.py build --v31`):

(a) Transform of existing v3 trajectories (legacy, v3 teacher and retry demos): where the final answer states a total that
    is the sum of two or more amounts from earlier search results (and not a number a tool returned, a single amount, or a
    difference), an assistant turn with `sum_transactions` (ids of those rows) and its simulated result is inserted before
    the final answer; two totals in one answer give one parallel turn. A whole-dollar figure that disagrees with the tool
    total by rounding is rewritten to the tool total. More than 200 ids, or rows without ids: record dropped. Trajectories
    with a create_rule are left alone (v3.1 allows no call after an executed rule).
(b) Template trajectories on train households (seeds from 97,000), each produced by `run_task` (pipeline v3) with a
    scripted arm and the teacher filter: trip totals (the reimbursable total of a work trip, the way reimb_trip asks, and
    the spend total of any trip: get_plan, search the trip dates, sum), merchant totals over a month, category totals over a
    date range (Monday through today, since Monday, last 7 or 14 days, between two dates), and month-versus-month category
    differences (two one-month searches, two sums, the answer quotes both tool totals and the one subtraction; skipped when a
    budget line tracks the category, where v3 teaches the report card).

**Counts** (`data/sft_v31`, rebuilt 2026-12-15):

| | train | dev |
|---|---|---|
| records | 19,154 (v3.1 create_rule only: 18,754; v3: 18,597) | 982 |
| agent records | 5,997 | 353 |
| existing trajectories transformed / left unchanged / dropped | 782 / 4,495 / 0 | 38 / 245 / 0 |
| sum templates: trip / merchant / range / compare | 100 / 100 / 100 / 100 | 10 / 10 / 10 / 10 |
| create_rule: legacy dropped / templates | 163 / 320 | 2 / 30 |
| records with a sum_transactions call | 1,182 (251 with two parallel sums) | 78 |

**Checks** (`build_sft_v3.py check --v31`, exit 0): everything in section 3, plus `check_sums`: every sum call's result equals
the sum of the rows it names (count, signed total to the cent, no missing id), its ids all come from an earlier search of
the same record, every v3.1 agent record offers the tool, the final answer quotes the tool total, at least 300 train
records use it, and no template record uses a test, held-out or probe merchant (88 excluded) or question (576 excluded);
template households are train seeds (the general check covers the seed range). The 47 conversations over the 16k-token
estimate are unchanged in kind from v3 (training drops their long final turns).

## 7. Run it (changed)

`scripts/runners/v31.sh` (job `hrc-slm-qwen35-9b-v31s`, same g7e spot config): after test and held-out it runs the locked
probes set (`--tasks data/agent/tasks_probes_v3_locked.jsonl --runid probes-v3-locked-v31`, results in `results/`) because
probe_week depends on sums, then `report_agent.py` (9B v3.1 against 9B v3 and Sonnet) and `report_probes_v3.py --final`
over every saved locked run. Security fix: before a regional `aws s3 sync` to `sagemaker-$R-$ACCOUNT` it runs
`aws s3api head-bucket --bucket ... --expected-bucket-owner $ACCOUNT --region $R`, and skips the region when the check or the
sync fails. `DRY_RUN=1` still prints the plan without credentials.

## 8. Caveats

- v3's tool list and the search description changed, so the earlier v3 runs (no sum tool) are not byte-reproducible under
  the new pipeline v3; v2 is. Compare v3.1 with the recorded v3 numbers as a before/after of model plus tool, not of the
  model alone.
- The HRC app's tool schema (`apps/server/src/llm/hrc-tool-schemas.ts`) must get the same sum_transactions tool and the
  same search_transactions sentence before this model is used there.
