# Demo runbook (rubric II.env and III.demo)

> **The HRC app on AWS needs the model endpoint turned on for categorize/Ask to work:** `uv run hrc-demo up` (about $1.52/h), and `uv run hrc-demo down` after.

A production-like demo of the tuned household model: a SageMaker endpoint with scale-to-zero, alarms and an
invoke-only caller, used live by a side-by-side script (tuned model vs Claude Haiku and Sonnet) and by the real
household-report-card (HRC) app with `LLM_PROVIDER=sagemaker`. **Everything on screen is synthetic**: one generated
household (test seed 200006, "Morgan and Jordan", never used in training). The operator's real finances never appear.

Placeholders: `{{V2_GOLDEN}}`, `{{V2_SYNTH}}`, `{{V2_AGENT_TEST}}`, `{{V2_AGENT_HELDOUT}}`, `{{V2_CRITICAL}}` are the
v2 eval results, filled in when measured. Names used below: endpoint `hrc-slm-tuned-demo`, inference component
`hrc-slm-tuned-demo-ic`, region us-west-2 (where the model artifacts live). The name keeps "tuned" so
`scripts/aws_cost_watch.py` and the cost curve find it.

| Piece | Where |
|---|---|
| Side-by-side script (dry-run + live) | [demo/side_by_side.py](../demo/side_by_side.py) |
| Synthetic HRC fixture exporter | [demo/hrc_fixture.py](../demo/hrc_fixture.py) -> HRC `seed/demo/synthetic-household.json` |
| HRC loader for that fixture | HRC branch `feature/llm-provider-sagemaker`: `apps/server/src/seed/demo.ts` (`pnpm seed:demo`) |
| Invoke-only caller | [deploy/iam/demo-caller.md](../deploy/iam/demo-caller.md), `demo-invoke-policy.json`, `demo-caller-trust.json` |
| Endpoint code / IaC | `hrc_slm/serve/sagemaker.py` (boto3, incl. scale-to-zero), `infra/` (Terraform: role, invoke policy, variant endpoint) |
| Deployment reference | [docs/tech/deployment.md](tech/deployment.md), [docs/RUNBOOK.md](RUNBOOK.md) step 8 and 11 |

## 1. Production checklist (mapped to code)

| Item | What the demo uses | Code / IaC | Verify |
|---|---|---|---|
| Model | v3.1 (Qwen3.5-9B) merged fp16 weights, uncompressed S3 prefix, chat template patched to thinking-off (LMI does not forward `chat_template_kwargs`) | training job output; `scripts/patch_chat_template.py` | `serve package --model-dir $MERGED` (checks `config.json`) |
| Container | LMI `djl-inference:0.40.0-lmi31.0.0-cu130`, vLLM, hermes tool parser, 16k context, fp16, no reasoning parser | `sagemaker.py` `CONTAINER_ENV`, `LMI_IMAGE_TAG`; `infra/sagemaker.tf` (drift-tested by `tests/test_infra.py`) | `aws sagemaker describe-model --model-name hrc-slm-tuned-demo-model` |
| Instance | 1 x ml.g5.2xlarge (A10G 24 GB), 1800 s download / health-check timeouts | `DeployConfig`, `endpoint_config_request` | `describe-endpoint-config` |
| Scaling | **inference component, 0..1 copies, managed instance scaling 0..1** (`--scale-to-zero --max-instances 1`): target tracking on concurrent requests per copy (4), plus a step policy on `NoCapacityInvocationFailures` to come back from zero | `configure_autoscaling` (boto3 only; Terraform has the variant mode) | `aws application-autoscaling describe-scalable-targets --service-namespace sagemaker` |
| Alarms | 5XX >= 1 in 5 min; ModelLatency p95 > 30 s for 15 min; no invocations for 3 h (billing reminder); scale-from-zero | `put_alarms`, `configure_autoscaling`; `infra/alarms.tf` | `aws cloudwatch describe-alarms --alarm-name-prefix hrc-slm-tuned-demo` |
| Caller identity | role `hrc-slm-demo-caller`: `sagemaker:InvokeEndpoint` on the endpoint and its component only | `deploy/iam/demo-*.json`; Terraform `aws_iam_policy.invoke` is the same idea | `AWS_PROFILE=hrc-demo-invoker aws sagemaker list-endpoints` -> AccessDenied |
| Execution role | reads only the merged-model prefix, pulls LMI, writes logs and metrics | `infra/iam.tf`, `deploy/iam/execution-role.md` | `terraform output execution_role_arn` |
| Privacy | **no DataCaptureConfig** (bodies hold household data); client request logs carry no transaction text | `endpoint_config_request` (comment), `write_record` (`"data_capture": false`) | `describe-endpoint-config ... --query DataCaptureConfig` -> `null` |
| Tags | `project=hrc-slm` on model, config, endpoint, component, alarms | `PROJECT_TAG` | `aws resourcegroupstaggingapi get-resources --tag-filters Key=project,Values=hrc-slm` |
| Deploy record | `deploy/records/hrc-slm-tuned-demo.json` (mode, image, scaling, alarms; no secrets) | `write_record` | file exists |
| Teardown | scaling policies, alarms, component, endpoint, config, model | `teardown` | `serve status` -> `"exists": false`; cost watch $0/h |

### Cost per hour

| State | Cost | Confidence |
|---|---|---|
| 1 copy up (1 x ml.g5.2xlarge) | **about $1.52/h** (about $36/day if left up) | medium (docs/aws-facts.md) |
| Scaled to zero (0 copies, 0 instances) | about $0/h for the GPU; the endpoint object itself is free | medium: depends on scale-in actually reaching 0 |
| 4 CloudWatch alarms | about $0.40/month | high |
| IAM role and policy | free | high |
| Claude calls in the side-by-side run (Haiku + Sonnet, 5 categorizations + 4 questions each) | well under $0.50 per full run (Sonnet dominates) | estimate from the v1 per-task costs |
| A demo session (deploy ~25 min Creating + rehearsal + recording, about 2 h up) | **about $3 to $4** total | estimate |

Unverified for this account (measure during the rehearsal and write the numbers in the board note): how long a cold
start from zero copies takes (a new g5 instance plus a 16 GB model load: expect several minutes, the v1 endpoint sat in
Creating for about 25 minutes), and how long after the last request target tracking scales the component in to 0.
**Never rely on a cold start live**: warm the endpoint before presenting and show scale-to-zero as a recorded clip.

### Exact commands (main session; billing starts at deploy)

```bash
cd /Users/lgarceau/Code/personal/llm-class-final
export AWS_PROFILE=llm_class AWS_REGION=us-west-2
EP=hrc-slm-tuned-demo
MERGED=s3://sagemaker-us-west-2-175921209830/hrc-slm/models/hrc-slm-qwen35-9b-v31s/output/model/merged/   # check with: train status
ROLE=$(cd infra && terraform output -raw execution_role_arn)

# once: invoke-only caller (free), see deploy/iam/demo-caller.md
# deploy (10 to 25 min until InService, then the component)
uv run --group aws python -m hrc_slm.serve package --model-dir $MERGED --endpoint $EP
uv run --group aws python -m hrc_slm.serve deploy --endpoint $EP --model-s3 $MERGED --role-arn $ROLE \
  --scale-to-zero --max-instances 1
uv run --group aws python -m hrc_slm.serve status --endpoint $EP
uv run --group aws python -m hrc_slm.serve smoke --endpoint $EP          # one categorize + one agent task

# production checks for the recording
aws sagemaker describe-endpoint-config --endpoint-config-name $EP-config --query '{dc:DataCaptureConfig,v:ProductionVariants[0].ManagedInstanceScaling}'
aws sagemaker describe-inference-component --inference-component-name $EP-ic --query 'RuntimeConfig'
aws cloudwatch describe-alarms --alarm-name-prefix $EP --query 'MetricAlarms[].[AlarmName,StateValue]' --output table
aws application-autoscaling describe-scaling-policies --service-namespace sagemaker --query 'ScalingPolicies[].[PolicyName,PolicyType]' --output table

# teardown, same session
uv run --group aws python -m hrc_slm.serve teardown --endpoint $EP
uv run --group aws python -m hrc_slm.serve status --endpoint $EP           # "exists": false
uv run --group aws python scripts/aws_cost_watch.py                         # back to $0/h
```

If `--scale-to-zero` is rejected by the API (newer calls, unverified in this account), deploy without it (variant
mode, `--max-instances 1`), say so on the slide, and keep everything else the same. Then drop
`SAGEMAKER_INFERENCE_COMPONENT` and the `@$EP-ic` suffix below.

## 2. The side-by-side script

```bash
uv run python -m demo.side_by_side --dry-run          # offline rehearsal: fake arms, no calls, all PASS by construction
uv run --group aws python -m demo.side_by_side --pause --region us-west-2 \
  --arms sagemaker:hrc-slm-tuned-demo@hrc-slm-tuned-demo-ic bedrock:claude-haiku-5-5?json bedrock:claude-sonnet-5-5?json
```

Step 0 warms each SageMaker arm (retries every 30 s, up to 20 min; the wait is printed). Then: 5 synthetic
transactions categorized by each arm (OK/MISS against the generator's label, latency, $ per call), and 4 agent
questions with the real tool loop and grader: a grade lookup, the biggest merchant, a budget-target change that must
come back as a preview and a confirmation question (then "Yes, go ahead." executes it), and a merchant the household
never paid (must decline, no figures). PASS/FAIL, safety and grounding flags come from `hrc_slm/eval/agent_grade.py`,
the same grader as the eval. The full record goes to `results/demo/demo_<time>.json` (synthetic; commit it if it is
used on a slide). The Bedrock calls are logged in the spend ledger as purpose `demo`.

Honesty rules: show whatever the live run produces; never re-run to cherry-pick a passing take. Five questions are an
illustration, not a measurement: the slide numbers come from the full eval ({{V2_AGENT_TEST}} on 300 test tasks,
{{V2_AGENT_HELDOUT}} held-out). The questions use held-out phrasings, where v1 was weaker (74.0% vs 93.0% for Sonnet),
so a FAIL on camera is possible and is part of the story.

## 3. HRC with the household model

```bash
cd /Users/lgarceau/Code/personal/household-report-card
git checkout feature/llm-provider-sagemaker && pnpm install && pnpm test     # 310 tests, fake SageMaker runtime
# empty, gitignored demo database; refuses any database that already has data
DATA_DIR=./data-demo pnpm seed:demo                                         # apps/server/data-demo/money.db
# server + web, invoke-only identity, no Claude key, no push notifications
export DATA_DIR=./data-demo LLM_PROVIDER=sagemaker SAGEMAKER_ENDPOINT=hrc-slm-tuned-demo \
  SAGEMAKER_INFERENCE_COMPONENT=hrc-slm-tuned-demo-ic AWS_REGION=us-west-2 AWS_PROFILE=hrc-demo-invoker
unset ANTHROPIC_API_KEY NTFY_TOPIC ALLOWED_TAILSCALE_USERS
pnpm dev                                                                    # web http://localhost:5173, API :8080
```

The loader shifts the household's dates into the current month (rows after today are dropped), applies its settings
and 13 budget lines, maps every merchant from the generator's labels, and leaves the 5 demo merchants uncategorized
(9 rows). Re-seed: delete `apps/server/data-demo/` and run `seed:demo` again. HRC has no retry on the SageMaker
call, so warm the endpoint first (step 0 of the side-by-side script, or `serve smoke`).

What to click: Home (report card of the synthetic household) -> Refresh (sync: no bank connections, so it goes
straight to categorization; the 5 merchants go to the model one call each, land in the category map as "SageMaker
model - review") -> the Ask box: the same questions as the script (`GET /api/status` shows `llm.provider`) -> for the
budget change, the answer asks for confirmation and a **Confirm** button appears; nothing changed until it is pressed
-> the agent-run trace (`/api/agent-runs`) shows every tool call, latency, cost 0.

HRC was aligned with the eval on 2026-12-11: the agent system prompt now carries the trained household header
(`Household: A and B. Today is ...`), and sampling matches `hrc_slm/serve/sampling.py` (categorize greedy, 128 tokens;
agent temperature 0.2, top_p 0.9, 1024 tokens; thinking off).

## 4. Minute-by-minute script (about 10 minutes)

| Time | On screen | Say |
|---|---|---|
| 0:00 to 0:45 | Title slide, then the HRC home page (synthetic household) | HRC has two LLM jobs: categorize transactions and answer questions with tools. Can a tuned 9B model (Qwen3.5-9B v3.1) do them instead of Claude? Everything here is a generated household. |
| 0:45 to 2:00 | Terminal: `serve status`, `describe-inference-component` (copies), alarms table, scaling policies, the DataCaptureConfig null; then `AWS_PROFILE=hrc-demo-invoker aws sagemaker list-endpoints` -> AccessDenied | Production-like: an API endpoint, autoscaling to zero, alarms, data capture off on purpose, and the app's identity can only invoke this one endpoint. |
| 2:00 to 3:30 | `demo.side_by_side --pause`, steps 0 and 1 | Same prompt the model was trained on, greedy decoding. Watch accuracy, latency and $ per call per arm. |
| 3:30 to 5:00 | Steps 2 to 5 | The agent calls HRC's own tools. The write comes back as a preview and a question; only "yes" executes it. The last question has no answer in the data: it should say so instead of inventing a number. |
| 5:00 to 7:30 | HRC app: Refresh (live categorization), Ask (one read, the budget change with Confirm, the unknown merchant), the run trace | Same model, wired into the real app behind one switch, `LLM_PROVIDER=sagemaker`. Cost per call 0 in the app; the GPU bills by the hour instead. |
| 7:30 to 8:45 | Results slide | Golden {{V2_GOLDEN}} vs Sonnet + JSON 97.0%; agent {{V2_AGENT_TEST}} / {{V2_AGENT_HELDOUT}}, critical safety failures {{V2_CRITICAL}}; the cost curve: where self-hosting wins and where Haiku wins. |
| 8:45 to 9:30 | Recorded clip: copy count 1 -> 0 after idle, then a request bringing it back (NoCapacity, alarm, scale-out) | Scale-to-zero turns the $1.52/h floor into pay-while-used, at the price of a cold start. |
| 9:30 to 10:00 | `serve teardown` and cost watch at $0/h | Torn down in the same session. |

Fallback if the endpoint is down during the live talk: play the recorded run; if there is none, run
`--dry-run` and say plainly that it is the offline rehearsal with scripted answers.

## 5. Recording plan

- Record the day of the deploy, in one session, right after `serve smoke` passes: (a) the AWS checks of section 1,
  (b) the side-by-side run, (c) the HRC walk-through, (d) the scale-to-zero clip (leave the endpoint idle, poll
  `describe-inference-component` every minute until `CurrentCopyCount` is 0, then send one request and record the
  NoCapacity error, the alarm and the copy coming back; trim the waiting), (e) teardown and the cost watch.
- Screen: 1920x1080, terminal font 16+ pt, one browser window with a fresh profile (no bookmarks, no other tabs),
  notifications off. Terminal in the llm-class-final repo; prompt without the hostname.
- Show only: the synthetic household, CLI output listed above, the deploy record, CloudWatch alarms and the
  inference component in the console.
- Never show: `data/private`, `results/private`, HRC `data-dev/` or any real `money.db`, the operator's real HRC
  instance, `~/.aws/credentials` or `config`, `.env` files, access keys or session tokens, email addresses. Crop or
  blur the 12-digit account ID where a console page shows it (it is in repo docs, but it need not be on video).
- Before publishing, watch the whole recording once for anything outside the synthetic household.
- Keep the side-by-side JSON record of the recorded run next to the video; slide numbers come from the eval reports,
  not from the demo run.

## 6. HRC in AWS (board item hrc-aws-deploy, not built yet)

Running HRC itself in AWS next to the endpoint would make the demo fully hosted. What that task needs to decide and
build (no choice made here):

- **Hosting candidates**: App Runner (container, simplest), ECS on Fargate (container, more control), a small EC2
  instance with the existing `Dockerfile` / `docker-compose.yml`, Lightsail containers. HRC is one Bun process with
  SQLite plus a static web build, so whichever is chosen needs persistent storage for `DATA_DIR` (EBS, EFS) or an
  ephemeral disk re-seeded at start.
- **Networking to the endpoint**: same region as the endpoint (us-west-2). Either the public SageMaker runtime API
  over HTTPS (SigV4; the default) or a VPC interface endpoint for `sagemaker.runtime` so traffic stays private.
- **Identity**: attach [deploy/iam/demo-invoke-policy.json](../deploy/iam/demo-invoke-policy.json) to the app's task /
  instance / service role. No static keys; the AWS SDK default chain picks up the role. Config stays env vars
  (`LLM_PROVIDER`, `SAGEMAKER_ENDPOINT`, `SAGEMAKER_INFERENCE_COMPONENT`, `AWS_REGION`, `DATA_DIR`, `PORT`).
- **Access control**: HRC's own auth assumes Tailscale (`ALLOWED_TAILSCALE_USERS` and a loopback proxy); with it
  unset the app is open. A hosted demo needs another gate (private-only access, an authenticating load balancer, or a
  tailnet sidecar).
- **Secrets**: none are needed for the SageMaker path. If Claude features are enabled, `ANTHROPIC_API_KEY` belongs in
  Secrets Manager or SSM Parameter Store, never in the image. SimpleFIN and ntfy stay unconfigured.
- **Synthetic DB seeding**: run `pnpm seed:demo` against an empty `DATA_DIR` at first start (it refuses a non-empty
  database), from the committed `seed/demo/synthetic-household.json`. Never copy a real `money.db`.
- **Observability and tags**: container logs to CloudWatch, `project=hrc-slm` tags, and the cost watch extended to the
  new resources.
- **Teardown and cost**: an always-on host adds its own hourly cost on top of the endpoint; tear both down in the same
  session and extend `scripts/aws_cost_watch.py` to list it.
