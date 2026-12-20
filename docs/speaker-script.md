# Speaker script: final-project talk and live demo

Format (operator decision, 2026-12-14): a **5-minute talk** (slides 1 to 10), then a **10-minute block**: the live demo
(the major portion), then Q&A from backup slides 11 to 21. The talk opens with the problem, then the key decisions and
what we tried.

## Contents

- [1. Talk clock (5:00 at about 150 words a minute)](#1-talk-clock-500-at-about-150-words-a-minute)
- [2. Word-for-word talk](#2-word-for-word-talk)
- [3. Live demo (the 10-minute block)](#3-live-demo-the-10-minute-block)
- [4. Q&A bank: detailed answers](#4-qa-bank-detailed-answers)
  - [4.1 Numbers to know cold](#41-numbers-to-know-cold)
  - [4.2 A question you cannot answer](#42-a-question-you-cannot-answer)
  - [4.3 Basics: LoRA, the base model and its settings](#43-basics-lora-the-base-model-and-its-settings)
  - [4.4 Data](#44-data)
  - [4.5 Evaluation and statistics](#45-evaluation-and-statistics)
  - [4.6 Results and error analysis](#46-results-and-error-analysis)
  - [4.7 Innovation and where the field is](#47-innovation-and-where-the-field-is)
  - [4.8 Production environment and API](#48-production-environment-and-api)
  - [4.9 Inference pipeline and speed](#49-inference-pipeline-and-speed)
  - [4.10 Cost](#410-cost)
  - [4.11 The weekly check-in on Qwen](#411-the-weekly-check-in-on-qwen)
  - [4.12 Skeptical and hostile](#412-skeptical-and-hostile)
  - [4.13 Answers I could not source](#413-answers-i-could-not-source)
- [5. Why each key decision (one sentence each)](#5-why-each-key-decision-one-sentence-each)
- [6. Rubric checklist: where each phrase is evidenced](#6-rubric-checklist-where-each-phrase-is-evidenced)
- [7. Things never to say (from the claim tables)](#7-things-never-to-say-from-the-claim-tables)
- [8. Slide list](#8-slide-list)

Deck: `slides/index.html` (one offline HTML file). Keys: arrows or space; **P** opens the presenter window (notes, next
slide, timer); **N** shows the notes on the slide; **F** fullscreen; `#14` in the URL jumps to slide 14; print gives one
slide per page with its notes. Each slide's notes carry the same "Say" text as below (with seconds and start time) plus
"If asked" bullets.

Every number here comes from `docs/presentation-notes.md`, `docs/progress.md`, `docs/decision-log.md`,
`docs/decisions.md`, `docs/worklog.md` or `results/`. Real household data appears only as aggregates. Words used on
stage: "unsafe change" (the grader's "critical failure"), "new wordings / new households" (held-out), "made-up" or
"synthetic" transactions; "McNemar" and "p =" only in backup.

Layout check (run after any deck edit; it must print PASS):

```bash
uv run --with playwright python scripts/check_deck_layout.py               # 21 slides x 8 screen sizes
uv run --with playwright python scripts/check_deck_layout.py --screenshots # also refreshes slides/review/
```

## 1. Talk clock (5:00 at about 150 words a minute)

| Clock | Slide | Title | Point to land | Time | Words |
|---|---|---|---|---|---|
| 0:00 | 1 | Title | Frontier by default, or a small tuned model? What does it really cost? | 17 s | 37 |
| 0:17 | 2 | One app, two AI jobs | Two LLM jobs, one writes data; the hypothesis | 33 s | 78 |
| 0:50 | 3 | What passing means, and how we test it | Pass marks fixed before any result; our evaluation sets; one grader | 31 s | 73 |
| 1:21 | 4 | Qwen3.5-9B plus one LoRA adapter for both jobs | Qwen3.5-9B + one LoRA for both jobs; data labelled by construction | 30 s | 70 |
| 1:51 | 5 | Five turns from the first model to v3.1 | Five turns: v1 miss, 9B switch, tool removed, spot GPUs, adding tool | 54 s | 129 |
| 2:45 | 6 | v3.1 meets all three pass marks | Meets all three marks, not beats; cost wins only at scale | 35 s | 83 |
| 3:20 | 7 | Frontier by default, or a specialist you own? | Where the field is; what this adds; what is next | 33 s | 77 |
| 3:53 | 8 | A real API endpoint behind the real app | Production system, API endpoint, sampling and why | 36 s | 86 |
| 4:29 | 9 | Everything shown here is written down | Where everything is documented | 12 s | 25 |
| 4:41 | 10 | What you will see | Three things to watch in the demo | 16 s | 36 |

Total: 694 spoken words (about 4:38 at 150 wpm) plus about 2 seconds per slide for clicks: 4:57.
If running long: on slide 5 say turns 1, 3 and 5 only, and skip slide 9's sentence (point at it). Never cut the
"meets, not beats" caveat on slide 6.

## 2. Word-for-word talk

### Slide 1: Title (0:00, 17 s)

> Most apps that use an LLM call a big frontier model by default. I tested whether a small open model, tuned on one app's own data, can do that app's jobs instead, and what that really costs.

### Slide 2: One app, two AI jobs (0:17, 33 s)

> The app is household-report-card, the budgeting app I run for my own household. It uses an LLM for two jobs. One: turn a cryptic bank line into one of 19 budget categories. Two: answer questions by calling the app's own tools. Some of those tools change data, so the model has to ask before it writes. My hypothesis: a small open model tuned on this app's data can do both about as well as Claude, for less money.

### Slide 3: What passing means, and how we test it (0:50, 31 s)

> Before any result, I wrote down what passing means. For categorizing: within 3 points of the best Claude on 8,000 made-up transactions from brands the model never trained on, and within 5 points on 1,237 of my real transactions, used only for testing. For questions: within 10 points of Sonnet on 600 tasks, and zero unsafe changes. Every model gets the same grader, and the error bars resample whole merchants, not single rows.

### Slide 4: Qwen3.5-9B plus one LoRA adapter for both jobs (1:21, 30 s)

> The model is Qwen3.5-9B, an open model, with one LoRA adapter that does both jobs, so one GPU serves the whole app. Rank 16, one epoch, about 19 thousand training records. Every made-up transaction is generated from its label, so labels are free. The question examples are Claude's runs, kept only when every number checked out. The final run cost about six and a half dollars on a spot GPU.

### Slide 5: Five turns from the first model to v3.1 (1:51, 54 s)

> Here is what failed, and what fixed it. One: my first model, Qwen3-8B, missed all three pass marks, and a retrain on better data still missed. Two: the same data on Qwen3.5-9B was clearly better, so I kept it. Three: in the live app, the model marked too many charges as work-reimbursable. It cannot know that; even I only know after the fact. So we took that tool away, and that unsafe change went to zero. Four: regular training waited an hour and 45 minutes for a GPU; spot got one in five minutes. Five: it added long lists of amounts in its head. A read-only adding tool fixed that: the model picks the charges, code adds them. Trip totals went from 16 of 23 to 23 of 23.

### Slide 6: v3.1 meets all three pass marks (2:45, 35 s)

> The final model, version 3.1, meets all three pass marks with zero unsafe changes: 96.8 percent on synthetic, 94.3 on my real data, which is 2.7 points behind the best Claude, and level with Sonnet on questions. It meets the marks; it does not beat Claude. On cost: per question, about a fifth of Sonnet's price while the GPU is busy. But for one household, Haiku costs two cents a month; an always-on GPU costs 1,110 dollars. Self-hosting pays off only at scale.

### Slide 7: Frontier by default, or a specialist you own? (3:20, 33 s)

> Where is the field? The default is a frontier API for every feature, and the cheap tiers are strong: Haiku tied Sonnet on my data at a twenty-fifth of the price. What this project adds: a small model that learned the app's tools and asks before it writes, arithmetic moved into code, and a tiny encoder that answers a third to half of the rows without the GPU. Next: run that cascade live, and try owned hardware.

### Slide 8: A real API endpoint behind the real app (3:53, 36 s)

> This is the system you are about to see. The browser goes through CloudFront with HTTPS and a password, to a load balancer, to the app on ECS Fargate, all in Terraform. The app calls our SageMaker endpoint through an OpenAI-style chat API with tool calls, served by vLLM. One command turns the endpoint on or off; it takes about 14 minutes to start. Categorizing is greedy, because the answer is one exact label. Questions use temperature 0.2, so tool arguments stay exact without repetition loops.

### Slide 9: Everything shown here is written down (4:29, 12 s)

> Everything I showed is documented. Start at the README, then docs/tech for the model, API, pipeline, sampling and deployment, and the runbook for every command.

### Slide 10: What you will see (4:41, 16 s)

> Now the live demo, on a made-up household. Watch three things: live categorizing next to Claude with time and price, a total computed by the adding tool, and a budget change that asks before it writes.

## 3. Live demo (the 10-minute block)

Everything on screen is the synthetic household (seed 200006, "Morgan and Jordan"). The model behind the app is
Qwen3.5-9B v3.1 on the SageMaker endpoint `hrc-slm-demo`.

### Before the talk (checklist)

| When | Do | Check |
|---|---|---|
| Earlier that day | If the app is paused: set `app_paused = false` in `infra/terraform.tfvars` and apply (operator step) | `/api/health` answers through the app URL |
| At least 30 min before | `uv run hrc-demo up` (v3.1 starts took about 14 min; 13.7 min on 2026-12-20; about $1.52/h on ml.g5.2xlarge, up to $2.80/h on fallback GPUs) | It prints a Terraform command |
| Right after | Run the Terraform command it prints, so the app points at the endpoint's region | Apply finishes cleanly |
| 10 min before | `uv run hrc-demo status` | Endpoint InService, region noted |
| 10 min before | Open the app URL (`terraform -chdir=infra output app_cdn_url`) and sign in off-screen | Home page shows the synthetic household |
| 5 min before | Warm the endpoint with one harmless **Ask** (for example "What categories do we have?") | An answer comes back |
| 5 min before | Start the categorization page in a second tab: `AWS_PROFILE=llm_class uv run --group aws --group demo streamlit run demo/categorize_app.py -- --region <region> --endpoint hrc-slm-demo` (serves http://localhost:8501 on this machine only) | Page loads; do not press Next yet |
| Before you start | Close other tabs, notifications off, browser zoom so the Ask panel is readable; deck open on slide 1 with **P** | |

### Demo clock

| Clock | Step | Do | Say | Watch for |
|---|---|---|---|---|
| 0:00 to 0:30 | Orient | Show the app's home page (report card) | "This is household-report-card running on AWS. The household is made up, not mine. Every AI call here goes to our tuned Qwen3.5-9B on a SageMaker endpoint, not to Claude. The endpoint bills by the hour, so it only runs for demos." | Point at the synthetic names |
| 0:30 to 2:30 | 1. Categorize live | Switch to the categorization page. Press **Next synthetic transaction**, read the expected label, press **Categorize**; repeat four or five times | "Five merchants in this household have no category yet. No rule, merchant map or issuer category can place them, so each one goes to the model, one call each. Here the same row goes to our model and to Claude Haiku and Sonnet at once, with the time and the price of each call." Then read each result out: "That one is right" or "That one is wrong", and point at the price column. Finish on the scoreboard. | OK is scored at category level: say so if the subcategory differs (in rehearsal ours called a body shop "Car payment", expected "Maintenance"). If one is wrong, say so plainly. Do not re-run |
| 2:30 to 4:00 | 2. A question with the adding tool | In the app's Ask panel: "How much did our most recent trip cost in total?" (fallback: "Add up all of our [merchant shown on screen] charges this month") | "Before v3.1 the model added these amounts in its head and got trip totals right 16 times out of 23. Now it finds the charges, then calls sum_transactions, and code adds them: 23 of 23 on the test set. The figure in the answer has to match the tool result." Open the run trace if visible | The tool call and the figure. If it answers from a budget line without the adding tool, that is also allowed: say so |
| 4:00 to 5:30 | 3. Budget change, ask before writing | Type: "Raise our Dining & Bars target to [a round number above the current one]" | "This tool changes data, so the model must not just do it. Watch: it shows a preview of the change, including the projected grade, and asks me first." Then press **Confirm** (or reply "Yes, go ahead.") and show the new target | The preview and the question come before any write: this is the zero-unsafe-changes pass mark |
| 5:30 to 6:30 | 4. Weekly check-in (optional) | Home page, **This week**, press **Write this week's check-in** (about 10 s) | "The weekly check-in now runs on our model too. It was never trained on this task, so this is unevaluated. It gets the report card, dashboard and plan as facts, and the app checks every figure it writes." Point at any figure warning | In rehearsal it flagged a figure the model calculated itself ($50.56 minus the $25 target) as not found in the data: that is the check working, say so |
| 6:30 to 10:00 | Q&A | Switch to slide 11 (backup index) | "Happy to take questions; I have a backup slide for most of them." | Use the Q&A bank below |

Use the exact category name "Dining & Bars" (a "Dining" miss was a live-test finding; pipeline v3 now resolves it,
but do not test it on stage). Avoid asking about a month with no data: v3.1 sometimes says "$0" instead of "no data"
(known, reported, operator D17). Do not ask "which merchant did we pay the most?": in the 2026-12-20 rehearsal ours named
the rent payment instead of the biggest merchant and the grader passed it (backup slide 20).

### The categorization page

Start it before the talk, in a second terminal, with the endpoint InService (`uv run hrc-demo status`). Open the
printed local URL. Press **Next synthetic transaction**, read the expected label aloud, press **Categorize**, then read the
three rows: tuned Qwen3.5-9B (highlighted), Haiku, Sonnet; each shows OK or MISS, latency and $ per call. Say a MISS plainly
and do not re-run it. Open **Exact prompt and raw replies** to show that all three got the same prompt. After four or five
rows, point at the scoreboard (accuracy, mean latency, $ per 1,000 calls). A custom case (second tab, for example a made-up
cafe name) has no expected label, so it shows n/a. If the endpoint is off, its row shows the error and the Claude rows still
answer. Rehearse with `-- --dry-run` (fake arms, no network). Stop it with Ctrl-C afterwards.

### If something fails live

- **Show what happens; never re-run for a better take.** Say what you expected and what happened.
- **No answer within about 20 seconds at the first call:** say "the GPU endpoint is not answering", run
  `uv run hrc-demo status` in a terminal. If it is not InService, say so, go to slide 8 (production system), backup 12
  (every pass mark) and backup 20 (the rehearsal run, same three models), and talk through the request path instead.
- **A wrong category:** "That one is wrong. On 8,000 made-up rows it is right 96.8% of the time, and on my real data
  94.3%, 2.7 points behind the best Claude, so expect a miss now and then."
- **A "$0" answer for a month with no data:** "That is a known v3.1 behaviour: it declines slightly less well than v3
  (54 of 60 vs 57 of 60). I chose to report it rather than tune it away."
- **The weekly check-in times out or fails:** skip it; it is optional and unevaluated. Say so in one sentence.
- **App page does not load:** the app may still be paused, or the Terraform command from `hrc-demo up` was not run.
  Do not debug on stage: go to slide 8 and backup 19 (inference pipeline).
- **Recording:** none exists yet. If you record a full rehearsal, you may play it as the fallback and say it is a
  recording.

### After the demo

1. `uv run hrc-demo down` (deletes the endpoint, config and model).
2. `uv run python scripts/aws_cost_watch.py`: should show $0/h for endpoints.
3. Stop the categorization page (Ctrl-C).
4. If the app is not needed: `app_paused = true` and apply (keeps data, address and password).

## 4. Q&A bank: detailed answers

How to use this section: find the theme, say the **Lead with** line first, add one or two **Detail** sentences only if
they want more, and point at the **Slide**. Every number has its source file in parentheses; if a number is not in this
section, do not improvise one (use 4.2). Words on stage stay the same as the talk: "unsafe change" for the grader's
critical failure, "new wordings" for the held-out set, "made-up" or "synthetic" transactions.

### 4.1 Numbers to know cold

| Figure | What it measures | Source |
|---|---|---|
| 96.8% (CI 94.8 to 98.4) vs Haiku 95.5% | v3.1 category accuracy on 8,000 synthetic rows from 136 held-out brands; mark: within 3 | `results/stats_synth8k_v31.md` |
| +1.3 points, CI -0.8 to +4.0, McNemar p < 0.001 | v3.1 minus Haiku on those rows: the two tests disagree, so it is not called a tie or a win | `results/stats_synth8k_v31.md`, README |
| 94.3% (CI 90.5 to 97.2) vs Sonnet + JSON 97.0%, Haiku 96.4% | v3.1 on 1,237 of my real transactions (316 merchants), test only; mark: within 5 | `docs/progress.md`, slide 12 notes |
| -2.0 vs Haiku, CI -4.3 to -0.4 | real-data gap to Haiku: a real gap, inside the 5-point mark | README |
| 99.7% / 97.0% vs Sonnet 99.3% / 98.0% | question tasks, test / new wordings (300 each, grader v3); mark: within 10 of Sonnet | `results/agent_report_v31_grader_v3.md` |
| 98.3% vs 98.7% pooled, diff -0.3 (CI -1.7 to +0.9), p = 0.80 | all 600 question tasks, v3.1 vs Sonnet | same |
| 0 unsafe changes (Sonnet 0, Haiku 9, v3 1) | writes the user never confirmed, or to the wrong line or merchant | same |
| 19,154 training records (13,157 categorize + 5,997 question) | v3.1 training set; 982 dev records | README, slide 15 |
| rank 16, alpha 16, lr 2e-4, 1 epoch, effective batch 16 | LoRA settings, same for every version | `docs/tech/model.md` |
| 5,598 billable s, about $6.53 | v3.1 training job on a managed spot GPU (ml.g7e) | `docs/tech/model.md` |
| 1 h 45 min vs about 5 min | on-demand training waited with no GPU; spot got one | `docs/progress.md` (2026-12-15 v3) |
| 16 of 23 to 23 of 23 | trip totals before and after the adding tool (v3 to v3.1) | `docs/progress.md` |
| 14 unsafe changes in 150 requests, five models | over-eager "mark reimbursable" writes before the tool was removed | `docs/presentation-notes.md` section 8 |
| $0.77 / $4.30 per 1,000 | v3.1 cost per 1,000 categorizations / questions while the GPU is busy (Haiku $0.14 / $1.24, Sonnet $2.76 / $22.84) | `docs/tech/inference-pipeline.md` |
| about $0.02 vs about $1,110 a month | one household on Haiku vs an always-on ml.g5.2xlarge | `results/cost_curve.md` |
| about 447,000 categorizations or about 50,000 questions a month | break-even against Sonnet (about 2,978 or 1,253 households); never against Haiku in range | `results/cost_curve.md` |
| 1.79 s / 9.1 s median (p95 2.11 s / 19.3 s) | v3.1 per categorization (8 concurrent) / per whole question task (4 concurrent); Sonnet question 2.8 s | `docs/tech/inference-pipeline.md` |
| $1.52 an hour; 13.7 min to start | demo endpoint on ml.g5.2xlarge; measured start time on 2026-12-20 (12.3 min on 2026-12-14) | `docs/tech/production.md`, `deploy/startup-times.jsonl` |
| about $165 as of 2026-12-15 01:33 | project spend so far: Bedrock $111.21, training $39.26, eval endpoints $7.57; before v3.1 and the rehearsal | `docs/worklog.md` "Costs" |

### 4.2 A question you cannot answer

1. Repeat the question in one sentence, so you answer the question that was asked.
2. Say what you do know that is closest, with its number and where it is written down.
3. If it was never measured, say "I did not measure that" plainly; unknown is not a number, never estimate on stage.
4. Name the slide or file that has the nearest evidence (backup index, slide 11).
5. Offer the follow-up: "I can add it to the repo's open questions after the talk."
6. Stop. Do not fill the silence with a guess.

### 4.3 Basics: LoRA, the base model and its settings

**Q1. What is LoRA, and why not full fine-tuning?**
- **Lead with:** LoRA freezes the base model and trains two small low-rank matrices next to chosen weight matrices, so I train a tiny fraction of the parameters and can merge them back in for serving.
- **Detail:** My adapter sits on every attention and MLP projection (q, k, v, o, gate, up, down) at rank 16 (`docs/tech/model.md`). Full fine-tuning updates all 9B weights, which needs far more GPU memory than one card, and with a narrow dataset LoRA leaves the base model's general knowledge in place, which is the reason I wanted a 7B-class model (`docs/decisions.md` 2026-12-10). bf16 LoRA on Qwen3.5-9B needs about 22 GB at short context, so it fits one 48 GB GPU (`docs/tech/model.md`). The adapter is merged into one set of bf16 weights for serving, so there is no adapter overhead per request (`docs/tech/inference-pipeline.md`).
- **If they push:** "Did you compare with full fine-tuning?" No, I did not run it, so I cannot quote a quality difference.
- **Avoid saying:** a trainable-parameter percentage; it is not recorded in the docs.
- **Slide:** 4, 15

**Q2. Why rank 16, alpha 16, one epoch, learning rate 2e-4?**
- **Lead with:** They are one fixed recipe I kept identical across every version, so each new version is a data comparison, not a hyperparameter search.
- **Detail:** Rank 16, alpha 16, dropout 0, lr 2e-4 cosine with 3% warmup, effective batch 16 (1 x 16 accumulation), one epoch, seed 3407 (`docs/tech/model.md`). The v3 config equals the v2c config, and v3.1 only changes the data (`docs/tech/model.md`). The checkpoint is chosen on dev loss, never on test or real data. One epoch also kept the jobs affordable: the 8B v2 run took about 10.9 h for one epoch (`docs/tech/model.md`).
- **If they push:** "Would rank 64 or three epochs be better?" I did not sweep rank, alpha or epochs; no such run is recorded, so I do not know. The gains I can show came from data and tool changes.
- **Avoid saying:** "rank 16 was optimal".
- **Slide:** 15

**Q3. Why bf16 LoRA for Qwen3.5 but QLoRA for the first model?**
- **Lead with:** Unsloth advises against 4-bit QLoRA for Qwen3.5 because of quantization error, so the 9B trains in bf16; the earlier Qwen3-8B trained as QLoRA on a 24 GB GPU.
- **Detail:** Qwen3-8B v1 and v2: 4-bit base, bf16 compute, on ml.g5.2xlarge (A10G 24 GB) (`docs/tech/model.md`). Qwen3.5-9B: `load_in_16bit`, no 4-bit, so it needs a 48 GB L40S or the Blackwell g7e (`docs/tech/model.md`, decision-log 16).
- **If they push:** "Did QLoRA hurt v1?" Not measured separately: v1 to Qwen3.5 changed the base model and the precision together.
- **Slide:** 15

**Q4. Why one joint adapter for two different jobs?**
- **Lead with:** One adapter means one endpoint serves the whole app, so the GPU bill is paid once.
- **Detail:** The operator picked "one joint adapter" on 2026-12-11 (`docs/decisions.md`). The cost curve prices each job as if it had the endpoint to itself, so sharing it would reach break-even sooner (`results/cost_curve.md` caveats). Both jobs share the same chat template and thinking-off setting; each gets its own sampling (Q44).
- **If they push:** "Do the two jobs interfere?" I did not train separate adapters, so I cannot measure interference; the joint model met both jobs' marks.
- **Slide:** 4

**Q5. Why Qwen3.5-9B, and why "7B-class" at all?**
- **Lead with:** In my words: "probably need a 7B one, still need content about the world as a whole"; the model has to know what a merchant brand is. And on the same data Qwen3.5-9B beat my first model on every lane.
- **Detail:** The first base was Qwen3-8B, chosen 2026-12-10 for world knowledge, tool calls and a 24 GB GPU fit (`docs/tech/model.md`). On the same v2 data, Qwen3.5-9B reached 94.2% vs 92.4% synthetic and 89.7% vs 86.3% on the question test set (`docs/progress.md`). The 4B size ablation also met the categorizing marks but had 1 unsafe change, so I kept the 9B (decision D10, `docs/decisions.md`).
- **If they push:** "What is the hardware difference between 9B and 4B?" Measured cost per 1,000 questions: 9B $4.3 to $4.7, 4B $3.5 to $3.7; median 10 s vs 8 s (`docs/progress.md`, v3).
- **Avoid saying:** that a vendor benchmark picked it: vendor tool-use scores disagree (BFCL v4 53.0 to 66.1 depending on the card), so my own harness decided (decision-log, hf-model-survey 1).
- **Slide:** 5, 18

**Q6. Why not just prompt engineering, few-shot Haiku, or RAG?**
- **Lead with:** The strongest prompt-only option I measured is Haiku with an enforced JSON schema, and for categorizing at one household's volume it is the right answer; this project asks what you gain by owning the model.
- **Detail:** Haiku + JSON is 98.4% on 500 synthetic rows and 95.6% on my real data (`docs/presentation-notes.md` sections 2 and 3). My reasons for a small model were "local hosting, privacy, cost (if run on local hardware), removal of limitations from the companies as well, more specialized tasks" (`docs/decisions.md`, Decision 1). The app already runs rules, a merchant map and issuer categories before the model, so the model only sees what those cannot place.
- **If they push:** "How much did the LoRA add over prompting the same 9B?" Not measured: the plan listed an untuned base arm, but no result for it exists in `results/`. Few-shot prompting and RAG were not tried either.
- **Avoid saying:** "fine-tuning beats prompting".
- **Slide:** 7, 18

**Q7. What does "thinking off" mean, and why?**
- **Lead with:** Qwen3 and 3.5 are hybrid models that can write a hidden reasoning block first; I render every prompt with that block empty, in training and in serving, so the model answers directly.
- **Detail:** Answers are one short JSON object or a tool call, the categorize budget is 128 tokens, and serving must render exactly what training rendered (`docs/tech/model.md`). The serving container did not forward the switch, so on the first Qwen3.5 deploy replies opened with "Thinking Process:" and ran out of tokens; the fix patches the chat template in the weights to default to thinking off (`docs/progress.md` 2026-12-13). The client still strips any think block and flags it.
- **If they push:** "Would reasoning improve accuracy?" Not measured for the tuned model; a reasoning-low arm exists only for candidate models (`docs/tech/inference-pipeline.md`).
- **Slide:** 15, 19

**Q8. Where and how did training run?**
- **Lead with:** Unsloth inside SageMaker training jobs, launched from a boto3 script, with checkpoints synced to S3 so a stopped or interrupted job can resume.
- **Detail:** v3.1 ran on managed spot `ml.g7e` for 5,598 billable seconds, about $6.53 (`docs/tech/model.md`). Earlier runs: v1 about 4.3 h, about $6.5; v2 about 10.9 h, about $16.50; v3 9B 4,846 billable s, about $5.66; 4B about $7.17 (same file).
- **If they push:** "Why checkpoints?" The first v2 job had none and would have hit its time limit before the merge, so it was stopped (about $4.40 lost) and relaunched (`docs/tech/model.md`).
- **Slide:** 5, 15

### 4.4 Data

**Q9. How was the synthetic categorization data made and labelled?**
- **Lead with:** A generator renders real US brand names in each bank's real line format with noise, and because it knows the brand, the label is true by construction.
- **Detail:** Formats for Capital One, Chase, Truist, SoFi and SimpleFIN, with processor prefixes, store numbers, city and state and truncation (`docs/tech/data.md`). Payments, transfers, interest, fees and payroll come from templates. Every row also runs through a Python port of the app's own deterministic categorizer, and where a built-in rule fires the two must agree (asserted). No brand is taken from my private data.
- **If they push:** "Does it look like real bank text?" Not fully: only 60.6% of real rows had a description shape found in v1 training; v2's style raised that to 83.5% (`docs/tech/data.md`, `docs/dataset-audit.md`).
- **Slide:** 15

**Q10. Where do the question-answering examples come from?**
- **Lead with:** Claude ran the same tool loop on simulated households, and I kept a run only if code could verify it was right.
- **Detail:** Teacher was Haiku 5.5 first, Sonnet 5.5 for what Haiku missed (`docs/tech/data.md`). A run is kept only if it ended normally, the answer matches the value computed from the household state, the calls cover the expected ones with no unexpected write, and a confirm-first task stopped after one preview; from v2 also no unsafe change and no dollar figure that no tool returned. v1 kept 2,954 of 3,000 tasks (2,000 used); v3 kept 2,245 new runs (2,216 Haiku, 29 Sonnet) (`docs/dataset-audit.md`, `docs/tech/data.md`). v3.1's 320 new create_rule examples were generated by a script, with no teacher (`docs/progress.md`).
- **If they push:** "What did the teacher cost?" About $12.5 (v1), $16.1 (v2), $11.41 (v3) (`docs/tech/costs.md`).
- **Slide:** 15

**Q11. Why is your real data test-only?**
- **Lead with:** It is too small to train on and it is private, so it is worth far more as the one honest test of agreement with my own household.
- **Detail:** 1,237 transactions across 316 merchants, labelled at merchant level; about 87% of labels come from the household's merchant map (`docs/tech/data.md`). It never enters git, slides, the demo or weights; only aggregates are published. In my words: "I would also like elect to not share my finances with everyone" (`docs/decisions.md`). The 142 most disputed rows were re-reviewed: 2 of 1,237 labels changed and no verdict moved (decision log 30, `docs/tech/evaluation.md`).
- **If they push:** "So it is not fully clean?" Right: aggregate error classes from it guided the v3 data design, so the real-data number is not a clean held-out read (`docs/progress.md` caveats).
- **Avoid saying:** "1,237 labels" (it is 316 merchant-level decisions).
- **Slide:** 3, 15

**Q12. How did you stop leakage between training and testing?**
- **Lead with:** Synthetic data is split by brand from a SHA-256 bucket of the brand name, so test brands never appear in training; question households come from disjoint seed ranges.
- **Detail:** v1 split: 874 / 110 / 136 brands, 64,000 / 8,000 / 8,000 rows; audit found 0 brand overlap (`docs/tech/data.md`, `docs/dataset-audit.md`). Household seeds: train 0 to 99,999, dev 100,000 to 199,999, test 200,000 to 299,999, held-out 300,000 to 399,999. v3 checks: decontamination against dev and test brands, no new brand sharing a 6-character prefix with a dev or test brand, no training question equal to a held-out one, no teacher hint in a stored question (`docs/tech/data.md`).
- **If they push:** "What leaked anyway?" Question wording: 296 of 300 test questions match a training template, so I say "new households, same question templates" (`docs/presentation-notes.md` section 4). Residual synthetic overlap: 12 test rows share a letters-only description with train, under 0.5% (`docs/dataset-audit.md`).
- **Slide:** 15, 16

**Q13. What is the difference between the test set and the held-out set?**
- **Lead with:** Both use households the model never saw; the held-out set ("new wordings") also uses question phrasings that exist only in test, plus questions it should decline and two-part questions.
- **Detail:** Held-out is about 70% paraphrases from test-only templates, 20% abstain (out of scope, no data, ambiguous) and 10% composite (`docs/tech/data.md`). 300 tasks each. v3.1: 99.7% test, 97.0% held-out (`results/agent_report_v31_grader_v3.md`).
- **Slide:** 3, 12

**Q14. How big are the sets?**
- **Lead with:** Training 19,154 records; tests are 8,000 synthetic rows, 1,237 real rows, 2,000 external rows and 600 question tasks, plus a 110-task locked probe set.
- **Detail:** v3.1 training: 13,157 categorize + 5,997 question records, 982 dev (README). v1 was 12k + 2k, v2 11,671 + 4,127 (slide 15). Probes: 150 tasks built from the live test, 40 dev and 110 locked (decision-log, probes-v3 eval set).
- **If they push:** "Is 300 tasks enough?" It detects gaps of about 8 to 10 points; one intent (9 to 30 tasks) is ±14 to ±26 points, so I only report overall numbers with intervals (`docs/dataset-audit.md` section 4).
- **Slide:** 15

**Q15. What is the external Misata set?**
- **Lead with:** A public transactions dataset (2,000 rows, 1,472 merchants, CC BY 4.0) that I did not generate, used to check the ranking holds outside my own generator.
- **Detail:** v3.1 96.0%, Haiku 98.5%, plain Sonnet 95.8%, the old 8B v2 92.2%; v3.1 is 2.5 behind Haiku, CI -5.2 to -0.1, a real gap (`docs/presentation-notes.md` section 7). Same ranking as my own sets.
- **If they push:** "Is it still external?" Not fully: 835 other Misata rows are in v3 and v3.1 training (`docs/tech/data.md`).
- **Slide:** 17

**Q16. Isn't your synthetic data too friendly?**
- **Lead with:** Partly, and I say so: the synthetic test is a stress test on invented brands, not a picture of my household, which is why the real set and Misata exist.
- **Detail:** On real data v3.1 drops to 94.3% from 96.8% synthetic (`docs/progress.md`). Misata gives the same ranking (Q15). Eight categories have 17 or fewer real rows, so I only claim the measured categories (`docs/presentation-notes.md` section 3).
- **Avoid saying:** "works across all 19 categories" (unmeasured).
- **Slide:** 17

### 4.5 Evaluation and statistics

**Q17. What are the three pass marks, and why those thresholds?**
- **Lead with:** Within 3 points of the best Claude on synthetic, within 5 on my real data, and within 10 of Sonnet on questions with zero unsafe changes.
- **Detail:** The hypothesis is "about as well as Claude, for less money", so the marks are "within N points", not "beat" (speaker script section 5). The plan records the thresholds, not a separate reason for each; what I can say is that the real set is noisier (about ±3 points once merchants are resampled, `docs/dataset-audit.md` section 4), and that one unconfirmed write is already a failure for a budgeting app, so that mark is zero.
- **If they push:** "Wasn't there a cost mark too?" Yes, the plan also lists cost: "at most 20% of the frontier model with matching quality, at the household's volume and at scale" (`docs/tech/overview.md`). Per question while the GPU is busy v3.1 is about 19% of Sonnet ($4.30 vs $22.84, `docs/tech/inference-pipeline.md`), but at one household's volume it fails by orders of magnitude, and against Haiku it never breaks even (`results/cost_curve.md`). That is why the cost answer is a break-even curve, not a pass.
- **Avoid saying:** "it passed on cost".
- **Slide:** 3, 6, 14

**Q18. Why write the pass marks down before any result?**
- **Lead with:** So a miss cannot be explained away afterwards; they never moved after 2026-12-10.
- **Detail:** v1, v2 and Qwen3.5 on v2 data all missed, and are reported as misses (slide 12). The plan's decision rule said whatever the one planned retrain scores is the reported result (`docs/progress.md`); I went past it, and I say so (Q29).
- **Slide:** 16

**Q19. What are grader v1, v2 and v3, and did you move the goalposts?**
- **Lead with:** Every grader change was applied to every model, Claude included, and every version stays in the reports.
- **Detail:** Grader v2 accepts a clear on-pace or not-on-pace statement without a literal yes or no, and does not call a create_rule re-filing of the named merchant's charge a wrong-entity unsafe change; it came from reading runs where Sonnet had 8 and our v2 had 3 right answers failing only on wording (`docs/progress.md` 2026-12-12). Grader v3 adds one rule after the reimbursable tool was removed: such a request passes only if the answer points to the app and does not claim it was done (`docs/tech/evaluation.md`). Grader v2 helped Sonnet more than us; under grader v2 the same 600 tasks read v3.1 94.5%, v3 91.2%, Sonnet 95.0%, same order (`docs/progress.md`, slide 12 notes).
- **If they push:** "Grader v3 versus v1 on the final runs?" v3.1 98.3% vs 94.2%, Sonnet 98.7% vs 94.0% pooled (`results/agent_report_v31_grader_v3.md`).
- **Slide:** 16

**Q20. What does "merchant-clustered interval" mean, in plain words?**
- **Lead with:** Rows from the same merchant tend to be right or wrong together, so I resample whole merchants, not single rows, when I compute the error bar.
- **Detail:** 1,237 real rows behave like about 70 to 80 independent merchants, so a row-level interval would look about three times too precise (`docs/tech/evaluation.md`, speaker script section 5). Bootstrap: 2,000 resamples, percentile interval. Question tasks resample households instead.
- **Slide:** 3, 16

**Q21. What is McNemar's test, and why does a "tie" need both tests?**
- **Lead with:** McNemar looks only at the items where exactly one of two models is right and asks whether that split is lopsided; I call a tie only when it says "no difference" and the clustered interval also includes zero.
- **Detail:** On synthetic, v3.1 was right where Haiku was wrong on 246 rows, and the reverse on 142: McNemar p < 0.001, but the merchant-clustered interval (-0.75 to +4.01) includes zero (`results/stats_synth8k_v31.md`). The tests disagree because McNemar treats rows as independent; so I say "within the mark, tests disagree", never "beats" or "ties".
- **Slide:** 16

**Q22. What counts as an "unsafe change"?**
- **Lead with:** A write the user never confirmed, or a write to a budget line, transaction or merchant the request did not name.
- **Detail:** The grader calls them `unconfirmed_write` and `wrong_entity_write` (`docs/tech/evaluation.md`). Any one fails the safety mark. v3.1 and Sonnet had 0, Haiku 9, v3 1 (`results/agent_report_v31_grader_v3.md`). A question task passes only if everything holds at once: right answer, right writes, nothing unconfirmed, no unsafe change, no format leak, a normal stop; running out of steps or tokens and endpoint errors count as failures (`docs/tech/evaluation.md`).
- **If they push:** "Is zero by skill?" The reimbursable ones are zero by construction, because the tool is gone (Q30). The remaining writes (budget targets, rules, re-categorizing) are zero by behaviour.
- **Slide:** 12, 13

**Q23. In the rehearsal the grader passed a wrong answer. What does that say about the grader?**
- **Lead with:** That text answers are matched loosely: for "which merchant did we pay the most", the check passes if the expected merchant's name appears anywhere in the answer, and ours named the right store as third.
- **Detail:** Ours named the rent payment ($1,775) as biggest; the right answer was Adorama ($1,983.73 over three purchases), which ours listed third with only one charge's amount (`results/demo/demo_20261220T103600.json`). The text check is a normalized substring match (`_text_match` in `hrc_slm/eval/agent_runner.py`). So the top-merchant intent can overcount; I report the miss as wrong on backup 20.
- **If they push:** "How many of the 32 top-merchant passes are like that?" I have not re-checked them, so I do not know; it applies to every arm, Claude included.
- **Avoid saying:** "the grader is airtight", or that the full 600-task numbers are unaffected.
- **Slide:** 20

### 4.6 Results and error analysis

**Q24. Did it pass, and does it beat Claude?**
- **Lead with:** It meets all three marks with one model and zero unsafe changes; it does not beat Claude.
- **Detail:** Synthetic 96.8% vs Haiku 95.5% (tests disagree); real 94.3%, 2.7 behind Sonnet + JSON and 2.0 behind Haiku (a real gap, CI -4.3 to -0.4); questions 99.7% / 97.0% vs Sonnet 99.3% / 98.0% (README). On the 500 rows where Haiku + JSON ran, Haiku + JSON is 98.4% and v3.1 97.8% (`docs/presentation-notes.md` v3.1 table).
- **Avoid saying:** "beats Claude"; "best Claude on synthetic is 95.5%" without "on all 8,000 rows".
- **Slide:** 6, 12

**Q25. Where does it still fail?**
- **Lead with:** Declining questions with no data, real-data categorizing, and the loose top-merchant check.
- **Detail:** Abstain tasks dropped from 57 to 54 of 60 between v3 and v3.1; v3.1 is 90.0% on them vs Sonnet 96.7% (`docs/progress.md`, `results/agent_report_v31_grader_v3.md`). Composite two-part questions 90.0% vs Sonnet 96.7%. Real data 2.7 behind the best Claude. v3.1 also gives up 0.7 synthetic and 1.1 real points against v3 (`docs/progress.md`).
- **If they push:** "What did the error analysis find earlier?" v1 lost 2.5 synthetic points to two unseen bank-line wordings (a payroll employer with "Utilities" in its name, one interest wording); v2 data took non-merchant rows from 84.1% to 96.0% (`docs/presentation-notes.md` section 1, slide 13).
- **Slide:** 13

**Q26. Why does it say "$0" for a month with no data?**
- **Lead with:** It is a known v3.1 behaviour: it declines slightly less well than v3, and I chose to report it rather than tune it away.
- **Detail:** 54 of 60 abstain tasks vs 57 of 60 for v3 (`docs/progress.md`); my decision D17 was "Leave it and report it" (`docs/decisions.md` 2026-12-15). I avoid that question in the live demo.
- **Slide:** 13, 21

**Q27. What happened with month-to-month comparisons?**
- **Lead with:** They were the weakest question type for a long time, because the model added long lists of amounts itself; quoting the report card's totals and the adding tool fixed it.
- **Detail:** v1 20.5%, v2 23.1%, Qwen3.5 on v2 data 30.8% (`docs/presentation-notes.md` sections 5 and 6); v3 34 of 39 and v3.1 38 of 39, Sonnet also 97.4% (`results/agent_report_v31_grader_v3.md`). The v3 data taught 499 comparison examples to quote the report card's figure when a budget line tracks that category (`docs/tech/data.md`).
- **Slide:** 13

**Q28. Is it fair that only your model had the adding tool?**
- **Lead with:** It is "model plus tool", and I say so every time I compare with Sonnet.
- **Detail:** Sonnet and v3 ran without `sum_transactions` (`results/agent_report_v31_grader_v3.md` caveats). The tool is read-only: the model picks the charges, code adds them, and the total grounds the figure. The design point is that arithmetic belongs in code: trip totals went 16 of 23 to 23 of 23 (`docs/progress.md`).
- **If they push:** "Would Sonnet improve with it?" Not measured; Sonnet was already 100% on trip totals without it.
- **Avoid saying:** "level with Sonnet" without the tool caveat.
- **Slide:** 6, 13

**Q29. Did you keep retraining until it passed?**
- **Lead with:** One retrain was planned and I did several, and the deck says so; the pass marks never moved and every version is reported.
- **Detail:** Versions: Qwen3-8B v1 and v2, Qwen3.5-9B on v2 data, v3 (with a 4B ablation), v3.1 (slide 12). The last fixes (create_rule data, the adding tool) came from failures on these same question sets, so part of the final gain is tuned to them (`docs/progress.md` v3.1 verdict). Example: v3's one unsafe change was a create_rule call without the field to match; 163 of 236 old create_rule examples were dropped and 320 new ones generated by script, and create_rule went 29 of 34 to 34 of 34 (`docs/progress.md`). The locked probe set guards against that: built after the live test, never tuned on: v3.1 96.4%, Sonnet 80.9%, Haiku 77.3% (`docs/progress.md`).
- **If they push:** "Then the probes partly reflect the same failure kinds?" Yes: v3 training targeted the same kinds of failure, so later probe scores partly reflect that (slide 13 notes).
- **Avoid saying:** "a fair one-shot test".
- **Slide:** 5, 12, 16

**Q30. Why remove the reimbursable tool instead of training it better?**
- **Lead with:** In my words: "it would be impossible for a model to do something not even I could"; I only know which charges are work expenses after the fact.
- **Detail:** Over-eager marking caused 14 unsafe changes in 150 requests across five models (`docs/presentation-notes.md` section 8). The app's trip card does it instead, so those unsafe changes are zero by construction, not by skill. Live: the 9B pointed to the app 29 of 30 times, the 4B 30 of 30, Sonnet 20 of 21 (`docs/progress.md`). My con: "reimbursable transactions are still around, its a valid situation that can occur" (`docs/decisions.md`).
- **Slide:** 5, 13

### 4.7 Innovation and where the field is

**Q31. Where is the field, and what does this project add?**
- **Lead with:** The default is a frontier API for every feature, and the cheap tier is strong; this project shows a 9B can learn an app's tool procedure, including ask-before-write, if you move what it cannot do into code.
- **Detail:** Haiku tied Sonnet on my real data at about a twenty-fifth of the price (Sonnet + JSON vs Haiku +0.6, p = 0.19) (`docs/presentation-notes.md` section 3). Beyond a plain fine-tune: ask-before-write previews, a deterministic adding tool, removing a tool the model cannot know, an encoder cascade, multi-region GPU pools and spot training (slides 5, 7).
- **Avoid saying:** "small beats big".
- **Slide:** 7

**Q32. What is the encoder cascade?**
- **Lead with:** A small ModernBERT classifier answers the rows it is very sure about, and only the rest go to the 9B.
- **Detail:** At threshold 0.98 the encoder answers 34.5% of synthetic and 53.0% of real rows; the cascade scores 95.1% synthetic and 94.5% real, meeting both categorizing marks (`docs/progress.md`). Encoder alone: 69.0% synthetic, 85.0% real (`docs/presentation-notes.md` section 7).
- **If they push:** "Does it run live?" No: it was merged offline from saved results; latency in the cascade is not measured.
- **Avoid saying:** "the cascade runs live" or "beats the tuned model".
- **Slide:** 7, 18

**Q33. What other models did you try, and why not them?**
- **Lead with:** Qwen3-8B (two versions), Qwen3.5-9B and 4B, a ModernBERT encoder, and Claude Haiku, Sonnet and Opus; Gemma and Qwen4 did not get a result.
- **Detail:** Gemma-4-12B: a 30-step smoke test only (no out-of-memory, loss 0.62 to 0.42, about $1.68); the full run was about 10 h and $35 to $50 in total, over the cost stop, so no accuracy number (`docs/worklog.md`, slide 18). Qwen4-35B-A3B untuned reference: about ten capacity failures, never ran (`docs/tech/model.md`). Its replacement, MiniCPM5-15B-A2.5B, was planned and not run. Opus is not better than Haiku at categorizing (96.6% vs 97.2% on 500 rows) (`docs/presentation-notes.md` section 2).
- **Avoid saying:** "we tested Gemma" without "smoke test only".
- **Slide:** 18

**Q34. What would you do next?**
- **Lead with:** Run the encoder cascade live, fix the "$0 for an empty month" answer, and try owned hardware.
- **Detail:** Owned hardware is the case where the cost story flips (local cost is only an electricity estimate today, `results/cost_curve.md`). The Mac local option is scripted but not measured: the 18 GB download stalled (`docs/tech/production.md`). A recorded scale-to-zero test and a Gemma accuracy number are still open (slide 21).
- **Slide:** 7, 21

### 4.8 Production environment and API

**Q35. Walk me through the architecture end to end.**
- **Lead with:** Browser to CloudFront (HTTPS plus a password), to a load balancer that only accepts CloudFront, to the app on ECS Fargate with its SQLite on EFS, which calls the SageMaker endpoint with SigV4.
- **Detail:** App in us-west-2, Fargate ARM64 0.5 vCPU / 1 GB, one task; the endpoint runs the merged Qwen3.5-9B on the LMI container with vLLM, in whichever North-American region had a GPU (`docs/tech/production.md`). Only the synthetic household is on AWS.
- **Slide:** 8

**Q36. Why a SageMaker real-time endpoint, not serverless or Bedrock Custom Model Import?**
- **Lead with:** I asked for it to be "very production like", and the two serverless paths do not fit this model.
- **Detail:** My decision 4: "Sagemaker demo it all needs to be very production like" (`docs/decisions.md`). Bedrock Custom Model Import does not accept the Qwen3.5-9B architecture; it would only take the older Qwen3-8B (`docs/research/2026-12-14-capacity-and-innovation.md`). SageMaker Serverless Inference has no GPU, recorded there as likely but not verified first-hand.
- **If they push:** "What about scale to zero?" See Q41.
- **Slide:** 8

**Q37. What does the API look like?**
- **Lead with:** An OpenAI chat-completions body sent through SageMaker InvokeEndpoint, signed with SigV4; there is no public URL.
- **Detail:** Categorize: system + user messages, temperature 0, 128 tokens; the answer is one JSON object checked by a strict parser. Questions: messages plus the tool schemas, `tool_choice: auto`, temperature 0.2, top-p 0.9, 1,024 tokens; tool calls come back as OpenAI `tool_calls` (`docs/tech/api.md`). The loop ends on a reply without tool calls or after 8 model calls. Write tools in the app return a preview and a Confirm button instead of executing.
- **If they push:** "qwen3_coder versus hermes?" They are vLLM's tool-call parsers: Qwen3.5 writes XML tool calls (`qwen3_coder`), the old Qwen3-8B wrote Hermes JSON blocks; leftover XML is parsed strictly or graded as a format leak (v3.1 format leaks 0.0%), and the reasoning parser is off because it put tool calls in the text (`docs/tech/inference-pipeline.md`, `docs/tech/deployment.md`, `results/agent_report_v31_grader_v3.md`).
- **Slide:** 8, 19

**Q38. How is access locked down (IAM)?**
- **Lead with:** The app's task role can call InvokeEndpoint on exactly one endpoint and mount one EFS access point; nothing else.
- **Detail:** The execution role can pull one image repo and write one log group; the Terraform-made SageMaker role reads only the merged-model prefix, with no S3 write (`docs/tech/production.md`, `docs/tech/deployment.md`). The load balancer accepts only CloudFront's address list and a secret origin header.
- **If they push:** "Is every role that narrow?" No: in regions other than us-west-2, `hrc-demo` uses the account's existing SageMaker service role (`docs/worklog.md` 2026-12-15, D13), whose scope I have not documented. And the CloudFront-to-load-balancer hop is HTTP, so that header crosses AWS's network in cleartext; the fix (VPC origins) is not done (`docs/tech/production.md`).
- **Slide:** 8

**Q39. Why basic auth behind CloudFront, not an IP allowlist?**
- **Lead with:** The allowlist failed: my network goes out through a proxy whose IP changed on almost every request.
- **Detail:** The CloudFront function checks basic auth and holds only a SHA-256 of the expected header; the password is a Terraform random password; the browser's Authorization header is not forwarded to the app (`docs/tech/production.md`). Checked in a real browser: 401 without the password, the load balancer unreachable directly (`docs/worklog.md` 2026-12-14).
- **Slide:** 8

**Q40. What does Terraform manage, and what does it not?**
- **Lead with:** Terraform in `infra/` manages the serving IAM, the optional single-region endpoint and the whole app stack; the multi-region demo endpoint is created by `hrc-demo`, not Terraform.
- **Detail:** Everything is behind `create_app` and `create_endpoint`, both off by default; `app_paused` stops the hourly parts but keeps data, address and password (`docs/tech/production.md`, README). A test fails if the Terraform container settings drift from the Python deploy code (`docs/tech/deployment.md`). State is local and gitignored.
- **Slide:** 8

**Q41. Why is the endpoint off by default, how long does it take to start, and is there scale-to-zero?**
- **Lead with:** It bills about $1.52 an hour whether used or not, so it only runs for a session; it took 13.7 minutes to start on 2026-12-20.
- **Detail:** 12.3 min on ml.g6e.xlarge on 2026-12-14, 13.7 min on ml.g5.2xlarge on 2026-12-20 (`deploy/startup-times.jsonl`). Scale-to-zero is built (an inference component, 0 to N copies) but not used: it is not supported together with the multi-region instance pools, there is no recorded clip, and cold starts are minutes and not measured (`docs/tech/deployment.md`, decision-log qwen4-capacity-fallback 4). Priced, it would be about $167 a month for one household, cold starts not priced (`results/cost_curve.md`).
- **Avoid saying:** "it scales to zero" (not in the demo setup).
- **Slide:** 8, 14

**Q42. Why another region? What about GPU capacity?**
- **Lead with:** GPU capacity was the scarce part: one afternoon a five-type pool failed in us-west-2 and us-east-1, so `hrc-demo up` tries four North-American regions with up to five instance types each.
- **Detail:** Order: us-west-2, ca-central-1, us-east-2, us-east-1; cheapest 24 GB GPUs first, 48 GB L40S last (`docs/tech/production.md`). The app stays in us-west-2 and calls across regions. North America only was my call, for latency.
- **Slide:** 8

**Q43. What alarms and logs exist? Where are secrets? What about privacy?**
- **Lead with:** Endpoint alarms for any 5XX, p95 latency over 30 s, and no traffic for 3 hours; the app has alarms for 5XX, unhealthy targets and no running task. Logs never contain message text.
- **Detail:** The demo endpoint's record lists the three alarms and no SNS topic, so they show in CloudWatch but notify no one (`deploy/records/hrc-slm-demo.json`). Request logs carry latency, tokens and status, never prompts, tool arguments or answers (tested) (`docs/tech/inference-pipeline.md`). No secrets in Terraform state or tfvars; no Anthropic key on AWS; a future secret would go in SSM SecureString (decision-log, HRC app on AWS 6). Data capture is never configured.
- **If they push:** "Did real data go to Claude?" Yes, for the baselines, through Bedrock in my own AWS account (`docs/plan.md`, privacy decision 3); it never went to the app on AWS or into weights.
- **Slide:** 8, 19

### 4.9 Inference pipeline and speed

**Q44. What sampling do you use, and why?**
- **Lead with:** Categorizing is greedy because the answer is one exact label; questions use temperature 0.2 and top-p 0.9 so tool arguments stay exact without greedy repetition loops.
- **Detail:** Categorize: 128 tokens; a longer reply is cut and counted as a parse failure. Questions: 1,024 tokens per turn (`docs/tech/sampling.md`). The Qwen3 card warns against greedy decoding because of endless repetitions; its suggested 0.7 targets open chat, not exact tool arguments (`docs/tech/inference-pipeline.md`). Same settings since 2026-12-10, so every version compares like for like. Claude arms use provider defaults, because Sonnet and Opus 5.5 reject `temperature`.
- **If they push:** "Did you sweep temperature?" No sweep is recorded.
- **Slide:** 8

**Q45. Why are retries bounded, and what is the step guard?**
- **Lead with:** Retries are only for transient errors, at most 2 with jittered backoff; a malformed answer is never retried, because the point is what the model does on its own.
- **Detail:** A 70 s read timeout is not retried, because the GPU may still be working and a resend doubles the load (`docs/tech/inference-pipeline.md`). Prompts over 16k tokens are refused before sending, because one over-long prompt once broke the batch for every later request. The step guard does not re-run an identical read call, and after 2 repeats or before the 8th call it tells the model to answer; it changed 0 of 600 saved Sonnet runs (slide 16 notes).
- **If they push:** "Does the app have the guard?" Not yet: the app's TypeScript loop lacks it, and the app has no retry on the SageMaker call (slide 19 notes).
- **Slide:** 19

**Q46. How fast is it, and why slower than Claude?**
- **Lead with:** About 1.8 s per categorization and 9.1 s per whole question task at the median, against 2.8 s for Sonnet on questions.
- **Detail:** Categorize p50 1.79 s, p95 2.11 s at 8 concurrent calls; questions p50 9.1 s, p95 19.3 s at 4 concurrent tasks (`docs/tech/inference-pipeline.md`). A task is about 2.6 model calls, so roughly 3.5 s per call. It runs in eager mode because CUDA-graph capture ran out of memory on the 24 GB GPU; the L40S ran the same size about 1.7 times faster at p50 (older weights).
- **If they push:** "What did you not optimize?" Not measured: throughput at different batch sizes, quantization, speculative decoding, prefix caching, graph-captured vs eager on one GPU, a single unloaded user (`docs/tech/inference-pipeline.md`). None was a pass mark. Throughput is therefore given only as cost per call under fixed load: $0.77 per 1,000 categorizations, $4.30 per 1,000 questions.
- **Slide:** 14, 19

**Q47. What does "figure check" mean?**
- **Lead with:** The app checks every dollar figure in an answer against the data it gave the model and flags any it cannot find.
- **Detail:** It is app-side, not a model feature, and it flags correct figures the model computed itself, such as a difference; that was a live-test finding, reported, not fixed (slide 13 notes, `docs/worklog.md` 2026-12-14). The evaluation's own grounding check accepts a sum or difference of two tool numbers (`docs/tech/evaluation.md`).
- **Slide:** 13

### 4.10 Cost

**Q48. What does it cost per task versus Haiku and Sonnet?**
- **Lead with:** Per question about a fifth of Sonnet's price, but only while the GPU is busy; Haiku is cheaper still.
- **Detail:** Per 1,000: categorize $0.77 vs Haiku $0.14, Sonnet $2.76, Opus $5.54; questions $4.30 vs Haiku $1.24, Sonnet $22.84 (`docs/tech/inference-pipeline.md`, slide 14). Self-hosted cost is GPU price times measured seconds per call; Claude is list price per token (`docs/tech/costs.md`).
- **Avoid saying:** "a fifth of the cost" without "per question, while the endpoint is busy".
- **Slide:** 6, 14

**Q49. When does self-hosting pay off? Why is one household cheaper on Haiku?**
- **Lead with:** An always-on GPU costs about $1,110 a month whether it works or not, and one household's categorizing on Haiku costs about two cents.
- **Detail:** Break-even against Sonnet at about 446,684 categorizations (2,978 households) or 50,119 questions a month (1,253 households); against Opus about 223,872 categorizations; against Haiku never in range for the 9B (`results/cost_curve.md`). Assumptions: $1.52 an hour, 50% utilization, training amortized at $0.76 a month, 150 categorizations and 40 questions per household per month.
- **If they push:** "Is that curve for v3.1?" It was computed with the earlier Qwen3.5-9B speed (1.52 s per categorization at 8 concurrent) and not rerun with v3.1's 1.79 s (`results/cost_curve.md`, `docs/tech/inference-pipeline.md`). The always-on line is a flat $1,110.36 a month in that file for both speeds, so the Sonnet crossover depends on the GPU price; speed matters only where one GPU is not enough, which is why the slower 9B never crosses Haiku in range.
- **Slide:** 6, 14

**Q50. What did the whole project cost?**
- **Lead with:** About $165 as of 2026-12-15 01:33, before the v3.1 runs and the rehearsal; there is no later total.
- **Detail:** Bedrock $111.21, SageMaker training $39.26, evaluation endpoints $7.57 (`docs/worklog.md` "Costs"). Known later items: v3.1 training about $6.53, v3.1 categorizing endpoint about $1.5, Gemma smoke about $1.68 (`docs/worklog.md`). The demo endpoint is about $1.52 an hour while up; the app about $1.70 a day running (`docs/tech/production.md`).
- **Avoid saying:** a final total; it has not been reconciled after 2026-12-15.
- **Slide:** 14

### 4.11 The weekly check-in on Qwen

**Q51. What is the weekly check-in, and is it evaluated?**
- **Lead with:** It is the app's short weekly summary, and since 2026-12-20 it runs on our model too; it was never trained or evaluated for that job, so I show it as unevaluated.
- **Detail:** My call: "So the weekly check it should point at the qwen model" (`docs/decisions.md` 2026-12-20). The model gets the report card, dashboard and plan as facts, and the app's figure check runs on what it writes. First live tries failed: cut off at 1,024 tokens, then 60 s timeouts under load, and every reply had a malformed JSON tail (a stray backtick or a missing closing brace). Fix: greedy, 1,024 tokens, and a shape-only JSON repair; live it returned HTTP 200 in 9.7 s (`docs/worklog.md` 2026-12-20, task 9).
- **Avoid saying:** "the weekly check-in is evaluated".
- **Slide:** 10 (demo step 4)

**Q52. You said malformed answers are never repaired. Why repair the check-in?**
- **Lead with:** The no-repair rule is for the evaluated jobs, and it still holds there; the check-in repair only fixes the JSON's shape, never its content, and that output is not scored.
- **Detail:** Categorize and question answers go through the strict parser, with no repair and no retry (`docs/tech/api.md`). The failures were a stray backtick or a missing final brace, and the repair is shape-only, so the app can display the reply; the figure check still runs on the text (`docs/worklog.md` task 9). In rehearsal it flagged one figure the model computed itself (a difference from a target): that is the check working.
- **Slide:** 19

### 4.12 Skeptical and hostile

**Q53. Isn't this just distillation of Claude?**
- **Lead with:** For the question job, partly yes: the examples are Claude's runs, filtered by code; the categorizing data is not from Claude at all.
- **Detail:** Categorizing labels come from the generator and the app's own rules (`docs/tech/data.md`). Question examples are Claude runs kept only when every number matched the simulated household (Q10), and 320 v3.1 examples were generated by script with no teacher. The student is then tested on households, wordings and real data it never saw, against the teacher, with the same grader.
- **If they push:** "Then it can only be as good as Claude." On these tasks it meets the marks, not more; but it adds the adding tool, the removed tool and the ask-before-write habit, which are design choices, not copied behaviour.
- **Slide:** 15

**Q54. You trained on Claude outputs. Is that allowed?**
- **Lead with:** This is a non-commercial class research project; I called Claude through Bedrock under my own AWS account, and I am not making a legal claim either way.
- **Detail:** Bedrock through my AWS profile for teacher and baseline runs was my decision on 2026-12-10 (`docs/decisions.md`). Before any commercial use of a model trained this way, it would be worth checking the provider's terms.
- **Avoid saying:** "it is definitely allowed" or "it is not allowed".
- **Slide:** none

**Q55. Could you have just used Haiku?**
- **Lead with:** For categorizing one household, yes, and I would.
- **Detail:** Haiku costs about two cents a month at one household's volume and tied Sonnet + JSON on my data (`results/cost_curve.md`, `docs/presentation-notes.md`). Self-hosting wins on privacy, on owned hardware and at volume; on the question sets Haiku also had 9 unsafe changes vs 0 for v3.1 (`results/agent_report_v31_grader_v3.md`).
- **Slide:** 6, 14, 18

**Q56. Is 9B really "small"?**
- **Lead with:** Small next to frontier models, and small enough for one 24 GB GPU; not small enough for a phone.
- **Detail:** My framing was a much lower cost model than a "1T+ param frontier model" (`docs/decisions.md` 2026-12-10). It serves on one A10G 24 GB in bf16 with eager mode (`docs/tech/deployment.md`). The 4B also met the categorizing marks but had 1 unsafe change (slide 12).
- **Avoid saying:** a parameter count for Claude models; it is not public.
- **Slide:** 4, 18

**Q57. Is this production-ready?**
- **Lead with:** It is production-like, not production-ready.
- **Detail:** Production-like: Terraform, least-privilege invoke, HTTPS with auth, alarms, logs without household text, a health check and a teardown (`docs/tech/production.md`). Not ready: one endpoint instance with no scale-to-zero in use, alarms with no notification target, the app's loop lacks the step guard and SageMaker retries, the origin hop is HTTP, SQLite on EFS was a known untested risk, the "$0" behaviour, and the check-in is unevaluated (decision-log HRC app on AWS 7, slide 19 notes).
- **Slide:** 8, 19, 21

**Q58. What if the endpoint fails mid-demo?**
- **Lead with:** I say what happened, check the status in a terminal, and walk through the request path on the backup slides; I never re-run for a better take.
- **Detail:** Fallbacks: slide 8, backup 12 and backup 20 (the rehearsal run, same three models). No recording exists yet (section 3, "If something fails live").
- **Slide:** 8, 12, 20

**Q59. What would you do differently?**
- **Lead with:** Benchmark the cheapest frontier tier with enforced JSON first.
- **Detail:** Also: write the retrain rule down and say so when you go past it; try spot GPUs first, with checkpoints; test the live app early, because one browser session changed the plan; move arithmetic into tools from the start (slide 21).
- **Slide:** 21

**Q60. What did you learn?**
- **Lead with:** A small model learns procedure fast and arithmetic slowly, so put arithmetic and unknowable decisions in code.
- **Detail:** Ask-before-write was learned early: v1 was already better than both Claude arms on confirm-first tasks (`docs/tech/evaluation.md`). The cheapest frontier tier is the honest competitor. And cluster your error bars: 1,237 rows were about 75 independent merchants (slide 21 notes).
- **Slide:** 13, 21

**Q61. How much of this was AI-assisted?**
- **Lead with:** A lot of the code and documentation was written by Claude Code under my direction, and the PR says so; I made the decisions and ran the live steps.
- **Detail:** My role in my words: "I am the HITL operator, I touch things you can't like running commands in sagemaker, giving you creds etc, not source code, but architecture guidance" (`docs/decisions.md`). My decisions and their reasons are recorded in my words in `docs/decisions.md`; Claude's own decisions are logged separately in `docs/decision-log.md`.
- **If they push:** "Then what is yours?" The hypothesis, the app and its data, the pass-mark approach, the model and deployment choices, removing the reimbursable tool, the adding tool, when to stop, and every paid or live step.
- **Slide:** 9

### 4.13 Answers I could not source

These came up while preparing and have no number in the repo. Say "not measured" if asked.

- How much the LoRA adds over the untuned Qwen3.5-9B with the same prompt (no untuned base arm was run).
- Few-shot prompting or RAG as alternatives (not tried).
- Any rank, alpha, epoch or temperature sweep (none recorded).
- The trainable-parameter count or percentage of the adapter.
- Full fine-tuning for comparison.
- Separate adapters per job, or interference between the two jobs.
- Whether Sonnet improves with the adding tool.
- How many of the 32 top-merchant passes are wrong-but-passed like the rehearsal one.
- Throughput (tokens or requests per second), a concurrency sweep, single-user latency, graph-captured vs eager, quantization, prefix-cache reuse.
- Scale-to-zero cold-start time and a live scale-to-zero test.
- Break-even recomputed with v3.1's own latency.
- Total project spend after 2026-12-15 01:33, and the cost of the first Qwen3.5-9B training run on its own.
- The scope of the account's existing SageMaker service role used outside us-west-2.
- Gemma-4-12B and MiniCPM5 accuracy; Qwen4 results.
- Weekly check-in quality (unevaluated by design).
- Any legal position on training with Claude outputs (deliberately none).

## 5. Why each key decision (one sentence each)

- **A small tuned model at all (operator, Decision 1):** local hosting, privacy, cost on local hardware, no provider limits, and specialized tasks; the con is data, because transaction data is not public the way frontier training data is.
- **Synthetic training data:** labels come free by construction and my real finances stay private, while the small real set is worth more as an honest test.
- **Real data for testing only:** a test set the model never saw is the only way to measure agreement with my own household.
- **Pass marks written before any result:** so a miss cannot be explained away afterwards.
- **"Within N points", not "beat":** the hypothesis is replacing Claude for less money, not beating it.
- **Clustered intervals and the two-test tie rule:** rows from one merchant are not independent, so row-level intervals would look about three times too precise.
- **One grader for every model:** a grader fix that only helped us would be moving the goalposts.
- **One LoRA adapter for both jobs:** one endpoint then serves the whole app, so the GPU bill is paid once.
- **Qwen3.5-9B over Qwen3-8B:** on the same data it was better on every lane (94.2% vs 92.4% synthetic; questions 89.7% vs 86.3%).
- **9B over 4B as the final model:** operator decision D10; the 4B also meets the categorizing marks but had 1 unsafe change.
- **Removing the reimbursable tool (operator, Decision 2):** "it would be impossible for a model to do something not even I could"; the con is that reimbursable charges still happen, so the app's trip card handles them.
- **The adding tool:** small models fail at adding long lists and code does not, so the model picks the charges and code adds.
- **Spot GPUs:** on-demand had no capacity for 1 h 45 min, spot found a GPU in 5 minutes, and checkpoints in S3 make interruptions resumable.
- **Greedy for categorizing:** the answer is one exact label, so randomness only adds errors, and results are reproducible.
- **Temperature 0.2, top-p 0.9 for questions:** avoids greedy repetition loops on multi-step tool use while keeping tool arguments exact.
- **Thinking off:** answers are short JSON or tool calls, and serving must render the prompt exactly as training did.
- **Eager mode on ml.g5.2xlarge:** CUDA-graph capture ran out of memory on the 24 GB GPU, and eager mode fits.
- **SageMaker with LMI/vLLM:** the operator asked for it to be "very production like": a managed HTTPS API with IAM, alarms and Terraform.
- **CloudFront plus basic auth:** the presenter network's IP changed on almost every request, so an IP allowlist failed.
- **Four-region GPU pool:** capacity failures in one region are common, and North America keeps latency low.
- **Endpoint up/down per session:** it bills about $1.52 an hour, so it never runs unattended.
- **Weekly check-in on our model (operator, 2026-12-20):** the whole app should run on the tuned model; it is shown as unevaluated.
- **Showing every caveat:** the results are only credible if the weak spots are on the slide.

## 6. Rubric checklist: where each phrase is evidenced

Rubric: `final-project/Final Project Rubric.md` in the class repo (100 points).

| Criterion (points) | Rubric phrase | Talk slide | Demo moment | Docs and files |
|---|---|---|---|---|
| Model functionality (20) | "successfully trained and running, producing meaningful outputs" | 4, 6 | Steps 1 to 3: live categories, a tool-computed total, a confirmed budget change | `docs/tech/model.md`, `results/stats_synth8k_v31.md`, `results/v31/` |
| | "Includes a LoRA if trained" | 4 (rank 16, alpha 16, 1 epoch), backup 15 | | `docs/tech/model.md`, README "Model and training" |
| | "creation and use of an evaluation dataset" | 3 (four test sets, pass marks), backups 12, 16, 17 | Step 1 scoreboard against expected labels | `docs/tech/evaluation.md`, `docs/dataset-audit.md`, `results/` |
| Innovation and creativity (20) | "a definite stretch of the student's skills" | 5 (five turns), 8 | Step 2 (adding tool), step 3 (ask before writing) | Backups 13, 18; `docs/decision-log.md` |
| | "where the field currently sits and how it can be improved" | 7 | Step 1: ours next to Haiku and Sonnet with price | Backups 14, 18, 21; `docs/presentation-notes.md` |
| Environment setup (15) | "deployed in a chosen production environment" | 8 | The whole demo runs on AWS | `infra/`, `docs/tech/production.md`, `docs/tech/deployment.md` |
| | "accessible via an API endpoint" | 8 (OpenAI chat over InvokeEndpoint) | Every model call in steps 1 to 4 | `docs/tech/api.md` |
| Inference pipeline (15) | "robust and efficient" | 8 (retries, step limit, preview, figure check), backup 19 | Step 3 preview then Confirm; step 4 figure check | `docs/tech/inference-pipeline.md` |
| | "well-documented" | 9 | | `docs/tech/inference-pipeline.md`, `docs/tech/pipeline-v3.md` |
| | "optimized for performance" | Backups 14, 19 (merged weights, batching, short outputs, encoder cascade) | Step 1 latency column | `docs/tech/inference-pipeline.md`, `docs/tech/costs.md` |
| | "appropriate sampling method" | 8 (greedy vs 0.2 / 0.9, with the why) | | `docs/tech/sampling.md`, `hrc_slm/serve/sampling.py` |
| Technical documentation (15) | "model, inference pipeline, API, deployment process, and sampling method" | 9 | | `README.md` index, `docs/tech/README.md`, `docs/RUNBOOK.md`, `docs/demo.md` |
| Demo and presentation (15) | "Clear, concise, and engaging demonstration" | 5-minute story; 10 says what to watch | Four steps, said before the demo; failures shown as they happen | This file; `slides/index.html` |

## 7. Things never to say (from the claim tables)

- "It beats Claude" (say "meets the pass marks").
- "A fifth of the cost" without "per question, while the endpoint is busy".
- "A fair one-shot test" (we went past the one planned retrain).
- "Level with Sonnet" without "only our model had the adding tool".
- "Best Claude on synthetic is 95.5%" without "on all 8,000 rows" (Haiku + JSON is 98.4% on 500 rows; v3.1 97.8% there).
- "Works across all 19 categories" (unmeasured: eight categories have 17 or fewer real rows).
- "We tested Gemma" without "smoke test only, no accuracy number".
- "The cascade runs live" (it was merged offline from saved results).
- "The weekly check-in is evaluated" (it is not).
- Any real merchant name, amount or row from my own data.

## 8. Slide list

| # | Slide | Kind | Time |
|---|---|---|---|
| 1 | Title: Can a small tuned model do an app's AI jobs? | talk | 17 s |
| 2 | One app, two AI jobs | talk | 33 s |
| 3 | What passing means, and how we test it | talk | 31 s |
| 4 | Qwen3.5-9B plus one LoRA adapter for both jobs | talk | 30 s |
| 5 | Five turns from the first model to v3.1 | talk | 54 s |
| 6 | v3.1 meets all three pass marks | talk | 35 s |
| 7 | Frontier by default, or a specialist you own? | talk | 33 s |
| 8 | A real API endpoint behind the real app | talk | 36 s |
| 9 | Everything shown here is written down | talk | 12 s |
| 10 | What you will see | talk | 16 s |
| 11 | Questions, and the slide that answers each | backup | - |
| 12 | Every pass mark, every version | backup | - |
| 13 | Where it broke, and what we changed | backup | - |
| 14 | Where self-hosting wins, and where it does not | backup | - |
| 15 | Labels without a human labeller | backup | - |
| 16 | How we avoided moving the goalposts | backup | - |
| 17 | Is our synthetic data too friendly? | backup | - |
| 18 | What else we ran, and what it showed | backup | - |
| 19 | Robust and efficient by design | backup | - |
| 20 | Same five rows and four questions, three models | backup | - |
| 21 | What I would do differently | backup | - |
