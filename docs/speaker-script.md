# Speaker script: final-project talk and live demo

Format (operator decision, 2026-12-14): a **5-minute talk** (slides 1 to 10), then a **10-minute block**: the live demo
(the major portion), then Q&A from backup slides 11 to 21. The talk opens with the problem, then the key decisions and
what we tried.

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

## 4. Q&A bank

| Question | Answer (2 to 3 sentences) | Slide |
|---|---|---|
| Did the tuned model pass? | Yes: v3.1 meets all three pass marks written before any result, with one model and zero unsafe changes. Synthetic 96.8% vs Haiku 95.5%, real 94.3% vs Sonnet + JSON 97.0%, questions 99.7% / 97.0% vs Sonnet 99.3% / 98.0%. It meets the marks; it does not beat Claude. | 6, 12 |
| Does it beat Claude? | No. On synthetic it is 1.3 points ahead of Haiku, but the merchant-clustered interval includes 0 while McNemar's test says p < 0.001, so the two tests disagree. On real data it is 2.0 behind Haiku, and that gap is real (interval -4.3 to -0.4). | 6, 12, 16 |
| Did you keep retraining until it passed? | One retrain was planned and we did several (v2, the 9B switch, v3, v3.1), and the deck says so. The pass marks never moved, every version is reported, and the last fixes came from failures on the same question sets, so part of that gain is tuned to them. | 5, 12, 16 |
| Is it fair that only your model had the adding tool? | It is model plus tool, and I say so. The point is a design one: arithmetic belongs in code. Sonnet and v3 ran without it, so "level with Sonnet" carries that caveat. | 6, 13 |
| Is it really deployed? Is there an API? | Yes: a SageMaker real-time endpoint serving the merged model with LMI and vLLM, an OpenAI-style chat API with tool calls over InvokeEndpoint, called by the app on ECS Fargate behind CloudFront and a load balancer, all in Terraform except the endpoint, which `hrc-demo` starts and deletes. The app's IAM role can only invoke this endpoint. | 8, 19 |
| What sampling do you use, and why? | Categorizing is greedy, 128 tokens, because the answer is one exact label and must be reproducible. Questions use temperature 0.2, top-p 0.9, 1,024 tokens, so multi-step answers avoid greedy repetition loops while tool arguments stay exact. Same settings for every model and in the app. | 8, 19 |
| How fast is it? | Categorizing median 1.8 s per call at 8 concurrent calls; a question takes a median 9.1 s against about 2.9 s for Sonnet. It runs in eager mode because CUDA-graph capture ran out of memory on the 24 GB GPU. | 14, 19 |
| How do you evaluate? Why clustered intervals? | Same harness and grader for every model, paired on the same items. Rows from one merchant are not independent: 1,237 real rows are about 70 to 80 merchants, so intervals resample merchants (households for questions). A tie needs McNemar and the interval to agree. | 3, 16 |
| Did you move the goalposts with grader changes? | Graders v2 and v3 apply to every model, Claude included, and every version stays in the reports. Grader v2 helped Sonnet more than us; grader v3 lifts Sonnet, v3 and v3.1 by about the same 3.6 to 3.8 points without changing their order. | 16 |
| What data did you train on? Your real data? | Made-up transactions labelled by construction, and question examples from Claude kept only when their numbers match the simulated household. My 1,237 real transactions are only a test set, never trained on and never shown; one caveat is that aggregate error classes from them guided the v3 data design. | 4, 15 |
| How was the LoRA trained? | Unsloth on SageMaker training jobs, one adapter for both jobs: rank 16, alpha 16, learning rate 2e-4, one epoch, effective batch 16, thinking off, 19,154 training records. v3.1 trained on a spot GPU in 5,598 billed seconds for about $6.53. | 4, 15 |
| Why did you remove the reimbursable tool? | The model cannot know which charges were work expenses; even I only know after the fact. Over-inclusive marking caused 14 unsafe changes in 150 requests across five models. The app's trip card does it instead, so those are zero by construction, not by skill. | 5, 13 |
| Where does it still fail? | Declining "no data" questions slightly worse than v3 (54 of 60 vs 57 of 60), sometimes "$0" for a month with no data, and real-data categorizing 2.7 behind the best Claude. In the rehearsal the grader passed one wrong "biggest merchant" answer. All reported, not tuned away. | 13, 20 |
| Why not just use Haiku? | For categorizing one household, you should: Haiku costs about two cents a month and tied Sonnet + JSON. Self-hosting wins on privacy and at volume, and on the question sets Haiku had 9 unsafe changes. | 6, 14, 18 |
| When does self-hosting pay off? | Against Sonnet at about 447,000 categorizations or about 50,000 questions a month (about 3,000 or 1,250 households). Against Haiku the 9B never breaks even in range. One household on an always-on GPU is about $1,110 a month. | 6, 14 |
| Where is the field, and what is new here? | Teams call a frontier API by default, and cheap tiers with structured output already match the top tier on narrow classification. This project shows a LoRA-tuned 9B can learn an app's tool procedure, including ask-before-write, that the remaining gap was arithmetic, which a tool closed, and that a small encoder can take a third to half of the rows off the GPU. | 7 |
| What would improve it next? | Run the encoder cascade live, fix the "$0 for an empty month" answer, and try owned hardware for privacy and cost (only an estimate today). | 7, 21 |
| What other models did you try? | Qwen3-8B (v1, v2), Qwen3.5-9B and 4B, a ModernBERT encoder cascade, and Claude Haiku, Sonnet and Opus. Gemma-4-12B got a smoke test only (a full run was about 10 hours and $35 to $50 in total); the untuned Qwen4-35B reference never got GPU capacity. | 7, 18 |
| Is the synthetic data too friendly? | A public external set (Misata, 2,000 rows) gives the same ranking: v3.1 96.0% vs Haiku 98.5%. Caveat: 835 other Misata rows are in v3 and v3.1 training. | 17 |
| What happened in the rehearsal run? | On 5 rows and 4 questions: ours 5 of 5 and 4 of 4, Haiku 5 of 5 and 2 of 4, Sonnet 4 of 5 and 4 of 4. One of our four passes is wrong: the grader accepted rent ($1,775) as the biggest merchant when it was Adorama ($1,983.73). | 20 |
| What did it all cost? | Training v1 about $6.5, v2 about $16.50, v3.1 about $6.53 on spot; teacher spend about $12.5 (v1) and $11.41 (v3). The demo endpoint is about $1.52 an hour while up. | 14, 15 |
| Why is the endpoint in another region? | GPU capacity: the same instance pool failed in us-west-2 and us-east-1 on one afternoon. `hrc-demo` tries four North American regions; the app stays in us-west-2 and calls across regions. | 8 |
| What would you do differently? | Benchmark the cheapest frontier tier with JSON first, write the retrain rule down, try spot GPUs first, test the live app earlier, and move arithmetic into tools from the start. | 21 |
| Where is the documentation? | README, then docs/tech: overview, data, model, evaluation, API, deployment, inference pipeline, sampling, costs, production; every command in docs/RUNBOOK.md; the demo in docs/demo.md. | 9 |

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
