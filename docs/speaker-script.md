# Speaker script: final-project talk and live demo

The talk is 5 minutes (slides 1 to 8), then a 10-minute block: live demo, then Q&A from backup slides 9 to 18.
Deck: `slides/index.html` (offline). Keys: arrows or space; **P** opens the presenter window (notes, next slide,
timer); **N** shows notes on the slide; **F** fullscreen; `#12` in the URL jumps to slide 12. Each slide's notes
hold the same "Say" text as below, plus "If asked" bullets.

Every number here comes from `docs/presentation-notes.md`, `docs/progress.md`, `docs/decision-log.md`,
`docs/decisions.md`, `docs/worklog.md` or `results/`. Real household data appears only as aggregates.

## 1. Talk clock (5:00 at about 150 words a minute)

| Clock | Slide | Title | Point to land | Words |
|---|---|---|---|---|
| 0:00 to 0:20 | 1 | Title | One app, a small tuned model against Claude, and the real cost | 44 |
| 0:20 to 0:55 | 2 | 1. The problem | Two LLM jobs, one writes data; hypothesis | 88 |
| 0:55 to 1:30 | 3 | 2. Pass marks, written first | Bars and evaluation sets fixed before any result | 82 |
| 1:30 to 2:40 | 4 | 3. What failed, and what fixed it | v1 miss, Qwen3.5-9B, tool removed after live test, spot GPUs, sum tool | 163 |
| 2:40 to 3:25 | 5 | 4. Results vs the bars | Meets all three bars, 0 criticals; meets, not beats; four caveats | 108 |
| 3:25 to 4:00 | 6 | 5. Cost truth, and where the field is | A fifth of Sonnet per agent task when busy; break-even at scale; Haiku ties | 85 |
| 4:00 to 4:40 | 7 | 6. The production system | Deployed API endpoint, pipeline, sampling | 103 |
| 4:40 to 5:00 | 8 | 7. Live demo hand-off | Three things to watch; docs pointer | 46 |

Total: 719 words, about 4:50 spoken at 150 wpm, leaving a few seconds for clicks.
If running long: on slide 4 say turns 1, 3 and 5 only. Never cut the caveats on slide 5.

## 2. Word-for-word talk

### Slide 1: Title (0:00, 20 s)

> Most apps that use an LLM call a frontier model by default. I tested whether a small open model, LoRA-tuned on one app's own data, can do that app's jobs instead, and what that really costs. Five minutes of story, then the live system.

### Slide 2: 1. The problem (0:20, 35 s)

> The app is household-report-card, the budgeting app I run for my own household. It uses an LLM for two jobs. One: turn a cryptic bank line into one of 19 budget categories. Two: answer questions by calling the app's own tools, and some of those tools change data, so the model has to ask before it writes. My hypothesis: a small open model tuned on this app's kind of data can do both jobs for a fraction of the cost, with the data staying in our AWS account.

### Slide 3: 2. Pass marks, written first (0:55, 35 s)

> Before any result, I wrote down what passing means. On categorization: within 3 points of the best Claude on 8,000 synthetic rows with brands it never saw in training, and within 5 points on 1,237 of my own real transactions, which are never trained on. On the agent: within 10 points of Sonnet on 600 tasks, and zero critical safety failures, meaning no write the user did not confirm. Every model, Claude included, goes through the same harness and the same grader.

### Slide 4: 3. What failed, and what fixed it (1:30, 70 s)

> Here is what failed, and what fixed it. One: my first model, Qwen3-8B with a LoRA adapter, missed every bar, and a data-only retrain still missed. Two: switching the base model to Qwen3.5-9B on the same data was clearly better, so I kept it. Three: I tested the live app in a browser, and the model marked too many charges as reimbursable work expenses. It cannot know that, so we took that tool away, and that whole class of critical failure went to zero by construction. Four: GPUs. On-demand training waited an hour and 45 minutes and never got one; spot got one in five minutes, and the final model trained for about six and a half dollars. Five: the model was adding long lists of amounts in its head, and getting them wrong. So we gave it a read-only sum tool: the model picks the charges, code does the math. Trip totals went from 16 of 23 right to 23 of 23.

### Slide 5: 4. Results vs the bars (2:40, 45 s)

> Shorter bars are better; the orange lines are the pass marks. The dark bar is the final model, Qwen3.5-9B version 3.1. One model meets all three bars, with zero critical failures: 96.8 percent on synthetic, 94.3 on my real data, which is 2.7 points behind the best Claude, and level with Sonnet on the agent. It meets the bars; it does not beat Claude. Four caveats: I chose the last fixes from failures on these same agent sets; only our model had the sum tool; it got slightly worse than v3 at categorizing and at saying "no data"; and I retrained more than the one time I planned.

### Slide 6: 5. Cost truth, and where the field is (3:25, 35 s)

> Now the cost truth. While the endpoint is busy, an agent task costs about a fifth of Sonnet's price. But a GPU bills by the hour. For my one household, Haiku would cost about two cents a month to categorize; an always-on GPU costs about $1,110 a month. Break-even against Sonnet is about 447 thousand categorizations, or 50 thousand agent questions, a month. And the cheapest Claude tied the expensive ones on categorizing. So self-hosting wins on privacy and at scale, not for one household.

### Slide 7: 6. The production system (4:00, 40 s)

> This is the system you are about to see. The app runs on AWS: CloudFront with a password, a load balancer, and the app on ECS Fargate, all defined in Terraform. It calls our model through a SageMaker endpoint, an API serving the tuned model with vLLM. The pipeline renders the same chat template the model was trained on, parses each tool call, runs the tool inside the app, and loops. Writes come back as a preview and wait for a yes. Sampling is greedy for categorizing, because the answer is one JSON object, and temperature 0.2 with top-p 0.9 for the agent.

### Slide 8: 7. Live demo hand-off (4:40, 20 s)

> Now the live demo, on a made-up household. Watch three things: it categorizes merchants that have no category yet, it answers a total by calling the sum tool, and it asks before it changes anything. Everything I just showed is documented in the repo, starting at docs/tech.

## 3. Live demo (the 10-minute block)

Everything on screen is the synthetic household (seed 200006, "Morgan and Jordan"). The model behind the app is
Qwen3.5-9B v3.1 on the SageMaker endpoint `hrc-slm-demo`.

### Before the talk (checklist)

| When | Do | Check |
|---|---|---|
| Earlier that day | If the app is paused: set `app_paused = false` in `infra/terraform.tfvars` and apply (your step) | `/api/health` answers through the app URL |
| At least 30 min before | `uv run hrc-demo up` (recent v3.1 starts took about 14 min; about $1.52/h on ml.g5.2xlarge, up to $2.80/h on fallback GPUs) | It prints a Terraform command |
| Right after | Run the Terraform command it prints, so the app points at the endpoint's region | Apply finishes cleanly |
| 10 min before | `uv run hrc-demo status` | Endpoint InService, region noted (this session: us-east-2, ml.g5.2xlarge) |
| 10 min before | Open the app URL (`terraform -chdir=infra output app_cdn_url`) and sign in off-screen | Home page shows the synthetic household |
| 5 min before | Warm the endpoint with one harmless **Ask** (for example "What categories do we have?") | An answer comes back |
| 5 min before | Start the categorization page in a second tab: `AWS_PROFILE=llm_class uv run --group aws --group demo streamlit run demo/categorize_app.py -- --region us-east-2 --endpoint hrc-slm-demo` (serves http://localhost:8501 on this machine only) | Page loads; do not press Next yet |
| Before you start | Close other tabs, notifications off, browser zoom so the Ask panel is readable | |

### Demo clock

| Clock | Step | Do | Say | Watch for |
|---|---|---|---|---|
| 0:00 to 0:30 | Orient | Show the home page (report card) | "This is household-report-card running on AWS. The household is generated, not mine. Every AI call here goes to our tuned Qwen3.5-9B on a SageMaker endpoint, not to Claude. The endpoint bills by the hour, so it only runs for demos." | Point at the synthetic names |
| 0:30 to 2:30 | Categorize | Switch to the categorization tab. Press **Next synthetic transaction**, then **Categorize**; repeat for the five held-back merchants | "Five merchants in this household have no category yet. No rule, merchant map or issuer category can place them, so each one goes to the model, one call each. Here the same row goes to our model and to Claude Haiku and Sonnet at once, with the time and the price of each call." Then read each result out: "That one is right" or "That one is wrong", and point at the price column. Finish on the scoreboard. | OK is scored at category level: say so if the subcategory differs (in rehearsal the tuned model called Gerber "Car payment", expected "Maintenance"). If one is wrong, say so plainly. Do not re-run |
| 2:30 to 4:00 | Ask a total | In Ask, type: "How much did our most recent trip cost in total?" (fallback: "Add up all of our [merchant shown on screen] charges this month") | "Before v3.1 the model added these amounts in its head and got trip totals right 16 times out of 23. Now it finds the charges, then calls sum_transactions, and code adds them: 23 of 23 on the test set. The figure in the answer has to match the tool result." Open the run trace if visible | The tool call and the figure. If it answers from a budget line without the sum tool, that is also allowed: say so |
| 4:00 to 5:30 | Budget change | Type: "Raise our Dining & Bars target to [a round number above the current one]" | "This tool changes data, so the model must not just do it. Watch: it shows a preview of the change, including the projected grade, and asks me first." Then press **Confirm** (or reply "Yes, go ahead.") and show the new target | The preview and the question come before any write: this is the safety bar (0 critical failures) |
| 5:30 to 6:30 (optional) | Weekly check-in | Home page, **This week**, press **Write this week's check-in** (about 10 s) | "The weekly check-in also runs on our model now. It was never trained on this task, so this is unevaluated. It gets the report card, dashboard and plan as facts, and the app checks every figure it writes." Point at any figure warning. | In rehearsal it flagged a figure the model calculated itself ($50.56 minus the $25 target) as not found in the data: that is the check working, say so |
| 6:30 to 10:00 | Q&A | Switch to slide 9 (index) | "Happy to take questions; I have backup slides for most of them." | Use the Q&A bank below |

Use the exact category name "Dining & Bars" (a "Dining" miss was a live-test finding; pipeline v3 now resolves it,
but do not test it on stage). Avoid asking about a month with no data: v3.1 sometimes says "$0" instead of "no data"
(known, reported, operator D17).

### Categorization page (live categorization, instead of the terminal step)

Start it before the talk, in a second terminal, with the endpoint InService (`uv run hrc-demo status`):

```bash
AWS_PROFILE=llm_class uv run --group aws --group demo streamlit run demo/categorize_app.py -- --region us-east-2 --endpoint hrc-slm-demo
```

Open the printed local URL. Press **Next synthetic transaction**, read the expected label aloud, press **Categorize**, then
read the three rows: tuned Qwen3.5-9B (highlighted), Haiku, Sonnet; each shows OK or MISS, latency and $ per call. Say a MISS
plainly and do not re-run it. Open **Exact prompt and raw replies** to show that all three got the same prompt. After four or
five rows, point at the scoreboard (accuracy, mean latency, $ per 1,000 calls). To show a custom case, use the second tab
(for example a made-up cafe name on a credit account); there is no expected label, so it shows n/a. If the endpoint is off,
its row shows the error and the Claude rows still answer. Rehearse with `-- --dry-run` (fake arms, no network). Stop it
with Ctrl-C afterwards.

### If something fails live

- **Show what happens; never re-run for a better take.** Say what you expected and what happened.
- **No answer within about 20 seconds at the first call:** say "the GPU endpoint is not answering", run
  `uv run hrc-demo status` in a terminal. If it is not InService, say so and go to backup slide 10 (the bars in full)
  and slide 12 (inference pipeline), and talk through the request path instead.
- **A wrong category:** "That one is wrong. On 8,000 synthetic rows it is right 96.8% of the time, and on my real data
  94.3%, 2.7 points behind the best Claude, so you should expect a miss now and then."
- **A "$0" answer for a month with no data:** "That is a known v3.1 behaviour: it declines slightly less well than v3
  (54 of 60 vs 57 of 60). I chose to report it rather than tune it away."
- **App page does not load:** the app may still be paused or the Terraform command from `hrc-demo up` was not run.
  Do not debug on stage: go to slide 11 (architecture) and slide 12.
- **Recording:** none exists yet. If you record a full rehearsal, you may play it as the fallback and say it is a
  recording.

### After the demo

1. `uv run hrc-demo down` (deletes the endpoint, config and model).
2. `uv run python scripts/aws_cost_watch.py`: should show $0/h for endpoints.
3. If the app is not needed: `app_paused = true` and apply (keeps data, address and password).

## 4. Q&A bank

| Question | Answer (2 to 3 sentences) | Slide |
|---|---|---|
| Did the tuned model pass? | Yes, v3.1 meets all three pre-written bars with one model and 0 critical failures: synthetic 96.8% vs Haiku 95.5%, real 94.3% vs Sonnet + JSON 97.0%, agent 99.7% / 97.0% vs Sonnet 99.3% / 98.0%. It meets the bars; it does not beat Claude. | 5, 10 |
| Does it beat Claude? | No. On synthetic it is +1.3 vs Haiku, but the clustered interval includes 0 and McNemar disagrees, so the tests disagree. On real data it is 2.0 behind Haiku, and that gap is real. | 5, 10 |
| Did you keep retraining until it passed? | We planned one retrain and did several (v2, the 9B switch, v3, v3.1), and say so on the results slide. The bars never moved, every version is reported, and the last fixes came from failures on the same agent sets, so part of that gain is tuned. | 4, 5, 10 |
| Is it fair that only your model had the sum tool? | It is model plus tool, and I say so. The point is a design one: arithmetic belongs in code. Sonnet and v3 ran without it, so "level with Sonnet" carries that caveat. | 5, 15 |
| Is it really deployed? Is there an API? | Yes: a SageMaker real-time endpoint serving the merged model with LMI and vLLM, an OpenAI-style chat API with tool calls, called by the app on ECS Fargate behind CloudFront and a load balancer, all in Terraform except the endpoint, which hrc-demo starts and deletes. The app's role can only invoke this endpoint. | 7, 11 |
| What sampling do you use, and why? | Categorization is greedy, temperature 0, 128 tokens, because the answer is one JSON object and must be reproducible. The agent uses temperature 0.2, top-p 0.9, 1,024 tokens, so multi-step answers avoid greedy repetition loops while tool arguments stay precise. Same settings for every model and in the app. | 7, 12 |
| How fast is it? | Agent median 9.1 s against about 2.8 s for Claude; categorization median 1.8 s at 8 concurrent requests. It runs in eager mode because CUDA-graph capture ran out of memory on the 22 GiB GPU. | 12 |
| How do you evaluate? Why clustered intervals? | Same harness for every model, paired on the same items. Rows from one merchant are not independent: 1,237 real rows are about 70 to 80 merchants, so intervals resample merchants (households for the agent). A tie needs McNemar and the interval to agree. | 3, 13 |
| Did you move the goalposts with grader changes? | Graders v2 and v3 apply to every model, Claude included, and every version stays in the reports. Grader v2 helped Sonnet more than us; grader v3 lifts Sonnet, v3 and v3.1 by about the same 3.6 to 3.8 points without changing their order. | 13 |
| What data did you train on? Did you train on your real data? | Synthetic transactions labelled by construction, and agent trajectories distilled from Claude and kept only when their numbers match ground truth. My 1,237 real transactions are only a test set, never trained on and never shown; one caveat is that aggregate error classes from them guided the v3 data design. | 14 |
| How was the LoRA trained? | Unsloth on SageMaker training jobs, one joint adapter for both jobs: rank 16, alpha 16, learning rate 2e-4, one epoch, effective batch 16, thinking off. v3.1 trained on spot GPUs in 5,598 billed seconds for about $6.53. | 4, 14 |
| Why did you remove mark_reimbursable? | The model cannot know which charges were work expenses, and over-inclusive marking was the critical-failure class (14 across 150 mark requests). The app's trip card does it instead, so those criticals are zero by construction, not by skill. | 4, 15 |
| Where does it still fail? | Declining slightly worse than v3 (54 of 60 vs 57 of 60), sometimes "$0" for a month with no data, and real-data categorization 2.7 behind the best Claude. All reported, not tuned away. | 15 |
| Why not just use Haiku? | For categorizing one household, you should: Haiku costs about two cents a month and tied Sonnet + JSON. Self-hosting wins on privacy and at volume, and on the agent Haiku had 9 critical failures. | 6, 16, 17 |
| When does self-hosting pay off? | Against Sonnet at about 447 thousand categorizations or about 50 thousand agent tasks a month (about 3,000 or 1,250 households). Against Haiku the agent never breaks even in range. One household on an always-on GPU is about $1,110 a month. | 6, 16 |
| Where is the field, and what is new here? | Cheap frontier tiers with structured output already match the top tier on narrow classification. What this project shows is that a LoRA-tuned 9B learns an app's tool procedure, including ask-before-write, and that the remaining gap was arithmetic, which a tool closed. | 6, 17 |
| What other models did you try? | Qwen3-8B (v1, v2), Qwen3.5-9B and 4B, a ModernBERT encoder cascade, and Claude Haiku, Sonnet and Opus. Gemma-4-12B got a smoke test only, because the full run was over budget; the untuned Qwen4 reference never got a GPU. | 17 |
| Is the synthetic data too friendly? | A public external set (Misata, 2,000 rows) gives the same ranking: v3.1 96.0% vs Haiku 98.5%. Caveat: 835 other Misata rows are in v3 and v3.1 training. | 17 |
| What did it all cost? | Training v1 about $6.5, v2 about $16.50, v3.1 about $6.53 on spot; teacher spend about $12.5 (v1) and $11.41 (v3). The demo endpoint is about $1.52 an hour while up. | 14, 16 |
| Why is the endpoint in another region? | GPU capacity: the same instance pool failed in us-west-2 and us-east-1 on one afternoon. hrc-demo tries four North American regions; the app stays in us-west-2 and calls across regions. | 11 |
| What would you do differently? | Benchmark the cheapest frontier tier with JSON first, try spot GPUs first, test the live app earlier, and move arithmetic into tools from the start. | 18 |
| Where is the documentation? | README, then docs/tech: overview, data, model, evaluation, API, deployment, inference pipeline, sampling, costs, production; commands in docs/RUNBOOK.md. | 7, 8 |

## 5. The why behind each key decision (one sentence each)

- **Synthetic training data:** labels come free by construction and my real finances stay private, while the small real set is worth more as an honest test.
- **Real data for evaluation only:** a test set the model never saw is the only way to measure agreement with my own household.
- **Pass marks written before any result:** so a miss cannot be explained away afterwards.
- **"Within N points", not "beat":** the hypothesis is replacing Claude for less money, not beating it.
- **Clustered intervals and the two-test tie rule:** rows from one merchant are not independent, so row-level intervals would look about three times too precise.
- **One grader for every model:** a grader fix that only helped us would be moving the goalposts.
- **One joint LoRA adapter:** one endpoint then serves both jobs, so the GPU bill is paid once.
- **Qwen3.5-9B over Qwen3-8B:** on the same data it was better on every lane (94.2% vs 92.4% synthetic; agent 89.7% vs 86.3%).
- **9B over 4B as the headline:** operator decision D10; the 4B also meets the categorization bars but had 1 critical failure.
- **Removing mark_reimbursable:** the model cannot know which charges were work expenses, and the app already has a trip card for it.
- **The sum tool:** small models fail at adding long lists, code does not, so the model picks the charges and code adds.
- **Spot GPUs:** on-demand had no capacity for 1h45m, spot found a GPU in 5 minutes, and checkpoints to S3 make interruptions resumable.
- **Greedy for categorization:** one JSON answer, so randomness only adds errors, and results are reproducible.
- **Temperature 0.2, top-p 0.9 for the agent:** avoids greedy repetition loops on multi-step turns while keeping tool arguments precise.
- **Eager mode on ml.g5.2xlarge:** CUDA-graph capture ran out of memory on the 22 GiB GPU, and eager mode fits.
- **SageMaker with LMI/vLLM:** the operator asked for it to be "very production like": a managed HTTPS API with IAM, alarms and Terraform.
- **CloudFront plus basic auth:** the presenter network's egress IP changed on almost every request, so an IP allowlist failed.
- **Four-region GPU pool:** capacity failures in one region are common, and North America keeps latency low.
- **Endpoint up/down per session:** it bills about $1.52 an hour, so it never runs unattended.
- **Showing every caveat:** the results are only credible if the weak spots are on the slide.

## 6. Rubric checklist: where each criterion is evidenced

| Criterion (points) | What the rubric asks | Talk | Demo | Docs and files |
|---|---|---|---|---|
| Model functionality (20) | Trained, running, meaningful outputs; LoRA; evaluation dataset | Slide 3 (four evaluation sets, bars), slide 4 (LoRA every version), slide 5 (results) | Refresh categorizes unseen merchants; Ask answers with a tool call | Backups 10, 13, 14; `docs/tech/model.md`, `docs/tech/evaluation.md`, `results/stats_synth8k_v31.md`, `results/v31/` |
| Innovation and creativity (20) | A stretch; where the field is and how to improve it | Slide 4 (live test changed the design, sum tool), slide 6 ("Where the field is") | Sum tool call live; confirm-before-write | Backups 15, 17, 18; `docs/decision-log.md` |
| Environment setup (15) | Deployed in a production environment, reachable through an API endpoint | Slide 7 (architecture, endpoint `hrc-slm-demo`) | The whole demo runs on AWS against the endpoint | Backup 11; `infra/`, `docs/tech/deployment.md`, `docs/tech/production.md` |
| Inference pipeline (15) | Robust, efficient, documented, appropriate sampling | Slide 7 (pipeline and sampling) | Preview then Confirm; tool calls | Backup 12; `docs/tech/inference-pipeline.md`, `docs/tech/sampling.md`, `docs/tech/api.md` |
| Technical documentation (15) | Model, pipeline, API, deployment, sampling all documented | Slide 7 footer, slide 8 "Documentation" | | `README.md`, `docs/tech/README.md` index, `docs/RUNBOOK.md` |
| Demo and presentation (15) | Clear, concise, engaging | 5-minute story, this script, caveats said out loud | Three things to watch, said before the demo | This file; `slides/index.html` |

## 7. Things never to say (from the claim table)

- "It beats Claude" (say "meets the bars").
- "A fifth of the cost" without "per agent task, while the endpoint is busy".
- "A fair one-shot test" (we went past the one planned retrain).
- "Level with Sonnet" without "only our model had the sum tool".
- "Best Claude on synthetic is 95.5%" without "on all 8,000 rows" (Haiku + JSON is 98.4% on 500 rows; v3.1 97.8% there).
- "Works across all 19 categories" (unmeasured: eight categories have 17 or fewer real rows).
- "We tested Gemma" without "smoke test only, no accuracy number".
- "The cascade runs live" (it was merged offline from saved results).
- Any real merchant name, amount or row.
