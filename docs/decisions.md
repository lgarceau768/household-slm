# Decisions (in my words)

These are my decisions and my wording. Claude may only transcribe here, not invent or expand.

## 2026-12-10: new direction

> "So AI is used in applications all the time, but most of the time we just use a frontier model. I have a hypothesis I want to see if its right. That I can train a much lower cost model than a 1T+ param frontier model like opus and openai models; specifically on data relevant to my application I want to slate the AI model for."

> "We can use the household-report-card project for this."

> "This will be a big effort becuase we will need substantial data for training for this - data around transactions and their classifications in the past; the rules the classifier that is code follows; and the tools the UI leverages and provides to the agent to interact with the user."

> "I think this can be done for a fraction of the cost of using a frontier model."

> "Lets clear out the llm-class-final repo (new default branch keeping old code) for this."

Roles: "I am the HITL operator, I touch things you can't like running commands in sagemaker, giving you creds etc, not source code, but architecture guidance."

The earlier PR-review project is kept on branch `archive/pr-review-model` (tag `pr-review-model-final`), and its old `main` branch is untouched.

## 2026-12-10: answers to the first open questions

1. Base model: "Yes probably need a 7B one imo, still need content about the world as a whole."
2. Teacher and baseline access: "Bedrock through my aws profile for those runs."
3. Real data: "I would also like elect to not share my finances with everyone 😆 but am alright with leveraging my rich data."
4. Deployment: "Sagemaker demo it all needs to be very production like"
5. Agent tools: "Writes the UI allows"

## 2026-12-10: follow-ups

- AWS: "we will use the one we've used in past homeworks no spending limits" (that is profile `llm_class`, region us-east-1, as in the class's HW RUN.md files).
- Live HRC data: asked Claude to SSH into the host and pull a DB backup.

- In reply to the Qwen3-8B recommendation and the host question: "do everything you can its the .170 host"

## 2026-12-11: after the v1 evaluation

- On the check-in questions: "Retrain v2 + agent fixes (~$27, cap $33); held-out baselines Haiku + Sonnet now; one joint adapter"
- On the projected overrun: "no spending cap"
- "if we need to rethink the model we are training from the start we can - dispatch a web search agent for this"
- "Lets slate the qwen3.5-9b as another model to eval against, I like your plan."
- On Qwen4-35B-A3B needing bigger GPUs: "If we are using sagemaker ai with all greens on approval / setup why is that a blocker? It seems like its not."
- "Dispatch subagents for all deliverables. Keep the screen awake. Record decisions as you make them. Stay true to project goals and rubric."

- "We also will need the HRC app - running in the AWS env alongside the LLM serving inference as this needs to represent a production level project. We don't need to do this now but we will and it should be slated as a task."

- On how many agent questions a household asks per month (Claude had assumed 20): "maybe 40"

- "also really we need to consider public models best suited for our problem from hugging face - send to subagent"

- 2026-12-12: "alright so ensure we pause and stop and teardown so billing does not go overnight - prior to our credentials running out."

- 2026-12-12, after the v2 results and the check-in questions (Qwen3.5-9B full run; untuned Qwen4 reference): "continue creds refreshed"

- 2026-12-12: "also if we need an additional financial dataset from hugging face to suppliment my own handcrafted one we can do that as well and bring it in (with a subagent)"

- 2026-12-12: "tear down and stop billing 1 hour before our creds expire"

- 2026-12-12, on the Qwen4 capacity failures: "We can retry for qwen 4"
- 2026-12-13, on the Qwen3.5 OOM and Qwen4: "option b first then a. And retry for qwen4 people say its really good."

- 2026-12-14: "our presentation is next week also for the final project we need to get up and going soon."
- 2026-12-14: "Well we need to get the application up and running in the aws env also thats a big priority, ensuring iac in the final glass repo"
- 2026-12-14: "15 min slot for presentation also"
- 2026-12-14 (correction): "5 min presentation actually 10 min demo / q&a"
- 2026-12-14, on the presentation: "key decisions we made, things we tried along the way, major portion is the live demo. But need to introduce the problem first."
- 2026-12-14, approving the HRC app apply + one-hour endpoint test: "exported the changes, and go for it. and ensure we just have a notice within the presentation and project that the endpoint needs to be turned on for any interactions to function. We could just use a basic cli command packaged within the repo"
- 2026-12-14: "commit and push and ensure we merge to the default branch"
- 2026-12-14: "ensure we record startup time needed also"
- 2026-12-14, after testing the live app: "Alright lets iterate more we need a better model. Better data. Better output based on my intent and constraints of the final project. Go ill be back later, stay on with caffenate"
- 2026-12-14: "Monitor costs but continue"
- 2026-12-14, on the check-in page decisions: "Can we not look at different models? Can we just completely remove the idea of the model classifying mark_reimbursable - its impossible for it to know and needs to just not be a thing the model does. we aren't doing the demo until next week. D1: Tear it down right after tonight's browser test; D2: Build it and rehearse with it; D3: Report the failures as they are; show the check as next steps; D4: Show a second scoring (asking which trip counts as correct) next to the original; D5: Deterministic write gate; D6: Run it once the demo works; D7: Use MiniCPM5-15B-A2.5B as the reference instead; D8: Blank the issuer category for the held-back merchants and regenerate the seed; D9: Leave the weekly check-in out of the demo."
- 2026-12-14 18:48 CST, after asking whether the credentials expire before the overnight runs: "creds refreshed continue"
- 2026-12-14: "use subagents to keep the presentation updated also"
- 2026-12-14 ~19:45 CST: "go, keep going overnight"
- 2026-12-14 ~20:50 CST: "alright lets not wait longer and try something different." then, choosing spot training: "Lets do A then can we do that overnight and expect results in the morning?"
- 2026-12-14 ~21:15 CST: "why didn't we do spot from the start :( can does that open any options? Put that in a morning brieifng and stop once these night runs complete and prepare a morning handoff document for me."
- 2026-12-15 ~07:30 CST, on the morning briefing: "whats the hardware requirement dif for the 9B vs vs the 4B. D10: 9B v3; D11: v3.1: small create-rule data fix, retrain on spot g7e (≈$6), re-run only the agent sets; D12: Build it now; D13: Switch hrc-demo to the 9B v3 model with the 4-region pool; D14: Yes, after D11"

- 2026-12-15 ~07:50 CST, on adding a sum tool (asked: in v3.1 or tested separately): "add the sum tool to v3.1, go"
- 2026-12-15 ~11:46 CST, on running categorization for v3.1 on a temporary endpoint: "yes, run the categorization sets on v3.1"
- 2026-12-15 ~13:00 CST, on the v3.1 check-in page: "D15: Rehearse now: apply the Terraform role change, bring v3.1 up, test in a browser, tear down; D16: Record the rehearsal as the backup; D17: Leave it and report it"
- 2026-12-15 ~13:03 CST, right after those picks: "Well actually lets wait on D15"
- 2026-12-15 ~13:13 CST, on Gemma-4-12B (asked: smoke test now, then the full run only if it passes, stopping at $30 total): "yes, start the gemma smoke test first."
- 2026-12-15 ~14:12 CST, after the Gemma smoke result (options: stop, half the data, full run): "Now lets doa detailed update on our presentation also. and lets stop here. Should be good enough for the final"

- 2026-12-20, on the rehearsal-day proposals (endpoint on, app unpaused, D1 to D3: rehearse first then revamp; rewrite the deck around v3.1; rewrite README and run docs): "Yes yes go go and open the presentation in firefox"
- 2026-12-20, on how to submit the final-project PR with the private repo: "With option C (it seems like the smoothest)"; then on a new public repo holding only the household-slm branch: "Yes go for it"
- 2026-12-20: "So the weekly check it should point at the qwen model." and, on building, pushing and applying it: "Yes and yes for all."
- 2026-12-20: "So that categorization, needs to be able to be like driven by a rudementary web app not the terminal"
- 2026-12-20, PR Decision 1 pros (small tuned model instead of a frontier model): "local hosting, privacy, cost (if run on local hardware), removal of limitations from the companies as well, more specialized tasks"

- 2026-12-20, PR Decision 1 cons: "Data creation - frontier models have massive datasets that are meticiously curated and transactions is something not as public."
- 2026-12-20, PR Decision 2 pros: "It was very good since I didn't even know what transcations could be marked as reimbursable until after the fact, it would be impossible for a model to do something not even I could."
- 2026-12-20, PR Decision 2 cons: "Cons was that reimbursable transactions are still around, its a valid situation that can occur."

## Open (waiting on me)

See [docs/open-questions.md](open-questions.md).
