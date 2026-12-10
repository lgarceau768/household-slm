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

## Open (waiting on me)

See [docs/open-questions.md](open-questions.md).
