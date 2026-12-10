# Open questions for the HITL operator

1. **Base model**: OK with Qwen3-4B-Instruct-2507 (plus a 1.7B stretch), or do you have a preference?
2. **Teacher and baseline access**: Anthropic API key / `ant auth login`, or Bedrock through your AWS profile? And a dollar cap for the teacher and baseline runs (proposed: $40 in total).
3. **Real data**: may the real ledger and merchant-map rows from `money/analysis/data/` be sent to the Claude API for the baseline arm? (They never go into git or training.) Is there a newer export from the live HRC host's DB you can give me?
4. **Deployment target for the cost argument**: SageMaker for the demo plus llama.cpp on the HRC host for the "real" number. Is that OK?
5. **Agent tool scope**: read-only tools only (report, budget, transactions, plan), or also writes the UI already allows (set a budget target, add a rule, mark reimbursable) with a confirmation step?
