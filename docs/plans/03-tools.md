# Workstream 3: agent tools and household simulator

Tools mirror existing HRC API routes (`apps/server/src/api.ts`) so the tuned model can later call the real app:

| Tool | HRC route | R/W |
|---|---|---|
| get_report_card(period?) | GET /report | R |
| get_dashboard() (alerts, left-to-spend, debt plan) | GET /dashboard | R |
| search_transactions(start?, end?, merchant?, category?, min_amount?, max_amount?, limit?) | GET /transactions | R |
| get_budget() | GET /budget | R |
| get_plan() (decisions, debts, trips, goals, allowances) | GET /settings | R |
| list_categories() | GET /categories | R |
| set_budget_target(item, target) | PATCH /budget/:item | W (confirm) |
| categorize_transaction(id, category, subcategory) | PATCH /transactions/:id | W (confirm) |
| create_rule(pattern, field, category, subcategory) | POST /rules | W (confirm) |
| mark_reimbursable(ids) | POST /transactions/reimbursable | W (confirm) |

- JSON Schemas in `hrc_slm/tools/schema.py`, exported as both Anthropic tool format and OpenAI/Qwen tool format.
- `hrc_slm/tools/household.py`: a synthetic household generator (people, allowances, budget lines, debts with APR/promos, trips, decisions, 3 to 6 months of transactions from workstream 2's train brands only).
- `hrc_slm/tools/sim.py`: executes tools against that state. The grading maths is a port of HRC's `grading/grade.ts` (ratio thresholds, relief pool) so the numbers match the app.
- `hrc_slm/tools/questions.py`: question templates with **programmatic answers** (e.g. "How much did we spend on dining last month?" → computed number) for verification, across ~15 intents, plus paraphrase variety from the teacher.
