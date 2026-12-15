# Working in llm-class-final (household-slm)

- Python ≥3.12, managed with uv. Run everything from the repo root: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
- Tests are offline (`--disable-socket`). Never call Anthropic, AWS or Hugging Face from tests; use fakes.
- The HRC source lives at `$HRC_REPO` (default /Users/lgarceau/Code/personal/household-report-card). Read it, never edit it from this repo.
- Real household data (`/Users/lgarceau/Code/personal/money`) is private: never copy it into the repo, tests or fixtures. `data/` is gitignored.
- Heavy deps (unsloth, trl, torch, boto3, sagemaker) are imported inside functions, never at module level.
- docs/decisions.md is only for the HITL operator's own words. Append what you did (step, result, cost, evidence path) to docs/worklog.md and your decisions with reasons to docs/decision-log.md.
- Keep it simple: no speculative abstractions.

## Working with the board

The roadmap to the 2026-12-30 deadline lives in `board/board.yaml`, driven by the `final-llm` CLI (`uv run final-llm ...`; the operator also has a `final-llm` shell alias). Every agent and session:

- At the start, run `final-llm status` (add `--offline` without AWS creds) to see the countdown, what is in progress or blocked, recent notes, live endpoints/burn and the newest results.
- While working, claim an item with `final-llm start ID --by <session>`, log progress and result files with `final-llm note ID "..." --link results/...`, and close it with `final-llm done ID` (or `final-llm block ID --reason "..."`). Add missing work with `final-llm add`. Pick work with `final-llm next`.
- At the end, run `final-llm handoff` and leave its markdown for the next session.
- Every verb takes `--json`. Edit the board only through the CLI (atomic, locked writes); never put private household data in notes.
