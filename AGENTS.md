# Working in llm-class-final (household-slm)

- Python ≥3.12, managed with uv. Run everything from the repo root: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.
- Tests are offline (`--disable-socket`). Never call Anthropic, AWS or Hugging Face from tests; use fakes.
- The HRC source lives at `$HRC_REPO` (default /Users/lgarceau/Code/personal/household-report-card). Read it, never edit it from this repo.
- Real household data (`/Users/lgarceau/Code/personal/money`) is private: never copy it into the repo, tests or fixtures. `data/` is gitignored.
- Heavy deps (unsloth, trl, torch, boto3, sagemaker) are imported inside functions, never at module level.
- docs/decisions.md is only for the HITL operator's own words.
- Keep it simple: no speculative abstractions.
