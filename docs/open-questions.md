# Open questions for the HITL operator

Answered on 2026-12-10: see [decisions.md](decisions.md).

1. **AWS profile** for Bedrock and SageMaker: which profile in `~/.aws/config` (e.g. `luke-dev-personal`), which region, and are the Claude models (Opus 5.5 / Sonnet 5.5 / Haiku 5.5) enabled on Bedrock there?
2. **Spend caps**: Bedrock teacher plus baselines (proposed $40), and SageMaker training plus endpoint time (proposed $60).
3. **More real data**: an export of the live HRC host's SQLite DB (`scripts/backup.sh` output) would grow the private golden set beyond the ~120 November rows. Can you copy one to `data/private/`?
4. **7B pick**: OK with Qwen2.5-7B-Instruct (known-good in HW9/HW10), or do you prefer Qwen3-8B?
