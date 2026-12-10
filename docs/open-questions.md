# Open questions for the HITL operator

1. **AWS credentials**: the `llm_class` profile's session token has expired. Refresh it so that Bedrock and SageMaker calls work.
2. **HRC host**: the operator named the .170 host (see decisions.md); reaching it from this Mac and pulling a DB backup is still operator-side.
3. ~~7B pick~~ Resolved 2026-12-10: Qwen3-8B (see decisions.md). Facts to check before deploying are in [aws-facts.md](aws-facts.md) (section "Unverified").
