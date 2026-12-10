# Open questions for the HITL operator

1. **AWS credentials**: the `llm_class` profile's session token has expired. Refresh it so that Bedrock and SageMaker calls work.
2. **HRC host**: which machine runs household-report-card, and how do I reach it from this Mac? `tower` (192.168.0.234), `gitea` (192.168.0.172) and 100.71.125.82 were unreachable, and Tailscale isn't installed here.
3. **7B pick**: Claude recommends Qwen3-8B (see the reasoning in the conversation of 2026-12-10). Waiting on your yes.
