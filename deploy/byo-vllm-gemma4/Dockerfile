# Fallback image for the Gemma-4-12B-it serving profile if the AWS vLLM DLC rejects its architecture
# (docs/plans/gemma4-run.md). vLLM's own build for this model (recipe https://recipes.vllm.ai/google/gemma-4-12B-it),
# amd64 manifest of vllm/vllm-openai:gemma4-unified-cu129 (CUDA 12.9, 11.6 GB, pushed 2026-06-03), pinned by digest.
# Build with the Qwen4 context, which holds the shared SM_VLLM_* entrypoint:
#   docker buildx build -f deploy/byo-vllm-gemma4/Dockerfile --platform linux/amd64 ... deploy/byo-vllm-qwen4
FROM vllm/vllm-openai@sha256:8b651ab8ece4b0cda0e1420436914e8fb227dee631d55b86785ce906c2e07168
COPY --chmod=755 sagemaker-entrypoint.sh /usr/local/bin/sagemaker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/sagemaker-entrypoint.sh"]
