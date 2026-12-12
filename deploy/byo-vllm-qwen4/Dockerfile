# Bring-your-own vLLM image for the untuned Qwen4-35B-A3B reference arm (docs/plans/candidates.md, section B).
# No AWS image ships vLLM >= 0.36 yet; this pins the vllm/vllm-openai:qwen4 build by digest (amd64).
FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
COPY --chmod=755 sagemaker-entrypoint.sh /usr/local/bin/sagemaker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/sagemaker-entrypoint.sh"]
