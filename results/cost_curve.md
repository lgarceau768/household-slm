# Break-even by lane (self-hosted vs Claude)

Endpoint ml.g5.2xlarge at $1.52/h, target utilization 0.5, training amortized $0.76/month. Each lane priced as if it had the endpoint to itself.

## categorize (per call)

| option | measured from | $ per call | n |
|---|---|---|---|
| Claude haiku | bedrock:claude-haiku-5-5 (full8k) | 0.00014 | 8000 |
| Claude opus | bedrock:claude-opus-5-5 (base1) | 0.00554 | 500 |
| Claude sonnet | bedrock:claude-sonnet-5-5 (base1) | 0.00276 | 500 |
| self-hosted | sagemaker:hrc-slm-tuned-qwen35 (full8k) | 0.191 instance-s (latency 1.52 s / concurrency 8) | 8000 |
| self-hosted | sagemaker:hrc-slm-tuned-v2 (full8k) | 0.149 instance-s (latency 1.19 s / concurrency 8) | 8000 |

Monthly $ at one household (150 calls/month, assumed):

- claude_haiku: $0.0216
- claude_opus: $0.8305
- claude_sonnet: $0.4139
- sagemaker_always_on: $1,110.36
- sagemaker_scale_to_zero: $167.20
- local_gguf_estimate: $0.0010
- sagemaker_always_on_qwen35: $1,110.36

| break-even (self-hosted <= Claude from here up) | calls/month | households |
|---|---|---|
| sagemaker_always_on_vs_haiku | 50,118,723 | 334,125 |
| sagemaker_scale_to_zero_vs_haiku | 50,118,723 | 334,125 |
| sagemaker_always_on_qwen35_vs_haiku | never (in range) | never (in range) |
| sagemaker_always_on_vs_opus | 223,872 | 1,492 |
| sagemaker_scale_to_zero_vs_opus | 223,872 | 1,492 |
| sagemaker_always_on_qwen35_vs_opus | 223,872 | 1,492 |
| sagemaker_always_on_vs_sonnet | 446,684 | 2,978 |
| sagemaker_scale_to_zero_vs_sonnet | 446,684 | 2,978 |
| sagemaker_always_on_qwen35_vs_sonnet | 446,684 | 2,978 |

## agent (per task)

| option | measured from | $ per task | n |
|---|---|---|---|
| Claude haiku | bedrock:claude-haiku-5-5 (test1) | 0.00118 | 300 |
| Claude sonnet | bedrock:claude-sonnet-5-5 (test1) | 0.02303 | 300 |
| self-hosted | sagemaker:hrc-slm-tuned-qwen35 (test3) | 10.187 instance-s (latency 10.19 s / concurrency 1) | 300 |
| self-hosted | sagemaker:hrc-slm-tuned-v2 (test3) | 8.171 instance-s (latency 8.17 s / concurrency 1) | 300 |

Monthly $ at one household (40 tasks/month, assumed):

- claude_haiku: $0.0471
- claude_sonnet: $0.9214
- sagemaker_always_on: $1,110.36
- sagemaker_scale_to_zero: $167.20
- local_gguf_estimate: $0.0019
- sagemaker_always_on_qwen35: $1,110.36

| break-even (self-hosted <= Claude from here up) | tasks/month | households |
|---|---|---|
| sagemaker_always_on_vs_haiku | never (in range) | never (in range) |
| sagemaker_scale_to_zero_vs_haiku | never (in range) | never (in range) |
| sagemaker_always_on_qwen35_vs_haiku | never (in range) | never (in range) |
| sagemaker_always_on_vs_sonnet | 50,119 | 1,253 |
| sagemaker_scale_to_zero_vs_sonnet | 50,119 | 1,253 |
| sagemaker_always_on_qwen35_vs_sonnet | 50,119 | 1,253 |

Caveats: scale-to-zero cold starts (minutes) are not priced and hurt interactive agent use; the local GGUF line is an estimate (electricity only, owned hardware, assumed speed); a lane sharing the endpoint with the other lane would reach break-even sooner.
