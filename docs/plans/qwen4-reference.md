# Qwen4-35B-A3B untuned reference: deploy with capacity fallback

Context: the untuned reference failed about 10 times on InsufficientInstanceCapacity (docs/decision-log.md,
docs/open-questions.md item 6). Serving profile, image build and eval steps are in docs/plans/candidates.md (B1 to B3);
this page only changes step B2.

## What changed

`python -m hrc_slm.serve deploy --instance-pool A,B,C` puts the types into the endpoint config as
`ProductionVariant.InstancePools` (1 to 5 entries, `Priority` 1 = first choice). SageMaker then retries the next pool on an
insufficient-capacity error instead of failing the endpoint. Field checked in the AWS API reference
(API_ProductionVariant, API_InstancePool) and in the installed botocore 1.44.22 service model; nothing guessed.

- The container env differs per type (g6e needs TP=4 and an fp8 KV cache, p5 uses nvfp4), so the deploy creates one
  SageMaker model per pool (`<endpoint>-model`, `-model-p2`, `-model-p3`) and sets each pool's `ModelNameOverride`.
- `InstanceType` is omitted when pools are used. `--instance-pool` is refused with `--instance` and with
  `--scale-to-zero` (not checked against inference components).
- `--provision-timeout` (300..3600 s, default 1200) is `VariantInstanceProvisionTimeoutInSeconds`: how long SageMaker keeps
  looking for capacity across the pools. The deploy waits that long on top of the usual endpoint wait.
- After InService the deploy reads `DescribeEndpoint` (pool with `CurrentInstanceCount > 0`) and writes that type to
  `deploy/records/<endpoint>.json` as `instance` (with `instance_pool` and `models`). `sagemaker:<endpoint>` arm specs
  without `?instance=` now take the instance from the record, so cost per call uses the price of the GPU that came up.
  If the pool cannot be resolved (`--no-wait`, or the API omits it) the record has `instance: null` and the arm
  raises until you pass `?instance=<type>`; it never guesses a price.
- Teardown deletes every model listed in the record.

## Run command (PAID, needs the operator's go; one environment at a time)

```bash
# Pool order = preference: p5.4xlarge $7.91/h, g6e.12xlarge $13.12/h, g6e.24xlarge about $18.83/h (estimate).
uv run --group aws python -m hrc_slm.serve deploy --endpoint hrc-slm-qwen4-ref --model qwen4-35b-a3b \
  --account $ACCOUNT --role-arn ROLE --profile PROFILE --region us-west-2 --max-instances 1 \
  --instance-pool ml.p5.4xlarge,ml.g6e.12xlarge,ml.g6e.24xlarge
jq .instance deploy/records/hrc-slm-qwen4-ref.json     # which one came up (drives the price)
uv run --group aws python -m hrc_slm.serve smoke --endpoint hrc-slm-qwen4-ref --model qwen4-35b-a3b \
  --profile PROFILE --region us-west-2
# evals as in candidates.md B3, but WITHOUT ?instance= (the arm reads the record):
#   sagemaker:hrc-slm-qwen4-ref   and   sagemaker:hrc-slm-qwen4-ref?reasoning=low
uv run python -m hrc_slm.serve teardown --endpoint hrc-slm-qwen4-ref --profile PROFILE --region us-west-2
```

## Before the paid run

- **Service quotas.** Endpoint-usage quotas were checked only for p5.4xlarge (1) and g6e.xlarge/2xlarge. Check
  `ml.g6e.12xlarge` and `ml.g6e.24xlarge` "for endpoint usage" in us-west-2 (default is often 0); a pool type without
  quota cannot come up. Request an increase or shorten the pool.
- **Price.** `ml.g6e.24xlarge` 18.8325/h in `hrc_slm/pricing.py` is an estimate (EC2 15.066 x the 1.25 markup that
  ml.g6e.12xlarge shows); confirm with the Price List API and drop it from `GPU_HOURLY_UNVERIFIED`.
- **Budget.** On g6e.12xlarge the 4 to 6 h run costs about $52 to $79, on g6e.24xlarge about $75 to $113 (candidates.md
  estimated $32 to $48 on p5 with a $50 cap). Decide the cap before starting.
- **Unverified on the real API:** that SageMaker accepts `ModelName` together with `InstancePools` (docs say the override
  replaces the variant's model), that Qwen4 FP8 fits TP=4 on L40S (the 12xlarge override is from the recipe, never run),
  and that `CurrentInstanceCount` is reported per pool. If create_endpoint_config rejects the shape, the fallback is
  a sequential retry loop per type (the shell runner in scripts/runners/ does this today).
