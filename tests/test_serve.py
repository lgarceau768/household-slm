"""Offline tests for hrc_slm.serve with fake boto3 clients asserting request shapes."""

from __future__ import annotations

import io
import json

import pytest

from hrc_slm.eval.arms import Completion
from hrc_slm.serve import sagemaker as sm
from hrc_slm.serve import sampling
from hrc_slm.serve.arm import SageMakerArm, make_sagemaker_arm
from hrc_slm.serve.client import SageMakerChatClient, parse_hermes_tool_calls


class NotFound(Exception):
    def __init__(self, msg="Could not find endpoint"):
        super().__init__(msg)
        self.response = {"Error": {"Code": "ValidationException", "Message": msg}}


class Rec:
    """Records every call as (method, kwargs)."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def of(self, name):
        return [kw for n, kw in self.calls if n == name]


class FakeSM(Rec):
    def __init__(self, exists=False, ic_gone_after=1):
        super().__init__()
        self.exists = exists
        self.created = False
        self.ic_deleting = 0
        self.ic_gone_after = ic_gone_after

    def _rec(self, name, kw):
        self.calls.append((name, kw))

    def describe_endpoint(self, **kw):
        self._rec("describe_endpoint", kw)
        if self.exists or self.created:
            return {"EndpointStatus": "InService"}
        raise NotFound()

    def describe_inference_component(self, **kw):
        self._rec("describe_inference_component", kw)
        if self.ic_deleting:
            self.ic_deleting -= 1
            if self.ic_deleting == 0:
                raise NotFound("Could not find inference component")
        return {"InferenceComponentStatus": "InService", "RuntimeConfig": {"CurrentCopyCount": 1}}

    def __getattr__(self, name):
        if not name.startswith(("create_", "delete_")):
            raise AttributeError(name)

        def f(**kw):
            self._rec(name, kw)
            if name == "create_endpoint":
                self.created = True
            if name == "delete_inference_component":
                self.ic_deleting = self.ic_gone_after + 1
            return {}

        return f


class FakeS3(Rec):
    def __init__(self, has_config=True):
        super().__init__()
        self.has_config = has_config

    def list_objects_v2(self, **kw):
        self.calls.append(("list_objects_v2", kw))
        return {"Contents": [{"Key": kw["Prefix"]}]} if self.has_config else {}

    def upload_file(self, *a):
        self.calls.append(("upload_file", {"args": a}))


class FakeCW(Rec):
    def put_metric_alarm(self, **kw):
        self.calls.append(("put_metric_alarm", kw))

    def delete_alarms(self, **kw):
        self.calls.append(("delete_alarms", kw))


class FakeAAS(Rec):
    def __init__(self, policies=()):
        super().__init__()
        self.policies = list(policies)

    def register_scalable_target(self, **kw):
        self.calls.append(("register_scalable_target", kw))

    def put_scaling_policy(self, **kw):
        self.calls.append(("put_scaling_policy", kw))
        return {"PolicyARN": "arn:policy/" + kw["PolicyName"]}

    def describe_scaling_policies(self, **kw):
        self.calls.append(("describe_scaling_policies", kw))
        if kw["ResourceId"].startswith("endpoint/"):
            return {"ScalingPolicies": [{"PolicyName": p} for p in self.policies]}
        return {"ScalingPolicies": []}

    def delete_scaling_policy(self, **kw):
        self.calls.append(("delete_scaling_policy", kw))

    def deregister_scalable_target(self, **kw):
        self.calls.append(("deregister_scalable_target", kw))


def make(**kw):
    return sm.Clients(
        FakeSM(**{k: v for k, v in kw.items() if k in ("exists", "ic_gone_after")}),
        FakeS3(),
        FakeCW(),
        FakeAAS(kw.get("policies", ())),
        sleep=lambda s: None,
    )


def cfg(tmp_path, **kw):
    return sm.DeployConfig(
        endpoint="ep",
        model_s3="s3://bkt/merged",
        role_arn="arn:aws:iam::1:role/r",
        region="us-east-1",
        record_dir=tmp_path,
        **kw,
    )


def test_deploy_variant_mode(tmp_path):
    c = make()
    rec = sm.deploy(c, cfg(tmp_path, alarm_sns="arn:sns"))
    model = c.sagemaker.of("create_model")[0]
    pc = model["PrimaryContainer"]
    assert pc["ModelDataSource"]["S3DataSource"] == {
        "S3Uri": "s3://bkt/merged/",
        "S3DataType": "S3Prefix",
        "CompressionType": "None",
    }
    assert pc["Image"].startswith("763104351884.dkr.ecr.us-east-1.amazonaws.com/djl-inference:")
    env = pc["Environment"]
    assert env["OPTION_ROLLING_BATCH"] == "vllm"
    assert env["OPTION_MAX_MODEL_LEN"] == "16384"
    assert env["OPTION_ENABLE_AUTO_TOOL_CHOICE"] == "true"
    assert env["OPTION_TOOL_CALL_PARSER"] == "hermes"
    assert env["OPTION_DTYPE"] == "fp16"
    assert env["TENSOR_PARALLEL_DEGREE"] == "1"
    assert model["Tags"] == [{"Key": "project", "Value": "hrc-slm"}]

    ec = c.sagemaker.of("create_endpoint_config")[0]
    v = ec["ProductionVariants"][0]
    assert v["ModelName"] == "ep-model" and v["InitialInstanceCount"] == 1
    assert "DataCaptureConfig" not in ec
    assert c.sagemaker.of("create_inference_component") == []

    t = c.autoscaling.of("register_scalable_target")[0]
    assert (t["MinCapacity"], t["MaxCapacity"]) == (1, 2)
    assert t["ResourceId"] == "endpoint/ep/variant/AllTraffic"

    alarms = {a["AlarmName"]: a for a in c.cloudwatch.of("put_metric_alarm")}
    assert set(alarms) == {"ep-5xx-errors", "ep-latency-p95", "ep-no-invocations"}
    assert alarms["ep-latency-p95"]["ExtendedStatistic"] == "p95"
    assert alarms["ep-5xx-errors"]["AlarmActions"] == ["arn:sns"]
    assert rec["data_capture"] is False
    saved = json.loads((tmp_path / "ep.json").read_text())
    assert saved["mode"] == "variant" and "role" not in json.dumps(saved).lower()


def test_deploy_scale_to_zero_shapes(tmp_path):
    c = make()
    rec = sm.deploy(c, cfg(tmp_path, scale_to_zero=True))
    ec = c.sagemaker.of("create_endpoint_config")[0]
    v = ec["ProductionVariants"][0]
    assert v["ManagedInstanceScaling"] == {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 2}
    assert v["RoutingConfig"]["RoutingStrategy"] == "LEAST_OUTSTANDING_REQUESTS"
    assert "ModelName" not in v and ec["ExecutionRoleArn"]
    ic = c.sagemaker.of("create_inference_component")[0]
    assert ic["Specification"]["ModelName"] == "ep-model" and ic["RuntimeConfig"]["CopyCount"] == 1

    t = c.autoscaling.of("register_scalable_target")[0]
    assert t["MinCapacity"] == 0 and t["ScalableDimension"].endswith("DesiredCopyCount")
    pols = {p["PolicyName"]: p for p in c.autoscaling.of("put_scaling_policy")}
    tt = pols["ep-concurrency-target"]["TargetTrackingScalingPolicyConfiguration"]
    assert tt["PredefinedMetricSpecification"]["PredefinedMetricType"].endswith(
        "ConcurrentRequestsPerCopyHighResolution"
    )
    assert pols["ep-scale-from-zero"]["PolicyType"] == "StepScaling"
    szero = next(a for a in c.cloudwatch.of("put_metric_alarm") if a["AlarmName"] == "ep-scale-from-zero")
    assert szero["MetricName"] == "NoCapacityInvocationFailures"
    assert szero["AlarmActions"] == ["arn:policy/ep-scale-from-zero"]
    assert rec["inference_component"] == "ep-ic"


def test_deploy_refuses_live_endpoint(tmp_path):
    c = make(exists=True)
    with pytest.raises(RuntimeError, match="already exists"):
        sm.deploy(c, cfg(tmp_path))
    assert c.sagemaker.of("create_model") == []


def test_deploy_requires_model_config(tmp_path):
    c = make()
    c.s3.has_config = False
    with pytest.raises(ValueError, match="config.json"):
        sm.deploy(c, cfg(tmp_path))


def test_teardown_deletes_everything_and_tolerates_missing():
    c = make(exists=True, policies=["p1"])
    done = c.sagemaker and sm.teardown(c, "ep")
    assert "scaling-policy:p1" in done and {"endpoint", "endpoint-config", "model"} <= set(done)
    assert c.cloudwatch.of("delete_alarms")[0]["AlarmNames"] == [
        "ep-5xx-errors",
        "ep-latency-p95",
        "ep-no-invocations",
        "ep-scale-from-zero",
    ]
    assert c.sagemaker.of("delete_endpoint") == [{"EndpointName": "ep"}]
    assert c.sagemaker.of("delete_model") == [{"ModelName": "ep-model"}] + [
        {"ModelName": f"ep-model-p{i}"} for i in range(2, 6)
    ]
    assert "inference-component:ep-ic" in done  # waited until the component disappeared


def test_status(tmp_path):
    c = make()
    assert sm.status(c, "ep") == {"endpoint": "ep", "exists": False}
    c = make(exists=True)
    s = sm.status(c, "ep")
    assert s["status"] == "InService" and s["inference_component"]["copies"] == 1


def test_package_local_dir_uploads(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "w.safetensors").write_text("x")
    c = make()
    assert sm.package(c, str(tmp_path), "s3://b/p") == "s3://b/p/"
    keys = [kw["args"][2] for kw in c.s3.of("upload_file")]
    assert keys == ["p/config.json", "p/sub/w.safetensors"]
    with pytest.raises(ValueError, match="s3-prefix"):
        sm.package(c, str(tmp_path))


def test_package_s3_source_validated():
    c = make()
    assert sm.package(c, "s3://b/m") == "s3://b/m/"
    assert c.s3.of("list_objects_v2")[0]["Prefix"] == "m/config.json"


# ---- client / arm


class FakeRuntime(Rec):
    def __init__(self, payload):
        super().__init__()
        self.payload = payload

    def invoke_endpoint(self, **kw):
        self.calls.append(("invoke_endpoint", kw))
        return {"Body": io.BytesIO(json.dumps(self.payload).encode())}


def reply(content, tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def test_client_request_shape_and_ic():
    rt = FakeRuntime(reply("hi"))
    cl = SageMakerChatClient("ep", "us-east-1", inference_component="ep-ic", runtime=rt)
    tools = [{"type": "function", "function": {"name": "t"}}]
    out = cl.chat([{"role": "user", "content": "q"}], tools=tools)
    kw = rt.of("invoke_endpoint")[0]
    assert kw["EndpointName"] == "ep" and kw["InferenceComponentName"] == "ep-ic"
    assert kw["ContentType"] == "application/json"
    body = json.loads(kw["Body"])
    assert body["temperature"] == 0.2 and body["top_p"] == 0.9 and body["max_tokens"] == 1024
    assert body["tools"] == tools and body["messages"][0]["content"] == "q"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert out["choices"][0]["message"]["content"] == "hi"


def test_client_strips_think_block_and_flags_it():
    rt = FakeRuntime(reply("<think>\nhmm\n</think>\n\nThe answer."))
    out = SageMakerChatClient("ep", "us-east-1", runtime=rt).chat([{"role": "user", "content": "q"}])
    assert out["choices"][0]["message"]["content"] == "The answer." and out["thinking_stripped"] is True
    clean = SageMakerChatClient("ep", "us-east-1", runtime=FakeRuntime(reply("plain"))).chat([])
    assert "thinking_stripped" not in clean


def test_container_env_matches_lmi_tool_calling_guide():
    env = sm.CONTAINER_ENV
    assert env["OPTION_ROLLING_BATCH"] == "vllm" and env["OPTION_TOOL_CALL_PARSER"] == "hermes"
    assert env["OPTION_ENABLE_AUTO_TOOL_CHOICE"] == "true"
    assert not [k for k in env if "REASONING" in k]  # reasoning parsers break hermes tool calls
    assert sm.LMI_IMAGE_TAG.startswith("0.40.0-lmi31")


def test_client_hermes_fallback():
    text = 'ok <tool_call>\n{"name": "get_budget", "arguments": {"month": "2026-01"}}\n</tool_call>'
    rt = FakeRuntime(reply(text))
    out = SageMakerChatClient("ep", "us-east-1", runtime=rt).chat([{"role": "user", "content": "q"}])
    msg = out["choices"][0]["message"]
    assert msg["tool_calls"][0]["function"]["name"] == "get_budget"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"month": "2026-01"}
    assert msg["content"] == "ok"
    assert parse_hermes_tool_calls("<tool_call>{bad}</tool_call>")[1] == []


def test_arm_complete_and_cost():
    rt = FakeRuntime(reply('{"category": "Groceries"}'))
    arm = SageMakerArm(
        "ep", instance="ml.g5.xlarge", client=SageMakerChatClient("ep", "us-east-1", runtime=rt)
    )
    c = arm.complete("sys", "user")
    assert isinstance(c, Completion) and c.text == '{"category": "Groceries"}'
    assert c.usage == {"input_tokens": 7, "output_tokens": 3}
    assert c.cost_usd == pytest.approx(1.408 * c.latency_s / 3600)
    body = json.loads(rt.of("invoke_endpoint")[0]["Body"])
    assert body["temperature"] == 0 and body["max_tokens"] == sampling.CATEGORIZE.max_tokens
    assert "top_p" not in body and "tools" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_make_sagemaker_arm_spec():
    a = make_sagemaker_arm("sagemaker:ep?instance=ml.g5.xlarge&ic=ep-ic&region=us-west-2")
    assert a.endpoint == "ep" and a.instance == "ml.g5.xlarge"
    assert a.client.inference_component == "ep-ic" and a.client.region == "us-west-2"
    assert make_sagemaker_arm("ep").instance == sm.DEFAULT_INSTANCE
    with pytest.raises(ValueError):
        make_sagemaker_arm("sagemaker:")


def test_cli_deploy_requires_role(monkeypatch, capsys):
    from hrc_slm.serve.__main__ import main

    monkeypatch.delenv("HRC_SLM_SAGEMAKER_ROLE_ARN", raising=False)
    assert main(["deploy", "--model-s3", "s3://b/m", "--region", "us-east-1"], clients=make()) == 2


def test_cli_status(capsys):
    from hrc_slm.serve.__main__ import main

    assert main(["status", "--endpoint", "ep", "--region", "us-east-1"], clients=make()) == 0
    assert '"exists": false' in capsys.readouterr().out


def test_client_refuses_over_long_prompt_before_sending():
    import pytest

    from hrc_slm.serve import sampling
    from hrc_slm.serve.client import SageMakerChatClient

    class NoCall:
        def invoke_endpoint(self, **kw):
            raise AssertionError("must not send")

    c = SageMakerChatClient.__new__(SageMakerChatClient)
    c.endpoint, c.inference_component, c._runtime = "e", None, NoCall()
    big = [
        {"role": "user", "content": "x" * int(sampling.MAX_CONTEXT_TOKENS * sampling.GUARD_CHARS_PER_TOKEN)}
    ]
    with pytest.raises(sampling.ContextTooLong):
        c.chat(big, max_tokens=16)
