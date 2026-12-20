"""Offline drift checks between infra/ (Terraform) and the boto3 serving path."""

import re
from pathlib import Path

from hrc_slm.serve import sagemaker

INFRA = Path(__file__).resolve().parents[1] / "infra"


def _tf_map(text: str, name: str) -> dict[str, str]:
    m = re.search(rf"^\s*{name}\s*=\s*\{{(.*?)^\s*\}}", text, re.DOTALL | re.MULTILINE)
    assert m, f"{name} block not found"
    return dict(re.findall(r'^\s*([A-Z0-9_]+)\s*=\s*"([^"]*)"\s*$', m.group(1), re.MULTILINE))


def _tf_default(text: str, var: str) -> str:
    m = re.search(rf'variable "{var}" \{{.*?default\s*=\s*"?([^"\n]*)"?\n', text, re.DOTALL)
    assert m, f"variable {var} not found"
    return m.group(1)


def test_terraform_container_env_matches_boto3():
    text = (INFRA / "sagemaker.tf").read_text()
    # the Qwen3-8B profile (history) and the served Qwen3.5-9B profile on the default instance
    assert _tf_map(text, "container_env_qwen3") == sagemaker.CONTAINER_ENV
    qwen35 = sagemaker.container_env(
        sagemaker.DeployConfig(
            endpoint="x", model_s3="s3://b/k/", role_arn="r", region="us-east-2", model="qwen3.5-9b"
        ),
        sagemaker.DEFAULT_INSTANCE,
    )
    assert _tf_map(text, "container_env_qwen35") == qwen35
    assert qwen35["OPTION_TOOL_CALL_PARSER"] == "qwen3_coder"  # Qwen3.5 emits XML; hermes would not parse it


def test_terraform_default_profile_is_the_served_model():
    variables = (INFRA / "variables.tf").read_text()
    assert _tf_default(variables, "model_profile") == "qwen3.5-9b"
    assert "v31s" in _tf_default(variables, "model_s3_key")


def test_terraform_defaults_match_boto3():
    variables = (INFRA / "variables.tf").read_text()
    assert _tf_default(variables, "lmi_image_tag") == sagemaker.LMI_IMAGE_TAG
    assert _tf_default(variables, "dlc_account") == sagemaker.DLC_ACCOUNT
    assert _tf_default(variables, "instance_type") == sagemaker.DEFAULT_INSTANCE
    assert _tf_default(variables, "max_instances") == "1"


def _app_tf() -> str:
    return "\n".join(p.read_text() for p in sorted(INFRA.glob("app_*.tf")))


def test_app_is_off_by_default():
    variables = (INFRA / "app_variables.tf").read_text()
    assert _tf_default(variables, "create_app") == "false"
    assert _tf_default(variables, "app_desired_count") == "1"
    for path in INFRA.glob("app_*.tf"):
        for block in re.split(r"^(?=resource |data )", path.read_text(), flags=re.MULTILINE):
            if block.startswith(("resource ", "data ")):
                assert "count " in block or "for_each " in block, (
                    f"{path.name}: unguarded {block.splitlines()[0]}"
                )


def test_app_alb_is_never_open_to_the_world_by_default():
    variables = (INFRA / "app_variables.tf").read_text()
    m = re.search(r'variable "app_allowed_cidrs" \{.*?default\s*=\s*(\[[^\]]*\])', variables, re.DOTALL)
    assert m and m.group(1).replace(" ", "") == "[]"
    assert _tf_default(variables, "app_allow_public") == "false"
    assert "0.0.0.0/0" in variables and "app_allow_public" in variables  # the validation that guards it
    alb = (INFRA / "app_alb.tf").read_text()
    assert "0.0.0.0/0" not in alb
    assert "cidr_ipv4         = each.value" in alb


def test_app_task_role_invokes_exactly_one_endpoint():
    iam = (INFRA / "app_iam.tf").read_text()
    m = re.search(r'actions\s*=\s*\["sagemaker:InvokeEndpoint"\]\s*resources\s*=\s*\[([^\]]*)\]', iam)
    assert m and m.group(1).strip() == "local.app_endpoint_arn"
    network = (INFRA / "app_network.tf").read_text()
    assert re.search(r'app_endpoint_arn\s*=.*:endpoint/\$\{local\.app_endpoint\}"', network)
    assert "sagemaker:*" not in iam and '"*"' not in re.search(
        r'"InvokeAppEndpointOnly".*?\n  \}', iam, re.DOTALL
    ).group(0)


def test_app_runs_on_graviton_with_one_writer():
    ecs = (INFRA / "app_ecs.tf").read_text()
    assert 'cpu_architecture        = "ARM64"' in ecs
    assert "deployment_minimum_healthy_percent = 0" in ecs
    assert "deployment_maximum_percent         = 100" in ecs
    variables = (INFRA / "app_variables.tf").read_text()
    assert "var.app_desired_count <= 1" in variables


def test_app_holds_no_secrets_and_logs_are_bounded():
    text = _app_tf()
    assert "ANTHROPIC_API_KEY" not in text.replace("ANTHROPIC_API_KEY, Teller", "")
    assert _tf_default((INFRA / "app_variables.tf").read_text(), "app_log_retention_days") == "14"
    assert "scan_on_push = true" in text and "countNumber = 5" in text
