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
    assert _tf_map((INFRA / "sagemaker.tf").read_text(), "container_env") == sagemaker.CONTAINER_ENV


def test_terraform_defaults_match_boto3():
    variables = (INFRA / "variables.tf").read_text()
    assert _tf_default(variables, "lmi_image_tag") == sagemaker.LMI_IMAGE_TAG
    assert _tf_default(variables, "dlc_account") == sagemaker.DLC_ACCOUNT
    assert _tf_default(variables, "instance_type") == sagemaker.DEFAULT_INSTANCE
    assert _tf_default(variables, "max_instances") == "1"
