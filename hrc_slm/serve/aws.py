"""Shared boto3 seam. boto3 is imported lazily so CI and tests never need it."""

from __future__ import annotations

import os

DEFAULT_REGION = "us-east-1"


def _boto3():
    import boto3

    return boto3


def resolve_region(region: str | None = None) -> str:
    """Explicit arg, then env AWS_REGION / AWS_DEFAULT_REGION, then the boto3 session, then us-east-1."""
    if region:
        return region
    env = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    if env:
        return env
    return _boto3().session.Session().region_name or DEFAULT_REGION


def resolve_profile(profile: str | None = None) -> str | None:
    """Explicit arg, then env AWS_PROFILE, else None (boto3 default credential chain)."""
    return profile or os.environ.get("AWS_PROFILE") or None


def make_session(profile: str | None = None, region: str | None = None):
    return _boto3().Session(profile_name=resolve_profile(profile), region_name=resolve_region(region))


def is_not_found(exc: Exception) -> bool:
    """True for botocore ClientErrors meaning 'resource does not exist' (SageMaker uses ValidationException)."""
    err = getattr(exc, "response", {}).get("Error", {})
    code, msg = err.get("Code", ""), err.get("Message", "")
    return (
        "NotFound" in code
        or "NoSuchEntity" in code
        or "Could not find" in msg
        or "does not exist" in msg
        or "Cannot find" in msg
    )
