from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub.utils import HFValidationError, validate_repo_id


@dataclass(frozen=True)
class Environment:
    path: Path
    name: str
    models: tuple[str, ...]
    endpoint: str
    sagemaker: dict[str, Any] | None
    aws_sigv4: dict[str, Any] | None
    timeout_s: float
    lifecycle: dict[str, Any]
    pricing: dict[str, Any]
    raw: dict[str, Any]
    fingerprint: str


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def load_environment(value: str) -> Environment:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        path = candidate
    elif candidate.is_dir():
        path = candidate / "environment.yaml"
    else:
        path = Path(__file__).resolve().parents[1] / "environments" / value / "environment.yaml"
    if not path.is_file():
        raise ValueError(f"environment configuration not found: {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    name = str(raw.get("name") or path.parent.name)
    configured_models = raw.get("models") or []
    if not isinstance(configured_models, list) or not all(
        isinstance(model, str) and model for model in configured_models
    ):
        raise ValueError(f"{path}: models must be a list of model identifiers")
    endpoint = raw.get("endpoint")
    sagemaker = raw.get("sagemaker")
    aws_sigv4 = raw.get("aws_sigv4")
    if sagemaker is not None and aws_sigv4 is not None:
        raise ValueError(f"{path}: configure either sagemaker or aws_sigv4, not both")
    timeout_s = float(raw.get("timeout_s", 120))
    lifecycle = raw.get("lifecycle") or {"type": "external"}
    pricing = raw.get("pricing") or {}
    if sagemaker is not None:
        if not isinstance(sagemaker, dict):
            raise ValueError(f"{path}: sagemaker must be a mapping")
        region = sagemaker.get("region")
        if not isinstance(region, str) or not region:
            raise ValueError(f"{path}: sagemaker.region is required")
        instance_type = sagemaker.get("instance_type")
        if not isinstance(instance_type, str) or not instance_type:
            raise ValueError(f"{path}: sagemaker.instance_type is required")
        endpoint_name = sagemaker.get("endpoint_name")
        endpoints = sagemaker.get("endpoints")
        if endpoint_name is not None and (not isinstance(endpoint_name, str) or not endpoint_name):
            raise ValueError(f"{path}: sagemaker.endpoint_name must be a model endpoint name")
        if endpoints is not None and (
            not isinstance(endpoints, dict)
            or not all(
                isinstance(model, str) and model and isinstance(name, str) and name
                for model, name in endpoints.items()
            )
        ):
            raise ValueError(
                f"{path}: sagemaker.endpoints must map model identifiers to endpoint names"
            )
        if endpoint_name and endpoints:
            raise ValueError(
                f"{path}: configure either sagemaker.endpoint_name or sagemaker.endpoints"
            )
        if not endpoint_name and not endpoints:
            raise ValueError(f"{path}: sagemaker.endpoint_name or sagemaker.endpoints is required")
        if endpoints:
            missing = [model for model in configured_models if model not in endpoints]
            if missing:
                raise ValueError(
                    f"{path}: sagemaker.endpoints is missing configured models: "
                    + ", ".join(missing)
                )
        elif len(configured_models) > 1:
            raise ValueError(f"{path}: multiple SageMaker models require sagemaker.endpoints")
        inference_components = sagemaker.get("inference_components")
        if inference_components is not None and (
            not isinstance(inference_components, dict)
            or not all(
                isinstance(model, str) and model and isinstance(name, str) and name
                for model, name in inference_components.items()
            )
        ):
            raise ValueError(
                f"{path}: sagemaker.inference_components must map model identifiers to "
                "inference component names"
            )
        if inference_components:
            missing = [model for model in configured_models if model not in inference_components]
            if missing:
                raise ValueError(
                    f"{path}: sagemaker.inference_components is missing configured models: "
                    + ", ".join(missing)
                )
        if not isinstance(endpoint, str) or not endpoint:
            endpoint = f"https://runtime.sagemaker.{region}.amazonaws.com"
    elif aws_sigv4 is not None:
        if not isinstance(aws_sigv4, dict):
            raise ValueError(f"{path}: aws_sigv4 must be a mapping")
        region = aws_sigv4.get("region")
        if not isinstance(region, str) or not region:
            raise ValueError(f"{path}: aws_sigv4.region is required")
        service = aws_sigv4.get("service", "lambda")
        if service != "lambda":
            raise ValueError(f"{path}: aws_sigv4.service={service!r} is not supported")
        function_arn = aws_sigv4.get("function_arn")
        if not isinstance(function_arn, str) or not function_arn.startswith(
            f"arn:aws:lambda:{region}:"
        ):
            raise ValueError(
                f"{path}: aws_sigv4.function_arn must be a Lambda ARN in region {region}"
            )
        function_url = aws_sigv4.get("function_url")
        if not isinstance(function_url, str) or not function_url.startswith("https://"):
            raise ValueError(f"{path}: aws_sigv4.function_url (https://...) is required")
        if not isinstance(endpoint, str) or not endpoint:
            endpoint = function_url.rstrip("/")
    elif not isinstance(endpoint, str) or not endpoint:
        raise ValueError(f"{path}: endpoint is required")
    if timeout_s <= 0:
        raise ValueError(f"{path}: timeout_s must be positive")
    if not isinstance(lifecycle, dict):
        raise ValueError(f"{path}: lifecycle must be a mapping")
    if lifecycle.get("type", "external") not in {"external", "managed"}:
        raise ValueError(f"{path}: lifecycle.type must be external or managed")

    execution_config = {key: value for key, value in raw.items() if key != "models"}
    fingerprint = hashlib.sha256(_canonical(execution_config).encode()).hexdigest()
    return Environment(
        path=path.resolve(),
        name=name,
        models=tuple(configured_models),
        endpoint=endpoint,
        sagemaker=sagemaker,
        aws_sigv4=aws_sigv4,
        timeout_s=timeout_s,
        lifecycle=lifecycle,
        pricing=pricing,
        raw=raw,
        fingerprint=fingerprint,
    )


def model_slug(model: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model.strip("/"))
    slug = slug.strip("-") or "model"
    if len(slug) <= 80:
        return slug
    suffix = hashlib.sha256(model.encode()).hexdigest()[:10]
    return f"{slug[:69]}-{suffix}"


def tokenizer_id(checkpoint: Any, model: str) -> str:
    """The tokenizer for `model`: the checkpoint /health reports, when this machine can load it.

    A container reports the path it loaded from (/opt/ml/model/...), which exists only on the
    server; the model identifier the run was given is the fallback.
    """
    if not isinstance(checkpoint, str) or not checkpoint:
        return model
    if Path(checkpoint).exists():
        return checkpoint
    try:
        validate_repo_id(checkpoint)
    except HFValidationError:
        return model
    return checkpoint


def environment_runs_dir(environment: Environment) -> Path:
    return environment.path.parent / "runs"


def accepted_baseline_dir(environment: Environment, model: str) -> Path:
    return environment_runs_dir(environment) / model_slug(model)
