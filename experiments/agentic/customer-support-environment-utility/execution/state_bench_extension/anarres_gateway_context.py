"""Shared request attribution for gateway-backed STATE-Bench extensions."""

from __future__ import annotations

import json
from contextvars import ContextVar, Token
from typing import Any

_JOB_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar("anarres_gateway_job", default=None)


def resolve_response_cost(
    *, model: str, reported_cost: float | None, zero_cost_models_json: str
) -> tuple[float | None, str]:
    """Resolve one gateway cost without silently treating missing data as zero."""
    try:
        models = json.loads(zero_cost_models_json)
    except json.JSONDecodeError as error:
        raise ValueError("zero-cost model declaration must be valid JSON") from error
    if not isinstance(models, list) or any(
        not isinstance(candidate, str) or not candidate.strip() for candidate in models
    ):
        raise ValueError("zero-cost model declaration must be a JSON string array")
    if reported_cost is not None:
        return reported_cost, "gateway_header"
    if model in {candidate.strip() for candidate in models}:
        return 0.0, "configured_zero_cost_model"
    return None, "missing"


def set_job_context(*, task_id: str, run_index: int) -> Token:
    """Bind gateway requests to one benchmark job in the current worker context."""
    return _JOB_CONTEXT.set({"task_id": task_id, "run_index": run_index})


def get_job_context() -> dict[str, Any]:
    """Return a copy of the active benchmark-job attribution."""
    return dict(_JOB_CONTEXT.get() or {})


def reset_job_context(token: Token) -> None:
    """Restore the worker's previous request-attribution context."""
    _JOB_CONTEXT.reset(token)
