"""Portable robotics input contract reported by source drivers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class RoboticsContractError(ValueError):
    """Raised when a source or probe plan violates the portable robotics contract."""


@dataclass(frozen=True)
class EpisodeUnit:
    """The independent unit of a source and the key that groups repeated attempts."""

    unit: str
    grouping_key: str


@dataclass(frozen=True)
class SourceDescription:
    """Native scientific meaning of one candidate source, reported by its driver."""

    environment_id: str
    native_format: str
    driver_version: str
    revision: str
    license: str
    content_digest: str
    episode_unit: EpisodeUnit
    episodes: int
    observation_fields: tuple[str, ...]
    action_fields: tuple[str, ...]
    language_field: str | None
    task_field: str | None
    cost_fields: dict[str, str]
    success_definition: str
    reset_semantics: str
    max_steps: int
    evaluation_contract_digest: str
    missing: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        for field in ("observation_fields", "action_fields", "missing"):
            record[field] = list(record[field])
        return record


def require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RoboticsContractError(f"{field} must be a non-empty string")
    return value
